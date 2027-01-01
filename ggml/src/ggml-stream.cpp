#include "ggml-stream.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

static constexpr size_t PG = 4096;
static size_t pg_up(size_t x) { return (x + PG - 1) & ~(PG - 1); }

//
// file and memory
//

static void * vm_reserve(size_t n, bool commit) {
#ifdef _WIN32
    return VirtualAlloc(nullptr, n, MEM_RESERVE | (commit ? MEM_COMMIT : 0), commit ? PAGE_READWRITE : PAGE_NOACCESS);
#else
    void * p = mmap(nullptr, n, commit ? PROT_READ | PROT_WRITE : PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
#endif
}

static void vm_free(void * p, size_t n) {
#ifdef _WIN32
    VirtualFree(p, 0, MEM_RELEASE); GGML_UNUSED(n);
#else
    munmap(p, n);
#endif
}

struct stream_file {
    std::string path;
#ifdef _WIN32
    HANDLE h = INVALID_HANDLE_VALUE;
    int64_t size = 0;
#else
    int h = -1;
#endif
    bool open(const char * p) {
        path = p;
#ifdef _WIN32
        std::wstring w(MultiByteToWideChar(CP_UTF8, 0, p, -1, nullptr, 0), 0);
        MultiByteToWideChar(CP_UTF8, 0, p, -1, &w[0], (int) w.size());
        h = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        LARGE_INTEGER li;
        if (h == INVALID_HANDLE_VALUE || !GetFileSizeEx(h, &li)) { return false; }
        size = li.QuadPart;
        return true;
#else
        h = ::open(p, O_RDONLY);
        return h >= 0;
#endif
    }
    void close() {
#ifdef _WIN32
        if (h != INVALID_HANDLE_VALUE) { CloseHandle(h); h = INVALID_HANDLE_VALUE; }
#else
        if (h >= 0) { ::close(h); h = -1; }
#endif
    }
    // offs, n and dst are multiples of 4 KiB; the end may lie past the end of the file
    bool read(void * dst, size_t offs, size_t n) const {
#ifdef _WIN32
        static thread_local HANDLE ev = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        OVERLAPPED ov = {};
        ov.Offset     = (DWORD) offs;
        ov.OffsetHigh = (DWORD) (offs >> 32);
        ov.hEvent     = ev;
        DWORD got = 0;
        if (!ReadFile(h, dst, (DWORD) n, nullptr, &ov) && GetLastError() != ERROR_IO_PENDING) { return false; }
        if (!GetOverlappedResult(h, &ov, &got, TRUE)) { return false; }
        return got == n || (int64_t) (offs + got) == size;
#else
        size_t d = 0;
        while (d < n) {
            const ssize_t r = pread(h, (char *) dst + d, n - d, offs + d);
            if (r < 0) { return false; }
            if (r == 0) { break; }
            d += r;
        }
        return true;
#endif
    }
};

//
// tensors, layers, cache
//

struct stream_tensor {
    const char * data   = nullptr;
    size_t       nbytes = 0;
    size_t       ex_size = 0;
    size_t       offs   = 0;       // in the file
    int          layer  = -1;
    int          part   = 0;
    size_t       blk_offs = 0;     // in the block of an expert
    const stream_file * file = nullptr;
    std::vector<const char *> ptr; // address of every cached expert
};

struct stream_layer {
    std::vector<stream_tensor *> parts;
    int    n_expert   = 0;
    size_t entry_size = 0;         // block of one expert: all its matrices, a multiple of 4 KiB
    size_t offs       = 0;         // first block in the expert file
    int    cls        = -1;
    std::vector<int32_t> entry;    // expert -> cache entry or -1
};

struct stream_entry { int32_t layer = -1, ex = -1, prev = -1, next = -1; };

// cache entries of one size, least recently used first
struct stream_class {
    size_t size = 0;
    size_t n_total = 0;            // experts of this size in the model
    size_t n_layer = 0;
    std::vector<char *> at;        // address of each entry
    std::vector<int>    unused;
    int    n_fixed = 0;            // the entries after these are in the layer slots, lent while the GPU does not need them
    char * addr(int i) const { return at[i]; }
    int    head = -1, tail = -1;
    std::vector<stream_entry> e;

    void unlink(int i) {
        stream_entry & x = e[i];
        (x.prev >= 0 ? e[x.prev].next : head) = x.next;
        (x.next >= 0 ? e[x.next].prev : tail) = x.prev;
        x.prev = x.next = -1;
    }
    void push_back(int i) {
        e[i].prev = tail; e[i].next = -1;
        (tail >= 0 ? e[tail].next : head) = i;
        tail = i;
    }
};

struct stream_job { const stream_file * f; char * dst; size_t offs, n; };

static struct stream_state {
    std::mutex mtx;
    bool ready = false;
    std::vector<std::unique_ptr<stream_file>>   files;
    stream_file experts;
    std::vector<std::unique_ptr<stream_tensor>> tensors;
    std::map<int, stream_layer> layers;
    std::vector<stream_class>   classes;
    std::vector<std::pair<char *, size_t>> lent;   // the layer slots

    // the op in progress
    std::vector<stream_job> jobs;
    std::atomic<int>  next{0};
    std::atomic<bool> failed{false};

    // statistics
    int64_t n_hit = 0, n_miss = 0, n_seed = 0, us_wait = 0, n_ops = 0, t_job = 0;
    bool    trace = false;
    int64_t n_tok = 0;
    FILE *  f_ids = nullptr;
} g;

// memory shared with the GPU, set by its backend. The CPU also reads it much faster than plain memory (29 against 20 tok/s).
static void * (*g_alloc)(size_t)       = nullptr;
static void   (*g_alloc_slots)(size_t) = nullptr;   // called first, with the size of the largest layer

extern "C" void ggml_stream_set_alloc(void * (*f)(size_t), void (*slots)(size_t)) { g_alloc = f; g_alloc_slots = slots; }

static size_t phys_free() {
#ifdef _WIN32
    MEMORYSTATUSEX m = {}; m.dwLength = sizeof m;
    GlobalMemoryStatusEx(&m);
    return (size_t) m.ullAvailPhys;
#else
    return (size_t) sysconf(_SC_AVPHYS_PAGES) * sysconf(_SC_PAGESIZE);
#endif
}

static void stream_print_stats() {
    fprintf(stderr, "stream: %lld experts from the cache, %lld from the SSD (%.1f%% hits), %lld copied from prompt slots, waited %.2f s in %lld ops\n",
            (long long) g.n_hit, (long long) g.n_miss, 100.0 * g.n_hit / std::max<int64_t>(1, g.n_hit + g.n_miss), (long long) g.n_seed,
            g.us_wait / 1e6, (long long) g.n_ops);
    g.n_hit = g.n_miss = g.n_seed = g.us_wait = g.n_ops = 0;
}

// The expert file: the matrices of each expert side by side, so that a miss is one large read instead of three smaller
// ones. Made once from the GGUF file, next to it (or GGML_STREAM_FILE).
static void stream_open_experts(uint64_t hash, size_t size) {
    const char * e = getenv("GGML_STREAM_FILE");
    const std::string path = e ? e : g.files[0]->path + ".experts";
    char * page = (char *) vm_reserve(PG, true);
    auto valid = [&] { return g.experts.open(path.c_str()) && g.experts.read(page, 0, PG) && memcmp(page, "ORYONEXP", 8) == 0 && memcmp(page + 8, &hash, 8) == 0; };
    if (!valid()) {
        g.experts.close();
        fprintf(stderr, "stream: writing %s (%.1f GB), only once\n", path.c_str(), size / 1e9);
        const int64_t t0 = ggml_time_ms();
        FILE * f = ggml_fopen((path + ".tmp").c_str(), "wb");
        if (!f) { GGML_ABORT("cannot write %s.tmp: set GGML_STREAM_FILE to a folder with enough free space", path.c_str()); }
        memset(page, 0, PG); memcpy(page, "ORYONEXP", 8); memcpy(page + 8, &hash, 8);
        bool ok = fwrite(page, 1, PG, f) == PG;
        for (auto & kv : g.layers) {
            stream_layer & l = kv.second;
            size_t nmax = 0;
            for (auto * t : l.parts) { nmax = std::max(nmax, pg_up(t->offs % PG + t->nbytes)); }
            const size_t n = l.entry_size * l.n_expert;
            char * in = (char *) vm_reserve(nmax, true), * out = (char *) vm_reserve(n, true);
            GGML_ASSERT(in && out);
            for (auto * t : l.parts) {
                const size_t o0 = t->offs / PG * PG, nr = pg_up(t->offs % PG + t->nbytes);
                for (size_t o = 0; ok && o < nr; o += 16ull << 20) { ok = t->file->read(in + o, o0 + o, std::min<size_t>(16ull << 20, nr - o)); }
                for (int ex = 0; ex < l.n_expert; ++ex) { memcpy(out + ex * l.entry_size + t->blk_offs, in + t->offs % PG + ex * t->ex_size, t->ex_size); }
            }
            ok = ok && fwrite(out, 1, n, f) == n;
            vm_free(in, nmax); vm_free(out, n);
        }
        ok = fclose(f) == 0 && ok;
        if (!ok) { remove((path + ".tmp").c_str()); GGML_ABORT("writing %s failed (disk full?)", path.c_str()); }
        remove(path.c_str());
        GGML_ASSERT(rename((path + ".tmp").c_str(), path.c_str()) == 0);
        fprintf(stderr, "stream: written in %.0f s\n", (ggml_time_ms() - t0) / 1e3);
        GGML_ASSERT(valid() && "the expert file cannot be read back");
    }
    vm_free(page, PG);
}

// offsets of the parts, size classes and the cache; g.mtx is held
static void stream_setup() {
    if (g.ready) { return; }
    size_t total = 0, offs = PG;
    uint64_t hash = 1469598103934665603ull;
    auto mix = [&](uint64_t v) { for (int i = 0; i < 8; ++i) { hash = (hash ^ (v >> (8*i) & 255)) * 1099511628211ull; } };
    for (auto & kv : g.layers) {
        stream_layer & l = kv.second;
        std::sort(l.parts.begin(), l.parts.end(), [](const stream_tensor * a, const stream_tensor * b) { return a->offs < b->offs; });
        for (size_t i = 0; i < l.parts.size(); ++i) {
            stream_tensor * t = l.parts[i];
            t->part     = (int) i;
            t->blk_offs = l.entry_size;
            l.entry_size += (t->ex_size + 127) & ~(size_t) 127;
            t->ptr.assign(l.n_expert, nullptr);
            mix(t->offs); mix(t->nbytes); mix(t->ex_size);
        }
        l.entry_size = pg_up(l.entry_size);
        l.offs = offs;
        offs  += l.entry_size * l.n_expert;
        mix(l.entry_size); mix(l.n_expert);
        l.entry.assign(l.n_expert, -1);
        for (size_t c = 0; c < g.classes.size(); ++c) { if (g.classes[c].size == l.entry_size) { l.cls = (int) c; } }
        if (l.cls < 0) { l.cls = (int) g.classes.size(); g.classes.emplace_back(); g.classes.back().size = l.entry_size; }
        g.classes[l.cls].n_total += l.n_expert;
        g.classes[l.cls].n_layer += 1;
        total += l.entry_size * l.n_expert;
    }
    stream_open_experts(hash, offs);

    if (g_alloc_slots) {
        size_t n = 0;
        for (auto & kv : g.layers) { n = std::max(n, kv.second.entry_size * kv.second.n_expert); }
        g_alloc_slots(n);
    }
    const char * e = getenv("GGML_STREAM_CACHE_MIB");
    const size_t avail = phys_free();
    const size_t keep  = 1792ull << 20;   // for the system and the buffers that are not touched yet (about 0.5 GiB)
    size_t want = e ? (size_t) atoll(e) << 20 : avail > keep + (512ull << 20) ? avail - keep : 512ull << 20;
    // the slots go to the most common size; the other sizes get more of the rest, so that all have the same share
    size_t lent = 0;
    for (auto & x : g.lent) { lent += x.second; }
    stream_class * big = &g.classes[0];
    for (auto & c : g.classes) { if (c.n_total > big->n_total) { big = &c; } }
    want = std::min(want + lent, total);
    int n_plain = 0, n_chunks = 0;
    for (auto & c : g.classes) {
        size_t n_slot = 0;
        if (&c == big) { for (auto & x : g.lent) { n_slot += x.second / c.size; } }
        size_t n = (size_t) ((double) want * (c.size * c.n_total) / total) / c.size;
        n = std::min(std::max<size_t>(n > n_slot ? n - n_slot : 0, 256), c.n_total);
        const size_t n_chunk = (1ull << 30) / c.size;
        for (size_t k = 0; k < n; k += n_chunk) {
            const size_t k_n = std::min(n_chunk, n - k);
            char * m = g_alloc && n_plain == 0 ? (char *) g_alloc(k_n * c.size) : nullptr;
            if (!m) { m = (char *) vm_reserve(k_n * c.size, true); ++n_plain; }
            GGML_ASSERT(m && "no memory for the expert cache");
            ++n_chunks;
            for (size_t i = 0; i < k_n; ++i) { c.at.push_back(m + i * c.size); }
        }
        c.n_fixed = (int) c.at.size();
        if (&c == big) { for (auto & x : g.lent) { for (size_t i = 0; i < x.second / c.size; ++i) { c.at.push_back(x.first + i * c.size); } } }
        c.e.resize(c.at.size());
        for (int i = (int) c.at.size(); i-- > 0; ) { c.unused.push_back(i); }
    }
    g.trace = getenv("GGML_STREAM_TRACE") != nullptr;
    fprintf(stderr, "stream: %zu layers, %.2f GiB of experts on the SSD, cache %.2f GiB (%.0f%%, %s memory), free RAM %.1f GiB\n", g.layers.size(), total / 1073741824.0,
            want / 1073741824.0, 100.0 * want / total, n_plain == 0 ? "shared" : n_plain == n_chunks ? "plain" : "part shared, part plain", avail / 1073741824.0);
    if (const char * fi = getenv("GGML_STREAM_TRACE_IDS")) { g.f_ids = ggml_fopen(fi, "w"); }
    fprintf(stderr, "stream: %zu layers, %.2f GiB of experts on the SSD, cache %.2f GiB (%.0f%%, %s memory), free RAM %.1f GiB\n", g.layers.size(), total / 1073741824.0,
            want / 1073741824.0, 100.0 * want / total, n_plain == 0 ? "shared" : n_plain == n_chunks ? "plain" : "part shared, part plain", avail / 1073741824.0);
    g.ready = true;
}

// called by the backend for each of its layer slots (from g_alloc_slots, g.mtx is held)
extern "C" void ggml_stream_add_slot(void * base, size_t size) { g.lent.push_back({ (char *) base, size }); }

static stream_tensor * stream_find(const ggml_tensor * t) {
    if (!t->buffer || !ggml_stream_is_buft(t->buffer->buft)) { return nullptr; }
    for (auto & s : g.tensors) { if (s->data == t->data) { return s.get(); } }   // 120 entries, once per op and thread
    return nullptr;
}

static void stream_drop(stream_class & c, int i) {
    c.unlink(i);
    stream_layer & o = g.layers[c.e[i].layer];
    o.entry[c.e[i].ex] = -1;
    for (auto * t : o.parts) { t->ptr[c.e[i].ex] = nullptr; }
    c.e[i].layer = -1;
}

// an entry for (layer, ex), evicting the least recently used one; g.mtx is held. The caller fills it.
static int stream_take(int il, stream_layer & l, int ex) {
    stream_class & c = g.classes[l.cls];
    int i;
    if (!c.unused.empty()) {
        i = c.unused.back();
        c.unused.pop_back();
    } else {
        i = c.head;
        stream_drop(c, i);
    }
    c.e[i].layer = il;
    c.e[i].ex    = ex;
    c.push_back(i);
    l.entry[ex] = i;
    for (auto * t : l.parts) { t->ptr[ex] = c.addr(i) + t->blk_offs; }
    return i;
}

// lend = false: a large batch starts and the GPU needs its slots; true: the cache may use them
extern "C" void ggml_stream_lend_slots(bool lend) {
    std::lock_guard<std::mutex> lk(g.mtx);
    for (auto & c : g.classes) {
        c.unused.erase(std::remove_if(c.unused.begin(), c.unused.end(), [&](int i) { return i >= c.n_fixed; }), c.unused.end());
        for (int i = c.n_fixed; i < (int) c.e.size(); ++i) {
            if (c.e[i].layer >= 0) { stream_drop(c, i); }
            if (lend) { c.unused.push_back(i); }
        }
    }
}

extern "C" bool ggml_stream_enabled(void) {
    static const bool v = [] { const char * e = getenv("GGML_STREAM_EXPERTS"); return e && e[0] == '1'; }();
    return v;
}

extern "C" bool ggml_stream_type_ok(enum ggml_type type) {
    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_XS;
}

//
// buffer type: reserved addresses only
//

struct stream_buffer { void * base; size_t size; };

static const char * stream_buft_name(ggml_backend_buffer_type_t) { return "SSD_Stream"; }
static void   stream_buf_free(ggml_backend_buffer_t b) { auto * c = (stream_buffer *) b->context; vm_free(c->base, c->size); delete c; }
static void * stream_buf_base(ggml_backend_buffer_t b) { return ((stream_buffer *) b->context)->base; }
static void   stream_buf_memset(ggml_backend_buffer_t, ggml_tensor *, uint8_t, size_t, size_t) { GGML_ABORT("streamed tensors are read-only"); }
static void   stream_buf_set(ggml_backend_buffer_t, ggml_tensor *, const void *, size_t, size_t) { GGML_ABORT("streamed tensors are read-only"); }
static void   stream_buf_get(ggml_backend_buffer_t, const ggml_tensor *, void *, size_t, size_t) { GGML_ABORT("streamed tensors cannot be copied"); }
static void   stream_buf_clear(ggml_backend_buffer_t, uint8_t) {}

static ggml_backend_buffer_t stream_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_buffer_i iface = {};
    iface.free_buffer   = stream_buf_free;
    iface.get_base      = stream_buf_base;
    iface.memset_tensor = stream_buf_memset;
    iface.set_tensor    = stream_buf_set;
    iface.get_tensor    = stream_buf_get;
    iface.clear         = stream_buf_clear;
    const size_t n = pg_up(size ? size : 1);
    void * p = vm_reserve(n, false);
    return p ? ggml_backend_buffer_init(buft, iface, new stream_buffer{ p, n }, size) : nullptr;
}
static size_t stream_buft_align(ggml_backend_buffer_type_t) { return 128; }
static bool   stream_buft_is_host(ggml_backend_buffer_type_t) { return true; }

extern "C" ggml_backend_buffer_type_t ggml_stream_buffer_type(void) {
    static ggml_backend_buffer_type bt = [] {
        ggml_backend_buffer_type b = {};
        b.iface.get_name      = stream_buft_name;
        b.iface.alloc_buffer  = stream_buft_alloc;
        b.iface.get_alignment = stream_buft_align;
        b.iface.is_host       = stream_buft_is_host;
        return b;
    }();
    return &bt;
}

extern "C" bool ggml_stream_is_buft(ggml_backend_buffer_type_t buft) { return buft && buft->iface.get_name == stream_buft_name; }

extern "C" void ggml_stream_register(const ggml_tensor * t, const char * path, size_t offs) {
    std::lock_guard<std::mutex> lk(g.mtx);
    GGML_ASSERT(!g.ready && "only one streamed model per process");
    const stream_file * f = nullptr;
    for (auto & x : g.files) { if (x->path == path) { f = x.get(); } }
    if (!f) {
        auto n = std::make_unique<stream_file>();
        if (!n->open(path)) { GGML_ABORT("cannot open %s for unbuffered reading", path); }
        f = n.get();
        g.files.push_back(std::move(n));
    }
    auto s = std::make_unique<stream_tensor>();
    int il = 0;
    sscanf(t->name, "blk.%d.", &il);
    s->data = (const char *) t->data; s->nbytes = ggml_nbytes(t); s->ex_size = t->nb[2]; s->offs = offs; s->layer = il; s->file = f;
    stream_layer & l = g.layers[il];
    l.n_expert = (int) t->ne[2];
    l.parts.push_back(s.get());
    g.tensors.push_back(std::move(s));
}

//
// CPU
//

extern "C" const char * const * ggml_stream_acquire(const ggml_tensor * t, const ggml_tensor * ids, int ith, int nth, void (*barrier)(void *), void * arg) {
    stream_tensor * s = stream_find(t);
    if (!s) { return nullptr; }
    if (ith == 0) {
        std::lock_guard<std::mutex> lk(g.mtx);
        stream_setup();
        stream_layer & l = g.layers[s->layer];
        stream_class & c = g.classes[l.cls];
        g.jobs.clear();
        int n_new = 0;
        // two passes: first refresh the cached ones, so that the misses do not evict them
        for (int pass = 0; pass < 2; ++pass) {
            for (int64_t i1 = 0; i1 < ids->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < ids->ne[0]; ++i0) {
                    const int32_t ex = *(const int32_t *) ((const char *) ids->data + i1*ids->nb[1] + i0*ids->nb[0]);
                    if (ex < 0 || ex >= l.n_expert) { continue; }
                    const int i = l.entry[ex];
                    if (pass == 0) {
                        if (i >= 0 && c.tail != i) { c.unlink(i); c.push_back(i); }
                    } else if (i < 0) {
                        const int k = stream_take(s->layer, l, ex);
                        g.jobs.push_back({ &g.experts, c.addr(k), l.offs + ex * l.entry_size, l.entry_size });
                        ++n_new;
                    }
                }
            }
        }
        if (s->part == 0) { g.n_miss += n_new; g.n_hit += ids->ne[0] * ids->ne[1] - n_new; } else { g.n_miss += n_new; }
        ++g.n_ops;
        if (g.trace && s->part == 0) {
            if (g.f_ids) { fprintf(g.f_ids, "%d", s->layer); for (int64_t i1 = 0; i1 < ids->ne[1]; ++i1) { for (int64_t i0 = 0; i0 < ids->ne[0]; ++i0) { fprintf(g.f_ids, " %d", *(const int32_t *) ((const char *) ids->data + i1*ids->nb[1] + i0*ids->nb[0])); } } fputc('\n', g.f_ids); }
            if (s->layer == g.layers.begin()->first && ++g.n_tok % 100 == 0) { stream_print_stats(); }
        }
        g.t_job = ggml_time_us();
        g.next.store(0, std::memory_order_relaxed);
    }
    barrier(arg);
    if (!g.jobs.empty()) {
        for (;;) {
            const int j = g.next.fetch_add(1, std::memory_order_relaxed);
            if (j >= (int) g.jobs.size()) { break; }
            if (!g.jobs[j].f->read(g.jobs[j].dst, g.jobs[j].offs, g.jobs[j].n)) { g.failed = true; }
        }
        barrier(arg);
        if (ith == 0) { g.us_wait += ggml_time_us() - g.t_job; }
        GGML_ASSERT(!g.failed && "reading the experts from the SSD failed");
    }
    return s->ptr.data();
    GGML_UNUSED(nth);
}

//
// whole layers
//

extern "C" bool ggml_stream_locate(const ggml_tensor * t, ggml_stream_part * part) {
    stream_tensor * s = stream_find(t);
    if (!s) { return false; }
    if (!g.ready) { std::lock_guard<std::mutex> lk(g.mtx); stream_setup(); }
    if (part) { part->layer = s->layer; part->offs = s->blk_offs; part->stride = g.layers.at(s->layer).entry_size; }
    return true;
}

extern "C" int ggml_stream_next_layer(int layer) {
    auto it = g.layers.upper_bound(layer);
    return it == g.layers.end() ? -1 : it->first;
}

extern "C" size_t ggml_stream_max_layer_size(void) {
    { std::lock_guard<std::mutex> lk(g.mtx); stream_setup(); }
    size_t n = 0;
    for (auto & kv : g.layers) { n = std::max(n, kv.second.entry_size * kv.second.n_expert); }
    return n;
}

extern "C" int ggml_stream_n_expert(int layer) { return g.layers.at(layer).n_expert; }

extern "C" bool ggml_stream_read_layer(int layer, char * dst) {
    const stream_layer & l = g.layers.at(layer);
    static constexpr size_t BLK = 4ull << 20;
    std::vector<stream_job> jobs;
    const size_t n = l.entry_size * l.n_expert;
    for (size_t o = 0; o < n; o += BLK) { jobs.push_back({ &g.experts, dst + o, l.offs + o, std::min(BLK, n - o) }); }
    std::atomic<int>  next{0};
    std::atomic<bool> ok{true};
    auto work = [&] {
        for (int j; (j = next.fetch_add(1)) < (int) jobs.size(); ) {
            if (!jobs[j].f->read(jobs[j].dst, jobs[j].offs, jobs[j].n)) { ok = false; }
        }
    };
    std::vector<std::thread> th;
    for (int i = 0; i < 3; ++i) { th.emplace_back(work); }
    work();
    for (auto & t : th) { t.join(); }
    return ok;
}

extern "C" void ggml_stream_seed(int layer, const char * slot, const int * count) {
    stream_layer & l = g.layers.at(layer);
    std::vector<int> order;
    for (int i = 0; i < l.n_expert; ++i) { if (count[i] > 0) { order.push_back(i); } }
    std::sort(order.begin(), order.end(), [&](int a, int b) { return count[a] > count[b]; });
    const stream_class & c = g.classes[l.cls];
    order.resize(std::min(order.size(), (size_t) c.n_fixed / c.n_layer));
    for (size_t k = order.size(); k-- > 0; ) {   // the most used one last, so that it is evicted last
        const int ex = order[k];
        std::lock_guard<std::mutex> lk(g.mtx);
        stream_class & cc = g.classes[l.cls];
        const int i = l.entry[ex];
        if (i >= 0) { cc.unlink(i); cc.push_back(i); continue; }
        const int ie = stream_take(layer, l, ex);
        memcpy(cc.addr(ie), slot + ex * l.entry_size, l.entry_size);
        ++g.n_seed;
    }
}

//
// table rows
//

struct ggml_stream_rows {
    stream_file f;
    size_t offs, row_size, n_set;
    char * mem;
    std::vector<int32_t> tag;      // row in each set, -1: empty
    std::mutex mtx;
    char * tmp;
    static constexpr size_t N_TMP = 4096;
#ifdef _WIN32
    HANDLE port = nullptr;
    std::vector<OVERLAPPED> ov;
#endif
    // pages[i] -> tmp + i * 4 KiB
    bool read_pages(const int64_t * pages, size_t n) {
#ifdef _WIN32
        constexpr size_t QD = 128;
        size_t sub = 0, done = 0;
        auto submit = [&] {
            OVERLAPPED & o = ov[sub];
            o = {};
            const uint64_t x = (uint64_t) pages[sub] * PG;
            o.Offset = (DWORD) x; o.OffsetHigh = (DWORD) (x >> 32);
            const BOOL r = ReadFile(f.h, tmp + sub * PG, PG, nullptr, &o);
            ++sub;
            return r || GetLastError() == ERROR_IO_PENDING;
        };
        while (sub < n && sub < QD) { if (!submit()) { return false; } }
        while (done < sub) {
            OVERLAPPED_ENTRY e[64];
            ULONG k = 0;
            if (!GetQueuedCompletionStatusEx(port, e, 64, &k, INFINITE, FALSE)) { return false; }
            for (ULONG i = 0; i < k; ++i) { ++done; if (sub < n && !submit()) { return false; } }
        }
        return true;
#else
        for (size_t i = 0; i < n; ++i) { if (!f.read(tmp + i * PG, pages[i] * PG, PG)) { return false; } }
        return true;
#endif
    }
};

extern "C" ggml_stream_rows * ggml_stream_rows_open(const char * path, size_t offs, size_t row_size, size_t cache_bytes) {
    auto * r = new ggml_stream_rows;
    if (!r->f.open(path)) { delete r; return nullptr; }
    r->offs = offs; r->row_size = row_size;
    r->n_set = std::max<size_t>(1, cache_bytes / row_size);
    r->mem = (char *) vm_reserve(pg_up(r->n_set * row_size), true);
    r->tmp = (char *) vm_reserve(ggml_stream_rows::N_TMP * PG, true);
    r->tag.assign(r->n_set, -1);
#ifdef _WIN32
    r->port = CreateIoCompletionPort(r->f.h, nullptr, 0, 1);
    r->ov.resize(ggml_stream_rows::N_TMP);
#endif
    return r;
}

extern "C" bool ggml_stream_rows_read(ggml_stream_rows * r, const int32_t * rows, size_t n, char * dst) {
    std::lock_guard<std::mutex> lk(r->mtx);
    struct seg { int64_t page; uint32_t off, len; char * dst; };
    std::vector<seg>    segs;
    std::vector<size_t> miss;
    std::vector<char>   tmp_dst;
    const size_t rs = r->row_size;
    if (!dst) { tmp_dst.resize(n * rs); dst = tmp_dst.data(); }   // only fill the cache
    for (size_t i = 0; i < n; ++i) {
        const size_t set = (size_t) rows[i] % r->n_set;
        if (r->tag[set] == rows[i]) { memcpy(dst + i * rs, r->mem + set * rs, rs); continue; }
        miss.push_back(i);
        size_t o = r->offs + (size_t) rows[i] * rs, left = rs;
        char * d = dst + i * rs;
        while (left) {
            const size_t k = std::min(left, PG - o % PG);
            segs.push_back({ (int64_t) (o / PG), (uint32_t) (o % PG), (uint32_t) k, d });
            o += k; d += k; left -= k;
        }
    }
    std::sort(segs.begin(), segs.end(), [](const seg & a, const seg & b) { return a.page < b.page; });
    for (size_t i = 0; i < segs.size(); ) {
        std::vector<int64_t> pages;
        size_t j = i;
        for (; j < segs.size(); ++j) {
            if (pages.empty() || pages.back() != segs[j].page) {
                if (pages.size() == ggml_stream_rows::N_TMP) { break; }
                pages.push_back(segs[j].page);
            }
        }
        if (!r->read_pages(pages.data(), pages.size())) { return false; }
        for (size_t k = 0; i < j; ++i) {
            while (pages[k] != segs[i].page) { ++k; }
            memcpy(segs[i].dst, r->tmp + k * PG + segs[i].off, segs[i].len);
        }
    }
    for (size_t i : miss) {
        const size_t set = (size_t) rows[i] % r->n_set;
        memcpy(r->mem + set * rs, dst + i * rs, rs);
        r->tag[set] = rows[i];
    }
    return true;
}

static std::map<const ggml_tensor *, ggml_stream_rows *> g_rows;

extern "C" bool ggml_stream_rows_enabled(void) {
    static const bool v = [] { const char * e = getenv("LLAMA_PLE_DIRECT"); return e ? e[0] == '1' : ggml_stream_enabled(); }();
    return v;
}

extern "C" void ggml_stream_rows_register(const ggml_tensor * t, const char * path, size_t offs) {
    const char * e = getenv("LLAMA_PLE_CACHE_MIB");
    std::lock_guard<std::mutex> lk(g.mtx);
    g_rows[t] = ggml_stream_rows_open(path, offs, t->nb[1], (size_t) (e ? atoll(e) : 64) << 20);
}

extern "C" ggml_stream_rows * ggml_stream_rows_find(const ggml_tensor * t) {
    std::lock_guard<std::mutex> lk(g.mtx);
    auto it = g_rows.find(t);
    return it == g_rows.end() ? nullptr : it->second;
}
