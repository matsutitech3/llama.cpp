#include <algorithm>
#include <sys/resource.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include "server-pipe.h"

#include "common.h"
#include "log.h"
#undef die   // common.h has a macro of that name
#include "../../a64fx/tools/pipe-ring.h"
#include "../../a64fx/tools/pipe-dspark.h"

#include "server-pc-file.h"

#include <dirent.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>

#include <list>
#include <unordered_map>

// what the ring has no answer to is fatal: the stages' memories would differ from here on, and with srun -K every stage then ends
#define PIPE_DIE(...) do { fprintf(stderr, "pipeline: " __VA_ARGS__); fflush(stderr); _exit(1); } while (0)

namespace {

struct setup {
    std::vector<std::string> hosts;
    std::vector<int>         cuts;
    int S = 1, s = 0, port = 29400; bool tp = false;   // tp: tensor parallelism (TP_HOSTS), every node has all layers
    // PIPE_TP=E with PIPE_HOSTS: every stage is a group of E nodes that share its layers (tensor parallelism), the ring goes through all nodes. Node g E + r is number r of stage g. A batch goes to all
    // nodes of a stage before they compute, the last of them hands the rows on, and the stages work on batches of different users. The weights and the cache of a node are 1 / (E stages) of the model's
    int E = 1, g = 0, r = 0, G = 1;
    setup() {
        auto split = [](const char * v) { std::vector<std::string> r; std::stringstream ss(v ? v : ""); std::string t; while (std::getline(ss, t, ',')) if (!t.empty()) r.push_back(t); return r; };
        hosts = split(getenv("PIPE_HOSTS")); const std::vector<std::string> th = split(getenv("TP_HOSTS"));
        if (th.size() > 1) { if (hosts.size() > 1) PIPE_DIE("PIPE_HOSTS and TP_HOSTS together\n"); hosts = th; tp = true; }
        for (const auto & c : split(getenv("PIPE_CUTS"))) cuts.push_back(atoi(c.c_str()));
        if (hosts.size() < 2) return;
        S = (int) hosts.size();
        const char * st = getenv("PIPE_STAGE") ? getenv("PIPE_STAGE") : getenv("SLURM_PROCID");
        s = st ? atoi(st) : 0;
        if (getenv("PIPE_PORT")) port = atoi(getenv("PIPE_PORT"));
        if (const char * e = getenv("PIPE_TP"); e && atoi(e) > 1 && !tp) { E = atoi(e); if (S % E || S == E) PIPE_DIE("%d hosts are not stages of %d nodes\n", S, E); }
        G = S / E; g = s / E; r = s % E;
        if ((!tp && (int) cuts.size() != G - 1) || s < 0 || s >= S) PIPE_DIE("%d stages need %d PIPE_CUTS (got %zu), node %d\n", G, G - 1, cuts.size(), s);
    }
    int l0() const { return g == 0 || tp ? 0 : cuts[g - 1]; }
    int l1() const { return g == G - 1 || tp ? -1 : cuts[g]; }
    bool hands_on() const { return r == E - 1; }   // the rows or logits of its stage
};
const setup & cfg() { static const setup c; return c; }

pipe_ring    ring;
pipe_weights weights;
int          n_vocab = 0, n_embd_pipe = 0;

// PIPE_TRACE=1: a line about every second of work: this stage's time per pass, drafts, waits, sends, page faults and preemptions, to find what a slow request waited for
struct tracer {
    // 2: only seconds in which this stage computed 1.5 times slower than at its best, with the node's busiest processes (at most every 30 s): cheap enough to leave on. A watcher that
    // looked at every process each second (0.14 of a core) slowed Muse by a quarter (p072): with 48 threads on 48 cores all wait for the one that was interrupted
    const int mode = getenv("PIPE_TRACE") ? atoi(getenv("PIPE_TRACE")) : 0; const bool on = mode > 0; double best[2] = { 1e30, 1e30 }, t_ps = -1e9;
    double t0 = 0, comp = 0, cmax = 0, wait = 0, wmax = 0, draft = 0, sent = 0, left = 0, wait_0 = 0; long n = 0, tok = 0; rusage ru{};
    void pass(int n_tok, double c, double w, double d) {
        if (!on) return;
        const double t = now_ms(); if (n && (t - t0 > 1000 || (n_tok > 8) != (tok > 8 * n))) flush(t);
        if (!n) t0 = t;
        n++; tok += n_tok; comp += c; cmax = std::max(cmax, c); wait += w; wmax = std::max(wmax, w); draft += d;
    }
    void flush(double t) {
        rusage r; getrusage(RUSAGE_SELF, &r); const double b = ring.tx.t_busy; timespec ts; clock_gettime(CLOCK_REALTIME, &ts); char h[16]; tm lt; strftime(h, sizeof h, "%H:%M:%S", localtime_r(&ts.tv_sec, &lt));
        const bool prompt = tok > 8 * n; const double c = prompt ? comp / tok : comp / n; const bool full = prompt ? tok >= 512 * n : n >= 10; bool say = mode == 1;
        if (mode == 2 && full) { double & b1 = best[prompt]; say = c > (prompt ? 2.5 : 1.5) * b1 && b1 < 1e29 && cmax < 20000;   /* a prompt's later passes take longer by themselves; stage 0 counts the time between requests */ b1 = std::min(b1, c); }
        if (say) fprintf(stderr, "TRACE %s %s stage %d passes %ld tokens %ld comp %.2f max %.2f draft %.2f wait %.2f max %.2f send %.2f major %ld minor %ld preempted %ld ms %.0f\n", h, tok > 8 * n ? "prompt" : "decode", cfg().s, n, tok, comp / n, cmax, draft / n, wait / n, wmax, (b - sent) / n,
                r.ru_majflt - ru.ru_majflt, r.ru_minflt - ru.ru_minflt, r.ru_nivcsw - ru.ru_nivcsw, t - t0);
        if (say && mode == 2 && t - t_ps > 30000) {
            t_ps = t; if (FILE * f = popen("ps -eo pcpu,etimes,comm --sort=-pcpu 2>/dev/null | head -n 7 | tail -n 6 | tr -s ' ' | tr '\\n' ';'", "r")) {
                char l[512]; const size_t k = fread(l, 1, sizeof l - 1, f); l[k] = 0; pclose(f); fprintf(stderr, "TRACE %s stage %d busiest (cpu %%, seconds, name): %s\n", h, cfg().s, l); }
        }
        ru = r; sent = b; n = tok = 0; comp = cmax = wait = wmax = draft = 0;
    }
};
tracer trace;

void open_ring(llama_context * ctx) {
    const llama_model * model = llama_get_model(ctx);
    n_vocab    = llama_vocab_n_tokens(llama_model_get_vocab(model));
    n_embd_pipe = cfg().tp ? 0 : llama_model_n_embd_pipe(model);
    if (char b[8]; cfg().tp && llama_model_meta_val_str(model, "general.tp_size", b, sizeof b) < 0) PIPE_DIE("this model cannot be cut by the loader: give a file made by tp-split\n");
    ring.open(cfg().hosts, cfg().port, cfg().s, (int) llama_n_batch(ctx), (int) llama_n_seq_max(ctx), n_embd_pipe, n_vocab); ring.rows_in = cfg().E == 1 || cfg().g > 0;
}

// settings that must be the same on every stage
hdr settings(llama_context * ctx) {
    return { 12, (int32_t) llama_n_batch(ctx), (int32_t) llama_n_ctx(ctx), (int32_t) llama_n_ubatch(ctx), (int32_t) llama_n_seq_max(ctx), 1 };
}

void put(const hdr & h) { ring.tx.put(pack(std::make_pair((const void *) &h, sizeof h))); }

template <typename T> std::pair<const void *, size_t> arr(const T * p, size_t n) { return { (const void *) p, sizeof(T) * n }; }

// the rows of a prompt's piece (21 MB per 512 tokens) are written by the computing threads where they are sent from and read by the next stage where they arrive. They were copied nine times by one
// thread, and the sending thread took a core from the 48: 24 ms per piece (p134). PIPE_DIRECT=0: as before
char * direct = nullptr;
size_t rows_at(int32_t n) { return sizeof(hdr) + 4 * sizeof(int32_t) * (size_t) n; }
bool direct_on() { static const bool v = !(getenv("PIPE_DIRECT") && atoi(getenv("PIPE_DIRECT")) == 0); return v; }
float * reserve_rows(int32_t n) {
    direct = nullptr; if (n <= 64 || !direct_on() || cfg().tp || cfg().s == cfg().S - 1 || !cfg().hands_on()) return nullptr;
    direct = ring.tx.acquire(rows_at(n) + sizeof(float) * (size_t) n * n_embd_pipe);
    return (float *) (direct + rows_at(n));
}

void put_batch(int32_t n, const int32_t * seq, const int32_t * pos, const int32_t * tok, const int32_t * out, const float * rows, bool ack, int flags) {
    const hdr h = { 10, n, 0, flags, 0, ack };
    if (direct && rows == (const float *) (direct + rows_at(n))) {
        char * p = direct; direct = nullptr; memcpy(p, &h, sizeof h); p += sizeof h;
        for (const int32_t * a : { seq, pos, tok, out }) { memcpy(p, a, sizeof(int32_t) * (size_t) n); p += sizeof(int32_t) * (size_t) n; }
        ring.tx.post(rows_at(n) + sizeof(float) * (size_t) n * n_embd_pipe); return;
    }
    ring.tx.put(pack(arr(&h, 1), arr(seq, n), arr(pos, n), arr(tok, n), arr(out, n), arr(rows, rows ? (size_t) n * n_embd_pipe : 0)), n <= 64);
}

// logits that arrived while stage 0 waited for the answer to something else
struct reply { hdr h; std::vector<char> data; };
std::deque<reply> early;

llama_context * front = nullptr;   // stage 0

std::deque<std::function<void(bool)>> exports;   // states on their way (export_begin): their answers (27) come in this order, before that to any later question

const char * next_logits(hdr & r, reply & hold) {
    while (early.empty()) {
        const char * p = ring.read(r);
        if (r.kind == 27 && !exports.empty()) { auto f = std::move(exports.front()); exports.pop_front(); f(r.pad != 0); continue; }
        if (r.kind != 25) return p;
        const std::vector<llama_token> z((const llama_token *) p, (const llama_token *) p + r.n);   // a block of drafts: into the pipeline
        llama_pipe_drafts(front, r.seq, r.pos0, z.data(), (int32_t) z.size(), pipe_dspark::block());
    }
    hold = std::move(early.front()); early.pop_front(); r = hold.h; return hold.data.data();
}

// an answer that comes round the ring, behind whatever batches are in flight
hdr round_trip(const hdr & h) {
    put(h); hdr r;
    for (;;) {
        const char * p = ring.read(r);
        if (r.kind == 11)      early.push_back({ r, std::vector<char>(p, p + sizeof(int32_t) + sizeof(float) * (size_t) n_vocab) });
        else if (r.kind == 16) early.push_back({ r, {} });
        else if (r.kind == 25) continue;   // drafts that nobody waits for
        else if (r.kind == 27 && !exports.empty()) { auto f = std::move(exports.front()); exports.pop_front(); f(r.pad != 0); }
        else break;
    }
    if (r.kind != h.kind) PIPE_DIE("expected the answer to message %d, got %d\n", h.kind, r.kind);
    return r;
}

bool link_submit(void *, int32_t n, const llama_token * tok, const llama_seq_id * seq, const llama_pos * pos, const int8_t * output, const float * rows, bool ack, int flags) {
    std::vector<int32_t> out(output, output + n);
    if (trace.left > 0) trace.pass(n, now_ms() - trace.left, trace.wait_0, 0);   // stage 0: from its last hand-over or answer to this one
    trace.wait_0 = 0;
    if (cfg().E == 1) put_batch(n, seq, pos, tok, out.data(), rows, ack, flags);   // else the last node of this stage sends the rows
    trace.left = now_ms();
    return true;
}
// before node 0 computes: the other nodes of its stage get the batch
bool link_begin(void *, int32_t n, const llama_token * tok, const llama_seq_id * seq, const llama_pos * pos, const int8_t * output, bool ack) {
    std::vector<int32_t> out(output, output + n); put_batch(n, seq, pos, tok, out.data(), nullptr, ack, 0); return true;
}
bool link_collect(void *, int32_t n_out, float * (*dst)(void *, int32_t), void * ud) {
    hdr r; reply hold; const double t_in = now_ms();
    struct done { double t; ~done() { trace.left = now_ms(); trace.wait_0 += trace.left - t; } } at_end{ t_in };
    if (n_out == 0) {
        next_logits(r, hold);
        if (r.kind != 16) PIPE_DIE("expected the end of a batch, got message %d\n", r.kind);
    }
    for (int32_t i = 0; i < n_out; i++) {
        const char * p = next_logits(r, hold);
        if (r.kind != 11) PIPE_DIE("expected logits, got message %d\n", r.kind);
        int32_t idx; memcpy(&idx, p, sizeof idx);
        memcpy(dst(ud, idx), p + sizeof idx, sizeof(float) * n_vocab);
    }
    return true;
}
void link_memory(void *, llama_pipe_mem_op op, llama_seq_id seq, llama_seq_id seq2, llama_pos p0, llama_pos p1) {
    put({ 13, seq2, p0, p1, seq, (int32_t) op });
}
bool link_state(void *, llama_pipe_state_op op, uint64_t id, llama_seq_id seq, uint32_t flags) {
    const int kind = op == LLAMA_PIPE_STATE_SAVE ? 14 : op == LLAMA_PIPE_STATE_LOAD ? 19 : 15;
    const hdr h = { kind, (int32_t) flags, (int32_t) (uint32_t) (id >> 32), (int32_t) (uint32_t) id, seq, 1 };
    if (kind != 15) { put(h); return true; }
    return round_trip(h).pad != 0;
}
bool ring_up = false;   // stage 0: attached and not at its end yet

// one stage's cached prompts on its own SSD, a file per state: DIR/ps-<stage>-<id>.bin. Written like the front end's (temporary name,
// data on the device, then the rename), so what an interrupted launch leaves behind is either whole or ignored
// The state, then its checkpoints: id, bytes, data for each (bytes counts all of it)
struct file_head { char magic[8]; uint64_t fingerprint, id, bytes, data_hash, head_hash, state_bytes; };
struct kept { uint64_t id; std::vector<uint8_t> data; };   // a state in memory

struct stage_files {
    static constexpr size_t off = 4096;
    struct entry { size_t bytes; uint64_t hash, used; std::shared_ptr<std::thread> writer; };
    std::string dir, pre; size_t limit = 0, total = 0; uint64_t fp = 0, clock = 0; int lock = -1;
    std::unordered_map<uint64_t, entry> m;
    size_t n_saved = 0, n_loaded = 0, n_evicted = 0; double t_save = 0, t_load = 0, gb_save = 0, gb_load = 0;

    bool on() const { return fp != 0; }
    std::string path(uint64_t id) const { char b[32]; snprintf(b, sizeof b, "%016llx", (unsigned long long) id); return dir + "/" + pre + b + ".bin"; }
    static uint64_t head_hash(file_head h) { h.head_hash = 0; return pc_hash_seq((const uint8_t *) &h, sizeof h, 5); }

    void open(const llama_model * model, const common_params & params) {
        const char * d = getenv("LLAMA_CACHE_DISK"), * pe = getenv("LLAMA_CACHE_DISK_PERSIST");
        if (!d || !*d || (pe && atoi(pe) == 0) || params.cache_ram_mib == 0) return;
        dir = d; mkdir(d, 0700); pre = "ps-" + std::to_string(cfg().s) + "-";
        lock = ::open((dir + "/.lock-stage" + std::to_string(cfg().s)).c_str(), O_RDWR | O_CREAT, 0600);
        if (lock < 0 || flock(lock, LOCK_EX | LOCK_NB) != 0) { LOG_WRN("pipeline: stage %d: %s cannot be used or belongs to another server, cached prompts stay in memory\n", cfg().s, d); return; }
        limit = (size_t) (getenv("LLAMA_CACHE_DISK_MIB") ? atoll(getenv("LLAMA_CACHE_DISK_MIB")) : 65536) << 20;
        char desc[256] = {0}; llama_model_desc(model, desc, sizeof desc);
        const char * epoch = getenv("LLAMA_CACHE_DISK_EPOCH");
        const std::string t = std::string("a64fx-ps-v2|") + desc + "|" + std::to_string(llama_model_size(model)) + "|" + std::to_string(llama_model_n_params(model)) + "|" +
            std::to_string((int) params.cache_type_k) + "|" + std::to_string((int) params.cache_type_v) + "|" + std::to_string((int) params.kv_unified) + "|" + (epoch ? epoch : "") +
            server_stages::tag() + "|" + std::to_string(cfg().s);
        fp = pc_hash_seq((const uint8_t *) t.data(), t.size(), 13) | 1;
        struct found { uint64_t id, hash; size_t bytes; time_t t; }; std::vector<found> fs;
        if (DIR * dd = opendir(d)) {
            while (dirent * e = readdir(dd)) {
                const std::string nm = e->d_name, p = dir + "/" + nm;
                if (nm.rfind(pre, 0) != 0) continue;
                if (nm.size() > 4 && nm.compare(nm.size() - 4, 4, ".tmp") == 0) { unlink(p.c_str()); continue; }
                file_head h; struct stat st; const int fd = ::open(p.c_str(), O_RDONLY); if (fd < 0) continue;
                const bool ok = pread(fd, &h, sizeof h, 0) == (ssize_t) sizeof h && fstat(fd, &st) == 0; close(fd);
                if (ok && memcmp(h.magic, "LLPSTAGE", 8) == 0 && h.head_hash == head_hash(h)) {
                    if (h.fingerprint != fp) continue;   // another model or split
                    if ((size_t) st.st_size == off + h.bytes && p == path(h.id)) { fs.push_back({ h.id, h.data_hash, (size_t) h.bytes, st.st_mtime }); continue; }
                }
                unlink(p.c_str());
            }
            closedir(dd);
        }
        std::sort(fs.begin(), fs.end(), [](const found & a, const found & b) { return a.t < b.t; });
        for (const auto & f : fs) { m[f.id] = { f.bytes, f.hash, ++clock, nullptr }; total += f.bytes; }
        LOG_INF("pipeline: stage %d: SSD tier %s, %zu cached prompts (%.0f MiB) of earlier launches, limit %.0f MiB\n", cfg().s, d, m.size(), total / 1048576.0, limit / 1048576.0);
    }
    static void settle(entry & e) { if (e.writer && e.writer->joinable()) e.writer->join(); e.writer.reset(); }
    void drop(uint64_t id) {
        auto it = m.find(id); if (it == m.end()) return;
        settle(it->second); unlink(path(id).c_str()); total -= it->second.bytes; m.erase(it);
    }
    bool save(llama_context * ctx, uint64_t id, llama_seq_id seq, const std::vector<const kept *> & ck) {
        const double t0 = now_ms(); const size_t n0 = llama_state_seq_get_size_ext(ctx, seq, 0); size_t n = n0;
        for (const kept * k : ck) n += 2 * sizeof(uint64_t) + k->data.size();
        if (n0 == 0 || n > limit) return false;
        while (total + n > limit && !m.empty()) {   // the least recently used goes; stage 0 finds out when it asks for it
            auto o = std::min_element(m.begin(), m.end(), [](const auto & a, const auto & b) { return a.second.used < b.second.used; });
            drop(uint64_t(o->first)); n_evicted++;
        }
        const std::string p = path(id), tmp = p + ".tmp"; const int fd = ::open(tmp.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600); if (fd < 0) return false;
        const size_t len = off + n; void * v = posix_fallocate(fd, 0, (off_t) len) == 0 ? mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : MAP_FAILED;
        file_head h; memset(&h, 0, sizeof h); memcpy(h.magic, "LLPSTAGE", 8); h.fingerprint = fp; h.id = id; h.bytes = n; h.state_bytes = n0;
        if (v == MAP_FAILED || llama_state_seq_get_data_ext(ctx, (uint8_t *) v + off, n0, seq, 0) != n0) {
            LOG_WRN("pipeline: stage %d: writing %s failed\n", cfg().s, tmp.c_str());
            if (v != MAP_FAILED) munmap(v, len);
            close(fd); unlink(tmp.c_str()); return false;
        }
        uint8_t * q = (uint8_t *) v + off + n0;
        for (const kept * k : ck) { const uint64_t r[2] = { k->id, k->data.size() }; memcpy(q, r, sizeof r); memcpy(q + sizeof r, k->data.data(), k->data.size()); q += sizeof r + k->data.size(); }
        h.data_hash = pc_hash((const uint8_t *) v + off, n); h.head_hash = head_hash(h); memcpy(v, &h, sizeof h);
        // to the device in the background: this waits for I/O, the stage goes on
        entry e = { n, h.data_hash, ++clock, nullptr }; const std::string dd = dir;
        e.writer = std::make_shared<std::thread>([v, len, fd, p, tmp, dd] {
            pc_unpin(); bool ok = msync(v, len, MS_SYNC) == 0; munmap(v, len); ok = fsync(fd) == 0 && ok; close(fd);
            if (ok && rename(tmp.c_str(), p.c_str()) == 0) pc_fsync_dir(dd); else unlink(tmp.c_str());
        });
        m[id] = std::move(e); total += n; n_saved++; t_save += now_ms() - t0; gb_save += n / 1e9; return true;
    }
    // ck: the checkpoints that came along
    bool load(llama_context * ctx, uint64_t id, llama_seq_id seq, std::vector<kept> & ck) {
        auto it = m.find(id); if (it == m.end()) return false;
        const double t0 = now_ms(); entry & e = it->second; settle(e); e.used = ++clock;
        const std::string p = path(id); const size_t len = off + e.bytes; struct stat st;
        const int fd = ::open(p.c_str(), O_RDONLY); void * v = MAP_FAILED;
        if (fd >= 0) { if (fstat(fd, &st) == 0 && (size_t) st.st_size == len) v = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0); close(fd); }
        bool ok = v != MAP_FAILED;
        if (ok) {
            madvise(v, len, MADV_WILLNEED);
            const uint8_t * d = (const uint8_t *) v + off;
            file_head h; memcpy(&h, v, sizeof h); const size_t n0 = h.state_bytes;
            ok = h.id == id && h.head_hash == head_hash(h) && n0 <= e.bytes && pc_hash(d, e.bytes) == e.hash && llama_state_seq_set_data_ext(ctx, d, n0, seq, 0) == n0;   // checked before it goes in
            for (size_t at = n0; ok && at + 2 * sizeof(uint64_t) <= e.bytes;) {
                uint64_t r[2]; memcpy(r, d + at, sizeof r); at += sizeof r; if (r[1] > e.bytes - at) break;
                ck.push_back({ r[0], std::vector<uint8_t>(d + at, d + at + r[1]) }); at += r[1];
            }
            munmap(v, len);
        }
        if (!ok) { LOG_WRN("pipeline: stage %d: %s is missing or damaged, dropped\n", cfg().s, p.c_str()); drop(id); return false; }
        utimensat(AT_FDCWD, p.c_str(), nullptr, 0); n_loaded++; t_load += now_ms() - t0; gb_load += e.bytes / 1e9; return true;
    }
    void finish() { for (auto & kv : m) settle(kv.second); if (lock >= 0) close(lock); }
};

}

int server_stages::in_flight() {
    static const int G = !enabled() || cfg().tp ? 1 : getenv("PIPE_GROUPS") ? std::max(1, atoi(getenv("PIPE_GROUPS"))) : cfg().G;
    return G;
}
bool server_stages::enabled()   { return cfg().S > 1; }
bool server_stages::is_worker() { return cfg().s > 0; }

static bool tp_mtp = false;   // tensor parallelism: node 0 drafts with an MTP head
void server_stages::configure(common_params & params) {
    if (!enabled()) return;
    if (cfg().tp) {   // the same command on every node; -m names the file of node 0 (..-tp0ofE.gguf, a64fx/tools/tp-split.cpp)
        std::string & m = params.model.path; const std::string a = "-tp0of" + std::to_string(cfg().S); const size_t at = m.rfind(a);
        if (at != std::string::npos) m.replace(at, a.size(), "-tp" + std::to_string(cfg().s) + "of" + std::to_string(cfg().S));
        else setenv("LLAMA_TP", std::to_string(cfg().S).c_str(), 1);   // the whole file: the loader reads this node's share (qwen4exp); checked when it is loaded
        setenv("GGML_XG_HOSTS", getenv("TP_HOSTS"), 1); setenv("GGML_XG_RANK", std::to_string(cfg().s).c_str(), 1);
        if (params.sampling.backend_sampling) { LOG_WRN("tensor parallelism: backend sampling is not supported, off\n"); params.sampling.backend_sampling = false; }
        if (params.ctx_shift) { LOG_WRN("tensor parallelism: context shift is not supported, off\n"); params.ctx_shift = false; }
        params.fit_params = false; params.n_cache_reuse = 0; params.sleep_idle_seconds = -1; if (params.embedding) PIPE_DIE("no embeddings with tensor parallelism\n");
        if (is_worker()) { tp_mtp = std::count(params.speculative.types.begin(), params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) > 0;
                           if (const uint32_t k = params.speculative.need_n_rs_seq(); k > 0) setenv("LLAMA_N_RS_SEQ", std::to_string(k).c_str(), 1);   // recurrent states that can go back as far as those of node 0
                           params.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE }; params.speculative.draft.mparams = {}; }   // node 0 drafts
        return;
    }
    if (cfg().E > 1) {
        std::string h; for (int i = 0; i < cfg().E; i++) h += (i ? "," : "") + cfg().hosts[cfg().g * cfg().E + i];
        setenv("LLAMA_TP", std::to_string(cfg().E).c_str(), 1); setenv("GGML_XG_HOSTS", h.c_str(), 1); setenv("GGML_XG_RANK", std::to_string(cfg().r).c_str(), 1);
        if (const char * m = getenv("GGML_XG_SHM")) setenv("GGML_XG_SHM", (std::string(m) + "." + std::to_string(cfg().g)).c_str(), 1);   // tests on one machine
        if (pipe_dspark::path()) PIPE_DIE("no drafter with stages of several nodes yet\n");
        setenv("LLAMA_TP_LAYERS", (std::to_string(cfg().l0()) + ":" + std::to_string(cfg().l1())).c_str(), 1);
        params.warmup = false;   // the nodes of a stage compute together or not at all
    }
    params.pipe_layer_begin = cfg().l0();
    params.pipe_layer_end   = cfg().l1();
    auto off = [&](bool & v, const char * name) { if (v) { LOG_WRN("pipeline: %s is not supported, off\n", name); v = false; } };
    off(params.sampling.backend_sampling, "backend sampling");   // the first stage has no logits in its graph
    off(params.ctx_shift, "context shift");
    params.fit_params    = false;
    params.n_cache_reuse = 0;
    params.sleep_idle_seconds = -1;
    if (params.speculative.has_dft() || params.embedding) PIPE_DIE("no speculative decoding and no embeddings in a pipeline\n");
    params.speculative.types = { COMMON_SPECULATIVE_TYPE_NONE };
    if (in_flight() > 1) setenv("LLAMA_GRAPH_CACHE", "8", 0);    // groups of users alternate on a stage: a graph for each
    if (pipe_dspark::path()) {
        if (in_flight() < 2) PIPE_DIE("PIPE_DSPARK needs several batches in flight (PIPE_GROUPS)\n");
        if (!pipe_dspark::prepare(cfg().cuts.back(), cfg().s == cfg().S - 1)) PIPE_DIE("cannot read the drafter %s\n", pipe_dspark::path());
    }
    if (is_worker()) params.warmup = false;                      // takes the previous stage's rows as input
    if (cfg().E == 1 && (params.tensor_buft_overrides.empty() || params.tensor_buft_overrides.front().pattern == nullptr)) {
        llama_model_params mp = llama_model_default_params();
        weights.apply(mp, cfg().l0(), cfg().l1());               // only this stage's layers are repacked and kept in memory
        if (!weights.ov.empty()) { params.tensor_buft_overrides = weights.ov; params.load_mode = mp.load_mode; }
    }
}

bool server_stages::attach(llama_context * ctx) {
    front = ctx;
    open_ring(ctx);
    if (round_trip(settings(ctx)).pad == 0) { LOG_ERR("pipeline: the stages run with different settings (context, batch, slots)\n"); return false; }
    const llama_pipe_link link = { nullptr, link_submit, link_collect, link_memory, link_state, cfg().tp, cfg().E > 1 ? link_begin : nullptr };
    llama_set_pipe_link(ctx, &link); if (!cfg().tp) llama_pipe_set_out(reserve_rows);
    llama_pipe_set_async(ctx, in_flight() > 1);
    if (!cfg().tp && pipe_dspark::path()) llama_pipe_set_spec(ctx, pipe_dspark::users_max(), getenv("PIPE_SPEC_FLIGHT") ? atoi(getenv("PIPE_SPEC_FLIGHT")) : in_flight());
    ring_up = true;
    atexit([] { ring_up = false; put({ 3, 0, 0, 0, 0, 0 }); ring.tx.finish(); });   // end the other stages
    if (cfg().tp) LOG_INF("tensor parallelism: %d nodes connected\n", cfg().S); else
    LOG_INF("pipeline: %d stages connected, this one runs layers [0, %d)\n", cfg().S, cfg().l1());
    return true;
}

// PD_SEND=<state-send> PD_TO=host:port: a part goes to the answering node and is gone here; otherwise it stays
static int state_tp();
struct send_jobs { std::vector<pid_t> pids; std::vector<std::string> files; bool ok = true; };
// rank >= 0: to that node of the group alone (LLAMA_STATE_TP: its own share of the heads)
static void send_start(send_jobs & j, const std::string & name, int rank) {
    const char * send = getenv("PD_SEND"), * to = getenv("PD_TO"); if (!send || !to || !*to) return;
    std::string l = std::string(to) + ","; int k = 0;   // to every node named, at once
    const size_t at = name.rfind('@'); const int only = at == std::string::npos || name.find('/', at) != std::string::npos ? -1 : atoi(name.c_str() + at + 1);   // NAME@2.bin: to the third of them alone
    const bool groups = l.find(';') != std::string::npos;   // h0:p,h1:p;h2:p,h3:p: answering servers of several nodes each (tensor parallelism); NAME@1.bin goes to all nodes of the second one
    if (groups) { size_t a = 0; for (int i = 0; i < std::max(only, 0) && a != std::string::npos; i++) { a = l.find(';', a); if (a != std::string::npos) a++; } if (a == std::string::npos) { j.ok = false; return; } const size_t e = l.find(';', a); l = l.substr(a, e == std::string::npos ? e : e - a) + ","; }
    bool any = false;
    for (size_t a = 0, e; (e = l.find(',', a)) != std::string::npos; a = e + 1) {
        const std::string one = l.substr(a, e - a); const size_t c = one.find(':'); if (c == std::string::npos) continue;
        const int i = k++; if (rank >= 0 ? i % std::max(1, state_tp()) != rank : !groups && only >= 0 && i != only) continue;
        const std::string host = one.substr(0, c), port = one.substr(c + 1); const char * argv[] = { send, "send", host.c_str(), port.c_str(), name.c_str(), nullptr }; pid_t pid;
        if (posix_spawn(&pid, send, nullptr, nullptr, (char * const *) argv, environ) == 0) { j.pids.push_back(pid); any = true; } else j.ok = false;
    }
    if (rank >= 0 && !any) j.ok = false;
    j.files.push_back(name);
}
static bool send_end(send_jobs & j) {
    for (pid_t pid : j.pids) { int st = 1; j.ok = waitpid(pid, &st, 0) == pid && st == 0 && j.ok; }
    for (const auto & f : j.files) unlink(f.c_str());
    if (!j.ok) LOG_WRN("pipeline: stage %d: sending %s failed\n", cfg().s, j.files.empty() ? "a state" : j.files[0].c_str());
    return j.ok;
}
static int state_tp() { static const int n = getenv("LLAMA_STATE_TP") ? std::max(1, atoi(getenv("LLAMA_STATE_TP"))) : 1; return n; }
static std::string rank_file(const std::string & file, int r) { return r ? file + ".s" + std::to_string(r) : file; }   // as llama_state_seq_save_file names them
static std::unordered_map<int64_t, bool> export_done;
int64_t server_stages::export_begin(const std::string & file, int seq, uint64_t key) {
    if (!ring_up || cfg().tp || cfg().E > 1) return 0;   // tp: a share of the heads, not of the layers
    const hdr h = { 26, (int32_t) file.size(), (int32_t) (uint32_t) (key >> 32), (int32_t) (uint32_t) key, seq, 0 };
    ring.tx.put(pack(arr(&h, 1), arr(file.data(), file.size())));
    put({ 27, 0, 0, 0, seq, 1 });
    const char * all = getenv("PD_SEND_ALL");   // the first stage's file too: the router runs elsewhere
    auto j = std::make_shared<send_jobs>(); if (all && atoi(all) != 0) for (int i = 0; i < state_tp(); i++) send_start(*j, rank_file(file, i), state_tp() > 1 ? i : -1);
    static int64_t last = 0; const int64_t id = ++last;
    exports.push_back([j, id](bool ok) { const bool mine = send_end(*j); export_done[id] = ok && mine; });
    return id;
}
int server_stages::export_result(int64_t id) {
    auto it = export_done.find(id); if (it == export_done.end()) return -1;
    const int v = it->second; export_done.erase(it); return v;
}
bool server_stages::export_wait() {
    if (exports.empty()) return false;
    const size_t n = exports.size(); hdr r;
    while (exports.size() == n) {
        const char * p = ring.read(r);
        if (r.kind == 27)      { auto f = std::move(exports.front()); exports.pop_front(); f(r.pad != 0); }
        else if (r.kind == 11) early.push_back({ r, std::vector<char>(p, p + sizeof(int32_t) + sizeof(float) * (size_t) n_vocab) });
        else if (r.kind == 16) early.push_back({ r, {} });
        else if (r.kind != 25) PIPE_DIE("expected the end of an export, got message %d\n", r.kind);
    }
    return true;
}
bool server_stages::export_state(const std::string & file, int seq, uint64_t key) {
    const int64_t id = export_begin(file, seq, key); if (id == 0) return false;
    int v; while ((v = export_result(id)) < 0) if (!export_wait()) return false;
    return v == 1;
}
// a worker's part of it
static bool export_part(llama_context * ctx, const std::string & file, int seq, uint64_t key) {
    struct { char magic[8]; uint64_t key; int32_t l0, l1, stage, n_stages; } h = { { 'L', 'L', 'P', 'D', 'P', 'A', 'R', 'T' }, key, cfg().l0(), cfg().l1(), cfg().s, cfg().S };   // llama_state_part_head
    const int E = state_tp(); send_jobs j;
    if (E > 1) {   // for a tensor-parallel group: to each node the heads that it has
        for (int i = 0; i < E && j.ok; i++) {
            const std::string name = rank_file(file, i) + ".part" + std::to_string(cfg().s);
            if (llama_state_seq_save_part(ctx, name.c_str(), seq, &h, sizeof h, E, i) == 0) { j.ok = false; unlink(name.c_str()); } else send_start(j, name, i);
        }
        if (getenv("PD_SEND") && getenv("PD_TO")) return send_end(j);
        return j.ok;
    }
    const std::string name = file + ".part" + std::to_string(cfg().s);
    const size_t n = llama_state_seq_get_size_ext(ctx, seq, 0), len = sizeof h + n; if (n == 0) return false;
    const int fd = ::open(name.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600); if (fd < 0) { LOG_WRN("pipeline: stage %d: cannot write %s\n", cfg().s, name.c_str()); return false; }
    void * v = posix_fallocate(fd, 0, (off_t) len) == 0 ? mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : MAP_FAILED; close(fd);
    bool ok = v != MAP_FAILED;
    if (ok) { memcpy(v, &h, sizeof h); ok = llama_state_seq_get_data_ext(ctx, (uint8_t *) v + sizeof h, n, seq, 0) == n; munmap(v, len); }
    if (!ok) { unlink(name.c_str()); return false; }
    if (!getenv("PD_SEND") || !getenv("PD_TO") || !*getenv("PD_TO")) return true;
    send_start(j, name, -1); return send_end(j);
}

bool server_stages::import_state(const std::string & file, int seq) { import_begin(file, seq); return import_end(seq); }
void server_stages::import_begin(const std::string & file, int seq) {
    if (!ring_up) return;
    const hdr h = { 28, (int32_t) file.size(), 0, 0, seq, 0 };
    ring.tx.put(pack(arr(&h, 1), arr(file.data(), file.size())));
}
bool server_stages::import_end(int seq) { return ring_up && round_trip({ 27, 0, 0, 0, seq, 1 }).pad != 0; }
static bool import_part(llama_context * ctx, const std::string & file_all, int seq) {
    std::string file = file_all + ".s" + std::to_string(cfg().E > 1 ? cfg().r : cfg().s); if (access(file.c_str(), R_OK) != 0) file = file_all;   // a file for this stage alone, from a server with all layers (LLAMA_STATE_CUTS, LLAMA_STATE_TP)
    size_t n = 0; std::vector<llama_token> t;
    if (access(file.c_str(), R_OK) != 0 || llama_state_seq_load_file(ctx, file.c_str(), seq, nullptr, 0, &n) == 0) { LOG_WRN("pipeline: stage %d: cannot read %s\n", cfg().s, file.c_str()); return false; }
    t.resize(std::max<size_t>(1, n)); return llama_state_seq_load_file(ctx, file.c_str(), seq, t.data(), t.size(), &n) != 0;
}

std::string server_stages::tag() {
    if (!enabled()) return "";
    if (cfg().tp) return "|tp:" + std::to_string(cfg().S);
    std::string t = "|pipe"; for (int c : cfg().cuts) t += ":" + std::to_string(c);
    if (cfg().E > 1) t += "|tp:" + std::to_string(cfg().E);
    return t;
}
void server_stages::with_checkpoints(const std::vector<uint64_t> & ids) {
    if (!ring_up) return;
    const hdr h = { 20, (int32_t) ids.size(), 0, 0, 0, 0 };
    ring.tx.put(pack(arr(&h, 1), arr(ids.data(), ids.size())));
}
void server_stages::drop_state(uint64_t id) {
    if (ring_up) put({ 17, 0, (int32_t) (uint32_t) (id >> 32), (int32_t) (uint32_t) id, 0, 0 });
}
std::vector<uint64_t> server_stages::sync_states(const std::vector<uint64_t> & ids) {
    std::vector<uint64_t> r = ids;
    for (int final_ = 0; final_ < 2; final_++) {   // at launch, before the first batch: the answer is the next message
        hdr h = { 18, (int32_t) r.size(), 0, 0, 0, final_ };
        ring.tx.put(pack(arr(&h, 1), arr(r.data(), r.size())));
        const char * p = ring.read(h); if (h.kind != 18) PIPE_DIE("expected the stages' cached prompts, got message %d\n", h.kind);
        r.resize(h.n); if (h.n) memcpy(r.data(), p, sizeof(uint64_t) * (size_t) h.n);
    }
    LOG_INF("pipeline: %zu of %zu cached prompts of earlier launches are whole on all stages\n", r.size(), ids.size());
    return r;
}

int server_stages::worker(common_params & params) {
    configure(params);
    common_init_result_ptr init = common_init_from_params(params);
    llama_context * ctx = init->context();
    if (!ctx) PIPE_DIE("stage %d: model or context failed\n", cfg().s);
    llama_memory_t mem = llama_get_memory(ctx);
    const bool last = cfg().s == cfg().S - 1;
    if (cfg().tp || (cfg().E > 1 && cfg().g == 0)) common_context_can_seq_rm(ctx);   // node 0 tries it too: two decodes
    if (tp_mtp) llama_set_embeddings_nextn(ctx, true, /*masked*/ false);   // as the MTP drafter of node 0 does: the last layer then runs on all rows, here too
    stage_files files; files.open(llama_get_model(ctx), params);
    pipe_dspark spec; const bool drafts = last && !cfg().tp && pipe_dspark::path();
    if (drafts && !spec.open(ctx, params.cpuparams.n_threads)) PIPE_DIE("the drafter %s does not load\n", pipe_dspark::path());
    open_ring(ctx); llama_pipe_set_out(reserve_rows);
    LOG_INF("pipeline: stage %d of %d, layers [%d, %d)\n", cfg().s, cfg().S, cfg().l0(), cfg().l1());

    // this stage's part of checkpoints and cached prompts, by id; stage 0 does not say when it drops one, so the oldest go first
    std::list<kept> states; size_t states_size = 0; bool exported = false, loaded = false; std::vector<uint64_t> next_ck;
    const size_t states_max = (size_t) (getenv("PIPE_STATE_MIB") ? atoll(getenv("PIPE_STATE_MIB")) : 4096) << 20;

    size_t n_lost = 0;
    auto keep = [&](kept && k) {
        states_size += k.data.size(); states.push_back(std::move(k));
        while (states_size > states_max && !states.empty()) { states_size -= states.front().data.size(); states.pop_front(); n_lost++; }
    };
    auto find = [&](uint64_t id) { return std::find_if(states.begin(), states.end(), [&](const kept & k) { return k.id == id; }); };

    llama_batch_ext * b = llama_batch_ext_init(ctx);
    std::vector<int32_t> ints; std::vector<float> rows; size_t n_batches = 0, n_tokens = 0; double t_comp = 0;
    for (;;) {
        const double t_read = now_ms(); hdr h; const char * p = ring.read(h);
        if (h.kind == 3) { if (!last) put(h); break; }
        if (h.kind == 10) {
            const int32_t n = h.n;
            ints.assign((const int32_t *) p, (const int32_t *) p + 4 * (size_t) n);
            const int32_t * seq = ints.data(), * pos = seq + n, * tok = pos + n, * out = tok + n;
            const float * in = (const float *) (p + 4 * sizeof(int32_t) * (size_t) n);
            llama_batch_ext_clear(b);
            if (cfg().tp) {   // on to the next node, then the same batch here: the nodes meet at the first sum
                if (!last) put_batch(n, seq, pos, tok, out, nullptr, false, 0);
                for (int32_t i = 0; i < n; i++) { const int idx = llama_batch_ext_add_token(b, seq[i], tok[i]); const llama_pos q = pos[i]; llama_batch_ext_set_pos(b, idx, &q); if (out[i]) llama_batch_ext_set_output_logits(b, idx, true); }
                const double t0 = now_ms(); const int ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b); if (ret != 0 && ret != 1) PIPE_DIE("node %d: decode of %d tokens failed (%d)\n", cfg().s, n, ret);   // 1: no room, on node 0 too
                llama_synchronize(ctx); t_comp += now_ms() - t0; n_batches++; n_tokens += n; continue;
            }
            const bool first = cfg().g == 0, end = cfg().g == cfg().G - 1;   // first: a node of stage 0, which takes the tokens themselves
            if (!cfg().hands_on()) put_batch(n, seq, pos, tok, out, first ? nullptr : in, h.pad != 0, h.step);   // to the next node of this stage, which computes the same batch
            for (int32_t i = 0; i < n; i++) {
                const int idx = llama_batch_ext_add_token(b, seq[i], tok[i]);
                const llama_pos q = pos[i]; llama_batch_ext_set_pos(b, idx, &q);
                if (!first && !direct_on()) { const llama_embd e = { in + (size_t) i * n_embd_pipe, 1, (size_t) n_embd_pipe }; llama_batch_ext_set_embd_state(b, idx, e); }
                // outputs are the last stage's; the stages between pass every row on
                if (end && out[i]) llama_batch_ext_set_output_logits(b, idx, true);
            }
            if (!first && direct_on() && !llama_batch_ext_set_state_rows(b, in)) PIPE_DIE("stage %d: no rows in a batch of %d tokens\n", cfg().s, n);
            const double t0 = now_ms(), t_got = t0 - t_read; llama_pipe_draft_batch((h.step & 1) != 0);
            const int ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
            if (ret == 1 && first) continue;   // no room, on node 0 too: it tries again with less
            if (ret != 0) PIPE_DIE("stage %d: decode of %d tokens failed (%d)\n", cfg().s, n, ret);
            llama_synchronize(ctx);
            const double t1 = now_ms(); t_comp += t1 - t0; n_batches++; n_tokens += n;
            if (!cfg().hands_on()) continue;
            if (const float * sent = last ? nullptr : llama_pipe_out_rows()) put_batch(n, seq, pos, tok, out, sent, h.pad != 0, h.step);
            else if (!last) {
                rows.resize((size_t) n * n_embd_pipe);
                for (int32_t i = 0; i < n; i++) memcpy(rows.data() + (size_t) i * n_embd_pipe, llama_get_embeddings_nextn_ith(ctx, i), sizeof(float) * n_embd_pipe);
                put_batch(n, seq, pos, tok, out, rows.data(), h.pad != 0, h.step);
            } else {
                if (h.pad && std::none_of(out, out + n, [](int32_t o) { return o != 0; })) put({ 16, 0, 0, 0, 0, 0 });
                for (int32_t i = 0; i < n; i++) if (out[i]) {
                    const hdr r = { 11, 1, 0, 0, seq[i], 0 };
                    ring.tx.put(pack(arr(&r, 1), arr(&i, 1), arr(llama_get_logits_ith(ctx, i), n_vocab)), true);
                }
                llama_token & expect = spec.expect; bool & alive = spec.alive;   // of the user that spec.select() brought in last
                if (drafts) {   // the logits are on their way; now the tokens after them, if there is room in the pipeline (h.step & 2)
                    int n_out = 0, i1 = 0; for (int32_t i = 0; i < n; i++) if (out[i]) { n_out++; i1 = i; }
                    if (n_out == 1) {
                        spec.select(seq[i1]);
                        alive  = !(h.step & 1) || (alive && tok[i1] == expect);
                        expect = argmax(llama_get_logits_ith(ctx, i1), n_vocab);
                    }
                    spec.add(ctx, n, seq, pos, tok); if (n_out == 1) spec.select(seq[i1]);
                    if (n_out == 1 && i1 == n - 1 && alive && (h.step & 2)) {   // a new block, or the rest of the last one, whose later tokens found no room in flight
                        const int at = pos[i1] + 1; spec.judge(seq[i1], expect, at);
                        static const bool stat = getenv("PIPE_DSPARK_STAT") != nullptr; if (stat && spec.n_draft % 64 == 63 && spec.wanted(seq[i1], expect, at)) spec.stats(t_comp, n_batches);
                        const auto sends = [&](std::vector<llama_token> z) { z.insert(z.begin(), expect); const hdr r = { 25, (int32_t) z.size(), at, 0, seq[i1], 0 }; ring.tx.put(pack(arr(&r, 1), arr(z.data(), z.size())), true); };
                        if (spec.mtp) { spec.draft_mtp(seq[i1], expect, at, sends); trace.pass(n, t1 - t0, t_got, now_ms() - t1); continue; }
                        std::vector<llama_token> z = spec.wanted(seq[i1], expect, at) ? spec.draft(seq[i1], expect, at) : spec.top_k > 0 ? spec.rest(seq[i1], expect, at) : std::vector<llama_token>();
                        if (!z.empty()) { z.insert(z.begin(), expect); const hdr r = { 25, (int32_t) z.size(), pos[i1] + 1, 0, seq[i1], 0 }; ring.tx.put(pack(arr(&r, 1), arr(z.data(), z.size())), true); }
                    }
                }
            }
            trace.pass(n, t1 - t0, t_got, now_ms() - t1);
            continue;
        }
        const uint64_t id = ((uint64_t) (uint32_t) h.pos0 << 32) | (uint32_t) h.step;
        switch (h.kind) {
            case 12: { const hdr me = settings(ctx); if (memcmp(&h, &me, sizeof(int32_t) * 5) != 0) LOG_ERR("pipeline: stage %d: batch %d context %d ubatch %d slots %d, the first stage has %d %d %d %d\n", cfg().s, me.n, me.pos0, me.step, me.seq, h.n, h.pos0, h.step, h.seq); h.pad = h.pad && memcmp(&h, &me, sizeof(int32_t) * 5) == 0; put(h); break; }
            case 13: {
                bool ok = true;
                switch ((llama_pipe_mem_op) h.pad) {
                    case LLAMA_PIPE_MEM_CLEAR: llama_memory_clear(mem, h.pos0 != 0); if (drafts) spec.clear(); break;
                    case LLAMA_PIPE_MEM_RM:    ok = llama_memory_seq_rm(mem, h.seq, h.pos0, h.step); if (drafts) { spec.remove(h.seq, h.pos0, h.step); spec.taken_back(h.seq, h.pos0); } break;
                    case LLAMA_PIPE_MEM_CP:    llama_memory_seq_cp(mem, h.seq, h.n, h.pos0, h.step); if (drafts) spec.forget(h.n); break;
                    case LLAMA_PIPE_MEM_KEEP:  llama_memory_seq_keep(mem, h.seq); break;
                }
                // stage 0 could, this stage could not: the memories differ now
                if (!ok) PIPE_DIE("stage %d: cannot remove [%d, %d) of sequence %d\n", cfg().s, h.pos0, h.step, h.seq);
                if (!last) put(h);
                break;
            }
            case 14: {
                if (h.n == 0 && files.on()) {   // a cached prompt, with its last checkpoints; the checkpoints of live slots stay in memory
                    static const size_t n_max = getenv("LLAMA_CACHE_DISK_CKPT") ? (size_t) std::max(0, atoi(getenv("LLAMA_CACHE_DISK_CKPT"))) : 4;
                    std::vector<const kept *> ck;
                    for (size_t i = next_ck.size() > n_max ? next_ck.size() - n_max : 0; i < next_ck.size(); i++) { auto it = find(next_ck[i]); if (it != states.end()) ck.push_back(&*it); }
                    next_ck.clear();
                    if (files.save(ctx, id, h.seq, ck)) { if (!last) put(h); break; }
                }
                kept k; k.id = id; k.data.resize(llama_state_seq_get_size_ext(ctx, h.seq, h.n));
                if (!k.data.empty() && llama_state_seq_get_data_ext(ctx, k.data.data(), k.data.size(), h.seq, h.n) == k.data.size()) {
                    keep(std::move(k));
                }
                if (!last) put(h);
                break;
            }
            case 19: {   // the next stage starts too, while this one restores
                if (!last) put(h);
                if (drafts) spec.forget(h.seq);   // its window comes back with the next tokens
                auto it = find(id);
                if (it != states.end()) { loaded = llama_state_seq_set_data_ext(ctx, it->data.data(), it->data.size(), h.seq, h.n) == it->data.size(); states.splice(states.end(), states, it); }
                else if (h.n == 0) {
                    std::vector<kept> ck; loaded = files.load(ctx, id, h.seq, ck);
                    for (auto & k : ck) if (find(k.id) == states.end()) keep(std::move(k));
                }
                break;
            }
            case 26: {   // every stage at once; 27 collects how it went
                const std::string f(p, (size_t) h.n); if (!last) ring.tx.put(pack(arr(&h, 1), arr(f.data(), f.size())));
                exported = export_part(ctx, f, h.seq, id); break;
            }
            case 28: {
                const std::string f(p, (size_t) h.n); if (!last) ring.tx.put(pack(arr(&h, 1), arr(f.data(), f.size())));
                if (drafts) spec.forget(h.seq);
                exported = import_part(ctx, f, h.seq); break;
            }
            case 27: h.pad = h.pad && exported; exported = false; put(h); break;
            case 15: h.pad = h.pad && loaded; loaded = false; put(h); break;
            case 17: {
                auto it = find(id);
                if (it != states.end()) { states_size -= it->data.size(); states.erase(it); }
                files.drop(id);
                if (!last) put(h);
                break;
            }
            case 20: {
                next_ck.resize(h.n); if (h.n) memcpy(next_ck.data(), p, sizeof(uint64_t) * (size_t) h.n);
                if (!last) ring.tx.put(pack(arr(&h, 1), arr(next_ck.data(), next_ck.size())));
                break;
            }
            case 18: {
                std::vector<uint64_t> ids(h.n), mine; if (h.n) memcpy(ids.data(), p, sizeof(uint64_t) * (size_t) h.n);
                if (h.pad == 0) ids.erase(std::remove_if(ids.begin(), ids.end(), [&](uint64_t i) { return files.m.count(i) == 0; }), ids.end());
                else {
                    for (const auto & kv : files.m) if (std::find(ids.begin(), ids.end(), kv.first) == ids.end()) mine.push_back(kv.first);
                    for (uint64_t i : mine) files.drop(i);
                }
                h.n = (int32_t) ids.size(); ring.tx.put(pack(arr(&h, 1), arr(ids.data(), ids.size())));
                break;
            }
            default: PIPE_DIE("stage %d: unknown message %d\n", cfg().s, h.kind);
        }
    }
    ring.tx.finish(); files.finish();
    if (files.on()) LOG_INF("pipeline: stage %d SSD: %zu cached prompts saved (%.2f GB, %.2f s of the stage), %zu restored (%.2f GB, %.2f s), %zu over the limit, %zu files left\n",
        cfg().s, files.n_saved, files.gb_save, files.t_save / 1e3, files.n_loaded, files.gb_load, files.t_load / 1e3, files.n_evicted, files.m.size());
    LOG_INF("pipeline: stage %d ends: %zu batches, %zu tokens, compute %.1f s, %zu states kept (%.1f MiB), %zu dropped\n",
            cfg().s, n_batches, n_tokens, t_comp / 1e3, states.size(), states_size / 1048576.0, n_lost);
    if (drafts) { LOG_INF("pipeline: drafter: %zu blocks, %.2f ms each; context rows %.1f s in all\n", spec.n_draft, spec.t_draft / std::max<size_t>(1, spec.n_draft), spec.t_ctx / 1e3); spec.close(); }
    llama_batch_ext_free(b);
    ring.close_fds();
    return 0;
}
