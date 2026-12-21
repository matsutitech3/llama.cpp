#include "llama-memory.h"

#include "llama-ext.h"
#include "llama-io.h"
#include "llama-impl.h"
#include <cerrno>

#include <set>
#include <cstdlib>
#include <cstring>
#if defined(__linux__)
#include <dirent.h>
#include <unistd.h>
#include <sys/syscall.h>
#endif
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>

llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1) {
    bool has_update = false;

    switch (s0) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s0;
            }
    }

    switch (s1) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s1;
            }
    }

    // if either status has an update, then the combined status has an update
    return has_update ? LLAMA_MEMORY_STATUS_SUCCESS : LLAMA_MEMORY_STATUS_NO_UPDATE;
}

bool llama_memory_status_is_fail(llama_memory_status status) {
    switch (status) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                return false;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return true;
            }
    }

    return false;
}

//
// llama_memory_bufs
//

ggml_backend_buffer_ptr llama_memory_bufs::alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name) {
    ggml_backend_buffer_ptr buf;
    if (no_alloc) {
        buf.reset(ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0)); // dummy buffer
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            t->buffer = buf.get(); // set dummy buffer so that the backend scheduler won't try to allocate the tensors
        }
    } else {
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft)); // real buffer
    }
    if (!buf) {
        throw std::runtime_error(std::string("failed to allocate buffer for ") + name);
    }
    return buf;
}

ggml_backend_buffer_t llama_memory_bufs::emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name) {
    ggml_backend_buffer_ptr buf = alloc_buf(ctx.get(), buft, no_alloc, name);

#if defined(__linux__) && defined(SYS_mbind)
    // LLAMA_KV_INTERLEAVE=1: the KV (and indexer) caches' pages interleaved over all NUMA nodes before the clear. On A64FX the
    // cache was first-touched by one thread (the clear, then thread 0's tiny SET_ROWS), so every decode FLASH_ATTN read 4-8 MB
    // from one node at ~93 GB/s for 48 threads (dsY0: FA 201 us per call at d4096, 2.0 ms of a 12.5 ms graph)
    static const bool kv_il = getenv("LLAMA_KV_INTERLEAVE") && atoi(getenv("LLAMA_KV_INTERLEAVE")) != 0;
    if (kv_il && !no_alloc && name && strcmp(name, "kv cache") == 0 && ggml_backend_buffer_is_host(buf.get())) {
        int nn = 0;
        if (DIR * d = opendir("/sys/devices/system/node")) {
            while (struct dirent * e = readdir(d)) if (strncmp(e->d_name, "node", 4) == 0 && e->d_name[4] >= '0' && e->d_name[4] <= '9') nn++;
            closedir(d);
        }
        if (nn > 1 && nn <= 64) {
            const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGESIZE);
            const uintptr_t a = ((uintptr_t) ggml_backend_buffer_get_base(buf.get()) + pg - 1) & ~(pg - 1);
            const uintptr_t b = ((uintptr_t) ggml_backend_buffer_get_base(buf.get()) + ggml_backend_buffer_get_size(buf.get())) & ~(pg - 1);
            unsigned long mask = nn == 64 ? ~0ul : ((1ul << nn) - 1);
            if (b > a && syscall(SYS_mbind, (void *) a, (unsigned long) (b - a), 3 /* MPOL_INTERLEAVE */, &mask, 8 * sizeof(mask) + 1, 2 /* MPOL_MF_MOVE */) != 0) {
                LLAMA_LOG_WARN("%s: mbind interleave of %s failed: %s\n", __func__, name, strerror(errno));
            }
        }
    }
#endif

    // initialize the buffer to avoid NaNs in the padding
    ggml_backend_buffer_clear(buf.get(), 0);

#if defined(__linux__) && defined(SYS_move_pages)
    // LLAMA_KV_NUMA_LOG=1: where the pages of every memory buffer sit after the clear (256 sampled pages, move_pages query)
    static const bool kv_log = getenv("LLAMA_KV_NUMA_LOG") && atoi(getenv("LLAMA_KV_NUMA_LOG")) != 0;
    if (kv_log && !no_alloc && ggml_backend_buffer_is_host(buf.get()) && ggml_backend_buffer_get_size(buf.get()) > 0) {
        const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGESIZE);
        const uintptr_t base = (uintptr_t) ggml_backend_buffer_get_base(buf.get()), sz = ggml_backend_buffer_get_size(buf.get());
        const size_t np = std::max<size_t>(1, std::min<size_t>(256, sz / pg));
        std::vector<void *> pages(np); std::vector<int> st(np, -100);
        for (size_t i = 0; i < np; i++) pages[i] = (void *) ((base + (sz * i) / np) & ~(pg - 1));
        syscall(SYS_move_pages, 0, (unsigned long) np, pages.data(), nullptr, st.data(), 0);
        int cnt[9] = {0};
        for (int x : st) cnt[(x >= 0 && x < 8) ? x : 8]++;
        LLAMA_LOG_WARN("kv numa: buffer '%s' %.1f MB, policy %s, sampled pages per node: %d %d %d %d (other %d), page %zu\n",
            name ? name : "?", sz / 1048576.0, kv_il ? "interleave" : "default", cnt[0], cnt[1], cnt[2], cnt[3], cnt[8] + cnt[4] + cnt[5] + cnt[6] + cnt[7], (size_t) pg);
    }
#endif

    bufs.emplace_back(std::move(ctx), std::move(buf));

    return bufs.back().second.get();
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_bufs::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, buf] : bufs) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf.get());

        if (no_alloc) {
            GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) == nullptr);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            ret[buft] += ggml_backend_buffer_get_size(buf.get());
        }
    }
    return ret;
}

// collects the tensors that a state write visits, without keeping the data
struct llama_memory_tensors_writer : public llama_io_write_i {
    std::set<ggml_tensor *> tensors;
    size_t size = 0;

    void write(const void *, size_t n) override {
        size += n;
    }

    void write_tensor(ggml_tensor * tensor, size_t, size_t n) override {
        tensors.insert(tensor);
        size += n;
    }

    size_t n_bytes() override {
        return size;
    }
};

std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem) {
    std::set<ggml_backend_buffer_t> buffers;
    for (ggml_tensor * tensor : llama_memory_get_tensors(mem)) {
        buffers.insert(tensor->buffer);
    }

    return std::vector<ggml_backend_buffer_t>(buffers.begin(), buffers.end());
}

std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem) {
    if (mem == nullptr) {
        return {};
    }

    llama_memory_tensors_writer writer;

    mem->state_write(writer);

    return std::vector<ggml_tensor *>(writer.tensors.begin(), writer.tensors.end());
}
