#include "server-slot-sched.h"

#include "common.h"
#include "llama.h"
#include "log.h"

#include <algorithm>

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

//
// server_prompt_cache
//

// ---- SSD tier of the prompt cache (a64fx fork) ----
// LLAMA_CACHE_DISK=DIR turns it on; LLAMA_CACHE_DISK_MIB caps the files (default 65536 MiB). Entries leave RAM oldest first
// into DIR/llama-pc-<pid>-<n>.bin (main state, then draft state) and come back through a read-only mapping when a new prompt
// shares their prefix, so a long conversation that left RAM resumes without re-processing its prompt. Checkpoints stay in
// RAM only (they are dropped when the entry goes to disk): a restored entry gives full-prefix reuse.
#include <sys/mman.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <cstring>
#include <array>
#include <thread>
#include <vector>

// persistent file format (a64fx fork): header, n_tokens int32 tokens, padding to 4096, main state, draft state
struct pc_file_header {
    char     magic[8];      // "LLPCACHE"
    uint32_t version;       // 1
    uint32_t n_tokens;
    uint64_t fingerprint;   // model + KV layout, see disk_open
    uint64_t main_bytes;
    uint64_t drft_bytes;
    uint64_t data_hash;     // pc_hash of main + draft
    uint64_t data_off;      // offset of the main state
    uint64_t header_hash;   // pc_hash of this struct with header_hash = 0, then of the tokens, combined
};

// 64-bit hash, 8 threads over 64 MiB blocks (a 1.5 GB state in well under a second)
static uint64_t pc_hash_seq(const uint8_t * p, size_t n, uint64_t h) {
    uint64_t a = h ^ 0x9e3779b97f4a7c15ull, b = h + 0x7f4a7c159e3779b9ull;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        uint64_t w0, w1; memcpy(&w0, p + i, 8); memcpy(&w1, p + i + 8, 8);
        a = (a ^ w0) * 0x100000001b3ull; a ^= a >> 29;
        b = (b ^ w1) * 0xc2b2ae3d27d4eb4full; b ^= b >> 31;
    }
    for (; i < n; i++) a = (a ^ p[i]) * 0x100000001b3ull;
    return (a ^ (b * 0x165667b19e3779f9ull)) ^ (n * 0x27d4eb2f165667c5ull);
}
static uint64_t pc_hash(const uint8_t * p, size_t n) {
    const size_t blk = 64u << 20;
    const size_t nb = (n + blk - 1) / blk;
    if (nb <= 1) return pc_hash_seq(p, n, 1);
    std::vector<uint64_t> hs(nb);
    std::vector<std::thread> th;
    const size_t nt = std::min<size_t>(8, nb);
    for (size_t t = 0; t < nt; t++) th.emplace_back([&, t] { for (size_t b = t; b < nb; b += nt) hs[b] = pc_hash_seq(p + b * blk, std::min(blk, n - b * blk), b + 1); });
    for (auto & x : th) x.join();
    return pc_hash_seq((const uint8_t *) hs.data(), hs.size() * 8, n);
}
static uint64_t pc_hash2(const uint8_t * a, size_t na, const uint8_t * b, size_t nb) {
    return pc_hash_seq((const uint8_t *) std::array<uint64_t, 2>{ pc_hash(a, na), pc_hash(b, nb) }.data(), 16, 7);
}
static uint64_t pc_header_hash(pc_file_header h, const llama_token * toks) {
    h.header_hash = 0;
    return pc_hash_seq((const uint8_t *) &h, sizeof(h), pc_hash_seq((const uint8_t *) toks, sizeof(llama_token) * h.n_tokens, 3));
}
static void pc_fsync_dir(const std::string & dir) {
    const int d = open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (d >= 0) { fsync(d); close(d); }
}

server_prompt_cache::server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
    this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
    this->limit_tokens = limit_tokens;
    if (const char * d = getenv("LLAMA_CACHE_DISK")) {
        if (*d) {
            disk_dir = d;
            const char * m = getenv("LLAMA_CACHE_DISK_MIB");
            disk_limit = 1024ull*1024ull*(m ? (size_t) atoll(m) : 65536ull);
            const char * pe = getenv("LLAMA_CACHE_DISK_PERSIST");
            disk_persist = !(pe && atoi(pe) == 0);
            SRV_INF("prompt cache SSD tier: %s, limit %.0f MiB, %s\n", disk_dir.c_str(), disk_limit / (1024.0 * 1024.0),
                    disk_persist ? "persistent (kept across launches after disk_open)" : "this process only");
        }
    }
}

server_prompt_cache::~server_prompt_cache() {
    if (disk_persist && disk_fp != 0) {
        // keep the files; write what is still in RAM so the next launch finds it (best effort: a kill skips this, and the
        // files written before stay valid)
        int n = 0;
        while (evict_oldest()) { n++; }
        if (n) SRV_INF("prompt cache: %d RAM entries written to SSD at shutdown\n", n);
        if (disk_lock_fd >= 0) close(disk_lock_fd);
        return;
    }
    for (const auto & st : states) {
        if (st.on_disk()) {
            unlink(st.disk_path.c_str());
        }
    }
}

void server_prompt_cache::disk_open(const llama_model * model, ggml_type type_k, ggml_type type_v, bool kv_unified, bool has_draft) {
    if (disk_dir.empty() || !disk_persist) return;
    // one server per directory: the lock is held for the life of the process (released by the kernel if it dies)
    const std::string lock_path = disk_dir + "/.lock";
    disk_lock_fd = open(lock_path.c_str(), O_RDWR | O_CREAT, 0600);
    if (disk_lock_fd < 0 || flock(disk_lock_fd, LOCK_EX | LOCK_NB) != 0) {
        SRV_WRN("prompt cache: %s is used by another server: SSD tier for this process only\n", disk_dir.c_str());
        if (disk_lock_fd >= 0) { close(disk_lock_fd); disk_lock_fd = -1; }
        disk_persist = false;
        return;
    }
    char desc[256] = {0};
    llama_model_desc(model, desc, sizeof(desc));
    const char * epoch = getenv("LLAMA_CACHE_DISK_EPOCH");   // bump to invalidate every file (e.g. after a state format change)
    std::string fp = std::string("a64fx-pc-v1|") + desc + "|" + std::to_string(llama_model_size(model)) + "|" +
                     std::to_string(llama_model_n_params(model)) + "|" + std::to_string(llama_model_n_layer(model)) + "|" +
                     std::to_string((int) type_k) + "|" + std::to_string((int) type_v) + "|" + std::to_string((int) kv_unified) + "|" +
                     std::to_string((int) has_draft) + "|" + (epoch ? epoch : "");
    disk_fp = pc_hash_seq((const uint8_t *) fp.data(), fp.size(), 11) | 1;
    // scan: drop leftovers of interrupted writes, index the valid files of this fingerprint (oldest first), leave other
    // fingerprints alone (another model may share the directory) but count nothing for them
    struct found { std::string path; time_t mtime; server_prompt_cache_state st; };
    std::vector<found> fs;
    size_t n_bad = 0, n_tmp = 0, n_other = 0;
    if (DIR * d = opendir(disk_dir.c_str())) {
        while (dirent * e = readdir(d)) {
            const std::string name = e->d_name;
            const std::string path = disk_dir + "/" + name;
            if (name.rfind("pc-", 0) == 0 && name.size() > 4 && name.compare(name.size() - 4, 4, ".tmp") == 0) { unlink(path.c_str()); n_tmp++; continue; }
            if (name.rfind("pc-", 0) != 0 || name.size() < 5 || name.compare(name.size() - 4, 4, ".bin") != 0) continue;
            struct stat sb; if (stat(path.c_str(), &sb) != 0) continue;
            const int fd = open(path.c_str(), O_RDONLY);
            if (fd < 0) continue;
            pc_file_header h;
            bool ok = read(fd, &h, sizeof(h)) == (ssize_t) sizeof(h) && memcmp(h.magic, "LLPCACHE", 8) == 0 && h.version == 1;
            std::vector<llama_token> toks;
            if (ok && h.fingerprint != disk_fp) { close(fd); n_other++; continue; }
            if (ok) {
                toks.resize(h.n_tokens);
                ok = h.n_tokens > 0 && read(fd, toks.data(), sizeof(llama_token) * h.n_tokens) == (ssize_t) (sizeof(llama_token) * h.n_tokens)
                     && pc_header_hash(h, toks.data()) == h.header_hash
                     && (uint64_t) sb.st_size == h.data_off + h.main_bytes + h.drft_bytes;
            }
            close(fd);
            if (!ok) { unlink(path.c_str()); n_bad++; continue; }
            found f; f.path = path; f.mtime = sb.st_mtime;
            f.st.prompt.tokens = server_tokens(toks, false);
            f.st.disk_path = path; f.st.disk_main = h.main_bytes; f.st.disk_drft = h.drft_bytes;
            f.st.disk_off = h.data_off; f.st.disk_hash = h.data_hash;
            fs.push_back(std::move(f));
        }
        closedir(d);
    }
    std::sort(fs.begin(), fs.end(), [](const found & a, const found & b) { return a.mtime < b.mtime; });
    size_t n_tok = 0;
    for (auto & f : fs) {
        n_tok += f.st.prompt.tokens.size();
        disk_used += f.st.disk_main + f.st.disk_drft;
        states.push_back(std::move(f.st));
    }
    // over the limit (a smaller LLAMA_CACHE_DISK_MIB than last time): drop the oldest
    while (disk_used > disk_limit && !states.empty() && states.front().on_disk()) {
        unlink(states.front().disk_path.c_str());
        disk_used -= states.front().disk_main + states.front().disk_drft;
        states.pop_front();
    }
    SRV_INF("prompt cache: SSD tier opened %zu entries (%zu tokens, %.0f MiB) from earlier launches; removed %zu interrupted writes, "
            "%zu damaged files; %zu files of another model or config left alone\n", fs.size(), n_tok, disk_used / (1024.0 * 1024.0),
            n_tmp, n_bad, n_other);
}

static bool pc_write_all(int fd, const uint8_t * p, size_t n) {
    while (n > 0) {
        const ssize_t w = write(fd, p, n > (64u << 20) ? (64u << 20) : n);
        if (w <= 0) {
            return false;
        }
        p += w; n -= (size_t) w;
    }
    return true;
}

bool server_prompt_cache::evict_oldest() {
    auto it = states.begin();
    while (it != states.end() && it->on_disk()) {
        ++it;
    }
    if (it == states.end()) {
        return false;
    }
    const size_t need = it->data.main.size() + it->data.drft.size();
    if (disk_dir.empty() || need == 0 || need > disk_limit) {
        states.erase(it);
        return true;
    }
    // room on disk: drop the oldest files first
    while (disk_used + need > disk_limit) {
        auto jt = states.begin();
        while (jt != states.end() && !jt->on_disk()) {
            ++jt;
        }
        if (jt == states.end()) {
            break;
        }
        unlink(jt->disk_path.c_str());
        disk_used -= jt->disk_main + jt->disk_drft;
        states.erase(jt);
    }
    const int64_t t0 = ggml_time_us();
    // persistent files only for text-only prompts without a LoRA (the tokens are the key; media and adapters are not stored)
    bool text_only = it->prompt.lora.empty();
    if (text_only) for (const llama_token t : it->prompt.tokens.get_tokens()) if (t == LLAMA_TOKEN_NULL) { text_only = false; break; }
    std::string path;
    if (disk_persist && disk_fp != 0 && text_only) {
        const llama_tokens & toks = it->prompt.tokens.get_tokens();
        // the same tokens already on disk (e.g. restored from there and put back unchanged): keep that file
        for (auto jt = states.begin(); jt != states.end(); ++jt) {
            if (jt != it && jt->on_disk() && jt->prompt.tokens.size() == toks.size() && jt->prompt.tokens.get_tokens() == toks) {
                states.erase(it);
                return true;
            }
        }
        pc_file_header h; memset(&h, 0, sizeof(h));
        memcpy(h.magic, "LLPCACHE", 8); h.version = 1; h.n_tokens = (uint32_t) toks.size(); h.fingerprint = disk_fp;
        h.main_bytes = it->data.main.size(); h.drft_bytes = it->data.drft.size();
        h.data_hash = pc_hash2(it->data.main.data(), it->data.main.size(), it->data.drft.data(), it->data.drft.size());
        h.data_off = (sizeof(h) + sizeof(llama_token) * toks.size() + 4095) & ~(uint64_t) 4095;
        h.header_hash = pc_header_hash(h, toks.data());
        char nm[64]; snprintf(nm, sizeof(nm), "pc-%016llx", (unsigned long long) (h.data_hash ^ h.header_hash));
        path = disk_dir + "/" + nm + ".bin";
        const std::string tmp = disk_dir + "/" + nm + "." + std::to_string((long) getpid()) + ".tmp";
        const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        std::vector<uint8_t> pad(h.data_off - sizeof(h) - sizeof(llama_token) * toks.size(), 0);
        bool ok = fd >= 0 && pc_write_all(fd, (const uint8_t *) &h, sizeof(h)) && pc_write_all(fd, (const uint8_t *) toks.data(), sizeof(llama_token) * toks.size())
                  && pc_write_all(fd, pad.data(), pad.size())
                  && pc_write_all(fd, it->data.main.data(), it->data.main.size()) && pc_write_all(fd, it->data.drft.data(), it->data.drft.size());
        ok = ok && fsync(fd) == 0;   // the data is on the device before the name points at it
        if (fd >= 0) ok = close(fd) == 0 && ok;
        ok = ok && rename(tmp.c_str(), path.c_str()) == 0;
        if (!ok) {
            SRV_WRN(" - prompt cache: writing %s failed, dropping the entry\n", path.c_str());
            unlink(tmp.c_str());
            states.erase(it);
            return true;
        }
        pc_fsync_dir(disk_dir);   // the rename itself survives a crash
        it->disk_off = h.data_off; it->disk_hash = h.data_hash;
    } else {
        path = disk_dir + "/llama-pc-" + std::to_string((long) getpid()) + "-" + std::to_string(disk_seq++) + ".bin";
        const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        bool ok = fd >= 0 && pc_write_all(fd, it->data.main.data(), it->data.main.size()) && pc_write_all(fd, it->data.drft.data(), it->data.drft.size());
        if (fd >= 0) {
            ok = close(fd) == 0 && ok;
        }
        if (!ok) {
            SRV_WRN(" - prompt cache: writing %s failed, dropping the entry\n", path.c_str());
            unlink(path.c_str());
            states.erase(it);
            return true;
        }
    }
    it->disk_path = path;
    it->disk_main = it->data.main.size();
    it->disk_drft = it->data.drft.size();
    disk_used += need;
    common_state_data().swap(it->data.main);
    common_state_data().swap(it->data.drft);
    it->prompt.checkpoints.clear();
    SRV_INF(" - prompt cache: %d tokens (%.1f MiB) moved to SSD in %.2f s (%.0f MiB on SSD)\n", it->prompt.n_tokens(),
            need / (1024.0 * 1024.0), (ggml_time_us() - t0) / 1e6, disk_used / (1024.0 * 1024.0));
    return true;
}

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        if (!state.on_disk()) {
            res += state.prompt.n_tokens();
        }
    }

    return res;
}

bool server_prompt_cache::save_direct(const server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot,
                                      size_t size_main, size_t size_drft) {
    // long prompts: q145 found that a heap copy of a whole state (4.6 GB at 131k, llama-bench) beside the locked KV swaps; the RAM
    // tier skipped such states, so prompts beyond ~30k tokens (1 GiB at ~35 KB/token) were never cached. Here the state is
    // written into a shared mapping of its file: page-cache pages that writeback cleans, not anonymous memory
    const llama_tokens & toks = prompt.tokens.get_tokens();
    if (!prompt.lora.empty() || toks.empty()) return false;
    for (const llama_token t : toks) if (t == LLAMA_TOKEN_NULL) return false;
    const size_t need = size_main + size_drft;
    if (need == 0 || need > disk_limit) return false;
    // already cached (same tokens), or cached prompts this one contains: as alloc()
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);
        if (len == (int) prompt.tokens.size() && len == (int) it->prompt.tokens.size()) return true;   // the same prompt is there
        if (len == (int) it->prompt.tokens.size() && it->prompt.lora.empty()) {
            if (it->on_disk()) { unlink(it->disk_path.c_str()); disk_used -= it->disk_main + it->disk_drft; }
            it = states.erase(it);
        } else ++it;
    }
    while (disk_used + need > disk_limit) {   // room on disk: the oldest files go first
        auto jt = states.begin();
        while (jt != states.end() && !jt->on_disk()) ++jt;
        if (jt == states.end()) return false;
        unlink(jt->disk_path.c_str()); disk_used -= jt->disk_main + jt->disk_drft; states.erase(jt);
    }
    const int64_t t0 = ggml_time_us();
    pc_file_header h; memset(&h, 0, sizeof(h));
    memcpy(h.magic, "LLPCACHE", 8); h.version = 1; h.n_tokens = (uint32_t) toks.size(); h.fingerprint = disk_fp;
    h.main_bytes = size_main; h.drft_bytes = size_drft;
    h.data_off = (sizeof(h) + sizeof(llama_token) * toks.size() + 4095) & ~(uint64_t) 4095;
    char tnm[96]; snprintf(tnm, sizeof(tnm), "pc-direct-%ld-%lld.tmp", (long) getpid(), (long long) t0);
    const std::string tmp = disk_dir + "/" + tnm;
    const int fd = open(tmp.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return false;
    const size_t flen = h.data_off + need;
    bool ok = ftruncate(fd, (off_t) flen) == 0;
    uint8_t * m = nullptr;
    if (ok) { void * p = mmap(nullptr, flen, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0); ok = p != MAP_FAILED; if (ok) m = (uint8_t *) p; }
    if (ok) {
        const size_t n1 = llama_state_seq_get_data_ext(ctx_tgt, m + h.data_off, size_main, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t n2 = ctx_dft && size_drft ? llama_state_seq_get_data_ext(ctx_dft, m + h.data_off + size_main, size_drft, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
        ok = n1 == size_main && n2 == size_drft;
    }
    if (ok) {
        h.data_hash = pc_hash2(m + h.data_off, size_main, m + h.data_off + size_main, size_drft);
        h.header_hash = pc_header_hash(h, toks.data());
        memcpy(m, &h, sizeof(h));
        memcpy(m + sizeof(h), toks.data(), sizeof(llama_token) * toks.size());
        ok = msync(m, flen, MS_SYNC) == 0;   // the data is on the device before the name points at it
    }
    if (m) munmap(m, flen);
    ok = ok && fsync(fd) == 0;
    ok = close(fd) == 0 && ok;
    char nm[64]; snprintf(nm, sizeof(nm), "pc-%016llx.bin", (unsigned long long) (h.data_hash ^ h.header_hash));
    const std::string path = disk_dir + "/" + nm;
    ok = ok && rename(tmp.c_str(), path.c_str()) == 0;
    if (!ok) {
        SRV_WRN(" - prompt cache: direct write of %d tokens (%.1f MiB) failed\n", (int) toks.size(), need / 1048576.0);
        unlink(tmp.c_str());
        return false;
    }
    pc_fsync_dir(disk_dir);
    states.emplace_back();
    server_prompt_cache_state & e = states.back();
    e.prompt.tokens = prompt.tokens.clone();
    e.prompt.lora   = prompt.lora;
    e.disk_path = path; e.disk_main = size_main; e.disk_drft = size_drft; e.disk_off = h.data_off; e.disk_hash = h.data_hash;
    disk_used += need;
    SRV_INF(" - prompt cache: %d tokens (%.1f MiB, over the RAM limit) written straight to SSD in %.2f s (%.0f MiB on SSD)\n",
            (int) toks.size(), need / 1048576.0, (ggml_time_us() - t0) / 1e6, disk_used / 1048576.0);
    return true;
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) {
    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return nullptr;
        }
    }

    // calculate checkpoints size to see if it will fit with the prompt
    size_t checkpoints_size = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size += ckpt->size();
    }

    const size_t state_size_new = state_size_tgt + state_size_dft + checkpoints_size;

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && state_size_new > limit_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            if (it->on_disk()) {
                unlink(it->disk_path.c_str());
                disk_used -= it->disk_main + it->disk_drft;
            }
            it = states.erase(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (size() + state_size_new > limit_size) {
            SRV_TRC("%s", " - making room for prompt cache entry: evicting the oldest RAM entry\n");

            if (!evict_oldest()) {
                break;
            }
        }
    }

    common_state_data state_data_tgt;
    common_state_data state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ {
            /*.tokens      =*/ prompt.tokens.clone(),
            /*.checkpoints =*/ prompt.checkpoints,
            /*.lora        =*/ prompt.lora,
        },
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
    });

    return &states.back();
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size(); // empty slot: any cache entry wins
    float f_sim_best  = float(lcp) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
            continue;
        }

        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            it_best = it;
        }
    }

    if (it_best != states.cend()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);
    }

    return it_best;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const {
    int lcp = 0;

    return find_better(prompt, tokens_new, lora_new, lcp) != states.cend();
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    int lcp_best = 0;

    const auto it_found = find_better(prompt, tokens_new, lora_new, lcp_best);

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(it_found, it_found);

    if (it_best != states.end()) {
        const int64_t t_start = ggml_time_us();

        if (it_best->on_disk()) {
            // map the file read-only and restore from the mapping (no second copy in RAM; the page cache can drop it after)
            const int fd = open(it_best->disk_path.c_str(), O_RDONLY);
            const size_t len = it_best->disk_main + it_best->disk_drft;
            const size_t flen = it_best->disk_off + len;
            void * m = fd >= 0 ? mmap(nullptr, flen, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
            if (fd >= 0) {
                close(fd);
            }
            const bool persistent = it_best->disk_off > 0;
            auto drop = [&](const char * why) {
                // a missing, damaged or unusable file is a cache miss: remove it and let the prompt be processed in full
                SRV_WRN("prompt cache: %s %s, entry dropped\n", why, it_best->disk_path.c_str());
                unlink(it_best->disk_path.c_str());
                disk_used -= len;
                states.erase(it_best);
            };
            if (m == MAP_FAILED) {
                drop("cannot map");
                return true;
            }
            madvise(m, flen, MADV_SEQUENTIAL | MADV_WILLNEED);
            const uint8_t * base = (const uint8_t *) m + it_best->disk_off;
            if (persistent) {
                // check before anything reaches the KV cache, so a bad file never leaves a half-written sequence
                const uint64_t hv = pc_hash2(base, it_best->disk_main, base + it_best->disk_main, it_best->disk_drft);
                if (hv != it_best->disk_hash) {
                    munmap(m, flen);
                    drop("hash mismatch in");
                    return true;
                }
            }
            size_t n = llama_state_seq_set_data_ext(ctx_tgt, base, it_best->disk_main, id_slot, 0);
            bool ok = n == it_best->disk_main;
            if (ok && it_best->disk_drft > 0 && ctx_dft) {
                n = llama_state_seq_set_data_ext(ctx_dft, base + it_best->disk_main, it_best->disk_drft, id_slot, 0);
                ok = n == it_best->disk_drft;
            }
            munmap(m, flen);
            if (!ok) {
                // the sequence may be partly written: clear it, then treat as a miss
                llama_memory_seq_rm(llama_get_memory(ctx_tgt), id_slot, -1, -1);
                if (ctx_dft) llama_memory_seq_rm(llama_get_memory(ctx_dft), id_slot, -1, -1);
                drop("failed to restore state from");
                return true;
            }
            if (persistent) {
                // keep the file for later launches and other conversations with this prefix: a disk-only index entry
                // (this one's prompt moves to the slot below), most recent position, file mtime refreshed for the next scan
                server_prompt_cache_state keep;
                keep.prompt.tokens = server_tokens(it_best->prompt.tokens.get_tokens(), false);
                keep.disk_path = it_best->disk_path; keep.disk_main = it_best->disk_main; keep.disk_drft = it_best->disk_drft;
                keep.disk_off = it_best->disk_off; keep.disk_hash = it_best->disk_hash;
                utimensat(AT_FDCWD, keep.disk_path.c_str(), nullptr, 0);
                states.push_back(std::move(keep));
            } else {
                unlink(it_best->disk_path.c_str());
                disk_used -= len;
            }
            SRV_INF("slot %d: prompt cache restored %d tokens (%.1f MiB) from SSD in %.2f s\n", id_slot, it_best->prompt.n_tokens(),
                    len / (1024.0 * 1024.0), (ggml_time_us() - t_start) / 1e6);
        } else {
            const auto & data = it_best->data.main;

            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);

                return false;
            }
        }

        {
            const auto & data = it_best->data.drft;

            if (!data.empty()) {
                GGML_ASSERT(ctx_dft);

                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_WRN("failed to restore state with size %zu\n", size);

                    return false;
                }
            }
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == (int) it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        prompt = std::move(it_best->prompt);

        states.erase(it_best);

        SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
    }

    return true;
}

void server_prompt_cache::update() {
    if (limit_size > 0) {
        while (size() > limit_size) {
            SRV_TRC("%s", " - cache size limit reached, evicting the oldest RAM entry\n");

            if (!evict_oldest()) {
                break;
            }
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (n_tokens() > limit_tokens_cur) {
            SRV_TRC(" - cache token limit (%zu, est: %zu) reached, evicting the oldest RAM entry\n", limit_tokens, limit_tokens_cur);

            if (!evict_oldest()) {
                break;
            }
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < 0.5f) {
                update_cache = true;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (prompt_cache == nullptr || task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, lora);

    return { ret->id, update_cache };
}
