#include "server-slot-sched.h"

#include "common.h"
#include "file-lock.h"
#include "hash/hash.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <regex>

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
// server_prompt_cache_disk
//

namespace fs = std::filesystem;

static const char * FILE_EXT     = ".cache";
static const char * FILE_EXT_TMP = ".tmp";

// of any compat id, other files in the directory are left alone
static const std::regex re_file_name("[0-9a-f]{16}-[0-9a-f]{32}\\.cache");
static const std::regex re_file_name_tmp("[0-9a-f]{16}-[0-9a-f]{32}\\.cache\\.tmp");

struct server_cache_disk_header {
    uint32_t magic   = 0x48434143; // "CACH"
    uint32_t version = 2; // to be increased when the file format changes

    uint64_t n_tokens      = 0;
    uint64_t n_checkpoints = 0;

    // in bytes
    uint64_t size_tokens      = 0; // server_tokens::serialize()
    uint64_t size_main        = 0;
    uint64_t size_drft        = 0;
    uint64_t size_checkpoints = 0; // headers included
};
static_assert(sizeof(server_cache_disk_header) == 56, "unexpected header size");

struct server_cache_disk_checkpoint {
    int64_t n_tokens = 0;
    int32_t pos_min  = 0;
    int32_t pos_max  = 0;

    // in bytes
    uint64_t size_tgt  = 0;
    uint64_t size_dft  = 0;
    uint64_t size_spec = 0;
};
static_assert(sizeof(server_cache_disk_checkpoint) == 40, "unexpected checkpoint header size");

static std::string make_name(const std::string & compat, const server_tokens::prompt_hash & hash) {
    static const char hex[] = "0123456789abcdef";

    // half of the hash is enough for a file name
    std::string res = compat + "-";
    for (size_t i = 0; i < hash.size() / 2; i++) {
        res += hex[hash[i] >> 4];
        res += hex[hash[i] & 0xf];
    }
    return res + FILE_EXT;
}

static void read_bytes(std::ifstream & in, void * data, size_t size) {
    in.read((char *) data, size);
    if (in.bad() || !in.is_open()) {
        throw std::ios_base::failure("cannot read cache file");
    }
    if (!in.good()) {
        throw std::runtime_error("unexpected end of file");
    }
}

static void consume_bytes(uint64_t & remaining, uint64_t size) {
    if (size > remaining) {
        throw std::runtime_error("invalid cache file size");
    }
    remaining -= size;
}

static void write_bytes(std::ofstream & out, const void * data, size_t size) {
    out.write((const char *) data, size);
}

// reads the header and the tokens, the stream is left at the start of the state
static server_cache_disk_header read_header(std::ifstream & in, const std::string & compat, bool has_mtmd, server_prompt_cache_disk_entry & entry) {
    server_cache_disk_header header;
    read_bytes(in, &header, sizeof(header));

    if (header.magic != server_cache_disk_header().magic || header.version != server_cache_disk_header().version) {
        throw std::runtime_error("unsupported file version");
    }

    uint64_t remaining = entry.size;
    consume_bytes(remaining, sizeof(header));
    consume_bytes(remaining, header.size_tokens);
    consume_bytes(remaining, header.size_main);
    consume_bytes(remaining, header.size_drft);
    if (header.size_tokens % sizeof(llama_token) != 0 || header.size_checkpoints != remaining ||
            header.n_checkpoints > remaining / sizeof(server_cache_disk_checkpoint)) {
        throw std::runtime_error("invalid header");
    }

    llama_tokens tokens_data(header.size_tokens / sizeof(llama_token));
    read_bytes(in, tokens_data.data(), header.size_tokens);

    entry.tokens = server_tokens::deserialize(tokens_data, has_mtmd);

    if (entry.tokens.size() != header.n_tokens || make_name(compat, entry.tokens.get_hash()) != entry.name) {
        throw std::runtime_error("the tokens do not match the file name");
    }

    return header;
}

server_prompt_cache_disk::server_prompt_cache_disk(const std::string & dir, const std::string & compat, size_t limit_size, bool has_mtmd)
        : dir(dir), compat(compat), limit_size(limit_size), has_mtmd(has_mtmd), lock_path((this->dir / ".lock").string()) {
    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return;
    }
    refresh();

    const size_t n_usable = std::count_if(entries.begin(), entries.end(), [](const auto & entry) {
        return !entry.tokens.empty();
    });

    SRV_INF("disk prompt cache '%s': %zu prompts, %zu other files, %.3f MiB (limit: %.3f MiB)\n",
            this->dir.string().c_str(), n_usable, entries.size() - n_usable, size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
}

void server_prompt_cache_disk::refresh() {
    entry_list known = std::move(entries);
    entries.clear();

    std::error_code ec;
    for (const auto & file : fs::directory_iterator(dir, ec)) {
        if (!file.is_regular_file(ec)) {
            continue;
        }

        const std::string name = file.path().filename().string();

        // a file is written under the lock, so this one was left by a server that was killed
        if (std::regex_match(name, re_file_name_tmp)) {
            fs::remove(file.path(), ec);
            continue;
        }

        if (!std::regex_match(name, re_file_name)) {
            continue;
        }

        const auto size_file = file.file_size(ec);
        if (ec || size_file > SIZE_MAX) {
            continue;
        }

        server_prompt_cache_disk_entry entry;
        entry.name   = name;
        entry.size   = size_file;
        entry.t_used = file.last_write_time(ec);

        if (string_starts_with(name, compat + "-")) {
            const auto it = std::find_if(known.begin(), known.end(), [&entry](const auto & cur) {
                return cur.name == entry.name && cur.size == entry.size;
            });

            if (it != known.end() && !it->tokens.empty()) {
                // the header of a known file is not read again
                entry.tokens = std::move(it->tokens);
                known.erase(it);
            } else {
                try {
                    std::ifstream in(file.path(), std::ios::binary);
                    read_header(in, compat, has_mtmd, entry);
                } catch (const std::ios_base::failure & e) {
                    SRV_WRN("skipping '%s': %s\n", name.c_str(), e.what());
                } catch (const std::bad_alloc & e) {
                    SRV_ERR("failed to allocate memory for '%s': %s\n", name.c_str(), e.what());
                    entry.tokens.clear();
                } catch (const std::exception & e) {
                    SRV_WRN("removing '%s': %s\n", name.c_str(), e.what());
                    fs::remove(file.path(), ec);
                    continue;
                }
            }
        }

        entries.push_back(std::move(entry));
    }

    entries.sort([](const auto & a, const auto & b) {
        return a.t_used < b.t_used;
    });
    dir_mtime = fs::last_write_time(dir, ec);
}

size_t server_prompt_cache_disk::size() const {
    size_t res = 0;

    for (const auto & entry : entries) {
        res += entry.size;
    }

    return res;
}

server_prompt_cache_disk_stats server_prompt_cache_disk::get_stats() const {
    server_prompt_cache_disk_stats res = stats;
    res.n_files = entries.size();
    res.size    = size();
    return res;
}

server_prompt_cache_disk::entry_list::iterator server_prompt_cache_disk::remove(entry_list::iterator it) {
    std::error_code ec;
    fs::remove(dir / it->name, ec);

    return entries.erase(it);
}

void server_prompt_cache_disk::touch(entry_list::iterator it) {
    std::error_code ec;
    it->t_used = fs::file_time_type::clock::now();
    fs::last_write_time(dir / it->name, it->t_used, ec);

    entries.splice(entries.end(), entries, it);
}

// tool calls can put the last user message several tasks back
static std::vector<std::shared_ptr<const common_prompt_checkpoint>> select_checkpoints(const server_prompt & prompt) {
    std::vector<std::shared_ptr<const common_prompt_checkpoint>> res;
    if (prompt.checkpoints.empty()) {
        return res;
    }

    // not created by a task, e.g. loaded from a file: nothing is known about them
    const int id_task = prompt.checkpoints.back()->id_task;
    if (id_task == -1) {
        return { prompt.checkpoints.begin(), prompt.checkpoints.end() };
    }

    const common_prompt_checkpoint * ckpt_system = nullptr;
    const common_prompt_checkpoint * ckpt_user   = nullptr;
    for (const auto & ckpt : prompt.checkpoints) {
        if (ckpt->n_tokens <= prompt.n_system) {
            ckpt_system = ckpt.get();
        }
        if (ckpt->n_tokens <= prompt.last_user_pos) {
            ckpt_user = ckpt.get();
        }
    }

    for (const auto & ckpt : prompt.checkpoints) {
        if (ckpt->id_task == id_task || ckpt.get() == ckpt_system || ckpt.get() == ckpt_user) {
            res.push_back(ckpt);
        }
    }

    return res;
}

bool server_prompt_cache_disk::save(const server_prompt_cache_state & state) {
    const auto & tokens = state.prompt.tokens;

    if (tokens.empty() || state.data.main.empty()) {
        return false;
    }
    if (!are_lora_equal(state.prompt.lora, lora)) {
        stats.n_skips_lora++;
        return false;
    }
    if (tokens.size() < (size_t) min_tokens) {
        stats.n_skips_min_tokens++;
        return false;
    }

    const auto checkpoints = select_checkpoints(state.prompt);
    const std::string name = make_name(compat, tokens.get_hash());

    std::vector<char> tokens_data;
    try {
        tokens_data = tokens.serialize();
    } catch (const std::exception & e) {
        SRV_WRN("failed to serialize the prompt: %s\n", e.what());
        return false;
    }

    server_cache_disk_header header;
    header.n_tokens      = tokens.size();
    header.n_checkpoints = checkpoints.size();
    header.size_tokens   = tokens_data.size();
    header.size_main     = state.data.main.size();
    header.size_drft     = state.data.drft.size();

    for (const auto & ckpt : checkpoints) {
        header.size_checkpoints += sizeof(server_cache_disk_checkpoint) + ckpt->data_tgt.size() + ckpt->data_dft.size() + ckpt->data_spec.size();
    }

    const size_t size_file = sizeof(header) + header.size_tokens + header.size_main + header.size_drft + header.size_checkpoints;

    if (limit_size > 0 && size_file > limit_size) {
        stats.n_skips_quota++;
        SRV_WRN(" - prompt size %.3f MiB exceeds disk cache size limit %.3f MiB, skipping\n",
                size_file / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return false;
    }

    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return false;
    }
    refresh();

    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->name == name) {
            SRV_TRC(" - prompt is already on disk, '%s'\n", name.c_str());
            touch(it);
            return true;
        }
    }

    const int64_t t_start = ggml_time_us();

    const fs::path path     = dir / name;
    const fs::path path_tmp = dir / (name + FILE_EXT_TMP);

    std::error_code ec;
    {
        std::ofstream out(path_tmp, std::ios::binary | std::ios::trunc);

        write_bytes(out, &header, sizeof(header));
        write_bytes(out, tokens_data.data(), tokens_data.size());
        write_bytes(out, state.data.main.data(), state.data.main.size());
        write_bytes(out, state.data.drft.data(), state.data.drft.size());

        for (const auto & ckpt : checkpoints) {
            server_cache_disk_checkpoint ckpt_header;
            ckpt_header.n_tokens  = ckpt->n_tokens;
            ckpt_header.pos_min   = ckpt->pos_min;
            ckpt_header.pos_max   = ckpt->pos_max;
            ckpt_header.size_tgt  = ckpt->data_tgt.size();
            ckpt_header.size_dft  = ckpt->data_dft.size();
            ckpt_header.size_spec = ckpt->data_spec.size();

            write_bytes(out, &ckpt_header, sizeof(ckpt_header));
            write_bytes(out, ckpt->data_tgt.data(), ckpt->data_tgt.size());
            write_bytes(out, ckpt->data_dft.data(), ckpt->data_dft.size());
            write_bytes(out, ckpt->data_spec.data(), ckpt->data_spec.size());
        }

        out.close();
        if (!out.good()) {
            SRV_ERR("failed to write '%s'\n", path_tmp.string().c_str());
            fs::remove(path_tmp, ec);
            return false;
        }
    }

    // a reader never sees a half written file
    fs::rename(path_tmp, path, ec);
    if (ec) {
        SRV_ERR("failed to rename '%s': %s\n", path_tmp.string().c_str(), ec.message().c_str());
        fs::remove(path_tmp, ec);
        return false;
    }

    server_prompt_cache_disk_entry entry;
    entry.name   = name;
    entry.size   = size_file;
    entry.t_used = fs::last_write_time(path, ec);

    // same as what refresh() reads from the file, a clone would also copy the media data
    llama_tokens packed(tokens_data.size() / sizeof(llama_token));
    memcpy(packed.data(), tokens_data.data(), tokens_data.size());
    entry.tokens = server_tokens::deserialize(packed, has_mtmd);

    for (auto it = entries.begin(); it != entries.end();) {
        const size_t n_cur = it->tokens.size();
        if (0 < n_cur && n_cur < tokens.size() && tokens.get_common_prefix(it->tokens) == n_cur) {
            SRV_TRC(" - removing obsolete prompt with length %zu from disk, '%s'\n", n_cur, it->name.c_str());
            it = remove(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        while (!entries.empty() && size() > limit_size - size_file) {
            SRV_TRC(" - making room on disk, removing oldest file '%s' (size = %.3f MiB)\n",
                    entries.front().name.c_str(), entries.front().size / (1024.0 * 1024.0));
            remove(entries.begin());
            stats.n_evictions++;
        }
    }

    entries.push_back(std::move(entry));
    dir_mtime = fs::last_write_time(dir, ec);

    stats.n_saves++;
    stats.size_saved += size_file;
    stats.t_save     += ggml_time_us() - t_start;

    SRV_INF("saved prompt with %zu tokens to disk, %.3f MiB, '%s'\n", tokens.size(), size_file / (1024.0 * 1024.0), name.c_str());

    return true;
}

static bool is_better_match(size_t lcp, float f_keep, size_t lcp_best, float f_keep_best) {
    // a64fx fork: more tokens to reuse win. Upstream also asks for a larger kept share (f_keep > f_keep_best), so that an older and shorter state of a conversation
    // that fits as a whole (as the SSD tier keeps them) stood before the newer, longer one; a slightly smaller share is no reason to read tokens again
    return f_keep >= 0.25f && lcp > lcp_best && f_keep > f_keep_best - 0.5f;
}

server_prompt_cache_disk::entry_list::iterator server_prompt_cache_disk::find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min) {
    auto   it_best       = entries.end();
    size_t n_prefix_best = n_prefix_min + min_tokens;

    for (auto it = entries.begin(); it != entries.end(); ++it) {
        const size_t n_cur = it->tokens.size();
        if (n_cur == 0 || n_cur > n_tokens_max) {
            continue;
        }

        const size_t n_prefix_cur = tokens.get_common_prefix(it->tokens);

        if (is_better_match(n_prefix_cur, float(n_prefix_cur) / n_cur, n_prefix_best, f_keep_min)) {
            n_prefix_best = n_prefix_cur;
            it_best       = it;
        }
    }

    return it_best;
}

bool server_prompt_cache_disk::has_better(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min) {
    return find(tokens, n_prefix_min, n_tokens_max, f_keep_min) != entries.end();
}

bool server_prompt_cache_disk::load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state, float f_keep_min) {
    if (find(tokens, n_prefix_min, n_tokens_max, f_keep_min) == entries.end()) {
        std::error_code ec;
        if (fs::last_write_time(dir, ec) == dir_mtime && !ec) {
            return false;
        }
    }

    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return false;
    }
    refresh();

    const auto it = find(tokens, n_prefix_min, n_tokens_max, f_keep_min);
    if (it == entries.end()) {
        return false;
    }

    SRV_TRC(" - found better prompt on disk with length %zu\n", it->tokens.size());

    return read(it, state);
}

bool server_prompt_cache_disk::read(entry_list::iterator it, server_prompt_cache_state & state) {
    server_prompt_cache_state res;

    const int64_t t_start = ggml_time_us();

    try {
        std::ifstream in(dir / it->name, std::ios::binary);

        server_prompt_cache_disk_entry cur;
        cur.name = it->name;
        cur.size = it->size;
        const auto header = read_header(in, compat, has_mtmd, cur);

        res.prompt.tokens = std::move(cur.tokens);

        res.data.main.resize(header.size_main);
        res.data.drft.resize(header.size_drft);
        read_bytes(in, res.data.main.data(), header.size_main);
        read_bytes(in, res.data.drft.data(), header.size_drft);

        uint64_t remaining = header.size_checkpoints;
        for (uint64_t i = 0; i < header.n_checkpoints; i++) {
            server_cache_disk_checkpoint ckpt_header;
            consume_bytes(remaining, sizeof(ckpt_header));
            read_bytes(in, &ckpt_header, sizeof(ckpt_header));
            consume_bytes(remaining, ckpt_header.size_tgt);
            consume_bytes(remaining, ckpt_header.size_dft);
            consume_bytes(remaining, ckpt_header.size_spec);

            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->n_tokens = ckpt_header.n_tokens;
            ckpt->pos_min  = ckpt_header.pos_min;
            ckpt->pos_max  = ckpt_header.pos_max;
            ckpt->data_tgt.resize(ckpt_header.size_tgt);
            ckpt->data_dft.resize(ckpt_header.size_dft);
            ckpt->data_spec.resize(ckpt_header.size_spec);
            read_bytes(in, ckpt->data_tgt.data(), ckpt_header.size_tgt);
            read_bytes(in, ckpt->data_dft.data(), ckpt_header.size_dft);
            read_bytes(in, ckpt->data_spec.data(), ckpt_header.size_spec);

            res.prompt.checkpoints.push_back(std::move(ckpt));
        }
        if (remaining != 0) {
            throw std::runtime_error("invalid checkpoint size");
        }
    } catch (const std::ios_base::failure & e) {
        SRV_WRN("skipping '%s': %s\n", it->name.c_str(), e.what());
        return false;
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for '%s': %s\n", it->name.c_str(), e.what());
        return false;
    } catch (const std::exception & e) {
        SRV_WRN("removing '%s': %s\n", it->name.c_str(), e.what());
        remove(it);
        return false;
    }

    SRV_INF("loaded prompt with %zu tokens from disk, %.3f MiB, '%s'\n", it->tokens.size(), it->size / (1024.0 * 1024.0), it->name.c_str());

    stats.n_loads++;
    stats.size_loaded += it->size;
    stats.t_load      += ggml_time_us() - t_start;

    touch(it);

    state = std::move(res);

    return true;
}

template <typename T>
static void compat_add(std::string & buf, const T & value) {
    static_assert(std::is_trivially_copyable<T>::value, "T must be trivially copyable");
    buf.append((const char *) &value, sizeof(value));
}

static void compat_add(std::string & buf, const std::string & value) {
    compat_add(buf, (uint64_t) value.size());
    buf += value;
}

// a file is known by its path, size and time, reading a model to hash it takes too long
static void compat_add_file(std::string & buf, const std::string & path) {
    std::error_code ec;
    compat_add(buf, path);
    compat_add(buf, (uint64_t) (path.empty() ? 0 : fs::file_size(path, ec)));
    compat_add(buf, (int64_t)  (path.empty() ? 0 : fs::last_write_time(path, ec).time_since_epoch().count()));
}

std::string server_prompt_cache_disk_compat(const common_params & params, uint64_t id_tgt, std::optional<uint64_t> id_dft) {
    std::string buf;

    compat_add(buf, id_tgt);
    compat_add_file(buf, params.model.path);
    compat_add_file(buf, params.mmproj.path);
    compat_add_file(buf, params.speculative.draft.mparams.path);
    compat_add(buf, (uint8_t) id_dft.has_value());
    if (id_dft) {
        compat_add(buf, *id_dft);
        compat_add(buf, (uint64_t) params.speculative.types.size());
        for (const auto type : params.speculative.types) {
            compat_add(buf, (int32_t) type);
        }
    }

    for (const auto & lora : params.lora_adapters) {
        compat_add_file(buf, lora.path);
        compat_add(buf, lora.scale);
    }

    for (const auto & cvec : params.control_vectors) {
        compat_add_file(buf, cvec.fname);
        compat_add(buf, cvec.strength);
    }
    compat_add(buf, params.control_vector_layer_start);
    compat_add(buf, params.control_vector_layer_end);

    compat_add(buf, (uint8_t) params.swa_full);

    return hash_sha256_hex(buf.data(), buf.size()).substr(0, 16);
}

//
// server_prompt_cache
//

// ---- SSD tier of the prompt cache (a64fx fork) ----
// LLAMA_CACHE_DISK=DIR turns it on; LLAMA_CACHE_DISK_MIB caps the files (default 65536 MiB). Entries leave RAM oldest first
// into DIR/llama-pc-<pid>-<n>.bin (main state, then draft state) and come back through a read-only mapping when a new prompt
// shares their prefix, so a long conversation that left RAM resumes without re-processing its prompt. The last
// LLAMA_CACHE_DISK_CKPT (default 4) checkpoints go along in persistent files: a chat template that drops the reasoning of earlier turns
// makes the next prompt leave the cached one before its end, where a recurrent model can only go on from a checkpoint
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

#include "server-pc-file.h"

// persistent file format (a64fx fork): header, n_tokens int32 tokens, padding to 4096, main state, draft state
struct pc_file_header {
    char     magic[8];      // "LLPCACHE"
    uint32_t version;       // 2
    uint32_t n_tokens;
    uint64_t fingerprint;   // model + KV layout, see disk_open
    uint64_t main_bytes;
    uint64_t drft_bytes;
    uint64_t data_hash;     // pc_hash of main + draft
    uint64_t data_off;      // offset of the main state
    uint64_t header_hash;   // pc_hash of this struct with header_hash = 0, then of the tokens, combined
    uint64_t ckpt_bytes;    // checkpoints behind the draft state: pc_ckpts
    uint64_t ckpt_hash;
};

// checkpoints in a file: count, a row for each, then their data in the same order
struct pc_ckpt_row { int64_t n_tokens; int32_t pos_min, pos_max; uint64_t tgt, dft, spec; };
using pc_ckpt_list = std::list<std::shared_ptr<const common_prompt_checkpoint>>;
struct pc_ckpts {
    std::vector<uint8_t> head;
    std::vector<std::pair<const uint8_t *, size_t>> parts;   // the head and the data, none of it copied
    size_t bytes = 0; uint64_t hash = 0; std::vector<int32_t> at;   // at: how many tokens each covers
    explicit pc_ckpts(const pc_ckpt_list & all) {
        static const size_t n_max = getenv("LLAMA_CACHE_DISK_CKPT") ? (size_t) std::max(0, atoi(getenv("LLAMA_CACHE_DISK_CKPT"))) : 4;
        const uint64_t n = std::min(n_max, all.size());
        if (n == 0) return;
        head.resize(sizeof(n) + n * sizeof(pc_ckpt_row)); memcpy(head.data(), &n, sizeof(n));
        parts.push_back({ nullptr, head.size() });
        size_t i = 0; auto it = all.begin(); std::advance(it, all.size() - n);
        for (; it != all.end(); ++it, ++i) {
            const auto & c = **it;
            const pc_ckpt_row r = { c.n_tokens, c.pos_min, c.pos_max, c.data_tgt.size(), c.data_dft.size(), c.data_spec.size() };
            memcpy(head.data() + sizeof(n) + i * sizeof(r), &r, sizeof(r)); at.push_back((int32_t) c.n_tokens);
            parts.push_back({ c.data_tgt.data(), c.data_tgt.size() }); parts.push_back({ c.data_dft.data(), c.data_dft.size() }); parts.push_back({ c.data_spec.data(), c.data_spec.size() });
        }
        parts[0].first = head.data();
        for (const auto & p : parts) { bytes += p.second; hash = fold(hash, p.first, p.second); }
    }
    static uint64_t fold(uint64_t h, const uint8_t * p, size_t n) { const uint64_t v[2] = { h, n ? pc_hash(p, n) : 0 }; return pc_hash_seq((const uint8_t *) v, sizeof(v), 9); }
    // false: damaged, out is left empty
    static bool read(const uint8_t * p, size_t n, uint64_t want, pc_ckpt_list & out) {
        out.clear(); if (n == 0) return true;
        uint64_t cnt = 0; if (n < sizeof(cnt)) return false;
        memcpy(&cnt, p, sizeof(cnt)); if (cnt > 4096 || n < sizeof(cnt) + cnt * sizeof(pc_ckpt_row)) return false;
        size_t at = sizeof(cnt) + cnt * sizeof(pc_ckpt_row); uint64_t h = fold(0, p, at);
        pc_ckpt_list l;
        for (uint64_t i = 0; i < cnt; i++) {
            pc_ckpt_row r; memcpy(&r, p + sizeof(cnt) + i * sizeof(r), sizeof(r));
            if (r.tgt > n - at || r.dft > n - at - r.tgt || r.spec > n - at - r.tgt - r.dft || r.tgt == 0) return false;
            auto c = std::make_shared<common_prompt_checkpoint>();
            c->id_task = -1; c->n_tokens = r.n_tokens; c->pos_min = r.pos_min; c->pos_max = r.pos_max;   // -1: from a file, a failed load means a new prefill
            h = fold(h, p + at, r.tgt); c->data_tgt.resize(r.tgt); memcpy(c->data_tgt.data(), p + at, r.tgt); at += r.tgt;
            h = fold(h, p + at, r.dft); c->data_dft.resize(r.dft); if (r.dft) memcpy(c->data_dft.data(), p + at, r.dft); at += r.dft;
            h = fold(h, p + at, r.spec); c->data_spec.assign(p + at, p + at + r.spec); at += r.spec;
            l.push_back(std::move(c));
        }
        if (at != n || h != want) return false;
        out = std::move(l); return true;
    }
};

static uint64_t pc_header_hash(pc_file_header h, const llama_token * toks) {
    h.header_hash = 0;
    return pc_hash_seq((const uint8_t *) &h, sizeof(h), pc_hash_seq((const uint8_t *) toks, sizeof(llama_token) * h.n_tokens, 3));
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

// pipeline: the other stages hold their part of an entry under the id at the end of its main state; tell them that it is gone
void server_prompt_cache::forget(const server_prompt_cache_state & st) {
    if (!on_drop) return;
    const uint64_t id = pipe_id(st);
    if (id != 0) on_drop(id);
}

uint64_t (*server_prompt_cache::id_of)(const uint8_t *, size_t) = nullptr;
uint64_t server_prompt_cache::state_id(const uint8_t * data, size_t size) { return id_of ? id_of(data, size) : 0; }

uint64_t server_prompt_cache::pipe_id(const server_prompt_cache_state & st) {
    return st.on_disk() ? st.stage_id : state_id(st.data.main.data(), st.data.main.size());
}

void server_prompt_cache::remove_file(server_prompt_cache_state & st) {
    if (!st.on_disk()) return;
    st.settle();
    unlink(st.disk_path.c_str());
    disk_used -= st.disk_bytes();
}

std::vector<uint64_t> server_prompt_cache::pipe_ids() const {
    std::vector<uint64_t> r;
    for (const auto & st : states) r.push_back(pipe_id(st));
    return r;
}

void server_prompt_cache::keep_ids(const std::vector<uint64_t> & ids) {
    size_t n = 0;
    for (auto it = states.begin(); it != states.end();) {
        const uint64_t id = pipe_id(*it);
        if (id != 0 && std::find(ids.begin(), ids.end(), id) != ids.end()) { ++it; continue; }
        remove_file(*it);
        it = states.erase(it); n++;
    }
    if (n) SRV_WRN("prompt cache: %zu entries dropped, a stage of the pipeline does not have its part\n", n);
}

server_prompt_cache::~server_prompt_cache() {
    if (disk_persist && disk_fp != 0) {
        // keep the files; write what is still in RAM so the next launch finds it (best effort: a kill skips this, and the
        // files written before stay valid)
        int n = 0;
        while (evict_oldest()) { n++; }
        if (n) SRV_INF("prompt cache: %d RAM entries written to SSD at shutdown\n", n);
        for (auto & st : states) st.settle();
        if (disk_lock_fd >= 0) close(disk_lock_fd);
        return;
    }
    for (const auto & st : states) {
        if (st.on_disk()) {
            unlink(st.disk_path.c_str());
        }
    }
}

void server_prompt_cache::disk_open(const llama_model * model, ggml_type type_k, ggml_type type_v, bool kv_unified, bool has_draft, const std::string & tag) {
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
                     std::to_string((int) has_draft) + "|" + (epoch ? epoch : "") + tag;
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
            bool ok = read(fd, &h, sizeof(h)) == (ssize_t) sizeof(h) && memcmp(h.magic, "LLPCACHE", 8) == 0 && h.version == 2;
            std::vector<llama_token> toks;
            if (ok && h.fingerprint != disk_fp) { close(fd); n_other++; continue; }
            if (ok) {
                toks.resize(h.n_tokens);
                ok = h.n_tokens > 0 && read(fd, toks.data(), sizeof(llama_token) * h.n_tokens) == (ssize_t) (sizeof(llama_token) * h.n_tokens)
                     && pc_header_hash(h, toks.data()) == h.header_hash
                     && (uint64_t) sb.st_size == h.data_off + h.main_bytes + h.drft_bytes + h.ckpt_bytes;
            }
            uint8_t tail[16] = {0};
            if (ok && h.main_bytes >= sizeof(tail)) ok = pread(fd, tail, sizeof(tail), (off_t) (h.data_off + h.main_bytes - sizeof(tail))) == (ssize_t) sizeof(tail);
            close(fd);
            if (!ok) { unlink(path.c_str()); n_bad++; continue; }
            found f; f.path = path; f.mtime = sb.st_mtime;
            f.st.prompt.tokens = server_tokens(toks, false);
            f.st.disk_path = path; f.st.disk_main = h.main_bytes; f.st.disk_drft = h.drft_bytes;
            f.st.disk_off = h.data_off; f.st.disk_hash = h.data_hash; f.st.disk_ckpt = h.ckpt_bytes; f.st.disk_ckpt_hash = h.ckpt_hash;
            f.st.stage_id = state_id(tail, sizeof(tail));
            fs.push_back(std::move(f));
        }
        closedir(d);
    }
    std::sort(fs.begin(), fs.end(), [](const found & a, const found & b) { return a.mtime < b.mtime; });
    size_t n_tok = 0;
    for (auto & f : fs) {
        n_tok += f.st.prompt.tokens.size();
        disk_used += f.st.disk_bytes();
        states.push_back(std::move(f.st));
    }
    // over the limit (a smaller LLAMA_CACHE_DISK_MIB than last time): drop the oldest
    while (disk_used > disk_limit && !states.empty() && states.front().on_disk()) {
        remove_file(states.front());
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
    const bool with_ckpt = disk_persist && disk_fp != 0;
    const pc_ckpts ck(with_ckpt ? it->prompt.checkpoints : pc_ckpt_list());
    const size_t need = it->data.main.size() + it->data.drft.size() + ck.bytes;
    if (disk_dir.empty() || need == 0 || need > disk_limit) {
        forget(*it);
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
        forget(*jt);
        remove_file(*jt);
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
                forget(*it);
                states.erase(it);
                return true;
            }
        }
        pc_file_header h; memset(&h, 0, sizeof(h));
        memcpy(h.magic, "LLPCACHE", 8); h.version = 2; h.n_tokens = (uint32_t) toks.size(); h.fingerprint = disk_fp;
        h.main_bytes = it->data.main.size(); h.drft_bytes = it->data.drft.size();
        h.data_hash = pc_hash2(it->data.main.data(), it->data.main.size(), it->data.drft.data(), it->data.drft.size());
        h.data_off = (sizeof(h) + sizeof(llama_token) * toks.size() + 4095) & ~(uint64_t) 4095;
        h.ckpt_bytes = ck.bytes; h.ckpt_hash = ck.hash;
        h.header_hash = pc_header_hash(h, toks.data());
        char nm[64]; snprintf(nm, sizeof(nm), "pc-%016llx", (unsigned long long) (h.data_hash ^ h.header_hash));
        path = disk_dir + "/" + nm + ".bin";
        const std::string tmp = disk_dir + "/" + nm + "." + std::to_string((long) getpid()) + ".tmp";
        const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        std::vector<uint8_t> pad(h.data_off - sizeof(h) - sizeof(llama_token) * toks.size(), 0);
        bool ok = fd >= 0 && pc_write_all(fd, (const uint8_t *) &h, sizeof(h)) && pc_write_all(fd, (const uint8_t *) toks.data(), sizeof(llama_token) * toks.size())
                  && pc_write_all(fd, pad.data(), pad.size())
                  && pc_write_all(fd, it->data.main.data(), it->data.main.size()) && pc_write_all(fd, it->data.drft.data(), it->data.drft.size());
        for (const auto & p : ck.parts) ok = ok && pc_write_all(fd, p.first, p.second);
        ok = ok && fsync(fd) == 0;   // the data is on the device before the name points at it
        if (fd >= 0) ok = close(fd) == 0 && ok;
        ok = ok && rename(tmp.c_str(), path.c_str()) == 0;
        if (!ok) {
            SRV_WRN(" - prompt cache: writing %s failed, dropping the entry\n", path.c_str());
            unlink(tmp.c_str());
            forget(*it);
            states.erase(it);
            return true;
        }
        pc_fsync_dir(disk_dir);   // the rename itself survives a crash
        it->disk_off = h.data_off; it->disk_hash = h.data_hash; it->disk_ckpt = ck.bytes; it->ckpt_at = ck.at; it->disk_ckpt_hash = ck.hash;
        it->stage_id = state_id(it->data.main.data(), it->data.main.size());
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
            forget(*it);
            states.erase(it);
            return true;
        }
    }
    it->disk_path = path;
    it->disk_main = it->data.main.size();
    it->disk_drft = it->data.drft.size();
    disk_used += it->disk_bytes();
    common_state_data().swap(it->data.main);
    common_state_data().swap(it->data.drft);
    it->prompt.checkpoints.clear();
    // the shorter files of the same conversation, kept until now
    for (auto jt = states.begin(); jt != states.end();) {
        if (jt != it && jt->on_disk() && jt->prompt.lora.empty() && it->prompt.lora.empty() &&
                jt->prompt.tokens.get_common_prefix(it->prompt.tokens) == jt->prompt.tokens.size()) {
            forget(*jt);
            remove_file(*jt);
            jt = states.erase(jt);
        } else {
            ++jt;
        }
    }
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
    const pc_ckpts ck(prompt.checkpoints);
    const size_t need = size_main + size_drft + ck.bytes;
    if (size_main == 0 || need > disk_limit) return false;
    // already cached (same tokens), or cached prompts this one contains: as alloc()
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);
        if (len == (int) prompt.tokens.size() && len == (int) it->prompt.tokens.size()) return true;   // the same prompt is there
        if (len == (int) it->prompt.tokens.size() && it->prompt.lora.empty()) {
            forget(*it);
            remove_file(*it);
            it = states.erase(it);
        } else ++it;
    }
    while (disk_used + need > disk_limit) {   // room on disk: the oldest files go first
        auto jt = states.begin();
        while (jt != states.end() && !jt->on_disk()) ++jt;
        if (jt == states.end()) return false;
        forget(*jt); remove_file(*jt); states.erase(jt);
    }
    const int64_t t0 = ggml_time_us();
    pc_file_header h; memset(&h, 0, sizeof(h));
    memcpy(h.magic, "LLPCACHE", 8); h.version = 2; h.n_tokens = (uint32_t) toks.size(); h.fingerprint = disk_fp;
    h.main_bytes = size_main; h.drft_bytes = size_drft;
    h.data_off = (sizeof(h) + sizeof(llama_token) * toks.size() + 4095) & ~(uint64_t) 4095;
    char tnm[96]; snprintf(tnm, sizeof(tnm), "pc-direct-%ld-%lld.tmp", (long) getpid(), (long long) t0);
    const std::string tmp = disk_dir + "/" + tnm;
    const int fd = open(tmp.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return false;
    const size_t flen = h.data_off + need;
    bool ok = posix_fallocate(fd, 0, (off_t) flen) == 0;   // a full disk is an error here, not a SIGBUS in the copy
    uint8_t * m = nullptr;
    if (ok) { void * p = mmap(nullptr, flen, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0); ok = p != MAP_FAILED; if (ok) m = (uint8_t *) p; }
    if (ok) {
        const size_t n1 = llama_state_seq_get_data_ext(ctx_tgt, m + h.data_off, size_main, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t n2 = ctx_dft && size_drft ? llama_state_seq_get_data_ext(ctx_dft, m + h.data_off + size_main, size_drft, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
        ok = n1 == size_main && n2 == size_drft;
    }
    const uint64_t stage_id = ok ? state_id(m + h.data_off, size_main) : 0;
    if (ok) {
        uint8_t * q = m + h.data_off + size_main + size_drft;
        for (const auto & p : ck.parts) if (p.second) { memcpy(q, p.first, p.second); q += p.second; }
        h.ckpt_bytes = ck.bytes; h.ckpt_hash = ck.hash;
        h.data_hash = pc_hash2(m + h.data_off, size_main, m + h.data_off + size_main, size_drft);
        h.header_hash = pc_header_hash(h, toks.data());
        memcpy(m, &h, sizeof(h));
        memcpy(m + sizeof(h), toks.data(), sizeof(llama_token) * toks.size());
    }
    if (!ok) {
        SRV_WRN(" - prompt cache: direct write of %d tokens (%.1f MiB) failed\n", (int) toks.size(), need / 1048576.0);
        if (m) munmap(m, flen);
        close(fd);
        unlink(tmp.c_str());
        return false;
    }
    char nm[64]; snprintf(nm, sizeof(nm), "pc-%016llx.bin", (unsigned long long) (h.data_hash ^ h.header_hash));
    const std::string path = disk_dir + "/" + nm;
    // to the device in the background (this waits for I/O), then the name: a file that never gets there is a cache miss
    const std::string dir = disk_dir;
    auto writer = std::make_shared<std::thread>([m, flen, fd, tmp, path, dir] {
        pc_unpin();
        bool done = msync(m, flen, MS_SYNC) == 0;   // the data is on the device before the name points at it
        munmap(m, flen);
        done = fsync(fd) == 0 && done;
        done = close(fd) == 0 && done;
        if (done && rename(tmp.c_str(), path.c_str()) == 0) pc_fsync_dir(dir); else unlink(tmp.c_str());
    });
    states.emplace_back();
    server_prompt_cache_state & e = states.back();
    e.prompt.tokens = prompt.tokens.clone();
    e.prompt.lora   = prompt.lora;
    e.disk_path = path; e.disk_main = size_main; e.disk_drft = size_drft; e.disk_off = h.data_off; e.disk_hash = h.data_hash; e.disk_ckpt = ck.bytes; e.ckpt_at = ck.at; e.disk_ckpt_hash = ck.hash;
    e.stage_id = stage_id; e.writer = std::move(writer);
    disk_used += need;
    SRV_INF(" - prompt cache: %d tokens (%.1f MiB) written straight to SSD, %.2f s before the device is done (%.0f MiB on SSD)\n",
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

        if (it->on_disk() && disk_persist && disk_fp != 0) {
            // the new entry lives in RAM only: the shorter one on the SSD is what a crash leaves of this conversation. It goes when
            // the new entry is written there (evict_oldest)
            ++it;
        } else if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            forget(*it);
            remove_file(*it);
            it = states.erase(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (size() + state_size_new > limit_size) {
            SRV_TRC("%s", " - making room for prompt cache entry: evicting the oldest RAM entry\n");

            // the fork's SSD tier (LLAMA_CACHE_DISK) or upstream's (--cache-disk)
            if (disk) {
                pop_oldest();
            } else if (!evict_oldest()) {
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
        /*.prompt =*/ prompt.clone(),
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
    });

    return &states.back();
}

void server_prompt_cache::save_to_disk(const server_prompt_cache_state & state) {
    if (disk) {
        disk->save(state);
    }
}

void server_prompt_cache::flush_to_disk() {
    for (const auto & state : states) {
        save_to_disk(state);
    }
}

void server_prompt_cache::pop_oldest() {
    save_to_disk(states.front());
    states.pop_front();
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp, float & f_keep_best) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : prompt.get_shareable_prefix(tokens_new, exact);
    const auto usable = [&](const server_prompt_cache_state & e) -> int {
        if (!exact || !e.on_disk()) {
            return e.prompt.get_shareable_prefix(tokens_new, exact);
        }
        const int n = e.prompt.tokens.get_common_prefix(tokens_new); const bool has_new = n < (int) tokens_new.size();
        if ((n == (int) e.prompt.tokens.size() && has_new) || (e.ckpt_at.empty() && e.disk_ckpt > 0)) {
            return n;
        }
        int res = 0; for (const int32_t c : e.ckpt_at) { if (c < n + (has_new ? 1 : 0)) { res = std::max(res, (int) c); } }
        return res;
    };

    f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size();
    float f_sim_best = float(lcp) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
            continue;
        }

        const int lcp_cur = usable(*it);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        if (is_better_match(lcp_cur, f_keep_cur, lcp, f_keep_best)) {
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

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx_slot) const {
    int lcp = 0;
    float f_keep = -1.0f;
    if (find_better(prompt, tokens_new, lora_new, lcp, f_keep) != states.cend()) {
        return true;
    }

    return disk && !lora_should_clear_cache(disk->lora, lora_new) && disk->has_better(tokens_new, lcp, n_ctx_slot, f_keep);
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, int32_t n_ctx_slot) {
    int lcp_best = 0;
    float f_keep_best = -1.0f;
    auto it_found = find_better(prompt, tokens_new, lora_new, lcp_best, f_keep_best);

    if (disk && !lora_should_clear_cache(disk->lora, lora_new)) {
        server_prompt_cache_state state;
        if (disk->load(tokens_new, lcp_best, n_ctx_slot, state, f_keep_best)) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_DISK_LOAD__\n");
            state.prompt.lora = disk->lora;
            lcp_best = state.prompt.tokens.get_common_prefix(tokens_new);
            states.push_back(std::move(state));
            it_found = std::prev(states.cend());
        }
    }

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(it_found, it_found);

    if (it_best != states.end()) {
        const int64_t t_start = ggml_time_us();

        const bool has_draft_state = !it_best->data.drft.empty();
        if (!it_best->on_disk() && has_draft_state != (ctx_dft != nullptr)) {
            SRV_WRN("%s", "cached prompt does not match the draft context, skipping\n");
            forget(*it_best);
            states.erase(it_best);
            return true;
        }

        const bool restored_from_disk = it_best->on_disk();
        if (restored_from_disk) {
            it_best->settle();
            // map the file read-only and restore from the mapping (no second copy in RAM; the page cache can drop it after)
            const int fd = open(it_best->disk_path.c_str(), O_RDONLY);
            const size_t len = it_best->disk_bytes();
            const size_t flen = it_best->disk_off + len;
            void * m = fd >= 0 ? mmap(nullptr, flen, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
            if (fd >= 0) {
                close(fd);
            }
            const bool persistent = it_best->disk_off > 0;
            auto drop = [&](const char * why) {
                // a missing, damaged or unusable file is a cache miss: remove it and let the prompt be processed in full
                SRV_WRN("prompt cache: %s %s, entry dropped\n", why, it_best->disk_path.c_str());
                forget(*it_best);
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
            if (ok && !pc_ckpts::read(base + it_best->disk_main + it_best->disk_drft, it_best->disk_ckpt, it_best->disk_ckpt_hash, it_best->prompt.checkpoints)) {
                SRV_WRN("prompt cache: the checkpoints in %s are damaged, going on without them\n", it_best->disk_path.c_str());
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
                keep.disk_ckpt = it_best->disk_ckpt; keep.disk_ckpt_hash = it_best->disk_ckpt_hash; keep.stage_id = it_best->stage_id; keep.ckpt_at = it_best->ckpt_at;
                utimensat(AT_FDCWD, keep.disk_path.c_str(), nullptr, 0);
                states.push_back(std::move(keep));
            } else {
                forget(*it_best);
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
            forget(*it_best);   // the entry goes, its content is in the slot now
        }

        if (!restored_from_disk) {   // an entry on SSD has restored the draft state above, its buffer here is empty
            const auto & data = it_best->data.drft;

            if (ctx_dft) {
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

            // the fork's SSD tier (LLAMA_CACHE_DISK) or upstream's (--cache-disk)
            if (disk) {
                pop_oldest();
            } else if (!evict_oldest()) {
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

            // the fork's SSD tier (LLAMA_CACHE_DISK) or upstream's (--cache-disk)
            if (disk) {
                pop_oldest();
            } else if (!evict_oldest()) {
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

    // a new request would take the cells that a paused request needs to resume, so it waits
    for (const auto & slot : slots) {
        if (slot.is_paused) {
            return {};
        }
    }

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
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, lora, ret->n_ctx);

    return { ret->id, update_cache };
}

int32_t server_prompt::get_shareable_prefix(const server_tokens & input, bool exact) const {
    const int32_t n = tokens.get_common_prefix(input);
    const bool has_new_tokens = n < (int32_t) input.size();
    if (!exact || n == 0 || (n == n_tokens() && has_new_tokens)) {
        return n;
    }

    // the live state is past the split, only a checkpoint can be shared
    return get_reuse(n, has_new_tokens, 0, INT32_MAX).n_past;
}

server_slot_donor server_slot_sched::select_donor(const std::vector<server_slot_info> & slots, const server_task & task, int id_slot, int32_t n_have) const {
    server_slot_donor ret;

    int32_t n_done_best = 0;

    for (const auto & slot : slots) {
        if (!slot.can_donate || !slot.is_processing || slot.task == nullptr || slot.id == id_slot) {
            continue;
        }

        // what the slot has now, and what it has once its prompt is processed
        const int32_t n_done = slot.prompt->get_shareable_prefix(task.tokens, donor_exact);
        int32_t       n_cur  = slot.task->tokens.get_common_prefix(task.tokens);

        if (donor_exact) {
            // the task needs at least 1 token of its own to evaluate [TAG_PROMPT_LOGITS]
            if (n_cur > 0 && n_cur == (int32_t) task.tokens.size()) {
                n_cur--;

                // the split would be inside a media chunk
                if (task.tokens[n_cur] == LLAMA_TOKEN_NULL) {
                    n_cur = 0;
                }
            }

            // the slot is already past the shared tokens
            if (slot.n_task_done > n_cur) {
                n_cur = 0;
            }
        }

        n_cur = std::max(n_cur, n_done);

        SLT_TRC(slot, " - checking donor, n_tokens = %d, n_done = %d, n_have = %d\n", n_cur, n_done, n_have);

        if (n_cur < n_have + n_donor_min) {
            continue;
        }

        // the longest prefix wins, then the slot that is the furthest along
        if (n_cur > ret.n_tokens || (n_cur == ret.n_tokens && n_done > n_done_best)) {
            ret         = { slot.id, n_cur };
            n_done_best = n_done;
        }
    }

    return ret;
}

// can the request of this slot be paused and recomputed later?
static bool can_preempt(const server_slot_info & slot) {
    // an idle slot holds no request, and only plain completions are replayed: the other task types are stateless (embedding, rerank) or run their own decode loop (TTS, realtime)
    if (!slot.is_processing || !slot.task || slot.task->type != SERVER_TASK_TYPE_COMPLETION) {
        return false;
    }

    // parallel completions (several outputs from one prompt): the children wait for the shared prefix of the parent and share its cells, pausing either side could break that hand-over
    // requests that only reuse a cached prefix are fine
    if (slot.task->is_parent() || slot.task->is_child() || slot.task->n_tokens_shared > 0) {
        return false;
    }

    // the tokens before the invocation of an aLoRA are processed without the adapter, the recompute does not
    if (slot.is_alora) {
        return false;
    }

    if (slot.is_paused) {
        // only when the recompute is under way, otherwise it holds no cells
        if (slot.prompt->n_tokens() == 0) {
            return false;
        }
    } else if (!slot.is_running) {
        return false;
    }

    return slot.is_text_only;
}

// is the request of this slot running and able to release cells when it ends?
static bool can_release_cells(const server_slot_info & slot) {
    if (!slot.is_processing || slot.audio_wait) {
        return false;
    }

    // they drive their own decode loop and may stay open, nothing is gained by waiting for them
    if (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
        return false;
    }

    // paused requests that are not recomputing yet do not run
    return !slot.is_paused || slot.prompt->n_tokens() > 0;
}

int server_slot_sched::select_preempt_victim(const std::vector<server_slot_info> & slots, int id_failed, const std::vector<int32_t> & n_undecoded) const {
    GGML_ASSERT(slots.size() == n_undecoded.size());

    const server_slot_info * victim = nullptr;
    int32_t n_cached_victim = 0;
    int n_candidates = 0;

    for (size_t i = 0; i < slots.size(); i++) {
        const auto & slot = slots[i];

        if (!can_preempt(slot)) {
            continue;
        }

        // tokens of this slot with cells in the cache
        const int32_t n_cached = slot.prompt->n_tokens() - n_undecoded[i];
        GGML_ASSERT(n_cached >= 0);

        // a request with nothing in the cache frees nothing
        if (n_cached == 0) {
            continue;
        }

        n_candidates++;

        // pause the newest request
        if (!victim || slot.task->id > victim->task->id) {
            victim = &slot;
            n_cached_victim = n_cached;
        }
    }

    if (!victim) {
        return -1;
    }

    // the request that cannot get a cell is the only one that can be paused, it waits for the others that cannot be paused, unless they do not exist: then it does not fit on its own
    if (n_candidates == 1 && victim->id == id_failed) {
        const bool has_others = std::any_of(slots.begin(), slots.end(), [&](const server_slot_info & slot) {
            return slot.id != victim->id && can_release_cells(slot);
        });

        if (!has_others) {
            return -1;
        }
    }

    SLT_WRN(*victim, "KV cache is full, pausing the request to recompute it later, n_tokens = %d, n_slots_busy = %d\n", n_cached_victim, n_candidates);

    return victim->id;
}

bool server_slot_sched::can_resume(const std::vector<server_slot_info> & slots, int id_slot, uint64_t n_release, int32_t n_ctx) const {
    const server_slot_info * slot = nullptr;
    for (const auto & other : slots) {
        if (other.id == id_slot) {
            slot = &other;
            break;
        }
    }

    GGML_ASSERT(slot);

    if (slot->prompt->n_tokens() > 0) {
        return true; // recompute under way
    }

    // tokens held by the running requests, each one also needs a cell for its next token
    // a request that recomputes is going to hold all of its tokens again
    int64_t n_others = 0;

    for (const auto & other : slots) {
        if (other.id != slot->id && can_release_cells(other)) {
            n_others += (other.is_paused ? other.n_preempt_tokens : other.prompt->n_tokens()) + 1;
        }
    }

    if (n_others == 0) {
        return true;
    }

    // the recompute would fill the cache and pause a request again, which wastes the work
    return slot->preempt_epoch != n_release &&
           n_others + (int64_t) slot->n_preempt_tokens + 1 <= (int64_t) n_ctx;
}
