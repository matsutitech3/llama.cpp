#pragma once

#include "server-common.h"
#include "server-task.h"

#include <functional>
#include <thread>
#include <list>
#include <memory>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    void clear() {
        tokens.clear();
        checkpoints.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;
};

struct server_prompt_data {
    common_state_data main;
    common_state_data drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    // a64fx fork, SSD tier (LLAMA_CACHE_DISK): an entry evicted from RAM is written to a file and kept here by its tokens;
    // its data vectors are empty while it is on disk and the file is mapped and restored when the entry is used
    std::string disk_path;
    size_t      disk_main = 0;   // bytes of the main state in the file
    size_t      disk_drft = 0;   // bytes of the draft state that follow it
    size_t      disk_off  = 0;   // offset of the main state in the file (0: legacy file without a header)
    uint64_t    disk_hash = 0;   // hash of the main + draft bytes (persistent files)
    size_t      disk_ckpt = 0;   // bytes of the checkpoints that follow the draft state
    uint64_t    disk_ckpt_hash = 0;
    uint64_t    stage_id  = 0;   // pipeline: the id of the other stages' part of a file
    std::shared_ptr<std::thread> writer;   // the file is still on its way to the device: settle() before it is used or removed

    size_t disk_bytes() const { return disk_main + disk_drft + disk_ckpt; }
    void settle() { if (writer && writer->joinable()) writer->join(); writer.reset(); }

    size_t size() const {   // bytes held in RAM
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }

    bool on_disk() const { return !disk_path.empty(); }
};

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens);
    ~server_prompt_cache();

    // SSD tier: directory (empty = off) and its byte limit
    std::string disk_dir;
    size_t      disk_limit = 0;
    size_t      disk_used  = 0;
    uint64_t    disk_seq   = 0;

    // move the oldest RAM-resident entry to disk (or drop it when there is no disk tier); false if none is resident
    bool evict_oldest();

    // persistent SSD tier (LLAMA_CACHE_DISK_PERSIST, default on with LLAMA_CACHE_DISK): files are written atomically
    // (tmp + fsync + rename + directory fsync) with a header (model/config fingerprint, tokens, sizes, data hash), found again
    // at the next launch by disk_open, checked against the hash before they are restored, and kept after a restore
    bool        disk_persist = false;
    uint64_t    disk_fp      = 0;
    int         disk_lock_fd = -1;
    void disk_open(const llama_model * model, ggml_type type_k, ggml_type type_v, bool kv_unified, bool has_draft, const std::string & tag = "");

    std::list<server_prompt_cache_state> states;

    // pipeline: called with the id of an entry that is dropped, so that the other stages drop their part
    std::function<void(uint64_t)> on_drop;
    void forget(const server_prompt_cache_state & st);
    void remove_file(server_prompt_cache_state & st);   // the entry's file, if it has one, and its bytes
    static uint64_t (*id_of)(const uint8_t * data, size_t size);   // reads that id from the end of a state; null: no pipeline
    static uint64_t state_id(const uint8_t * data, size_t size);
    static uint64_t pipe_id(const server_prompt_cache_state & st);
    std::vector<uint64_t> pipe_ids() const;
    void keep_ids(const std::vector<uint64_t> & ids);

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    size_t size() const;

    size_t n_tokens() const;

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    // a64fx fork: a state larger than the RAM limit goes straight to a persistent SSD file (written through a shared mapping of
    // the file, so no heap copy of it exists), instead of being skipped. Returns false where that is not possible (no
    // persistent SSD tier, media or LoRA prompt, too big for the SSD limit, I/O error); the caller then skips it as before
    bool save_direct(const server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot,
                     size_t state_size_main, size_t state_size_drft);
    bool direct_always = false;   // pipeline: every entry goes to its file at once, as on the other stages, so it survives a kill
    bool direct_wanted(size_t state_size) const { return limit_size > 0 && (direct_always || state_size > limit_size) && disk_persist && disk_fp != 0 && !disk_dir.empty(); }

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const;

    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const;

    // restore the result of find_better into the slot `id_slot`
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot);

    void update();
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // only for logging

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;
};
