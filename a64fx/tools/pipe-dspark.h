#pragma once
// A DSpark / DFlash block drafter on the last stage of a pipeline (server-pipe.cpp). Its context is made of the inputs of the target's
// layers named in the file (dflash.target_layers), row by row; from the newest token it drafts a block of the tokens after it.
// PIPE_DSPARK=file. Include after pipe-ring.h
// A file without dflash.target_layers is the target's own MTP head: its row p is (token p, the target's hidden state at p - 1) and drafts the token at p + 1; for the
// ones after that it goes on from its own hidden state. As many as are in flight (stages - 1); a right draft adds one at the end in one pass (p084: drafting all anew with every result cost 2.2 ms each).
// PIPE_SPEC_W: drafts in flight behind the newest token (default 5; stages - 1 at most pays). A DFlash-2 drafter (tokens from its selector's lattice, the first row
// of a block is the newest token) drafts PIPE_SPEC_B tokens (default 7), of which W are in flight; the others follow as results come in. PIPE_DSPARK_KEEP: a new
// block once no more than that many are left (default: 3, DFlash-2: W - 1)
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include "gguf.h"
#include "llama.h"
#include "../../src/llama-ext.h"   // llama_set_embeddings_layer_inp_attn

// what the drafter knows of one user (sequence): the newest block, the rows that wait, the head's own rows. select() brings a user's in
struct pipe_user {
    int until = -1, of = -1; std::vector<llama_token> last;   // the newest block: tokens at positions until - size + 1 .. until of sequence of
    std::vector<float> wait; int w_seq = -1, w_pos = 0, w_n = 0;   // context rows wait here until a draft needs them (or w_max have come): a pass of the drafter for every checked token would hold up the last stage
    // MTP head: tokens of the waiting rows; the target's newest hidden states by position; the row of the last draft's first token, which stays if that token comes
    std::vector<llama_token> w_tok; std::vector<float> hist; std::vector<int> h_pos, deep; std::vector<float> own; int h_seq = -1, k_seq = -1, k_pos = -1; llama_token k_tok = -1;
    bool alive = false; llama_token expect = -1;   // the batch belongs to tokens that agree with the greedy ones here
};

struct pipe_dspark : pipe_user {
    llama_model * model = nullptr; llama_context * ctx = nullptr; llama_batch_ext * b = nullptr;
    std::vector<int32_t> layers; std::vector<float> feat; int n_embd = 0, n_vocab = 0, n_rows = 0, width = 5; llama_token mask = 0;
    int keep = 3, top_k = 0, n_embd_d = 0, w_max = 64, cur = -1; std::map<int, pipe_user> users;
    float pmin = 0; double t_ctx = 0, t_draft = 0; size_t n_draft = 0;

    static const char * path() { const char * p = getenv("PIPE_DSPARK"); return p && *p ? p : nullptr; }
    static int & block_default() { static int n = 5; return n; }   // DFlash-2: stages - 1 (p066, Muse: 1 / 2 / 3 on 2 / 3 / 4 nodes; one more costs 10 - 14%)
    // PIPE_SPEC_USERS: drafts while at most so many users generate; default stages - 1, with more of them every stage has work
    static int  users_max() { const char * h = getenv("PIPE_HOSTS"); return getenv("PIPE_SPEC_USERS") ? std::max(1, atoi(getenv("PIPE_SPEC_USERS"))) : h ? std::max(1, (int) std::count(h, h + strlen(h), ',')) : 1; }
    static int  block() { return getenv("PIPE_SPEC_W") ? std::max(1, atoi(getenv("PIPE_SPEC_W"))) : block_default(); }
    bool mtp = false; static constexpr int H = 64;
    void select(int seq) {
        if (seq == cur) return;
        if (cur >= 0) std::swap((pipe_user &) *this, users[cur]);
        cur = seq; pipe_user & u = users[seq]; std::swap((pipe_user &) *this, u); u = {};
        if (mtp && hist.empty()) { hist.assign((size_t) H * n_embd, 0.0f); h_pos.assign(H, -1); }
    }
    long n_ctx = 0, seen[16] = {}, right[16] = {};   // passes for context rows; drafts checked and right by their place in the block

    // every stage, before the model is loaded: the target layers in front of the last stage travel there in the pipe rows, and the
    // memories can take back a block. false: the file cannot be read
    static bool prepare(int l0_last, bool last) {
        gguf_init_params ip = { true, nullptr }; gguf_context * g = gguf_init_from_file(path(), ip); if (!g) return false;
        const int64_t k = gguf_find_key(g, "dflash.target_layers"); std::string s;
        if (k >= 0) { const int32_t * d = (const int32_t *) gguf_get_arr_data(g, k); for (size_t i = 0; i < gguf_get_arr_n(g, k); i++) if (d[i] < l0_last) s += (s.empty() ? "" : ",") + std::to_string(d[i]); }
        bool sel = false; for (int64_t i = 0; i < gguf_get_n_kv(g); i++) sel = sel || strstr(gguf_get_key(g, i), ".selector_top_k");
        if ((sel || k < 0) && getenv("PIPE_HOSTS")) block_default() = std::max(1, (int) std::count(getenv("PIPE_HOSTS"), getenv("PIPE_HOSTS") + strlen(getenv("PIPE_HOSTS")), ','));
        if (k < 0) block_default() = block_default() > 2 ? 2 : 1;   // MTP head (p085, Mistral: 1 / 2 / 3 in flight 61.5 / 63.5 / 59.5 tok/s on 4 nodes, 60.9 / 59.0 / 50.4 on 3)
        gguf_free(g);
        if (!s.empty()) setenv("LLAMA_PIPE_FEATS", s.c_str(), 1);
        setenv("LLAMA_N_RS_SEQ", std::to_string(block() + 2).c_str(), 1);
        setenv("LLAMA_RS_HIST",  std::to_string(block() + 2).c_str(), 0);   // models with recurrent layers keep whole states instead, so many for each sequence
        if (!getenv("LLAMA_GRAPH_CACHE")) setenv("LLAMA_GRAPH_CACHE", std::to_string(std::max(1, users_max()) * (block() + 3) + 8).c_str(), 1);   // a graph for each cell of each user
        if (last) setenv("LLAMA_WARM_TOKEN_EMBD", "1", 0);   // the drafter reads the target's token embeddings
        return true;
    }
    bool open_mtp(llama_context * tgt, int n_threads) {
        llama_model_params p = llama_model_default_params(); p.load_mtp = true; model = llama_model_load_from_file(path(), p); if (!model) return false;
        const llama_model * m = llama_get_model(tgt); n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(m)); n_embd = llama_model_n_embd_nextn(m); width = block(); keep = block() - 1; w_max = 1024;
        if (getenv("PIPE_DSPARK_KEEP")) keep = atoi(getenv("PIPE_DSPARK_KEEP"));
        pmin = getenv("PIPE_DSPARK_PMIN") ? (float) atof(getenv("PIPE_DSPARK_PMIN")) : 0.0f;
        llama_context_params c = llama_context_default_params(); c.n_ctx = llama_n_ctx(tgt); c.n_seq_max = llama_n_seq_max(tgt); c.n_batch = c.n_ubatch = w_max;
        c.n_threads = c.n_threads_batch = n_threads; c.ctx_other = tgt; c.kv_unified = true; c.ctx_type = LLAMA_CONTEXT_TYPE_MTP; c.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        ctx = llama_init_from_model(model, c); if (!ctx) return false;
        llama_set_embeddings_nextn(tgt, true, false); llama_set_embeddings_nextn(ctx, true, false);
        b = llama_batch_ext_init(ctx); mtp = true; return true;
    }
    static bool is_mtp() {
        gguf_init_params ip = { true, nullptr }; gguf_context * g = gguf_init_from_file(path(), ip); if (!g) return false;
        const bool z = gguf_find_key(g, "dflash.target_layers") < 0; gguf_free(g); return z;
    }
    bool open(llama_context * tgt, int n_threads) {
        if (is_mtp()) return open_mtp(tgt, n_threads);
        model = llama_model_load_from_file(path(), llama_model_default_params()); if (!model) return false;
        const int32_t * ids = llama_model_target_layer_ids(model); layers.assign(ids, ids + llama_model_target_layer_ids_n(model));
        for (int32_t id : layers) llama_set_embeddings_layer_inp(tgt, (uint32_t) id, true);
        const llama_vocab * v = llama_model_get_vocab(llama_get_model(tgt)); n_vocab = llama_vocab_n_tokens(v); n_embd = llama_model_n_embd(llama_get_model(tgt));
        n_rows = std::max(1, llama_model_n_swa(model)); mask = std::max(0, llama_vocab_mask(llama_model_get_vocab(model))); width = block();
        top_k = llama_model_dflash_selector_top_k(model); n_embd_d = llama_model_n_embd(model); char buf[32] = {};
        if (top_k > 0) { width = getenv("PIPE_SPEC_B") ? std::max(1, atoi(getenv("PIPE_SPEC_B"))) : 7; keep = block() - 1; if (llama_model_meta_val_str(model, "dflash.block_size", buf, sizeof buf) >= 0) width = std::min(width, atoi(buf) - 1); }
        const bool causal = llama_model_meta_val_str(model, "dflash.attention.causal", buf, sizeof buf) >= 0 && !strcmp(buf, "true");
        if (llama_model_meta_val_str(model, "dflash.target_feature_tap", buf, sizeof buf) >= 0 && strcmp(buf, "layer_input") && !(!strcmp(buf, "attn_input") && llama_set_embeddings_layer_inp_attn(tgt, true))) { fprintf(stderr, "PIPE_DSPARK: drafters that read %s are not supported\n", buf); return false; }
        // a layer without a window reads the whole context ("dflash.full_context" is written by a64fx/tools/st-dflash.cpp)
        if (llama_model_meta_val_str(model, "dflash.full_context", buf, sizeof buf) >= 0 && !strcmp(buf, "true")) n_rows = 1 << 30;
        if (getenv("PIPE_DSPARK_KEEP")) keep = atoi(getenv("PIPE_DSPARK_KEEP"));
        pmin = getenv("PIPE_DSPARK_PMIN") ? (float) atof(getenv("PIPE_DSPARK_PMIN")) : 0.0f;
        llama_context_params c = llama_context_default_params(); c.n_ctx = llama_n_ctx(tgt); c.n_seq_max = llama_n_seq_max(tgt); c.n_batch = c.n_ubatch = w_max = n_rows == 1 << 30 ? 1024 : std::max(n_rows, 64);
        c.n_threads = c.n_threads_batch = n_threads; c.ctx_other = tgt; c.kv_unified = true;
        ctx = llama_init_from_model(model, c); if (!ctx) return false;
        llama_set_embeddings_nextn(ctx, true, top_k == 0); llama_set_causal_attn(ctx, causal); b = llama_batch_ext_init(ctx); return true;
    }
    llama_memory_t mem() { return llama_get_memory(ctx); }
    // no new block while more than PIPE_DSPARK_KEEP (3) drafts of the newest one are unchecked and the token at pos agrees with it: a block is
    // 11 ms of the last stage (p057: 47.7 tok/s with 3, 40.7 after every token, 46.4 with 1)
    bool wanted(int seq, llama_token x, int pos) { select(seq); const int at = pos - (until - (int) last.size() + 1); return !(seq == of && at >= 0 && at < (int) last.size() && last[at] == x && until - pos > keep); }
    // what is left of the newest block behind x at pos, if that agrees with it
    std::vector<llama_token> rest(int seq, llama_token x, int pos) {
        select(seq);
        const int at = pos - (until - (int) last.size() + 1);
        return seq == of && at >= 0 && at < (int) last.size() && last[at] == x ? std::vector<llama_token>(last.begin() + at + 1, last.end()) : std::vector<llama_token>();
    }
    void fresh() { k_seq = -1; std::fill(h_pos.begin(), h_pos.end(), -1); }
    void forget(int seq) { select(seq); if (w_seq == seq) w_n = 0; if (h_seq == seq || k_seq == seq) fresh(); llama_memory_seq_rm(mem(), seq, -1, -1); }
    void clear() { users.clear(); cur = -1; (pipe_user &) *this = {}; llama_memory_clear(mem(), false); }
    void taken_back(int seq, int p0) { select(seq); if (seq == of && p0 <= until) of = -1; }   // stage 0 has no drafts from there on any more
    void remove(int seq, int p0, int p1) {
        select(seq);
        if (k_seq == seq && p0 <= k_pos && (p1 < 0 || p1 > k_pos)) k_seq = -1;   // its row goes below
        if (w_n && w_seq == seq && (p1 < 0 || p1 > w_pos)) {   // rows that still wait
            if (p1 >= 0 && p1 < w_pos + w_n) flush(); else w_n = std::min(w_n, std::max(0, p0 - w_pos));
        }
        if (!llama_memory_seq_rm(mem(), seq, p0, p1)) forget(seq);
    }

    // one pass of the head over the waiting rows; out: logits and hidden state of the last one
    bool mtp_pass(bool out) {
        if (llama_memory_seq_pos_max(mem(), w_seq) != w_pos - 1) { llama_memory_seq_rm(mem(), w_seq, -1, -1); }   // a gap: what is before it is not used
        llama_batch_ext_clear(b); const int n = w_n; w_n = 0;
        for (int i = 0; i < n; i++) {
            const int idx = llama_batch_ext_add_token(b, w_seq, w_tok[i]); const llama_pos p = w_pos + i; llama_batch_ext_set_pos(b, idx, &p);
            llama_batch_ext_set_embd_state(b, idx, { wait.data() + (size_t) i * n_embd, 1, (size_t) n_embd }); if (out && i == n - 1) llama_batch_ext_set_output_logits(b, idx, true);
        }
        return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0;
    }
    void mtp_row(int seq, int pos, llama_token t, const float * h) {
        if (w_n && (w_seq != seq || w_pos + w_n != pos || w_n == w_max)) { if (!mtp_pass(false)) w_n = 0; n_ctx++; }
        if (!w_n) { w_seq = seq; w_pos = pos; }
        wait.resize((size_t) w_max * n_embd); w_tok.resize(w_max); w_tok[w_n] = t;
        if (h) memcpy(wait.data() + (size_t) w_n * n_embd, h, sizeof(float) * n_embd); else std::fill_n(wait.data() + (size_t) w_n * n_embd, n_embd, 0.0f);
        w_n++;
    }
    const float * hidden(int seq, int pos) const { return pos >= 0 && h_seq == seq && h_pos[pos % H] == pos ? hist.data() + (size_t) (pos % H) * n_embd : nullptr; }
    void add_mtp(llama_context * tgt, int n, const int32_t * seq, const int32_t * pos, const int32_t * tok) {
        const double t0 = now_ms();
        for (int i = 0; i < n; i++) {
            const int q = seq[i], p = pos[i]; select(q);
            if (k_seq == q && k_pos == p && k_tok == tok[i] && !w_n) k_seq = -1;   // its row is there since the draft
            else { if (k_seq == q && k_pos >= p) { llama_memory_seq_rm(mem(), q, p, -1); k_seq = -1; } mtp_row(q, p, tok[i], hidden(q, p - 1)); }
            if (h_seq != q) { std::fill(h_pos.begin(), h_pos.end(), -1); h_seq = q; }
            memcpy(hist.data() + (size_t) (p % H) * n_embd, llama_get_embeddings_nextn_ith(tgt, i), sizeof(float) * n_embd); h_pos[p % H] = p;
        }
        t_ctx += now_ms() - t0;
    }
    void for_tests(std::vector<llama_token> & z, int pos) const {
        // for tests: PIPE_DSPARK_TEST=FILE of "position token" lines, drafts from there with every 5th one wrong
        static const std::vector<std::pair<int, int>> told = [] { std::vector<std::pair<int, int>> v; if (const char * t = getenv("PIPE_DSPARK_TEST")) if (FILE * h = fopen(t, "r")) { int p, k; while (fscanf(h, "%d %d", &p, &k) == 2) v.push_back({ p, k }); fclose(h); } return v; }();
        if (!told.empty()) { z.clear(); for (int i = 1; i <= width; i++) for (const auto & k : told) if (k.first == pos + i) z.push_back(k.first % 5 ? k.second : (k.second + 1) % n_vocab); }
    }
    // sends(z): the tokens behind x so far, after every new one (a wrong draft has emptied the pipeline: the first one should not wait for the others)
    template <class F> void draft_mtp(int seq, llama_token x, int pos, F && sends) {
        select(seq); const double t0 = now_ms(); const float * h = hidden(seq, pos - 1); if (!h) return;
        const int at = pos - (until - (int) last.size() + 1); const bool on = seq == of && at >= 0 && at < (int) last.size() && last[at] == x; const size_t E = n_embd;
        if (on) { last.erase(last.begin(), last.begin() + at + 1); deep.erase(deep.begin(), deep.begin() + at + 1); own.erase(own.begin(), own.begin() + (size_t) (at + 1) * E); }   // what is in flight behind x stays
        else { last.clear(); deep.clear(); own.clear(); }
        mtp_row(seq, pos, x, h); const int first = w_n; for (size_t k = 0; k < last.size(); k++) mtp_row(seq, pos + 1 + (int) k, last[k], own.data() + k * E);
        while ((int) last.size() < width) {
            const int n = w_n; if (!mtp_pass(true)) break;
            const float * l = llama_get_logits_ith(ctx, n - 1); const llama_token t = argmax(l, n_vocab);
            if (pmin > 0) { float s2 = -1e30f; for (int k = 0; k < n_vocab; k++) if (k != t) s2 = std::max(s2, l[k]); if (1.0f / (1.0f + std::exp(s2 - l[t])) < pmin) break; }   // against the second best only
            std::vector<llama_token> z = { t }; for_tests(z, pos + (int) last.size()); if (z.empty()) break;
            // the hidden states of all rows from x on: what the tokens behind them go on from
            const size_t k0 = n > 1 || last.empty() ? 0 : last.size(); const int r0 = k0 ? 0 : first - 1; own.resize((last.size() + 1) * E);
            for (size_t k = k0; k <= last.size(); k++) memcpy(own.data() + k * E, llama_get_embeddings_nextn_ith(ctx, r0 + (int) (k - k0)), sizeof(float) * E);
            last.push_back(z[0]); deep.push_back((int) last.size() - 1); sends(last);
            if ((int) last.size() < width) mtp_row(seq, pos + (int) last.size(), z[0], own.data() + (last.size() - 1) * E);
        }
        w_n = 0; llama_memory_seq_rm(mem(), seq, pos + 1, -1); k_seq = seq; k_pos = pos; k_tok = x;
        if (getenv("PIPE_DSPARK_LOG")) { fprintf(stderr, "DRAFT %d %d:", pos, x); for (llama_token t : last) fprintf(stderr, " %d", t); fprintf(stderr, "\n"); }
        of = seq; until = pos + (int) last.size(); t_draft += now_ms() - t0; n_draft++;
    }
    // rows of the batch that tgt has just decoded; of a long run of one sequence only what its window holds
    void add(llama_context * tgt, int n, const int32_t * seq, const int32_t * pos, const int32_t * tok) {
        if (mtp) return add_mtp(tgt, n, seq, pos, tok);
        const double t0 = now_ms(); const size_t w = layers.size() * n_embd;
        std::vector<const float *> f; for (int32_t id : layers) f.push_back(llama_get_embeddings_layer_inp(tgt, (uint32_t) id));
        for (int i0 = 0, i1; i0 < n; i0 = i1) {
            for (i1 = i0 + 1; i1 < n && seq[i1] == seq[i0] && pos[i1] == pos[i1 - 1] + 1 && i1 - i0 < std::max(w_max, n_rows == 1 << 30 ? 0 : n); i1++) {}
            const int a = std::max(i0, i1 - n_rows); select(seq[i0]);
            if (w_n && w_seq != seq[a]) flush();
            if (w_n && w_pos + w_n != pos[a]) forget(seq[a]);   // rows left out: start again
            if (w_n + i1 - a > w_max) flush();
            if (!w_n) { w_seq = seq[a]; w_pos = pos[a]; }
            wait.resize((size_t) (w_n + i1 - a) * w);
            for (int i = a; i < i1; i++, w_n++) for (size_t k = 0; k < f.size(); k++) memcpy(wait.data() + (size_t) w_n * w + k * n_embd, f[k] + (size_t) i * n_embd, sizeof(float) * n_embd);
        }
        t_ctx += now_ms() - t0;
    }
    void flush() {
        if (!w_n) return;
        if (mtp) { mtp_pass(false); n_ctx++; return; }
        const double t0 = now_ms(); const size_t w = layers.size() * n_embd; const int n = w_n; w_n = 0;
        if (llama_memory_seq_pos_max(mem(), w_seq) != w_pos - 1) forget(w_seq);
        llama_batch_ext_clear(b);
        for (int i = 0; i < n; i++) { const int idx = llama_batch_ext_add_embd(b, w_seq, { wait.data() + (size_t) i * w, 1, w }); const llama_pos p = w_pos + i; llama_batch_ext_set_pos(b, idx, &p); }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) forget(w_seq);   // no drafts from this, nothing worse
        n_ctx++; t_ctx += now_ms() - t0;
    }
    // x is the token at pos: was it drafted there?
    void judge(int seq, llama_token x, int pos) { select(seq); const int at = pos - (until - (int) last.size() + 1); if (seq == of && at >= 0 && at < (int) last.size() && at < 16) { const int d = mtp ? deep[at] : at; seen[d]++; if (last[at] == x) right[d]++; else of = -1; } }
    void stats(double t_stage, long n_stage) const {
        fprintf(stderr, "DRAFTER: %zu blocks, %.2f ms each; %ld passes for context rows, %.2f ms each; the stage's own passes %ld, %.2f ms each; right by place:", n_draft, t_draft / std::max<size_t>(1, n_draft), n_ctx, t_ctx / std::max(1L, n_ctx), n_stage, t_stage / std::max(1L, n_stage));
        for (int i = 0; i < 16 && seen[i]; i++) fprintf(stderr, " %ld/%ld", right[i], seen[i]);
        fprintf(stderr, "\n");
    }
    // x stands at pos, right behind the rows of its sequence
    std::vector<llama_token> draft(int seq, llama_token x, int pos) {
        select(seq); flush(); const double t0 = now_ms(); std::vector<llama_token> z; if (llama_memory_seq_pos_max(mem(), seq) != pos - 1) return z;
        llama_batch_ext_clear(b); const bool lat = top_k > 0; const int n_row = lat ? width + 1 : width;
        for (int i = 0; i < n_row; i++) { const int idx = llama_batch_ext_add_token(b, seq, i ? mask : x); const llama_pos p = pos + i; llama_batch_ext_set_pos(b, idx, &p); llama_batch_ext_set_output_logits(b, idx, !lat); }
        const bool ok = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0;
        if (ok && lat) {   // the best path, greedily, as common_speculative_impl_draft_dflash2
            const float * l = llama_get_embeddings_nextn(ctx); int pre = 0;
            for (int i = 1; l && i < n_row; i++) {
                const float * r = l + (size_t) i * n_embd_d, * sc = r + top_k + (size_t) pre * top_k; pre = (int) (std::max_element(sc, sc + top_k) - sc);
                if (pmin > 0) { float s = 0; for (int k = 0; k < top_k; k++) s += std::exp(sc[k] - sc[pre]); if (1.0f / s < pmin) break; }
                z.push_back((llama_token) r[pre]);
            }
        } else if (ok)
            for (int i = 0; i < width; i++) { if (pmin > 0 && llama_get_embeddings_nextn_ith(ctx, i)[0] < pmin) break; z.push_back(argmax(llama_get_logits_ith(ctx, i), n_vocab)); }
        static const bool say = getenv("PIPE_DSPARK_LOG") != nullptr;
        if (say) { fprintf(stderr, "DRAFT %d %d:", pos, x); for (llama_token t : z) fprintf(stderr, " %d", t); fprintf(stderr, "\n"); }
        for_tests(z, pos);
        last = z; of = seq; until = pos + (int) z.size();
        remove(seq, pos, -1); t_draft += now_ms() - t0; n_draft++; return z;
    }
    void close() { if (b) llama_batch_ext_free(b); if (ctx) llama_free(ctx); if (model) llama_model_free(model); b = nullptr; ctx = nullptr; model = nullptr; }
};
