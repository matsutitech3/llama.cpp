// pipe-node: one pipeline stage per process, stages on different nodes, the residual stream between them over TCP
// (PIPELINE-PLAN.md, P2). Stage s runs the main layers [cut[s-1], cut[s]) in a context whose memory holds those layers only.
// Stage 0 drives: it sends the prompt in n_batch chunks (each goes on as soon as it is done, so the stages overlap in
// prefill), then decodes greedily; the last stage makes the logits and sends the chosen token back to stage 0 (a ring).
//
//   pipe-node MODEL CUTS [n_prompt=2048] [n_gen=32] [threads=48] [n_batch=1024] [prompt.txt]
//   env: PIPE_STAGE (default SLURM_PROCID), PIPE_HOSTS=h0,h1,... (one per stage), PIPE_PORT (default 29400)
//   CUTS "-" (or no PIPE_HOSTS): the whole model in one process, the reference
// Output (last stage, or the single process): one line per generated token "TOK step id hash" (hash: FNV-1a of the logits'
// bits), so a pipelined run and the reference can be compared line by line, then timings.
#include "pipe-ring.h"

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s MODEL CUTS [n_prompt] [n_gen] [threads] [n_batch] [prompt.txt]\n", argv[0]); return 1; }
    std::vector<int> cuts;
    if (strcmp(argv[2], "-") != 0) { std::stringstream ss(argv[2]); std::string t; while (std::getline(ss, t, ',')) if (!t.empty()) cuts.push_back(atoi(t.c_str())); }
    const int n_prompt = argc > 3 ? atoi(argv[3]) : 2048;
    const int n_gen    = argc > 4 ? atoi(argv[4]) : 32;
    const int threads  = argc > 5 ? atoi(argv[5]) : 48;
    const int n_batch  = argc > 6 ? atoi(argv[6]) : 1024;
    const char * ppath = argc > 7 ? argv[7] : nullptr;

    std::vector<std::string> hosts;
    if (const char * h = getenv("PIPE_HOSTS")) { std::stringstream ss(h); std::string t; while (std::getline(ss, t, ',')) if (!t.empty()) hosts.push_back(t); }
    const int S = cuts.empty() || hosts.empty() ? 1 : (int) cuts.size() + 1;
    if (S > 1 && (int) hosts.size() != S) { fprintf(stderr, "PIPE_HOSTS has %zu hosts for %d stages\n", hosts.size(), S); return 1; }
    const int s = S == 1 ? 0 : atoi(getenv("PIPE_STAGE") ? getenv("PIPE_STAGE") : (getenv("SLURM_PROCID") ? getenv("SLURM_PROCID") : "0"));
    const int port = getenv("PIPE_PORT") ? atoi(getenv("PIPE_PORT")) : 29400;
    const bool first = s == 0, last = s == S - 1;

    // groups of sequences alternate on a stage: keep a graph for each (p020: a rebuild costs 4.5 ms per 4-token call on 40 layers)
    setenv("LLAMA_GRAPH_CACHE", "8", 0);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    pipe_weights pw;   // only this stage's layers (PIPE_WEIGHTS=0: load everything)
    if (S > 1) pw.apply(mp, s == 0 ? 0 : cuts[s - 1], last ? -1 : cuts[s]);
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_embd_out = llama_model_n_embd_out(model);

    std::vector<llama_token> prompt;
    if (ppath) {
        std::ifstream f(ppath); std::stringstream b; b << f.rdbuf(); std::string text = b.str();
        prompt.resize(text.size() + 16);
        int n = llama_tokenize(vocab, text.c_str(), (int) text.size(), prompt.data(), (int) prompt.size(), true, false);
        prompt.resize(std::max(0, std::min(n, n_prompt)));
    }
    if ((int) prompt.size() < n_prompt) { srand(1234); while ((int) prompt.size() < n_prompt) prompt.push_back(1000 + rand() % (n_vocab - 2000)); }

    llama_context_params cp = llama_context_default_params();
    // PIPE_SEQS=P: P sequences, each with its own prompt (the file's tokens shifted by 977 per sequence), decoded with P tokens in
    // flight on the ring, so the stages work on different sequences at once in decode too. A sequence's tokens and hashes do
    // not depend on P (each its own KV stream)
    const int P = std::max(1, getenv("PIPE_SEQS") ? atoi(getenv("PIPE_SEQS")) : 1);
    cp.n_ctx = (uint32_t) P * (n_prompt + n_gen + 16); cp.n_batch = n_batch; cp.n_ubatch = n_batch;
    // PIPE_HASH=0: no logits hash (tokens only), as in production; PIPE_UNIFIED=1: one KV buffer for all sequences
    const bool hash_on = !(getenv("PIPE_HASH") && atoi(getenv("PIPE_HASH")) == 0);
    cp.kv_unified = getenv("PIPE_UNIFIED") && atoi(getenv("PIPE_UNIFIED")) != 0;
    cp.n_threads = threads; cp.n_threads_batch = threads; cp.n_seq_max = P;
    if (S > 1) { cp.pipe_layer_begin = s == 0 ? 0 : cuts[s - 1]; cp.pipe_layer_end = last ? -1 : cuts[s]; }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }
    llama_batch_ext * b = llama_batch_ext_init(ctx);
    {   // resident memory of this stage after load and context creation (anonymous = repacked weights, KV, buffers)
        FILE * f = fopen("/proc/self/status", "r"); char ln[256]; long an = -1, fl = -1;
        while (f && fgets(ln, sizeof ln, f)) { sscanf(ln, "RssAnon: %ld", &an); sscanf(ln, "RssFile: %ld", &fl); }
        if (f) fclose(f);
        fprintf(stderr, "MEM stage %d: RssAnon %.0f MB RssFile %.0f MB\n", s, an / 1024.0, fl / 1024.0);
    }

    const int ret_logits = getenv("PIPE_LOGITS") && S > 1 ? atoi(getenv("PIPE_LOGITS")) : 0;
    pipe_ring ring; sender & tx = ring.tx;
    if (S > 1) {
        ring.open(hosts, port, s, n_batch, P, n_embd_out, ret_logits ? n_vocab : 0);
        fprintf(stderr, "stage %d/%d on %s: layers [%d, %d), ring up, row %zu bytes\n", s, S, hosts[s].c_str(), cp.pipe_layer_begin, cp.pipe_layer_end, sizeof(float) * (size_t) n_embd_out);
    }

    stage_cache pc;
    if (const char * d = getenv("PIPE_CACHE")) {
        pc.dir = d; mkdir(d, 0700); pc.l0 = s == 0 ? 0 : cuts[s - 1]; pc.l1 = last ? -1 : cuts[s]; pc.n_tok = n_prompt;
        // the model: size and first MB (tensor table and metadata)
        std::ifstream f(argv[1], std::ios::binary | std::ios::ate); std::vector<char> mb(1 << 20); const uint64_t sz = f.tellg();
        f.seekg(0); f.read(mb.data(), mb.size()); pc.model = hash_bytes(mb.data(), mb.size()) ^ sz;
    }
    // cache messages, header only: kind 6 save, 7 probe, 8 load, 9 clear; key in pos0 and step, pad = every stage so far succeeded
    auto cache_op = [&](hdr & h, int32_t & next) {
        const uint64_t key = ((uint64_t) (uint32_t) h.pos0 << 32) | (uint32_t) h.step;
        bool ok = true;
        if      (h.kind == 6) ok = pc.save(ctx, key, h.seq, next);
        else if (h.kind == 7) ok = h.pad && pc.probe(key);
        else if (h.kind == 8) ok = h.pad && pc.load(ctx, key, h.seq, next);
        else if (h.kind == 9) llama_memory_seq_rm(llama_get_memory(ctx), h.seq, -1, -1);
        h.pad = h.pad && ok;
    };
    // PIPE_LOGITS=1: the last stage returns each token's full logits (one message per sequence, kind 5 with n = 1), as a server on
    // stage 0 with its own samplers needs; stage 0 takes the greedy token and, PIPE_LOGITS=2, also times a usual sampler chain
    double t_comp = 0, t_wait = 0, t_send = 0; size_t bytes_out = 0;
    const double T00 = now_ms();
    auto read_msg = [&](hdr & h) -> const char * { return ring.read(h); };
    rusage ru0{}; bool ru_set = false;
    std::vector<float> rows; std::vector<llama_token> tok; std::vector<int32_t> gseq, gpos; std::vector<llama_token> gout;
    // one batch through this stage: decode, then pass it on (rows to the next stage, or the greedy token back to stage 0).
    // kind 4 (a decode group): token i belongs to sequence seqs[i] at position poss[i]; every token has an output, and the last
    // stage leaves the group's tokens in gout and sends them back as one kind 5 message
    auto step = [&](const hdr & h, const llama_token * toks, const float * in_rows, const int32_t * seqs = nullptr, const int32_t * poss = nullptr) -> llama_token {
        const double t_prep0 = now_ms();   // batch building (and the state rows) before llama_process
        const bool multi = h.kind == 4;
        llama_batch_ext_clear(b);
        for (int i = 0; i < h.n; i++) {
            const int idx = llama_batch_ext_add_token(b, multi ? seqs[i] : h.seq, toks[i]);
            const llama_pos p = multi ? poss[i] : h.pos0 + i; llama_batch_ext_set_pos(b, idx, &p);
            if (in_rows) { llama_embd e = { in_rows + (size_t) i * n_embd_out, 1, (size_t) n_embd_out }; llama_batch_ext_set_embd_state(b, idx, e); }
            if (multi || i == h.n - 1) llama_batch_ext_set_output_logits(b, idx, true);
        }
        double t0 = now_ms();
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "stage %d decode failed\n", s); exit(1); }
        t_comp += now_ms() - t0;
        static const int plog_lv = getenv("PIPE_LOG") ? atoi(getenv("PIPE_LOG")) : 0;
        const bool plog = plog_lv > 0;
        const double t_c1 = now_ms(), t_c0 = t0;
        // page faults and preemptions over the decode phase (from the first decode step to the end)
        if (!ru_set && (h.n == 1 || multi) && h.step >= 0) { getrusage(RUSAGE_SELF, &ru0); ru_set = true; }
        const bool dlog = h.n == 1 || multi;   // a decode step (one token, or one per sequence of a group)
        if (plog && !dlog) fprintf(stderr, "STEP stage %d seq %d pos %d n %d: compute %.1f ms (at %.1f ms)\n", s, h.seq, h.pos0, h.n, now_ms() - t0, now_ms() - T00);
        if (!last) {
            rows.resize((size_t) h.n * n_embd_out);
            for (int i = 0; i < h.n; i++) memcpy(rows.data() + (size_t) i * n_embd_out, llama_get_embeddings_nextn_ith(ctx, i), sizeof(float) * n_embd_out);
            t0 = now_ms();
            if (multi) tx.put(pack(std::make_pair((const void *) &h, sizeof h), std::make_pair((const void *) seqs, sizeof(int32_t) * h.n),
                                   std::make_pair((const void *) poss, sizeof(int32_t) * h.n), std::make_pair((const void *) toks, sizeof(int32_t) * h.n),
                                   std::make_pair((const void *) rows.data(), sizeof(float) * rows.size())), true);
            else tx.put(pack(std::make_pair((const void *) &h, sizeof h), std::make_pair((const void *) toks, sizeof(int32_t) * h.n),
                        std::make_pair((const void *) rows.data(), sizeof(float) * rows.size())));
            t_send += now_ms() - t0; bytes_out += sizeof(float) * rows.size();   // t_send: time the stage was held up by sending
            // PIPE_LOG=2: one line per decode step: compute, then the stream rows out (extract + hand to the link), ms
            if (plog_lv >= 2 && dlog) fprintf(stderr, "DSTEP stage %d seq %d step %d: prep %.3f compute %.3f out %.3f at %.3f\n", s, h.seq, h.step, t_c0 - t_prep0, t_c1 - t_c0, now_ms() - t_c1, t_c0 - T00);
            return -1;
        }
        if (multi) {
            gout.resize(h.n);
            for (int i = 0; i < h.n; i++) {
                const float * lg = llama_get_logits_ith(ctx, i);
                if (ret_logits) {   // no hash or argmax here: stage 0 does them
                    hdr r = { 5, 1, 0, h.step, h.seq, 0 }; const llama_token none = -1;
                    tx.put(pack(std::make_pair((const void *) &r, sizeof r), std::make_pair((const void *) &seqs[i], sizeof(int32_t)),
                                std::make_pair((const void *) &none, sizeof none), std::make_pair((const void *) lg, sizeof(float) * n_vocab)), true);
                    continue;
                }
                gout[i] = argmax(lg, n_vocab);
                printf("TOK %d %d %d %016llx\n", seqs[i], h.step, gout[i], (unsigned long long) (hash_on ? fnv(lg, n_vocab) : 0));
            }
            if (plog_lv >= 2) fprintf(stderr, "DSTEP stage %d seq %d step %d: prep %.3f compute %.3f out %.3f at %.3f\n", s, h.seq, h.step, t_c0 - t_prep0, t_c1 - t_c0, now_ms() - t_c1, t_c0 - T00);
            if (S > 1 && !ret_logits) { hdr r = { 5, h.n, 0, h.step, h.seq, 0 };
                tx.put(pack(std::make_pair((const void *) &r, sizeof r), std::make_pair((const void *) seqs, sizeof(int32_t) * h.n), std::make_pair((const void *) gout.data(), sizeof(llama_token) * h.n))); }
            return gout[0];
        }
        const float * lg = llama_get_logits_ith(ctx, h.n - 1);
        const llama_token t = argmax(lg, n_vocab);
        if (h.step < -1) return t;   // a prompt chunk before the last: nothing to report or send back
        printf("TOK %d %d %d %016llx\n", h.seq, h.step, t, (unsigned long long) (hash_on ? fnv(lg, n_vocab) : 0));
        if (plog_lv >= 2 && dlog) fprintf(stderr, "DSTEP stage %d seq %d step %d: prep %.3f compute %.3f out %.3f at %.3f\n", s, h.seq, h.step, t_c0 - t_prep0, t_c1 - t_c0, now_ms() - t_c1, t_c0 - T00);
        if (S > 1) { hdr r = { 2, 1, 0, h.step, h.seq, 0 }; tx.put(pack(std::make_pair((const void *) &r, sizeof r), std::make_pair((const void *) &t, sizeof t))); }
        return t;
    };

    const double T0 = now_ms(); double t_pp = 0, t_tg = 0;
    if (first) {
        // prompt chunks go out back to back; the stages overlap. The prompt's last chunk is step -1 (its token: the first)
        std::vector<std::vector<llama_token>> pr(P);
        for (int q = 0; q < P; q++) {
            pr[q].resize(n_prompt);
            for (int i = 0; i < n_prompt; i++) pr[q][i] = prompt[(i + 977 * q) % n_prompt];
        }
        std::vector<llama_token> t(P, -1);
        // one cache operation for the sequences in qs, all in flight on the ring at once; ok[q] = it succeeded on every stage
        std::vector<char> hit(P, 0);
        auto ring_op = [&](int kind, const std::vector<int> & qs, std::vector<char> & okv) {
            for (int q : qs) {
                const uint64_t key = hash_bytes(pr[q].data(), sizeof(llama_token) * n_prompt);
                hdr h = { kind, 0, (int) (uint32_t) (key >> 32), (int) (uint32_t) key, q, 1 };
                cache_op(h, t[q]);
                if (S == 1) okv[q] = h.pad != 0; else tx.put(pack(std::make_pair((const void *) &h, sizeof h)));
            }
            if (S > 1) for (size_t i = 0; i < qs.size(); i++) {
                hdr r; read_msg(r); if (r.kind != kind) { fprintf(stderr, "stage 0: expected cache reply %d, got kind %d\n", kind, r.kind); exit(1); }
                okv[r.seq] = r.pad != 0;
            }
        };
        if (pc.on()) {
            std::vector<int> all(P), have, bad; for (int q = 0; q < P; q++) all[q] = q;
            const double tc0 = now_ms(); ring_op(7, all, hit); const double tc1 = now_ms();
            for (int q : all) if (hit[q]) have.push_back(q);
            ring_op(8, have, hit);
            for (int q : have) if (!hit[q]) bad.push_back(q);
            std::vector<char> dummy(P, 0); ring_op(9, bad, dummy);
            printf("CACHE %d of %d prompts restored on all stages (probe %.0f ms, load %.0f ms), %zu failed to load\n", (int) (have.size() - bad.size()), P, tc1 - tc0, now_ms() - tc1, bad.size());
        }
        for (int q = 0; q < P; q++) {
            if (hit[q]) continue;
            for (int p = 0; p < n_prompt; p += n_batch) {
                const int n = std::min(n_batch, n_prompt - p);
                hdr h = { 1, n, p, p + n >= n_prompt ? -1 : -2, q, 0 };
                const llama_token x = step(h, pr[q].data() + p, nullptr);
                if (S == 1) t[q] = x;
            }
        }
        auto wait_tok = [&](int & q, int & g) {
            hdr r; double t0 = now_ms(); const char * pl = read_msg(r); llama_token x; memcpy(&x, pl, sizeof x); t_wait += now_ms() - t0;
            q = r.seq; g = r.step; return x;
        };
        if (S > 1) for (int k = 0; k < P; k++) if (!hit[k]) { int q, g; const llama_token x = wait_tok(q, g); t[q] = x; }
        t_pp = now_ms() - T0;
        if (pc.on()) {
            std::vector<int> miss; std::vector<char> ok(P, 0); for (int q = 0; q < P; q++) if (!hit[q]) miss.push_back(q);
            const double tc = now_ms(); if (!miss.empty()) ring_op(6, miss, ok);
            int n = 0; for (int q : miss) n += ok[q];
            printf("CACHE saved %d of %zu prompts on all stages in %.0f ms\n", n, miss.size(), now_ms() - tc);
        }
        const double T1 = now_ms();
        // PIPE_GROUPS=G (default P): the P sequences go in G groups of P/G; a group's tokens go through each stage in one
        // llama_process call (kind 4), and the G groups are the steps in flight on the ring
        // default (p014): one node G=1 (all sequences in one call: 144 tok/s at P=8 vs 66 one call per token); stages G = the
        // largest divisor of P up to S (one group per stage in flight: P=8 on 4 stages, G=4 232 tok/s vs G=8 190, G=2 184)
        int Gd = 1; if (S > 1) for (int g = 1; g <= std::min(P, S); g++) if (P % g == 0) Gd = g;
        const int G = getenv("PIPE_GROUPS") ? std::max(1, std::min(P, atoi(getenv("PIPE_GROUPS")))) : Gd;
        if (P % G != 0) { fprintf(stderr, "PIPE_GROUPS %d does not divide PIPE_SEQS %d\n", G, P); exit(1); }
        const int m = P / G;
        auto group = [&](int k, int g) {   // group k's step g
            gseq.resize(m); gpos.resize(m); tok.resize(m);
            for (int j = 0; j < m; j++) { gseq[j] = k * m + j; gpos[j] = n_prompt + g; tok[j] = t[k * m + j]; }
            hdr h = { 4, m, 0, g, k, 0 };
            step(h, tok.data(), nullptr, gseq.data(), gpos.data());
            if (S == 1) for (int j = 0; j < m; j++) t[k * m + j] = gout[j];
        };
        if (m > 1) {
            if (S == 1) { for (int g = 0; g < n_gen; g++) for (int k = 0; k < G; k++) group(k, g); }
            else {
                for (int k = 0; k < G; k++) group(k, 0);
                std::vector<int> got(G, 0); double t_smp = 0, t_arg = 0; long n_smp = 0;
                llama_sampler * chain = nullptr; std::vector<llama_token_data> cand;
                if (ret_logits == 2) {
                    chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                    llama_sampler_chain_add(chain, llama_sampler_init_top_k(40)); llama_sampler_chain_add(chain, llama_sampler_init_top_p(0.95f, 1));
                    llama_sampler_chain_add(chain, llama_sampler_init_min_p(0.05f, 1)); llama_sampler_chain_add(chain, llama_sampler_init_temp(0.8f));
                    llama_sampler_chain_add(chain, llama_sampler_init_dist(1)); cand.resize(n_vocab);
                }
                for (int done = 0; ret_logits && done < P * n_gen; done++) {
                    hdr r; double t0 = now_ms(); const char * pl = read_msg(r); t_wait += now_ms() - t0;
                    if (r.kind != 5) { fprintf(stderr, "stage 0: expected logits, got kind %d\n", r.kind); exit(1); }
                    int32_t q; memcpy(&q, pl, sizeof q); const float * lg = (const float *) (pl + 2 * sizeof(int32_t));
                    const double t2 = now_ms(); t[q] = argmax(lg, n_vocab); const double t3 = now_ms(); t_arg += t3 - t2;
                    printf("TOK %d %d %d %016llx\n", q, r.step, t[q], (unsigned long long) (hash_on ? fnv(lg, n_vocab) : 0));
                    if (chain) {
                        const double t4 = now_ms();
                        // PIPE_PREFILTER=0: the whole vocabulary as candidates (p023: 0.75 ms per token)
                        static const bool pre = !(getenv("PIPE_PREFILTER") && atoi(getenv("PIPE_PREFILTER")) == 0);
                        static std::vector<int> ids; static std::vector<float> tmp; ids.clear(); size_t nc = n_vocab;
                        if (pre && topk_prefilter(lg, n_vocab, 40, ids, tmp)) { nc = ids.size(); for (size_t i = 0; i < nc; i++) cand[i] = { ids[i], lg[ids[i]], 0.0f }; }
                        else for (int i = 0; i < n_vocab; i++) cand[i] = { i, lg[i], 0.0f };
                        llama_token_data_array ca = { cand.data(), nc, -1, false }; llama_sampler_apply(chain, &ca);
                        t_smp += now_ms() - t4;
                    }
                    n_smp++;
                    if (++got[r.seq] == m) { got[r.seq] = 0; if (r.step + 1 < n_gen) group(r.seq, r.step + 1); }
                }
                if (ret_logits) fprintf(stderr, "SAMPLE stage 0: per token argmax %.3f ms, sampler chain %.3f ms\n", t_arg / std::max(1L, n_smp), t_smp / std::max(1L, n_smp));
                if (chain) llama_sampler_free(chain);
                for (int done = 0; !ret_logits && done < G * n_gen; done++) {
                    hdr r; double t0 = now_ms(); const char * pl = read_msg(r); t_wait += now_ms() - t0;
                    if (r.kind != 5) { fprintf(stderr, "stage 0: expected a group's tokens, got kind %d\n", r.kind); exit(1); }
                    const int32_t * sq = (const int32_t *) pl; const llama_token * tk = (const llama_token *) (pl + sizeof(int32_t) * r.n);
                    for (int j = 0; j < r.n; j++) t[sq[j]] = tk[j];
                    if (r.step + 1 < n_gen) group(r.seq, r.step + 1);
                }
            }
        } else if (S == 1) {
            for (int g = 0; g < n_gen; g++) for (int q = 0; q < P; q++) { hdr h = { 1, 1, n_prompt + g, g, q, 0 }; t[q] = step(h, &t[q], nullptr); }
        } else {
            // P steps in flight: each returning token goes straight back in as that sequence's next step
            for (int q = 0; q < P; q++) { hdr h = { 1, 1, n_prompt, 0, q, 0 }; step(h, &t[q], nullptr); }
            for (int done = 0; done < P * n_gen; done++) {
                int q, g; const llama_token x = wait_tok(q, g); t[q] = x;
                if (g + 1 < n_gen) { hdr h = { 1, 1, n_prompt + g + 1, g + 1, q, 0 }; step(h, &t[q], nullptr); }
            }
        }
        t_tg = now_ms() - T1;
        if (S > 1) { hdr e = { 3, 0, 0, 0, 0, 0 }; tx.put(pack(std::make_pair((const void *) &e, sizeof e))); }
        printf("RESULT stages %d, sequences %d in %d groups: prefill %d tokens %.1f ms (%.1f tok/s, end to end), decode %.2f ms per step, %.1f tok/s over the %d sequences (%d steps)\n",
               S, P, G, P * n_prompt, t_pp, P * n_prompt * 1000.0 / t_pp, t_tg / std::max(1, n_gen), P * n_gen * 1000.0 / std::max(1e-9, t_tg), P, n_gen);
    } else {
        for (;;) {
            hdr h; double t0 = now_ms(); const char * pl = read_msg(h);
            if (h.kind == 3) { if (!last) tx.put(pack(std::make_pair((const void *) &h, sizeof h))); break; }
            if (h.kind >= 6) { int32_t next = -1; cache_op(h, next); tx.put(pack(std::make_pair((const void *) &h, sizeof h))); continue; }
            const int nh = h.kind == 4 ? 3 : 1;   // int32 arrays before the rows: tok, or seq, pos, tok
            if (h.kind == 4) { gseq.assign((const int32_t *) pl, (const int32_t *) pl + h.n); gpos.assign((const int32_t *) pl + h.n, (const int32_t *) pl + 2 * h.n); }
            tok.resize(h.n); memcpy(tok.data(), pl + sizeof(int32_t) * h.n * (nh - 1), sizeof(int32_t) * h.n);
            std::vector<float> in((size_t) h.n * n_embd_out);   // step() reuses rows for the output
            memcpy(in.data(), pl + sizeof(int32_t) * h.n * nh, sizeof(float) * in.size());
            t_wait += now_ms() - t0;
            if (h.kind == 4) step(h, tok.data(), in.data(), gseq.data(), gpos.data()); else step(h, tok.data(), in.data());
        }
    }
    tx.finish();
    if (ru_set) { rusage r1; getrusage(RUSAGE_SELF, &r1);
        fprintf(stderr, "FAULTS stage %d decode: minor %ld major %ld, preempted %ld\n", s, r1.ru_minflt - ru0.ru_minflt, r1.ru_majflt - ru0.ru_majflt, r1.ru_nivcsw - ru0.ru_nivcsw); }
    if (pc.on()) fprintf(stderr, "CACHE stage %d: %.1f MB of state written or read\n", s, pc.bytes / 1e6);
    { const auto pd = llama_perf_context(ctx); fprintf(stderr, "REUSE stage %d: graphs reused %d\n", s, pd.n_reused); }
    fprintf(stderr, "STAGE %d: compute %.1f ms, wait %.1f ms, held up by send %.1f ms; link busy %.1f ms for %.1f MB (%.2f GB/s)%s\n",
            s, t_comp, t_wait, t_send, tx.t_busy, tx.bytes / 1e6, tx.t_busy > 0 ? tx.bytes / 1e6 / tx.t_busy : 0.0, tx.async ? "" : ", inline sends");
    fflush(stdout);
    llama_batch_ext_free(b); llama_free(ctx); llama_model_free(model);
    ring.close_fds();
    return 0;
}
