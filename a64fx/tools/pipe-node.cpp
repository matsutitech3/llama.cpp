// pipe-node: one pipeline stage per process, stages on different nodes, the residual stream between them over TCP
// (PIPELINE-PLAN.md, P2). Stage s runs the main layers [cut[s-1], cut[s]) in a context whose memory holds those layers only.
// Stage 0 drives: it sends the prompt in n_batch chunks (each goes on as soon as it is done, so the stages overlap in
// prefill), then decodes greedily; the last stage makes the logits and sends the chosen token back to stage 0 (a ring).
//
//   pipe-node MODEL CUTS [n_prompt=2048] [n_gen=32] [threads=48] [n_batch=1024] [prompt.txt]
//   env: PIPE_STAGE (default SLURM_PROCID), PIPE_HOSTS=h0,h1,... (one per stage), PIPE_PORT (default 29400)
//   PIPE_SPEC=1 (one sequence): draft tokens in the stages that would be idle, each a batch of its own behind the token it follows. The
//     result of token k gives the true token k + 1 and a draft of k + 2; a wrong draft is taken back on every stage (kind 21, seq_rm;
//     LLAMA_RS_KEEP1). Drafts: PIPE_MTP=file, the MTP head on the last stage; or PIPE_ORACLE=file (the TOK lines of a run without
//     drafts) with PIPE_ORACLE_P=0.7 of them right, for the speed of the pipeline alone
//     PIPE_DSPARK=file: a DSpark block drafter on the last stage. Every result there drafts the next PIPE_SPEC_W (5) tokens (kind 23);
//     stage 0 lets them in one per batch, so up to W drafts are in flight behind the newest true token. The drafter's target layers
//     in front of the last stage go into LLAMA_PIPE_FEATS on every stage. PIPE_DSPARK_PMIN=0.x: cut a block below that confidence.
//     PIPE_SPEC_W=n with PIPE_ORACLE: the same protocol with drafts from the file. PIPE_ROUNDS, PIPE_DSPARK_KEEP: see below
//   PIPE_SPECIAL=1: the prompt file is a chat already in the model's template (special tokens are read as such); n_prompt = 0: all of the file
//   CUTS "-" (or no PIPE_HOSTS): the whole model in one process, the reference
// Output (last stage, or the single process): one line per generated token "TOK step id hash" (hash: FNV-1a of the logits'
// bits), so a pipelined run and the reference can be compared line by line, then timings.
#include "pipe-ring.h"

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s MODEL CUTS [n_prompt] [n_gen] [threads] [n_batch] [prompt.txt]\n", argv[0]); return 1; }
    std::vector<int> cuts;
    if (strcmp(argv[2], "-") != 0) { std::stringstream ss(argv[2]); std::string t; while (std::getline(ss, t, ',')) if (!t.empty()) cuts.push_back(atoi(t.c_str())); }
    int n_prompt = argc > 3 ? atoi(argv[3]) : 2048;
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
    if (last && getenv("PIPE_SPEC") && getenv("PIPE_DSPARK")) setenv("LLAMA_WARM_TOKEN_EMBD", "1", 0);   // the drafter reads the target's token embeddings
    pipe_weights pw;   // only this stage's layers (PIPE_WEIGHTS=0: load everything)
    if (S > 1 || getenv("LLAMA_PIPE_TRUNC")) pw.apply(mp, s == 0 ? 0 : cuts[s - 1], last ? -1 : cuts[s]);
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_embd_nextn = llama_model_n_embd_nextn(model);
    const int n_embd_pipe = llama_model_n_embd_pipe(model);   // the stream between stages; n_embd_nextn: what the MTP head reads

    std::vector<llama_token> prompt;
    if (ppath) {
        std::ifstream f(ppath); std::stringstream b; b << f.rdbuf(); std::string text = b.str();
        prompt.resize(text.size() + 16); const bool chat = getenv("PIPE_SPECIAL") && atoi(getenv("PIPE_SPECIAL")) != 0;
        int n = llama_tokenize(vocab, text.c_str(), (int) text.size(), prompt.data(), (int) prompt.size(), !chat, chat);
        prompt.resize(std::max(0, n_prompt > 0 ? std::min(n, n_prompt) : n));
        if (chat && llama_vocab_get_add_bos(vocab) && (prompt.empty() || prompt[0] != llama_vocab_bos(vocab))) prompt.insert(prompt.begin(), llama_vocab_bos(vocab));
        if (n_prompt <= 0) n_prompt = (int) prompt.size();
    }
    if ((int) prompt.size() < n_prompt) { srand(1234); while ((int) prompt.size() < n_prompt) prompt.push_back(n_vocab > 4000 ? 1000 + rand() % (n_vocab - 2000) : rand() % n_vocab); }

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
    const bool spec = S > 1 && P == 1 && getenv("PIPE_SPEC") && atoi(getenv("PIPE_SPEC")) != 0;
    const char * mtp_path = getenv("PIPE_MTP");
    const char * dsp_path = getenv("PIPE_DSPARK");
    const int spec_wmax = getenv("PIPE_SPEC_W") ? std::max(1, atoi(getenv("PIPE_SPEC_W"))) : dsp_path ? 5 : 0;   // > 0: the block protocol
    int spec_w = spec_wmax;   // drafts allowed behind the newest true token in this round (PIPE_ROUNDS)
    if (spec && spec_wmax > 0) cp.n_rs_seq = spec_wmax + 2;
    else if (spec) { setenv("LLAMA_RS_KEEP1", "1", 1); cp.n_rs_seq = 1; }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }
    llama_batch_ext * b = llama_batch_ext_init(ctx);
    // the draft head: position p of its memory holds (token p, hidden state of p - 1); its output there drafts token p + 1
    llama_model * mm = nullptr; llama_context * mctx = nullptr; llama_batch_ext * mb = nullptr; std::vector<float> h_prev; double t_mtp = 0, t_mtp_pp = 0; int n_mtp = 0;
    if (spec && last && mtp_path) {
        llama_model_params p2 = llama_model_default_params(); p2.load_mtp = true; mm = llama_model_load_from_file(mtp_path, p2); if (!mm) { fprintf(stderr, "PIPE_MTP: load failed\n"); return 1; }
        llama_context_params c2 = cp; c2.pipe_layer_begin = llama_context_default_params().pipe_layer_begin; c2.pipe_layer_end = llama_context_default_params().pipe_layer_end;
        c2.n_rs_seq = 0; c2.ctx_type = LLAMA_CONTEXT_TYPE_MTP; c2.ctx_other = ctx;
        mctx = llama_init_from_model(mm, c2); if (!mctx) { fprintf(stderr, "PIPE_MTP: context failed\n"); return 1; }
        mb = llama_batch_ext_init(mctx); llama_set_embeddings_nextn(ctx, true, false); h_prev.assign(n_embd_nextn, 0.0f);
    }
    // the block drafter: context row p of its memory is made of the target layers' inputs at position p
    llama_model * dm = nullptr; llama_context * dc = nullptr; llama_batch_ext * db = nullptr; std::vector<int32_t> dl; std::vector<float> dfeat;
    const int n_embd_t = llama_model_n_embd(model); int d_rows = 0, d_epoch = 0; bool d_alive = true; llama_token d_expect = -1, d_mask = 0;
    double t_dinj = 0, t_dsp = 0; int n_dsp = 0, n_dead = 0; float d_pmin = getenv("PIPE_DSPARK_PMIN") ? (float) atof(getenv("PIPE_DSPARK_PMIN")) : 0.0f;
    int d_keep = getenv("PIPE_DSPARK_KEEP") ? atoi(getenv("PIPE_DSPARK_KEEP")) : 3, d_until = -1; std::vector<llama_token> d_last;   // the newest block sent: its tokens stand at steps d_until - size + 1 .. d_until
    if (spec && last && dsp_path) {
        dm = llama_model_load_from_file(dsp_path, llama_model_default_params()); if (!dm) { fprintf(stderr, "PIPE_DSPARK: load failed\n"); return 1; }
        const int32_t * ids = llama_model_target_layer_ids(dm); dl.assign(ids, ids + llama_model_target_layer_ids_n(dm));
        for (int32_t id : dl) llama_set_embeddings_layer_inp(ctx, (uint32_t) id, true);
        d_rows = std::max(1, llama_model_n_swa(dm)); d_mask = std::max(0, llama_vocab_mask(llama_model_get_vocab(dm)));
        llama_context_params c2 = llama_context_default_params(); c2.n_ctx = cp.n_ctx + spec_wmax; c2.n_batch = c2.n_ubatch = std::max(d_rows, 64); c2.n_seq_max = 1;
        c2.n_threads = c2.n_threads_batch = threads; c2.flash_attn_type = cp.flash_attn_type; c2.ctx_other = ctx;
        dc = llama_init_from_model(dm, c2); if (!dc) { fprintf(stderr, "PIPE_DSPARK: context failed\n"); return 1; }
        llama_set_embeddings_nextn(dc, true, true); llama_set_causal_attn(dc, false); db = llama_batch_ext_init(dc);
    }
    auto dsp_inject = [&](int i0, int n, int pos0) {   // rows i0 .. n - 1 of the batch just decoded
        if (i0 > 0) llama_memory_seq_rm(llama_get_memory(dc), 0, -1, -1);   // rows left out: start again, all in the window are here
        const double t0 = now_ms(); const size_t w = dl.size() * n_embd_t; dfeat.resize((size_t) (n - i0) * w); llama_batch_ext_clear(db);
        for (size_t k = 0; k < dl.size(); k++) {
            const float * f = llama_get_embeddings_layer_inp(ctx, (uint32_t) dl[k]);
            for (int i = i0; i < n; i++) memcpy(dfeat.data() + (size_t) (i - i0) * w + k * n_embd_t, f + (size_t) i * n_embd_t, sizeof(float) * n_embd_t);
        }
        for (int i = i0; i < n; i++) {
            const int idx = llama_batch_ext_add_embd(db, 0, { dfeat.data() + (size_t) (i - i0) * w, 1, w }); const llama_pos p = pos0 + i; llama_batch_ext_set_pos(db, idx, &p);
        }
        if (llama_process(dc, LLAMA_PROCESS_TYPE_DECODE, db) != 0) { fprintf(stderr, "drafter: context rows failed\n"); exit(1); }
        t_dinj += now_ms() - t0;
    };
    auto dsp_draft = [&](llama_token x, int pos) {   // the tokens after x, which stands at position pos
        const double t0 = now_ms(); std::vector<llama_token> z; llama_batch_ext_clear(db);
        for (int i = 0; i < spec_w; i++) {
            const int idx = llama_batch_ext_add_token(db, 0, i ? d_mask : x); const llama_pos p = pos + i; llama_batch_ext_set_pos(db, idx, &p); llama_batch_ext_set_output_logits(db, idx, true);
        }
        if (llama_process(dc, LLAMA_PROCESS_TYPE_DECODE, db) != 0) { fprintf(stderr, "drafter: decode failed\n"); exit(1); }
        for (int i = 0; i < spec_w; i++) {
            if (d_pmin > 0.0f && llama_get_embeddings_nextn_ith(dc, i)[0] < d_pmin) break;
            z.push_back(argmax(llama_get_logits_ith(dc, i), n_vocab));
        }
        llama_memory_seq_rm(llama_get_memory(dc), 0, pos, -1); t_dsp += now_ms() - t0; n_dsp++;
        return z;
    };
    auto mtp_run = [&](const llama_token * tk, const float * h, int n, int pos0, bool out) -> llama_token {
        const double t0 = now_ms(); llama_batch_ext_clear(mb);
        for (int i = 0; i < n; i++) {
            const int idx = llama_batch_ext_add_token(mb, 0, tk[i]); const llama_pos p = pos0 + i; llama_batch_ext_set_pos(mb, idx, &p);
            llama_embd e = { h + (size_t) i * n_embd_nextn, 1, (size_t) n_embd_nextn }; llama_batch_ext_set_embd_state(mb, idx, e);
            if (out && i == n - 1) llama_batch_ext_set_output_logits(mb, idx, true);
        }
        if (llama_process(mctx, LLAMA_PROCESS_TYPE_DECODE, mb) != 0) { fprintf(stderr, "draft head: decode failed\n"); exit(1); }
        const llama_token z = out ? argmax(llama_get_logits_ith(mctx, n - 1), n_vocab) : -1;
        if (out) { t_mtp += now_ms() - t0; n_mtp++; } else t_mtp_pp += now_ms() - t0;
        return z;
    };
    {   // resident memory of this stage after load and context creation (anonymous = repacked weights, KV, buffers)
        FILE * f = fopen("/proc/self/status", "r"); char ln[256]; long an = -1, fl = -1;
        while (f && fgets(ln, sizeof ln, f)) { sscanf(ln, "RssAnon: %ld", &an); sscanf(ln, "RssFile: %ld", &fl); }
        if (f) fclose(f);
        fprintf(stderr, "MEM stage %d: RssAnon %.0f MB RssFile %.0f MB\n", s, an / 1024.0, fl / 1024.0);
    }

    const int ret_logits = getenv("PIPE_LOGITS") && S > 1 ? atoi(getenv("PIPE_LOGITS")) : 0;
    pipe_ring ring; sender & tx = ring.tx;
    if (S > 1) {
        ring.open(hosts, port, s, n_batch, P, n_embd_pipe, ret_logits ? n_vocab : 0);
        fprintf(stderr, "stage %d/%d on %s: layers [%d, %d), ring up, row %zu bytes\n", s, S, hosts[s].c_str(), cp.pipe_layer_begin, cp.pipe_layer_end, sizeof(float) * (size_t) n_embd_pipe);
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
        if (spec && last && spec_wmax > 0 && h.step >= 0) {   // a draft that this stage already knows to be wrong: stage 0 is about to take it back
            if (h.pad != d_epoch) { d_epoch = h.pad; d_alive = true; d_expect = toks[0]; d_last.clear(); }
            d_alive = d_alive && toks[0] == d_expect;
            if (!d_alive) { n_dead++; return -1; }
        }
        llama_batch_ext_clear(b);
        for (int i = 0; i < h.n; i++) {
            const int idx = llama_batch_ext_add_token(b, multi ? seqs[i] : h.seq, toks[i]);
            const llama_pos p = multi ? poss[i] : h.pos0 + i; llama_batch_ext_set_pos(b, idx, &p);
            if (in_rows) { llama_embd e = { in_rows + (size_t) i * n_embd_pipe, 1, (size_t) n_embd_pipe }; llama_batch_ext_set_embd_state(b, idx, e); }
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
            rows.resize((size_t) h.n * n_embd_pipe);
            for (int i = 0; i < h.n; i++) memcpy(rows.data() + (size_t) i * n_embd_pipe, llama_get_embeddings_nextn_ith(ctx, i), sizeof(float) * n_embd_pipe);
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
        if (mctx && h.step < 0) {   // prompt chunk: the draft head reads it too, each token with the hidden state before it
            static std::vector<float> hh; hh.resize((size_t) h.n * n_embd_nextn); memcpy(hh.data(), h_prev.data(), sizeof(float) * n_embd_nextn);
            for (int i = 1; i < h.n; i++) memcpy(hh.data() + (size_t) i * n_embd_nextn, llama_get_embeddings_nextn_ith(ctx, i - 1), sizeof(float) * n_embd_nextn);
            memcpy(h_prev.data(), llama_get_embeddings_nextn_ith(ctx, h.n - 1), sizeof(float) * n_embd_nextn);
            mtp_run(toks, hh.data(), h.n, h.pos0, false);
        }
        if (dc && h.step < 0) dsp_inject(std::max(0, h.n - d_rows), h.n, h.pos0);
        if (h.step < -1) return t;   // a prompt chunk before the last: nothing to report or send back
        printf("TOK %d %d %d %016llx\n", h.seq, h.step, t, (unsigned long long) (hash_on ? fnv(lg, n_vocab) : 0));
        if (plog_lv >= 2 && dlog) fprintf(stderr, "DSTEP stage %d seq %d step %d: prep %.3f compute %.3f out %.3f at %.3f\n", s, h.seq, h.step, t_c0 - t_prep0, t_c1 - t_c0, now_ms() - t_c1, t_c0 - T00);
        if (S > 1) { hdr r = { 2, 1, 0, h.step, h.seq, h.pad }; tx.put(pack(std::make_pair((const void *) &r, sizeof r), std::make_pair((const void *) &t, sizeof t))); }
        if (spec && spec_wmax > 0) d_expect = t;
        if (dc) {   // the token is on its way; now the block after it
            const int p = h.pos0 + h.n - 1, g = h.step + 1; if (h.step >= 0) dsp_inject(0, 1, p);   // t stands at step g
            // PIPE_DSPARK_KEEP=k: no new block while more than k drafts of the newest one are still to be checked and t agrees with it
            const int at = g - (d_until - (int) d_last.size() + 1); const bool agrees = at >= 0 && at < (int) d_last.size() && d_last[at] == t;
            if (spec_w == 0 || (agrees && d_until - g > d_keep)) return t;
            if (!agrees) d_last.clear();
            const std::vector<llama_token> z = dsp_draft(t, p + 1);
            if (plog_lv >= 1) { fprintf(stderr, "BLOCK after step %d:", h.step); for (llama_token x : z) fprintf(stderr, " %d", x); fprintf(stderr, "\n"); }
            d_last = z; d_until = g + (int) z.size();
            if (!z.empty()) { hdr r = { 23, (int) z.size(), 0, h.step, h.seq, h.pad }; tx.put(pack(std::make_pair((const void *) &r, sizeof r), std::make_pair((const void *) z.data(), sizeof(llama_token) * z.size()))); }
        }
        if (mctx) {   // the token is on its way; now the draft of the one after it (kind 22), from this token's hidden state
            const int p = h.pos0 + h.n - 1;
            const llama_token z = mtp_run(&t, h.step < 0 ? h_prev.data() : llama_get_embeddings_nextn_ith(ctx, h.n - 1), 1, p + 1, true);
            hdr r = { 22, 1, 0, h.step, h.seq, h.pad }; tx.put(pack(std::make_pair((const void *) &r, sizeof r), std::make_pair((const void *) &z, sizeof z)));
        }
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
        // speed up to the end of the answer (generation itself goes on to n_gen): time of each token after the first, and whether a draft for it was right (1), wrong (0) or missing (-1)
        std::vector<std::array<double, 3>> steps;
        auto answer = [&](double t_begin) {
            size_t n = 0; bool end = false; int right = 0, wrong = 0;
            while (n < steps.size() && !end) { end = llama_vocab_is_eog(vocab, (llama_token) steps[n][1]); right += steps[n][2] == 1; wrong += steps[n][2] == 0; n++; }
            if (n) printf("ANSWER prompt %d tokens %.1f ms, %zu tokens%s in %.1f ms, %.2f tok/s, drafts %d right %d\n", n_prompt, t_pp, n, end ? " (end)" : "", steps[n - 1][0] - t_begin, n * 1000.0 / (steps[n - 1][0] - t_begin), right + wrong, right);
            steps.clear();
        };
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
        // PIPE_ROUNDS=w:k:pmin:chunk,...: after the first generation (the PIPE_SPEC_W, PIPE_DSPARK_KEEP and PMIN settings), forget all and do prompt and
        // generation again with w drafts in flight (0: none), KEEP k, that confidence and prompt chunks of that size, without loading the model again
        std::vector<std::array<float, 4>> rounds(1, { (float) spec_w, 99.0f, 0.0f, (float) n_batch });
        if (const char * e = spec && spec_wmax > 0 ? getenv("PIPE_ROUNDS") : nullptr) { std::string a = e; char * p = &a[0]; for (char * q = strtok(p, ","); q; q = strtok(nullptr, ",")) { std::array<float, 4> v = { 0, 99, 0, (float) n_batch }; sscanf(q, "%f:%f:%f:%f", &v[0], &v[1], &v[2], &v[3]); rounds.push_back(v); } }
        for (size_t rd = 0; spec && rd < rounds.size(); rd++) {
            if (rd > 0) {
                hdr h = { 24, 0, (int) rounds[rd][0], (int) rounds[rd][1], 0, (int) (rounds[rd][2] * 1000.0f) }; tx.put(pack(std::make_pair((const void *) &h, sizeof h)));
                hdr r; do read_msg(r); while (r.kind != 24);   // what the last round left on the ring goes first
                llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1); spec_w = std::min(spec_wmax, h.pos0);
                const double tp = now_ms();
                const int nb = std::max(1, std::min(n_batch, (int) rounds[rd][3]));
                for (int p = 0; p < n_prompt; p += nb) { const int n = std::min(nb, n_prompt - p); hdr c = { 1, n, p, p + n >= n_prompt ? -1 : -2, 0, 0 }; step(c, pr[0].data() + p, nullptr); }
                int q, g; do t[0] = wait_tok(q, g); while (g != -1);
                printf("ROUND %d: %d drafts, keep %d, pmin %.2f, chunk %d: prefill %.1f ms\n", (int) rd, spec_w, h.step, h.pad / 1000.0, nb, now_ms() - tp);
            }
            const double T1r = now_ms();
            // position n_prompt + g holds step g's token. In flight: at most the newest confirmed token and one draft behind it
            std::vector<llama_token> ref; std::vector<char> good;
            if (const char * f = getenv("PIPE_ORACLE")) {
                std::ifstream in(f); std::string w, hx; int q, g; long id; const double pr_ok = getenv("PIPE_ORACLE_P") ? atof(getenv("PIPE_ORACLE_P")) : 0.7; srand48(7);
                while (in >> w >> q >> g >> id >> hx) if (w == "TOK" && q == 0 && g >= -1) { if ((int) ref.size() < g + 2) { ref.resize(g + 2, -1); good.resize(g + 2, 0); } ref[g + 1] = (llama_token) id; good[g + 1] = drand48() < pr_ok; }
            }   // ref[g]: the token of step g (the output of step g - 1)
            std::vector<llama_token> tk(n_gen + 3 + spec_wmax, -1); std::vector<int> ep(n_gen + 3 + spec_wmax, -1);   // the token entered at step g, and in which epoch
            int epoch = 0, known = 0, n_draft = 0, n_hit = 0, n_rm = 0;   // known: steps 0 .. known have their true token
            auto enter = [&](int g, llama_token x) { tk[g] = x; ep[g] = epoch; hdr h = { 1, 1, n_prompt + g, g, 0, epoch }; step(h, &tk[g], nullptr); };
            auto draft = [&](int g, llama_token z) { if (z < 0 || g >= n_gen || ep[g] >= 0) return; n_draft++; enter(g, z); };
            auto oracle = [&](int g) -> llama_token { return g < (int) ref.size() && ref[g] >= 0 ? (good[g] ? ref[g] : (ref[g] + 17) % n_vocab) : -1; };
            tk[0] = t[0]; enter(0, t[0]); std::vector<llama_token> out(1, t[0]);
            if (spec_wmax > 0) {
                // drafts z for steps s0, s0 + 1, ...: what is in flight stays, new ones go in behind it while they agree with it
                int front = 0, n_in = 0, n_res = 0;   // front: the newest step in flight
                auto extend = [&](int s0, const std::vector<llama_token> & z) {
                    for (size_t i = 0; i < z.size(); i++) {
                        const int g = s0 + (int) i; if (g >= n_gen || g > known + spec_w) break;
                        if (g <= front) { if (tk[g] != z[i]) break; continue; }
                        if (g != front + 1) break;
                        enter(g, z[i]); front = g; n_in++;
                    }
                };
                auto fill = [&] { if (dsp_path) return; std::vector<llama_token> z; for (int g = known + 1; g <= known + spec_w && oracle(g) >= 0; g++) z.push_back(oracle(g)); extend(known + 1, z); };
                fill();
                while (known < n_gen) {
                    hdr r; double t0 = now_ms(); const char * pl = read_msg(r); std::vector<llama_token> z((const llama_token *) pl, (const llama_token *) pl + r.n); t_wait += now_ms() - t0;
                    const bool valid = r.step < 0 || ep[r.step] == r.pad;
                    if (r.kind == 23) { if (valid) extend(r.step + 2, z); continue; }
                    if (r.kind != 2 || !valid || r.step != known) continue;
                    if (r.step < 0) continue;
                    known = r.step + 1; out.push_back(z[0]); n_res++;
                    steps.push_back({ now_ms(), (double) z[0], known <= front ? (tk[known] == z[0] ? 1.0 : 0.0) : -1.0 });
                    if (known >= n_gen) break;
                    if (known <= front && tk[known] == z[0]) n_hit++;
                    else {
                        if (known <= front) {
                            hdr h = { 21, 0, n_prompt + known, 0, 0, 0 }; if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, h.pos0, -1)) { fprintf(stderr, "stage 0: cannot take back position %d\n", h.pos0); exit(1); }
                            tx.put(pack(std::make_pair((const void *) &h, sizeof h))); n_rm++; epoch++;
                            for (int g = known; g <= front; g++) ep[g] = -1;
                        }
                        enter(known, z[0]); front = known;
                    }
                    fill();
                }
                n_draft = n_in;
            } else if (!mtp_path) draft(1, oracle(1));
            while (known < n_gen) {   // one draft in flight (the block protocol above has already reached the end)
                hdr r; double t0 = now_ms(); const char * pl = read_msg(r); llama_token x; memcpy(&x, pl, sizeof x); t_wait += now_ms() - t0;
                if (r.kind == 22) {   // draft of step r.step + 2, made on the result of r.step: useful if that step still stands
                    if (r.step < 0) { draft(1, x); continue; }
                    if (r.pad == epoch || (r.step <= known - 1 && ep[r.step] == r.pad)) draft(r.step + 2, x);
                    continue;
                }
                if (r.kind != 2 || ep[r.step] != r.pad || r.step != known) continue;   // the result of a token that was taken back
                known = r.step + 1; out.push_back(x);   // x: the true token of step `known`
                steps.push_back({ now_ms(), (double) x, ep[known] >= 0 ? (tk[known] == x ? 1.0 : 0.0) : -1.0 });
                if (known >= n_gen) break;
                if (ep[known] >= 0) {
                    if (tk[known] == x) n_hit++;
                    else {   // wrong: every stage forgets it, then the right one goes in
                        hdr h = { 21, 0, n_prompt + known, 0, 0, 0 }; if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, h.pos0, -1)) { fprintf(stderr, "stage 0: cannot take back position %d\n", h.pos0); exit(1); }
                        tx.put(pack(std::make_pair((const void *) &h, sizeof h))); n_rm++; epoch++;
                        for (int g = known; g < (int) ep.size(); g++) ep[g] = -1;
                        enter(known, x);
                    }
                } else enter(known, x);
                if (!mtp_path) draft(known + 1, oracle(known + 1));
            }
            const double dt = now_ms() - T1r; answer(T1r);
            for (size_t i = 0; i < out.size(); i++) printf(rd == 0 ? "SPEC_TOK 0 %d %d\n" : "SPEC_TOK%d 0 %d %d\n", rd == 0 ? (int) i - 1 : (int) rd, rd == 0 ? out[i] : (int) i - 1, out[i]);
            printf("DECODE round %d: %d tokens in %.1f ms, %.1f tok/s\n", (int) rd, n_gen, dt, n_gen * 1000.0 / dt);
            printf("SPEC drafts %d, right %d (%.1f%%), taken back %d; %d tokens\n", n_draft, n_hit, 100.0 * n_hit / std::max(1, n_hit + n_rm), n_rm, n_gen);
        }
        if (spec) {
        } else if (m > 1) {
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
                int q, g; const llama_token x = wait_tok(q, g); t[q] = x; if (P == 1) steps.push_back({ now_ms(), (double) x, -1.0 });
                if (g + 1 < n_gen) { hdr h = { 1, 1, n_prompt + g + 1, g + 1, q, 0 }; step(h, &t[q], nullptr); }
            }
        }
        t_tg = now_ms() - T1; if (!spec) answer(T1);
        if (S > 1) { hdr e = { 3, 0, 0, 0, 0, 0 }; tx.put(pack(std::make_pair((const void *) &e, sizeof e))); }
        printf("RESULT stages %d, sequences %d in %d groups: prefill %d tokens %.1f ms (%.1f tok/s, end to end), decode %.2f ms per step, %.1f tok/s over the %d sequences (%d steps)\n",
               S, P, G, P * n_prompt, t_pp, P * n_prompt * 1000.0 / t_pp, t_tg / std::max(1, n_gen), P * n_gen * 1000.0 / std::max(1e-9, t_tg), P, n_gen);
    } else {
        for (;;) {
            hdr h; double t0 = now_ms(); const char * pl = read_msg(h);
            if (h.kind == 3) { if (!last) tx.put(pack(std::make_pair((const void *) &h, sizeof h))); break; }
            if (h.kind == 24) {   // a new round
                llama_memory_seq_rm(llama_get_memory(ctx), 0, -1, -1); if (dc) llama_memory_seq_rm(llama_get_memory(dc), 0, -1, -1);
                if (last) fprintf(stderr, "DSPARK round: %d blocks, %.3f ms each; context rows %.1f ms; %d dead drafts skipped\n", n_dsp, t_dsp / std::max(1, n_dsp), t_dinj, n_dead);
                spec_w = std::min(spec_wmax, h.pos0); d_keep = h.step; d_pmin = h.pad / 1000.0f; d_epoch = 0; d_alive = true; d_expect = -1; d_until = -1; d_last.clear(); t_dsp = t_dinj = 0; n_dsp = n_dead = 0;
                tx.put(pack(std::make_pair((const void *) &h, sizeof h))); continue;
            }
            if (h.kind == 21) {
                if (!llama_memory_seq_rm(llama_get_memory(ctx), h.seq, h.pos0, -1)) { fprintf(stderr, "stage %d: cannot take back position %d\n", s, h.pos0); exit(1); }
                if (mctx) llama_memory_seq_rm(llama_get_memory(mctx), h.seq, h.pos0 + 1, -1);   // its entry for that position holds the true token
                if (!last) tx.put(pack(std::make_pair((const void *) &h, sizeof h)));
                continue;
            }
            if (h.kind >= 6) { int32_t next = -1; cache_op(h, next); tx.put(pack(std::make_pair((const void *) &h, sizeof h))); continue; }
            const int nh = h.kind == 4 ? 3 : 1;   // int32 arrays before the rows: tok, or seq, pos, tok
            if (h.kind == 4) { gseq.assign((const int32_t *) pl, (const int32_t *) pl + h.n); gpos.assign((const int32_t *) pl + h.n, (const int32_t *) pl + 2 * h.n); }
            tok.resize(h.n); memcpy(tok.data(), pl + sizeof(int32_t) * h.n * (nh - 1), sizeof(int32_t) * h.n);
            std::vector<float> in((size_t) h.n * n_embd_pipe);   // step() reuses rows for the output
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
    if (spec && last && spec_wmax > 0) fprintf(stderr, "DSPARK: %d blocks, %.3f ms each; context rows %.1f ms in all; %d dead drafts skipped by the last stage\n", n_dsp, t_dsp / std::max(1, n_dsp), t_dinj, n_dead);
    if (dc) { llama_batch_ext_free(db); llama_free(dc); llama_model_free(dm); }
    if (mctx) { fprintf(stderr, "MTP: %d drafts, %.3f ms each, prompt %.1f ms\n", n_mtp, t_mtp / std::max(1, n_mtp), t_mtp_pp); llama_batch_ext_free(mb); llama_free(mctx); llama_model_free(mm); }
    fflush(stdout);
    llama_batch_ext_free(b); llama_free(ctx); llama_model_free(model);
    ring.close_fds();
    return 0;
}
