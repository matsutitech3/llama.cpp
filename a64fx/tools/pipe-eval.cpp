// pipe-eval: pipeline stages in one process (PIPELINE-PLAN.md, P1). The model's main layers are cut into stages, one
// llama_context each (llama_set_pipe_stage); every stage gets the batch's tokens and the residual stream that the stage before
// it left (state embedding, f32), the last stage makes the logits. The same prompt and the same continuation go through a
// whole-model context first; the tool reports the largest logit difference and the greedy-token agreement at every step,
// and the time per stage.
//
//   pipe-eval MODEL CUTS [n_prompt=2048] [n_gen=32] [threads=48] [n_batch=1024] [prompt.txt]
//   CUTS: layer indices where a new stage starts, e.g. 20 (two stages) or 10,20,30 (four)
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static llama_context * make_ctx(llama_model * model, int n_ctx, int n_batch, int threads, int l0, int l1) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_batch;
    cp.n_ubatch = n_batch;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.n_seq_max = 1;
    // P2: the stage is a context parameter, so its memory holds its own layers only; PIPE_EVAL_SET=1: the P1 path
    // (whole-model memory, llama_set_pipe_stage after creation)
    static const bool set_after = getenv("PIPE_EVAL_SET") && atoi(getenv("PIPE_EVAL_SET")) != 0;
    if (!set_after) { cp.pipe_layer_begin = l0; cp.pipe_layer_end = l1; }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); exit(1); }
    if (set_after && (l0 > 0 || l1 >= 0) && !llama_set_pipe_stage(ctx, l0, l1)) { fprintf(stderr, "stage [%d,%d) refused\n", l0, l1); exit(1); }
    return ctx;
}

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s MODEL CUTS [n_prompt] [n_gen] [threads] [n_batch] [prompt.txt]\n", argv[0]); return 1; }
    const char * mpath = argv[1];
    std::vector<int> cuts;
    { std::stringstream ss(argv[2]); std::string t; while (std::getline(ss, t, ',')) if (!t.empty()) cuts.push_back(atoi(t.c_str())); }
    const int n_prompt = argc > 3 ? atoi(argv[3]) : 2048;
    const int n_gen    = argc > 4 ? atoi(argv[4]) : 32;
    const int threads  = argc > 5 ? atoi(argv[5]) : 48;
    const int n_batch  = argc > 6 ? atoi(argv[6]) : 1024;
    const char * ppath = argc > 7 ? argv[7] : nullptr;

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(mpath, mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_embd_pipe = llama_model_n_embd_pipe(model);
    const int n_ctx = n_prompt + n_gen + 16;

    // prompt: the file's tokens (first n_prompt) or a fixed pseudo-random sequence
    std::vector<llama_token> prompt;
    if (ppath) {
        std::ifstream f(ppath); std::stringstream b; b << f.rdbuf(); std::string text = b.str();
        prompt.resize(text.size() + 16);
        int n = llama_tokenize(vocab, text.c_str(), (int) text.size(), prompt.data(), (int) prompt.size(), true, false);
        prompt.resize(std::max(0, std::min(n, n_prompt)));
    }
    if ((int) prompt.size() < n_prompt) {
        srand(1234);
        while ((int) prompt.size() < n_prompt) prompt.push_back(n_vocab > 4000 ? 1000 + rand() % (n_vocab - 2000) : rand() % n_vocab);
    }

    // whole model: prompt, then n_gen greedy steps; keep the logits of the last prompt token and of every step
    std::vector<std::vector<float>> ref_logits;
    std::vector<llama_token> gen;
    double t_ref_pp = 0, t_ref_tg = 0;
    {
        llama_context * ctx = make_ctx(model, n_ctx, n_batch, threads, 0, -1);
        llama_batch_ext * b = llama_batch_ext_init(ctx);
        auto run = [&](const llama_token * tok, int n, int pos0) {
            llama_batch_ext_clear(b);
            for (int i = 0; i < n; i++) {
                const int idx = llama_batch_ext_add_token(b, 0, tok[i]);
                const llama_pos p = pos0 + i; llama_batch_ext_set_pos(b, idx, &p);
                if (i == n - 1) llama_batch_ext_set_output_logits(b, idx, true);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "ref decode failed\n"); exit(1); }
            const float * lg = llama_get_logits_ith(ctx, n - 1);
            return std::vector<float>(lg, lg + n_vocab);
        };
        double t0 = now_ms();
        std::vector<float> lg;
        for (int p = 0; p < n_prompt; p += n_batch) lg = run(prompt.data() + p, std::min(n_batch, n_prompt - p), p);
        t_ref_pp = now_ms() - t0;
        ref_logits.push_back(lg);
        t0 = now_ms();
        for (int g = 0; g < n_gen; g++) {
            const llama_token t = (llama_token) (std::max_element(lg.begin(), lg.end()) - lg.begin());
            gen.push_back(t);
            lg = run(&t, 1, n_prompt + g);
            ref_logits.push_back(lg);
        }
        t_ref_tg = now_ms() - t0;
        llama_batch_ext_free(b);
        llama_free(ctx);
    }
    printf("whole model: pp%d %.1f ms (%.1f tok/s), %d decode steps %.2f ms/token\n", n_prompt, t_ref_pp, n_prompt * 1000.0 / t_ref_pp,
           n_gen, t_ref_tg / std::max(1, n_gen));

    // stages
    std::vector<int> bounds = { 0 };
    for (int c : cuts) bounds.push_back(c);
    bounds.push_back(-1);
    const int S = (int) bounds.size() - 1;
    std::vector<llama_context *> ctx(S);
    std::vector<llama_batch_ext *> bat(S);
    for (int s = 0; s < S; s++) {
        ctx[s] = make_ctx(model, n_ctx, n_batch, threads, bounds[s], bounds[s + 1]);
        bat[s] = llama_batch_ext_init(ctx[s]);
    }
    std::vector<double> t_pp(S, 0), t_tg(S, 0);
    std::vector<float> stream;   // [n, n_embd_pipe] the residual between two stages
    auto run_stages = [&](const llama_token * tok, int n, int pos0, std::vector<double> & tacc) {
        for (int s = 0; s < S; s++) {
            llama_batch_ext * b = bat[s];
            llama_batch_ext_clear(b);
            for (int i = 0; i < n; i++) {
                const int idx = llama_batch_ext_add_token(b, 0, tok[i]);
                const llama_pos p = pos0 + i; llama_batch_ext_set_pos(b, idx, &p);
                if (s > 0) {
                    llama_embd e = { stream.data() + (size_t) i * n_embd_pipe, 1, (size_t) n_embd_pipe };
                    if (!llama_batch_ext_set_embd_state(b, idx, e)) { fprintf(stderr, "stage %d: state refused\n", s); exit(1); }
                }
                if (i == n - 1) llama_batch_ext_set_output_logits(b, idx, true);
            }
            const double t0 = now_ms();
            if (llama_process(ctx[s], LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "stage %d decode failed\n", s); exit(1); }
            if (s < S - 1) {
                stream.resize((size_t) n * n_embd_pipe);
                for (int i = 0; i < n; i++) {
                    const float * r = llama_get_embeddings_nextn_ith(ctx[s], i);
                    if (!r) { fprintf(stderr, "stage %d: no stream row %d\n", s, i); exit(1); }
                    memcpy(stream.data() + (size_t) i * n_embd_pipe, r, sizeof(float) * n_embd_pipe);
                }
            } else {
                (void) llama_get_logits_ith(ctx[s], n - 1);
            }
            tacc[s] += now_ms() - t0;
        }
        const float * lg = llama_get_logits_ith(ctx[S - 1], n - 1);
        return std::vector<float>(lg, lg + n_vocab);
    };
    double worst = 0; int agree = 0, total = 0;
    auto compare = [&](const std::vector<float> & a, const std::vector<float> & r, int step) {
        double m = 0;
        for (int i = 0; i < n_vocab; i++) m = std::max(m, (double) std::fabs(a[i] - r[i]));
        const int aa = (int) (std::max_element(a.begin(), a.end()) - a.begin());
        const int ra = (int) (std::max_element(r.begin(), r.end()) - r.begin());
        worst = std::max(worst, m); agree += aa == ra; total++;
        if (step < 3 || m > 0) printf("  step %3d: max|dlogit| %.3e, argmax %s\n", step, m, aa == ra ? "same" : "DIFFERENT");
    };
    std::vector<float> lg;
    for (int p = 0; p < n_prompt; p += n_batch) lg = run_stages(prompt.data() + p, std::min(n_batch, n_prompt - p), p, t_pp);
    compare(lg, ref_logits[0], -1);
    for (int g = 0; g < n_gen; g++) {   // teacher-forced with the whole model's greedy tokens, so the steps line up
        lg = run_stages(&gen[g], 1, n_prompt + g, t_tg);
        compare(lg, ref_logits[g + 1], g);
    }
    printf("stages %d (cuts %s): worst max|dlogit| %.3e over %d steps, greedy argmax agreement %d/%d\n", S, argv[2], worst, total, agree, total);
    for (int s = 0; s < S; s++) {
        printf("  stage %d layers [%d,%d): prefill %.1f ms (%.1f%%), decode %.2f ms/token (%.1f%%)\n", s, bounds[s],
               bounds[s + 1] < 0 ? -1 : bounds[s + 1], t_pp[s], 100.0 * t_pp[s] / t_ref_pp, t_tg[s] / std::max(1, n_gen),
               100.0 * t_tg[s] / std::max(1e-9, t_ref_tg));
    }
    for (int s = 0; s < S; s++) { llama_batch_ext_free(bat[s]); llama_free(ctx[s]); }
    llama_model_free(model);
    printf("PIPE_EVAL %s\n", worst == 0 ? "EXACT" : (agree == total ? "ARGMAX_SAME" : "MISMATCH"));
    return 0;
}
