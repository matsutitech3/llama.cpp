// batch-nll: does decoding several sequences in one batch cost quality? The same text is fed token by token (teacher forced), 8
// sequences, with 1 / 2 / 4 / 8 of them per batch; greedy tokens of a batch and of single tokens part at the first near tie, so
// this compares the log probability of the text's own next token at every position instead.
//   batch-nll MODEL TEXT [n_prompt=512] [n_steps=256] [threads=48]
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s MODEL TEXT [n_prompt] [n_steps] [threads]\n", argv[0]); return 1; }
    const int np = argc > 3 ? atoi(argv[3]) : 512, ns = argc > 4 ? atoi(argv[4]) : 256, th = argc > 5 ? atoi(argv[5]) : 48, P = 8;
    llama_backend_init();
    llama_model * model = llama_model_load_from_file(argv[1], llama_model_default_params());
    if (!model) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model); const int nv = llama_vocab_n_tokens(vocab);
    std::ifstream f(argv[2]); std::stringstream ss; ss << f.rdbuf(); const std::string text = ss.str();
    std::vector<llama_token> t(text.size() + 16);
    const int nt = llama_tokenize(vocab, text.c_str(), (int) text.size(), t.data(), (int) t.size(), true, false);
    if (nt < P * (np + ns + 1)) { fprintf(stderr, "text too short: %d tokens\n", nt); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = P * (np + ns + 16); cp.n_batch = cp.n_ubatch = 512; cp.n_threads = cp.n_threads_batch = th; cp.n_seq_max = P; cp.kv_unified = false;
    llama_context * ctx = llama_init_from_model(model, cp); if (!ctx) return 1;
    // how far does a change of the input in the last place go, always one token per batch? The rotary base times 1 + eps
    double base = 0; char key[128], val[128];
    for (int i = 0; i < llama_model_meta_count(model); i++) if (llama_model_meta_key_by_index(model, i, key, sizeof key) > 0 && strstr(key, ".rope.freq_base") && !strstr(key, "swa") && llama_model_meta_val_str_by_index(model, i, val, sizeof val) > 0) base = atof(val);
    printf("rotary base %g\n", base);
    llama_context * const ctx0 = ctx;
    llama_batch_ext * b = llama_batch_ext_init(ctx);
    auto add = [&](int q, int i, bool out) {
        const int idx = llama_batch_ext_add_token(b, q, t[q * (np + ns + 1) + i]); const llama_pos p = i;
        llama_batch_ext_set_pos(b, idx, &p); if (out) llama_batch_ext_set_output_logits(b, idx, true);
    };
    auto run = [&] { if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) { fprintf(stderr, "decode failed\n"); exit(1); } llama_synchronize(ctx); };
    std::vector<double> ref; std::vector<int> top_ref; std::vector<std::pair<int, std::vector<double>>> all;
    std::vector<std::vector<float>> first_l;   // all logits of the first forced step, per run
   
    for (int mm : { 1, 1, 2, 4, 8, -5, -4 }) {   // 1 twice: the run to run difference; -5, -4: one per batch, the base times 1 + 1e-5, 1 + 1e-4
                                               // (1e-5 moves the float factor between the rotary frequencies by about one unit in the last place, 1e-6 not at all)
        const int m = std::max(1, mm);
        if (mm < 0) {
            if (base == 0) break;
            if (ctx != ctx0) llama_free(ctx);
            llama_context_params c2 = cp; c2.rope_freq_base = (float) (base * (1 + std::pow(10.0, mm)));
            if (!(ctx = llama_init_from_model(model, c2))) return 1;
            llama_batch_ext_free(b); b = llama_batch_ext_init(ctx);
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        for (int q = 0; q < P; q++) for (int i = 0; i < np; i += 512) { llama_batch_ext_clear(b); for (int j = i; j < std::min(np, i + 512); j++) add(q, j, j == np - 1); run(); }
        std::vector<double> lp((size_t) P * ns); std::vector<int> top((size_t) P * ns);
        for (int s = 0; s < ns; s++) for (int q0 = 0; q0 < P; q0 += m) {
            llama_batch_ext_clear(b); for (int j = 0; j < m; j++) add(q0 + j, np + s, true);
            run();
            if (s == 0) { if (q0 == 0) first_l.emplace_back(); for (int j = 0; j < m; j++) { const float * l = llama_get_logits_ith(ctx, j); first_l.back().insert(first_l.back().end(), l, l + nv); } }
            for (int j = 0; j < m; j++) {
                const float * l = llama_get_logits_ith(ctx, j); const float mx = *std::max_element(l, l + nv); double z = 0;
                for (int v = 0; v < nv; v++) z += std::exp((double) l[v] - mx);
                const int q = q0 + j; lp[(size_t) q * ns + s] = l[t[q * (np + ns + 1) + np + s + 1]] - mx - std::log(z);
                top[(size_t) q * ns + s] = (int) (std::max_element(l, l + nv) - l);
            }
        }
        double nll = 0, d = 0, d2 = 0; int same = 0;
        const bool first = ref.empty(); if (first) { ref = lp; top_ref = top; }
        for (size_t i = 0; i < lp.size(); i++) { nll -= lp[i]; const double x = lp[i] - ref[i]; d += x; d2 += x * x; same += top[i] == top_ref[i]; }
        const double n = (double) lp.size(), md = d / n, se = std::sqrt(std::max(0.0, d2 / n - md * md) / n);
        printf("NLL %d per batch%s: %.5f per token, difference to 1 per batch %+.5f +- %.5f (standard error), rms %.4f, same first choice %.2f%%\n",
               m, first ? "" : mm == -5 ? ", rotary base times 1 + 1e-5" : mm == -4 ? ", rotary base times 1 + 1e-4" : m == 1 ? " again" : "", nll / n, -md, se, std::sqrt(d2 / n), 100.0 * same / n);
        fflush(stdout);
        all.push_back({ mm, lp });
    }
    // where the difference comes from: between which batch sizes, from the first step on (same memory, one decode) or growing
    for (size_t x = 1; x < all.size(); x++) for (size_t y = x + 1; y < all.size(); y++) {
        double r[4] = {0}; int c[4] = {0}; double e = 0, w = 0;
        for (int q = 0; q < P; q++) for (int s = 0; s < ns; s++) { const double d = all[x].second[(size_t) q * ns + s] - all[y].second[(size_t) q * ns + s]; const int k = s < 1 ? 0 : s < 16 ? 1 : s < 128 ? 2 : 3; r[k] += d * d; c[k]++; }
        for (size_t i = 0; i < first_l[x].size(); i++) { const double d = first_l[x][i] - first_l[y][i]; e += d * d; w += (double) first_l[x][i] * first_l[x][i]; }
        printf("PAIR %d and %d per batch: rms log p difference at step 0 / 1-15 / 16-127 / 128+: %.4f %.4f %.4f %.4f; logits of step 0: relative rms %.2e\n", all[x].first, all[y].first,
               std::sqrt(r[0] / std::max(1, c[0])), std::sqrt(r[1] / std::max(1, c[1])), std::sqrt(r[2] / std::max(1, c[2])), std::sqrt(r[3] / std::max(1, c[3])), std::sqrt(e / w));
    }
    llama_batch_ext_free(b); if (ctx != ctx0) llama_free(ctx); llama_free(ctx0); llama_model_free(model);
    return 0;
}
