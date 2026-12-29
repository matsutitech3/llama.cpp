// Do short passes give the logits of one long pass? Random tokens, no vocabulary needed:  pass-size MODEL [tokens 96] [threads 4] [sizes ...]
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0); const int n = argc > 2 ? atoi(argv[2]) : 96, nt = argc > 3 ? atoi(argv[3]) : 4; std::vector<int> sz; for (int i = 4; i < argc; i++) sz.push_back(atoi(argv[i])); if (sz.empty()) sz = { 48, 16, 12, 8, 7, 6, 5, 4, 3, 2, 1 };
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr); llama_backend_init();
    llama_model_kv_override kv[3] = {}; const char * a = getenv("PS_POOL"); if (a) { snprintf(kv[0].key, sizeof kv[0].key, "%s.pooling_type", a); kv[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT; kv[0].val_i64 = 0; }
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0; if (a) mp.kv_overrides = kv; auto * m = llama_model_load_from_file(argv[1], mp); if (!m) return 1;
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m)); std::vector<llama_token> t(n); srand(7); for (auto & x : t) x = rand() % nv;
    std::vector<float> ref; int bad = 0; sz.insert(sz.begin(), n);
    for (size_t s = 0; s < sz.size(); s++) for (int rep = 0; rep < (s ? 2 : 1); rep++) {
        auto cp = llama_context_default_params(); cp.n_ctx = 2 * n; cp.n_batch = n; cp.n_ubatch = n; cp.n_threads = cp.n_threads_batch = nt; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; auto * c = llama_init_from_model(m, cp); if (!c) return 1;
        std::vector<float> o; for (int i = 0; i < n; i += sz[s]) { const int k = std::min(sz[s], n - i); auto b = llama_batch_init(k, 0, 1); b.n_tokens = k; for (int j = 0; j < k; j++) { b.token[j] = t[i + j]; b.pos[j] = i + j; b.n_seq_id[j] = 1; b.seq_id[j][0] = 0; b.logits[j] = 1; }
            if (llama_decode(c, b)) return 1; for (int j = 0; j < k; j++) { const float * l = llama_get_logits_ith(c, j); o.insert(o.end(), l, l + nv); } llama_batch_free(b); }
        llama_free(c); if (!s) { ref = o; if (const char * f = getenv("PS_DUMP")) { FILE * h = fopen(f, "wb"); fwrite(o.data(), 4, o.size(), h); fclose(h); }
            if (const char * f = getenv("PS_REF")) { FILE * h = fopen(f, "rb"); if (!h || fread(ref.data(), 4, ref.size(), h) != ref.size()) { puts("PS_REF does not fit"); return 1; } fclose(h); double e = 0, r = 0; for (size_t i = 0; i < o.size(); i++) { const double d = o[i] - ref[i]; e += d * d; r += (double) ref[i] * ref[i]; } printf("one pass against the reference file: difference %.2e\n", sqrt(e / r)); } continue; }
        double e = 0, r = 0; int first = -1; for (int i = 0; i < n; i++) { double ei = 0, ri = 0; for (int v = 0; v < nv; v++) { const double d = o[(size_t) i * nv + v] - ref[(size_t) i * nv + v]; ei += d * d; ri += (double) ref[(size_t) i * nv + v] * ref[(size_t) i * nv + v]; } if (first < 0 && !(ei < 1e-4 * ri)) first = i; e += ei; r += ri; }
        const double x = sqrt(e / r); printf("%3d tokens a pass: difference %.2e, first wrong token %d\n", sz[s], x, first); bad += !(x < 2e-2);
    }
    puts(bad ? "DIFFERENT" : "ALL ALIKE"); return bad != 0;
}
