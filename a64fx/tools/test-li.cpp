// Correctness test: lightning indexer (GGML_LI_T=1 SVE kernel or the stock loop) vs a double-precision reference.
// score[t][j] = sum_h w[t][h] * relu(q[t][h] . k[j]) + mask[t][j]; f32 q / k / w, causal f16 mask.
// LI_BENCH_REPS=n: also time the node.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static std::mt19937 rng(91);
static float frand() { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); }

static int run(int D, int H, int T, int NKV, int nth) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_init_params ip = { 16 << 20, nullptr, true };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * q = ggml_new_tensor_3d(c, GGML_TYPE_F32, D, H, T);
    ggml_tensor * k = ggml_new_tensor_3d(c, GGML_TYPE_F32, D, 1, NKV);
    ggml_tensor * w = ggml_new_tensor_2d(c, GGML_TYPE_F32, H, T);
    ggml_tensor * m = ggml_new_tensor_2d(c, GGML_TYPE_F16, NKV, T);
    ggml_tensor * o = ggml_lightning_indexer(c, q, k, w, m);
    ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, o);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
    std::vector<float> qf((size_t) D * H * T), kf((size_t) D * NKV), wf((size_t) H * T);
    for (auto & x : qf) x = frand();
    for (auto & x : kf) x = frand();
    for (auto & x : wf) x = 1.0f / std::sqrt((float) D) * (0.5f + 0.5f * std::fabs(frand()));
    std::vector<ggml_fp16_t> mk((size_t) NKV * T);
    for (int t = 0; t < T; t++) for (int j = 0; j < NKV; j++)
        mk[(size_t) t * NKV + j] = ggml_fp32_to_fp16(j > NKV - T + t ? -INFINITY : 0.0f);
    ggml_backend_tensor_set(q, qf.data(), 0, qf.size() * 4);
    ggml_backend_tensor_set(k, kf.data(), 0, kf.size() * 4);
    ggml_backend_tensor_set(w, wf.data(), 0, wf.size() * 4);
    ggml_backend_tensor_set(m, mk.data(), 0, mk.size() * 2);
    ggml_backend_graph_compute(be, g);
    if (const char * e = getenv("LI_BENCH_REPS")) {
        const int reps = atoi(e);
        for (int r = 0; r < 5; r++) ggml_backend_graph_compute(be, g);
        const int64_t t0 = ggml_time_us();
        for (int r = 0; r < reps; r++) ggml_backend_graph_compute(be, g);
        printf("LI_BENCH D=%d H=%d T=%d NKV=%d nth=%d: %.1f us per call\n", D, H, T, NKV, nth, (double) (ggml_time_us() - t0) / reps);
    }
    std::vector<float> out((size_t) NKV * T); ggml_backend_tensor_get(o, out.data(), 0, out.size() * 4);
    double se = 0, sr = 0, mx = 0; int bad_inf = 0;
    for (int t = 0; t < T; t++) for (int j = 0; j < NKV; j++) {
        const bool masked = j > NKV - T + t;
        const float got = out[(size_t) t * NKV + j];
        if (masked) { if (got != -INFINITY) bad_inf++; continue; }
        double s = 0;
        for (int h = 0; h < H; h++) {
            double d = 0;
            for (int i = 0; i < D; i++) d += (double) qf[((size_t) t * H + h) * D + i] * kf[(size_t) j * D + i];
            s += wf[(size_t) t * H + h] * std::max(d, 0.0);
        }
        se += (got - s) * (got - s); sr += s * s; mx = std::max(mx, std::fabs(got - s));
    }
    const double rel = std::sqrt(se / std::max(sr, 1e-30));
    const bool ok = rel < 1e-5 && bad_inf == 0;
    printf("LI D=%d H=%d T=%d NKV=%d nth=%d rel_rms=%.2e max_abs=%.2e bad_inf=%d %s\n", D, H, T, NKV, nth, rel, mx, bad_inf, ok ? "OK" : "FAIL");
    ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    return ok ? 0 : 1;
}

int main() {
    int bad = 0;
    for (int nth : {1, 7, 48}) {
        bad += run(128, 32, 37, 300, nth); bad += run(128, 64, 20, 129, nth); bad += run(64, 16, 9, 70, nth);
        bad += run(128, 8, 33, 33, nth); bad += run(128, 40, 5, 517, nth);
        bad += run(128, 4, 1, 1000, nth); bad += run(128, 4, 3, 517, nth); bad += run(128, 4, 37, 300, nth); bad += run(128, 4, 64, 1000, nth); bad += run(128, 8, 20, 129, nth); bad += run(128, 2, 17, 70, nth);   // LI-TB
        bad += run(128, 32, 1, 4100, nth); bad += run(128, 64, 2, 1000, nth); bad += run(128, 32, 1, 70, nth);   // decode: keys split
    }
    if (getenv("LI_BENCH_REPS")) { run(128, 32, 1024, 2048, 48); run(128, 64, 1024, 2048, 48); run(128, 4, 1024, 8768, 48); }
    printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
    return bad != 0;
}
