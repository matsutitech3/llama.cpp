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
#include <cstring>

static std::mt19937 rng(91);
static float frand() { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); }

static int run(int D, int H, int T, int NKV, int nth, bool kf16 = false) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_init_params ip = { 16 << 20, nullptr, true };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * q = ggml_new_tensor_3d(c, GGML_TYPE_F32, D, H, T);
    ggml_tensor * k = ggml_new_tensor_3d(c, kf16 ? GGML_TYPE_F16 : GGML_TYPE_F32, D, 1, NKV);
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
    if (kf16) {
        std::vector<ggml_fp16_t> kh(kf.size()); ggml_fp32_to_fp16_row(kf.data(), kh.data(), kf.size()); ggml_fp16_to_fp32_row(kh.data(), kf.data(), kf.size());
        ggml_backend_tensor_set(k, kh.data(), 0, kh.size() * 2);
    } else ggml_backend_tensor_set(k, kf.data(), 0, kf.size() * 4);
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
    const bool h16 = H == 4 && T >= 16 && !(getenv("GGML_LI_H16") && atoi(getenv("GGML_LI_H16")) == 0), ok = rel < (h16 ? 3e-3 : 1e-5) && bad_inf == 0;
    printf("LI D=%d H=%d T=%d NKV=%d nth=%d rel_rms=%.2e max_abs=%.2e bad_inf=%d %s\n", D, H, T, NKV, nth, rel, mx, bad_inf, ok ? "OK" : "FAIL");
    ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    return ok ? 0 : 1;
}

// LI-IND: keys read in place (f16 cache rows raw | pooled, the pooled half, rows picked by an index) vs the gathered form
// (get_rows to f32, then the indexer): the scores must be identical bit for bit; with LI_BENCH_REPS, the time of each
// parts: the tokens are of different sequences, token t sees the t-th part of the keys only (a batch of users in the pipeline)
static int run_ind(int D, int H, int T, int NROWS, int NSEL, int nth, bool parts = false) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_init_params ip = { 16 << 20, nullptr, true };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * q  = ggml_new_tensor_3d(c, GGML_TYPE_F32, D, H, T);
    ggml_tensor * ks = ggml_new_tensor_2d(c, GGML_TYPE_F16, 2 * D, NROWS);
    ggml_tensor * kr = ggml_view_2d(c, ks, D, NROWS, ks->nb[1], ggml_row_size(GGML_TYPE_F16, D));
    ggml_tensor * ix = ggml_new_tensor_1d(c, GGML_TYPE_I32, NSEL);
    ggml_tensor * w  = ggml_new_tensor_2d(c, GGML_TYPE_F32, H, T);
    ggml_tensor * m  = ggml_new_tensor_2d(c, GGML_TYPE_F16, NSEL, T);
    ggml_tensor * kg = ggml_reshape_3d(c, ggml_get_rows(c, kr, ix), D, 1, NSEL);
    ggml_tensor * o1 = ggml_lightning_indexer_ind(c, q, kr, ix, w, m);
    ggml_tensor * o2 = ggml_lightning_indexer(c, q, kg, w, m);
    ggml_cgraph * g1 = ggml_new_graph(c); ggml_build_forward_expand(g1, o1);
    ggml_cgraph * g2 = ggml_new_graph(c); ggml_build_forward_expand(g2, o2);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
    std::vector<float> qf((size_t) D * H * T), wf((size_t) H * T);
    for (auto & x : qf) x = frand();
    for (auto & x : wf) x = 1.0f / std::sqrt((float) D) * (0.5f + 0.5f * std::fabs(frand()));
    std::vector<ggml_fp16_t> kh((size_t) 2 * D * NROWS);
    for (auto & x : kh) x = ggml_fp32_to_fp16(frand());
    std::vector<int32_t> idx(NSEL);
    for (int j = 0; j < NSEL; j++) idx[j] = (int32_t) ((j * 4 + 3 + (j % 7 == 0 ? 1 : 0)) % NROWS);
    std::vector<ggml_fp16_t> mk((size_t) NSEL * T);
    for (int t = 0; t < T; t++) for (int j = 0; j < NSEL; j++)
        mk[(size_t) t * NSEL + j] = ggml_fp32_to_fp16((parts ? j < NSEL * t / T || j >= NSEL * (t + 1) / T - t : j > NSEL - T + t) || j % 53 == 5 ? -INFINITY : 0.0f);
    ggml_backend_tensor_set(q, qf.data(), 0, qf.size() * 4);
    ggml_backend_tensor_set(ks, kh.data(), 0, kh.size() * 2);
    ggml_backend_tensor_set(ix, idx.data(), 0, idx.size() * 4);
    ggml_backend_tensor_set(w, wf.data(), 0, wf.size() * 4);
    ggml_backend_tensor_set(m, mk.data(), 0, mk.size() * 2);
    ggml_backend_graph_compute(be, g1); ggml_backend_graph_compute(be, g2);
    std::vector<float> a((size_t) NSEL * T), b((size_t) NSEL * T);
    ggml_backend_tensor_get(o1, a.data(), 0, a.size() * 4); ggml_backend_tensor_get(o2, b.data(), 0, b.size() * 4);
    const bool same = memcmp(a.data(), b.data(), a.size() * 4) == 0;
    printf("LI-IND%s D=%d H=%d T=%d rows=%d sel=%d nth=%d: %s\n", parts ? " (sequences)" : "", D, H, T, NROWS, NSEL, nth, same ? "identical to the gathered form" : "FAIL (differs)");
    if (const char * e = getenv("LI_BENCH_REPS")) {
        const int reps = atoi(e);
        for (ggml_cgraph * g : { g1, g2 }) {
            for (int r = 0; r < 3; r++) ggml_backend_graph_compute(be, g);
            const int64_t t0 = ggml_time_us();
            for (int r = 0; r < reps; r++) ggml_backend_graph_compute(be, g);
            printf("LI_BENCH %s D=%d H=%d T=%d sel=%d nth=%d: %.1f us per call\n", g == g1 ? "in-place" : "gather+indexer", D, H, T, NSEL, nth, (double) (ggml_time_us() - t0) / reps);
        }
    }
    ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    return same ? 0 : 1;
}

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    int bad = 0;
    if (getenv("LI_TEST_H16")) { bad = 0; for (int nth : {1, 4}) { bad += run(128, 4, 16, 300, nth); bad += run(128, 4, 37, 1000, nth); bad += run(128, 4, 20, 517, nth, true); bad += run(64, 4, 21, 33, nth); } printf(bad ? "FAILED %d\n" : "ALL OK\n", bad); return bad != 0; }
    if (getenv("LI_BENCH_PP")) { for (int n : {4096, 16384, 32768, 62000}) run(128, 4, 512, n, 48); return 0; }
    for (int nth : {1, 5, 8}) {   // f16 keys (NemoChonk): prompts in groups of 8 tokens, decode
        bad += run(128, 32, 37, 300, nth, true); bad += run(128, 16, 16, 33, nth, true); bad += run(128, 40, 21, 517, nth, true); bad += run(48, 64, 24, 130, nth, true);
        bad += run(128, 64, 37, 300, nth, true); bad += run(128, 64, 24, 400, nth, true); bad += run(48, 32, 18, 25, nth, true); bad += run(256, 64, 16, 40, nth, true);   // LI-GEMM
        bad += run(256, 8, 39, 517, nth, true); bad += run(256, 8, 32, 300, nth, true); bad += run(128, 4, 37, 300, nth, true); bad += run(128, 2, 131, 70, nth, true); bad += run(128, 5, 20, 100, nth, true);
        bad += run(128, 32, 1, 1000, nth, true); bad += run(128, 32, 3, 517, nth, true); bad += run(128, 4, 1, 300, nth, true);
    }
    if (getenv("LI_BENCH_F16")) { run(128, 64, 1024, 6144, 48, true); run(128, 64, 1024, 16384, 48, true); run(256, 8, 1024, 6144, 48, true); run(128, 64, 1, 32768, 48, true); }
    if (getenv("LI_TEST_F16")) { printf(bad ? "FAILED %d\n" : "ALL OK\n", bad); return bad != 0; }
    for (int nth : {1, 7, 48}) {
        bad += run(128, 32, 37, 300, nth); bad += run(128, 64, 20, 129, nth); bad += run(64, 16, 9, 70, nth);
        bad += run(128, 8, 33, 33, nth); bad += run(128, 40, 5, 517, nth);
        bad += run_ind(128, 4, 1, 4000, 1000, nth); bad += run_ind(128, 4, 3, 4000, 517, nth); bad += run_ind(128, 8, 2, 3000, 700, nth); bad += run_ind(128, 4, 2, 9000, 4000, nth, true); bad += run_ind(128, 4, 3, 9000, 2101, nth, true); bad += run_ind(128, 4, 8, 9000, 700, nth, true); bad += run(128, 4, 1, 1000, nth); bad += run(128, 4, 3, 517, nth); bad += run(128, 4, 37, 300, nth); bad += run(128, 4, 64, 1000, nth); bad += run(128, 8, 20, 129, nth); bad += run(128, 2, 17, 70, nth);   // LI-TB
        bad += run(128, 32, 1, 4100, nth); bad += run(128, 64, 2, 1000, nth); bad += run(128, 32, 1, 70, nth);   // decode: keys split
    }
    if (getenv("LI_BENCH_REPS")) { run(128, 32, 1024, 2048, 48); run(128, 64, 1024, 2048, 48); run(128, 4, 1024, 8768, 48); run_ind(128, 4, 1, 131328, 32832, 48); run_ind(128, 4, 2, 262400, 65600, 48, true); }
    printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
    return bad != 0;
}
