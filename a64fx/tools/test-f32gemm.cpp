// f32 x f32 MUL_MAT (prefill sizes) against a double reference; GGML_F32GEMM=1 (dot tiles) or 2 (outer product, cached W^T).
// Two graph runs per case: the second hits the transposed-weight cache.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
static std::mt19937 rng(7);
static int run(int K, int M, int T, int nth) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_init_params ip = { 16 << 20, nullptr, true };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * w = ggml_new_tensor_2d(c, GGML_TYPE_F32, K, M), * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, K, T);
    ggml_tensor * o = ggml_mul_mat(c, w, x);
    ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, o);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
    std::vector<float> wf((size_t) K * M), xf((size_t) K * T);
    std::uniform_real_distribution<float> u(-1, 1);
    for (auto & v : wf) v = u(rng); for (auto & v : xf) v = u(rng);
    ggml_backend_tensor_set(w, wf.data(), 0, wf.size() * 4); ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);
    ggml_backend_graph_compute(be, g); ggml_backend_graph_compute(be, g);
    if (const char * e = getenv("F32GEMM_BENCH")) {
        const int reps = atoi(e); const int64_t t0 = ggml_time_us();
        for (int r = 0; r < reps; r++) ggml_backend_graph_compute(be, g);
        const double us = (double) (ggml_time_us() - t0) / reps;
        printf("BENCH K=%d M=%d T=%d nth=%d: %.1f us, %.2f TFLOPS\n", K, M, T, nth, us, 2.0 * K * M * T / us * 1e-6);
    }
    std::vector<float> out((size_t) M * T); ggml_backend_tensor_get(o, out.data(), 0, out.size() * 4);
    double se = 0, sr = 0;
    for (int t = 0; t < T; t++) for (int m = 0; m < M; m++) {
        double s = 0; for (int k = 0; k < K; k++) s += (double) wf[(size_t) m * K + k] * xf[(size_t) t * K + k];
        const double d = out[(size_t) t * M + m] - s; se += d * d; sr += s * s;
    }
    const double rel = std::sqrt(se / sr); const bool ok = rel < 1e-6;
    printf("F32GEMM K=%d M=%d T=%d nth=%d rel_rms=%.2e %s\n", K, M, T, nth, rel, ok ? "OK" : "FAIL");
    ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    return ok ? 0 : 1;
}
int main() {
    int bad = 0;
    for (int nth : {1, 7}) { bad += run(16, 1025, 301, nth); bad += run(64, 2304, 67, nth); bad += run(64, 40, 2003, nth); }   // small K, lanes = rows
    if (getenv("F32GEMM_SK_ONLY")) { printf(bad ? "FAILED %d\n" : "ALL OK\n", bad); return bad != 0; }
    for (int nth : {1, 7, 8}) { bad += run(3072, 512, 38, nth); bad += run(2560, 37, 20, nth); }   // K in blocks
    if (getenv("F32GEMM_QUICK")) { printf(bad ? "FAILED %d\n" : "ALL OK\n", bad); return bad != 0; }
    for (int nth : {1, 7, 48}) { bad += run(2048, 256, 37, nth); bad += run(512, 64, 33, nth); bad += run(256, 32, 20, nth); }
    if (getenv("F32GEMM_BENCH")) run(2048, 256, 1024, 48);
    printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
    return bad != 0;
}
