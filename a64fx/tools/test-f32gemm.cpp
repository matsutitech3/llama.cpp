// test-f32gemm: the SVE f32 GEMM for prefill (ggml_f32_gemm, more than 16 tokens) against a double-precision reference:
// the MoE router (K=2048, M=256), the shared-expert gate (M=1) and ragged shapes, several thread counts.
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static std::mt19937 rng(11);
static float frand() { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); }

static int run(int64_t K, int64_t M, int64_t T, int nth) {
    ggml_init_params ip = { (size_t) (K * (M + T) + M * T) * 4 + (16u << 20), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M), * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
    for (int64_t i = 0; i < K * M; i++) ((float *) a->data)[i] = frand();
    for (int64_t i = 0; i < K * T; i++) ((float *) b->data)[i] = frand();
    ggml_tensor * y = ggml_mul_mat(ctx, a, b);
    ggml_cgraph * gf = ggml_new_graph(ctx); ggml_build_forward_expand(gf, y);
    ggml_graph_compute_with_ctx(ctx, gf, nth);
    double md = 0, mr = 0;
    for (int64_t t = 0; t < T; t++) for (int64_t m = 0; m < M; m++) {
        double r = 0; for (int64_t k = 0; k < K; k++) r += (double) ((float *) a->data)[m * K + k] * ((float *) b->data)[t * K + k];
        md = std::max(md, std::fabs(((float *) y->data)[t * M + m] - r)); mr = std::max(mr, std::fabs(r));
    }
    const double rel = md / mr; const bool ok = rel < 1e-5;
    printf("F32GEMM K=%lld M=%lld T=%lld nth=%d  max rel err %.2e  %s\n", (long long) K, (long long) M, (long long) T, nth, rel, ok ? "OK" : "FAIL");
    ggml_free(ctx);
    return ok ? 0 : 1;
}

int main() {
    int bad = 0;
    for (int nth : {1, 4, 6}) { bad += run(2048, 256, 61, nth); bad += run(2048, 1, 37, nth); bad += run(64, 7, 20, nth); bad += run(512, 130, 17, nth); }
    printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
    return bad != 0;
}
