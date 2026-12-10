// Barrier / tiny-node-chain correctness: long alternating chains of tiny elementwise nodes (thread 0 alone, no barriers between them)
// and parallel matmul nodes, compared with a double-precision reference. Run with several thread counts and GGML_HBAR / GGML_TINY settings.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <chrono>
#include <cstring>
#include <vector>

// Barrier / node-overhead microbenchmark: chain of 3000 dependent ADD nodes; ne=16384 (parallel, one barrier per node) and ne=2048 (tiny-chain eligible).
// usage: test-sync bench [nth...]   (set GGML_HBAR / GGML_TINY in the environment)
static int bench_main(int argc, char ** argv) {
    std::vector<int> nths = {48};
    if (argc > 2) { nths.clear(); for (int i = 2; i < argc; i++) nths.push_back(atoi(argv[i])); }
    for (int nth : nths) for (int ne : {16384, 2048}) {
        const int N = 3000;
        ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
        ggml_init_params ip = { 64 << 20, nullptr, true };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * x0 = ggml_new_tensor_1d(c, GGML_TYPE_F32, ne), * cst = ggml_new_tensor_1d(c, GGML_TYPE_F32, ne);
        ggml_tensor * x = x0;
        for (int i = 0; i < N; i++) x = ggml_add(c, x, cst);
        ggml_cgraph * g = ggml_new_graph_custom(c, 8192, false); ggml_build_forward_expand(g, x);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
        std::vector<float> z(ne, 0.f), o(ne, 1e-6f);
        ggml_backend_tensor_set(x0, z.data(), 0, ne * 4); ggml_backend_tensor_set(cst, o.data(), 0, ne * 4);
        for (int w = 0; w < 5; w++) ggml_backend_graph_compute(be, g);
        double best = 1e30, sum = 0; const int R = 30;
        for (int r = 0; r < R; r++) {
            auto t0 = std::chrono::steady_clock::now(); ggml_backend_graph_compute(be, g);
            double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N;
            best = std::min(best, us); sum += us;
        }
        printf("BENCH nth=%d ne=%d hbar=%s tiny=%s  us/node best=%.2f mean=%.2f\n", nth, ne, getenv("GGML_HBAR") ? getenv("GGML_HBAR") : "def", getenv("GGML_TINY") ? getenv("GGML_TINY") : "def", best, sum / R);
        ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc > 1 && !strcmp(argv[1], "bench")) { setvbuf(stdout, nullptr, _IOLBF, 0); return bench_main(argc, argv); }
    const int LAYERS_ARG = argc > 1 ? atoi(argv[1]) : 60, REPS = argc > 2 ? atoi(argv[2]) : 40;
    std::vector<int> nths = {1, 4, 8, 12, 48};
    if (argc > 3) { nths.clear(); for (int i = 3; i < argc; i++) nths.push_back(atoi(argv[i])); }
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::mt19937 rng(1);
    auto fr = [&] { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); };
    int bad = 0;
    for (int nth : nths) {
        const int D = 96, LAYERS = LAYERS_ARG;
        ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
        ggml_init_params ip = { 256 << 20, nullptr, true };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * x0 = ggml_new_tensor_1d(c, GGML_TYPE_F32, D);
        ggml_tensor * cst = ggml_new_tensor_1d(c, GGML_TYPE_F32, D);
        std::vector<ggml_tensor *> W;
        for (int l = 0; l < LAYERS; l++) W.push_back(ggml_new_tensor_2d(c, GGML_TYPE_F32, D, D));
        ggml_tensor * x = x0;
        for (int l = 0; l < LAYERS; l++) {
            x = ggml_mul_mat(c, W[l], x);                 // parallel node
            x = ggml_scale(c, x, 0.5f);                   // tiny chain
            x = ggml_add(c, x, cst);
            x = ggml_silu(c, x);
            x = ggml_mul(c, x, cst);
            x = ggml_add(c, x, x0);
            x = ggml_soft_max(c, ggml_reshape_2d(c, x, D / 2, 2));   // tiny, then back
            x = ggml_reshape_1d(c, x, D);
            x = ggml_scale(c, x, 4.0f);
        }
        ggml_cgraph * g = ggml_new_graph_custom(c, 8192, false); ggml_build_forward_expand(g, x);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
        std::vector<float> xv(D), cv(D); for (auto & v : xv) v = fr(); for (auto & v : cv) v = 0.3f * fr();
        ggml_backend_tensor_set(x0, xv.data(), 0, D * 4); ggml_backend_tensor_set(cst, cv.data(), 0, D * 4);
        std::vector<std::vector<float>> Wv(LAYERS, std::vector<float>(D * D));
        for (int l = 0; l < LAYERS; l++) { for (auto & v : Wv[l]) v = fr() / std::sqrt((float) D) ; ggml_backend_tensor_set(W[l], Wv[l].data(), 0, D * D * 4); }
        double maxrel = 0;
        for (int rep = 0; rep < REPS; rep++) {
            ggml_backend_graph_compute(be, g);
            std::vector<float> out(D); ggml_backend_tensor_get(x, out.data(), 0, D * 4);
            std::vector<double> r(xv.begin(), xv.end());
            for (int l = 0; l < LAYERS; l++) {
                std::vector<double> y(D, 0.0);
                for (int i = 0; i < D; i++) for (int k = 0; k < D; k++) y[i] += (double) Wv[l][(size_t) i * D + k] * r[k];
                for (int i = 0; i < D; i++) { y[i] *= 0.5; y[i] += cv[i]; y[i] = y[i] / (1.0 + std::exp(-y[i])); y[i] *= cv[i]; y[i] += xv[i]; }
                for (int h = 0; h < 2; h++) { double m = -1e30, s = 0; for (int i = 0; i < D / 2; i++) m = std::max(m, y[h * D / 2 + i]);
                    for (int i = 0; i < D / 2; i++) s += std::exp(y[h * D / 2 + i] - m);
                    for (int i = 0; i < D / 2; i++) y[h * D / 2 + i] = std::exp(y[h * D / 2 + i] - m) / s; }
                for (int i = 0; i < D; i++) y[i] *= 4.0;
                r = y;
            }
            for (int i = 0; i < D; i++) maxrel = std::max(maxrel, std::fabs(out[i] - r[i]) / (std::fabs(r[i]) + 1e-3));
        }
        const bool ok = maxrel < 1e-3;
        printf("SYNC nth=%d layers=%d reps=%d hbar=%s tiny=%s max_rel=%.2e %s\n", nth, LAYERS, REPS, getenv("GGML_HBAR") ? getenv("GGML_HBAR") : "def", getenv("GGML_TINY") ? getenv("GGML_TINY") : "def", maxrel, ok ? "OK" : "FAIL");
        bad += !ok;
        ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    }
    printf("%s\n", bad ? "SOME FAILED" : "ALL OK");
    return bad;
}
