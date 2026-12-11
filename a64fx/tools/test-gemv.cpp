// f32 GEMV (router) correctness against a double-precision reference, several shapes and thread counts.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::vector<int> nths = {1, 3, 8, 48};
    if (argc > 1) { nths.clear(); for (int i = 1; i < argc; i++) nths.push_back(atoi(argv[i])); }
    const int shapes[][2] = {{2048, 256}, {64, 7}, {192, 1}, {4096, 33}, {2048, 2}, {128, 255}};
    std::mt19937 rng(7);
    auto fr = [&] { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); };
    int bad = 0;
    for (int T : {1, 2, 3, 5, 8, 9, 16}) for (auto & sh : shapes) for (int nth : nths) {   // T tokens (multi-token path for T > 1)
        const int K = sh[0], M = sh[1];
        if (T > 1 && nth == 48 && getenv("GEMV_QUICK")) continue;
        ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
        ggml_init_params ip = { 16 << 20, nullptr, true };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * W = ggml_new_tensor_2d(c, GGML_TYPE_F32, K, M), * x = getenv("GEMV_3D") ? ggml_new_tensor_3d(c, GGML_TYPE_F32, K, 1, T) : ggml_new_tensor_2d(c, GGML_TYPE_F32, K, T);
        ggml_tensor * y = ggml_mul_mat(c, W, x);
        ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, y);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
        std::vector<float> wv((size_t) K * M), xv((size_t) K * T); for (auto & v : wv) v = fr(); for (auto & v : xv) v = fr();
        ggml_backend_tensor_set(W, wv.data(), 0, wv.size() * 4); ggml_backend_tensor_set(x, xv.data(), 0, (size_t) K * T * 4);
        ggml_backend_graph_compute(be, g);
        std::vector<float> out((size_t) M * T); ggml_backend_tensor_get(y, out.data(), 0, (size_t) M * T * 4);
        double mx = 0;
        for (int tt = 0; tt < T; tt++) for (int r = 0; r < M; r++) { double ref = 0, sa = 0; for (int k = 0; k < K; k++) { const double t = (double) wv[(size_t) r * K + k] * xv[(size_t) tt * K + k]; ref += t; sa += std::fabs(t); } mx = std::max(mx, std::fabs(out[(size_t) tt * M + r] - ref) / (sa + 1e-9)); }   // error relative to sum |w*x|
        const bool ok = mx < 5e-6;
        printf("GEMV K=%d M=%d T=%d nth=%d max_rel=%.2e %s\n", K, M, T, nth, mx, ok ? "OK" : "FAIL");
        bad += !ok;
        ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    }
    printf("%s\n", bad ? "SOME FAILED" : "ALL OK");
    return bad;
}
