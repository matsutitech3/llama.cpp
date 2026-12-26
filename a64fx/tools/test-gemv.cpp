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
    const int shapes[][2] = {{2048, 256}, {64, 7}, {192, 1}, {4096, 33}, {2048, 2}, {128, 255}, {20480, 24}, {4096, 7}, {5120, 3}};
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
    // several split matrices in one graph, run three times (the partial sums alternate between two buffers); conversion of [n,1,m]; rope and back
    for (int nth : nths) {
        const int K = 20480, M = 24, N = 5;
        ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
        ggml_init_params ip = { 16 << 20, nullptr, true }; ggml_context * c = ggml_init(ip);
        ggml_tensor * W[N], * y[N], * x = ggml_new_tensor_1d(c, GGML_TYPE_F32, K); ggml_cgraph * g = ggml_new_graph(c);
        for (int i = 0; i < N; i++) { W[i] = ggml_new_tensor_2d(c, GGML_TYPE_F32, K, M); y[i] = ggml_mul_mat(c, W[i], x); ggml_build_forward_expand(g, y[i]); }
        ggml_tensor * r = ggml_new_tensor_3d(c, GGML_TYPE_F32, 512, 1, 77), * h = ggml_cast(c, r, GGML_TYPE_F16), * back = ggml_cast(c, h, GGML_TYPE_F32);
        ggml_tensor * q = ggml_new_tensor_3d(c, GGML_TYPE_F32, 512, 64, 1), * pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1);
        ggml_tensor * q1 = ggml_rope_ext(c, q, pos, nullptr, 512, 0, 0, 10000.f, 1.f, 0.f, 1.f, 32.f, 1.f), * q2 = ggml_rope_ext_back(c, q1, pos, nullptr, 512, 0, 0, 10000.f, 1.f, 0.f, 1.f, 32.f, 1.f);
        ggml_build_forward_expand(g, back); ggml_build_forward_expand(g, q2);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be); double mx = 0, mr = 0; int nd = 0;
        std::vector<std::vector<float>> wv(N); for (int i = 0; i < N; i++) { wv[i].resize((size_t) K * M); for (auto & v : wv[i]) v = fr(); ggml_backend_tensor_set(W[i], wv[i].data(), 0, wv[i].size() * 4); }
        for (int rep = 0; rep < 3; rep++) {
            std::vector<float> xv(K), rv(512 * 77), qv(512 * 64), o(M); for (auto & v : xv) v = fr(); for (auto & v : rv) v = fr(); for (auto & v : qv) v = fr(); const int32_t p = 1000 + rep;
            ggml_backend_tensor_set(x, xv.data(), 0, K * 4); ggml_backend_tensor_set(r, rv.data(), 0, rv.size() * 4); ggml_backend_tensor_set(q, qv.data(), 0, qv.size() * 4); ggml_backend_tensor_set(pos, &p, 0, 4);
            ggml_backend_graph_compute(be, g);
            for (int i = 0; i < N; i++) { ggml_backend_tensor_get(y[i], o.data(), 0, M * 4);
                for (int m = 0; m < M; m++) { double ref = 0, sa = 0; for (int k = 0; k < K; k++) { const double t = (double) wv[i][(size_t) m * K + k] * xv[k]; ref += t; sa += std::fabs(t); } mx = std::max(mx, std::fabs(o[m] - ref) / sa); } }
            std::vector<ggml_fp16_t> hv(512 * 77), want(512 * 77); ggml_backend_tensor_get(h, hv.data(), 0, hv.size() * 2); ggml_fp32_to_fp16_row(rv.data(), want.data(), rv.size());
            std::vector<float> bv(512 * 77); ggml_backend_tensor_get(back, bv.data(), 0, bv.size() * 4);
            for (size_t i = 0; i < hv.size(); i++) nd += hv[i] != want[i] || bv[i] != ggml_fp16_to_fp32(want[i]);
            std::vector<float> q2v(512 * 64); ggml_backend_tensor_get(q2, q2v.data(), 0, q2v.size() * 4); for (size_t i = 0; i < qv.size(); i++) mr = std::max(mr, (double) std::fabs(q2v[i] - qv[i]));
        }
        const bool ok = mx < 5e-6 && nd == 0 && mr < 1e-5;
        printf("CHAIN nth=%d gemv max_rel=%.2e, f16 conversion %d differ, rope and back max err %.2e %s\n", nth, mx, nd, mr, ok ? "OK" : "FAIL"); bad += !ok;
        ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    }
    printf("%s\n", bad ? "SOME FAILED" : "ALL OK");
    return bad;
}
