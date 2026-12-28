// l2_norm and out_prod against ggml's reference path / a plain loop
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
int main() {
    std::mt19937 rng(3); std::uniform_real_distribution<float> u(-1, 1); int bad = 0;
    for (int nth : {1, 5}) for (int n : {7, 200, 2304}) for (int S : {1, 3, 11}) {
        const int Q = 2, T = 13; ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth); ggml_init_params ip = { 1 << 20, nullptr, true }; ggml_context * c = ggml_init(ip);
        ggml_tensor * a = ggml_new_tensor_3d(c, GGML_TYPE_F32, n, S, T), * b = ggml_new_tensor_3d(c, GGML_TYPE_F32, S, Q, T), * l = ggml_l2_norm(c, a, 0.5f), * o = ggml_out_prod(c, a, ggml_transpose(c, b));
        ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, l); ggml_build_forward_expand(g, o); ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
        std::vector<float> A(n * S * T), B(S * Q * T), L(A.size()), O(n * Q * T); for (auto & x : A) x = u(rng); for (auto & x : B) x = u(rng);
        ggml_backend_tensor_set(a, A.data(), 0, A.size() * 4); ggml_backend_tensor_set(b, B.data(), 0, B.size() * 4); ggml_backend_graph_compute(be, g); ggml_backend_graph_compute(be, g);
        ggml_backend_tensor_get(l, L.data(), 0, L.size() * 4); ggml_backend_tensor_get(o, O.data(), 0, O.size() * 4); double e1 = 0, e2 = 0;
        for (int r = 0; r < S * T; r++) { double s = 0; for (int i = 0; i < n; i++) s += (double) A[r * n + i] * A[r * n + i]; s = 1 / std::max(std::sqrt(s), 0.5); for (int i = 0; i < n; i++) e1 = std::max(e1, std::fabs(L[r * n + i] - A[r * n + i] * s)); }
        for (int t = 0; t < T; t++) for (int q = 0; q < Q; q++) for (int i = 0; i < n; i++) { double s = 0; for (int k = 0; k < S; k++) s += (double) A[(t * S + k) * n + i] * B[(t * Q + q) * S + k]; e2 = std::max(e2, std::fabs(O[(t * Q + q) * n + i] - s)); }
        const bool f = e1 > 1e-6 || e2 > 2e-6; bad += f; printf("n %d rows %d nth %d: l2_norm %.1e out_prod %.1e %s\n", n, S, nth, e1, e2, f ? "FAIL" : "OK");
        ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    }
    printf(bad ? "FAILED\n" : "ALL OK\n"); return bad != 0;
}
