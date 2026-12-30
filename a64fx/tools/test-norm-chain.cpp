// post-norm, residual, pre-norm as one node (GGML_NORM_CHAIN) against the separate nodes: run twice, GGML_NORM_CHAIN=0 / 1, and compare the printed numbers
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main() {
    double worst = 0; std::vector<double> sums;
    for (int n : { 2048, 2560, 5120, 6656 }) for (int nt : { 4, 7 }) for (int R : { 1, 2, 5 }) {
        ggml_init_params ip = { 64u << 20, nullptr, false }; ggml_context * c = ggml_init(ip); srand(n + nt);
        const auto vec = [&](float s) { ggml_tensor * t = ggml_new_tensor_1d(c, GGML_TYPE_F32, n); for (int i = 0; i < n; i++) ((float *) t->data)[i] = s * (rand() / (float) RAND_MAX - 0.5f); return t; };
        ggml_tensor * h = ggml_new_tensor_2d(c, GGML_TYPE_F32, n, R); for (int i = 0; i < n * R; i++) ((float *) h->data)[i] = 3 * (rand() / (float) RAND_MAX - 0.5f);
        ggml_tensor * w[5], * g = vec(1); for (auto & x : w) x = vec(2);
        const auto norm = [&](ggml_tensor * x, ggml_tensor * k) { return ggml_mul(c, ggml_rms_norm(c, x, 1e-5f), k); };
        ggml_tensor * cur = norm(h, w[0]);
        for (int l = 0; l < 3; l++) { cur = ggml_mul(c, cur, g); if (l != 1) cur = norm(cur, w[1 + l]); h = ggml_add(c, cur, h); cur = norm(h, w[4 - l]); }
        ggml_tensor * out = ggml_add(c, cur, h); ggml_cgraph * gf = ggml_new_graph(c); ggml_build_forward_expand(gf, out); ggml_graph_compute_with_ctx(c, gf, nt);
        double a = 0, b = 0; for (int i = 0; i < n * R; i++) { const double v = ((float *) out->data)[i]; a += v * (i % 7 - 3) * (1 + i / n); b += v * v; } printf("%d floats, %d rows, %d threads: %.10g %.10g\n", n, R, nt, a, b); ggml_free(c);
    }
}
