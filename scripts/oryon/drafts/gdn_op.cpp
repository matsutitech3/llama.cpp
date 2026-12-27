#include "ggml.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <random>
#include <vector>
int main(int, char ** v) {
    FILE * f = fopen(v[1], "wb"); std::mt19937 g(3); std::normal_distribution<float> N(0, .3f); int n = 0;
    for (int S : {32, 128}) for (int H : {4, 8}) for (int ns : {1, 2}) for (int T : {1, 2, 4, 8, 9}) for (int rep = 0; rep <= 4; rep++) for (int keep = 0; keep < 2; keep++) {
        ggml_init_params ip = { 256u << 20, nullptr, false }; auto * c = ggml_init(ip);
        auto mk = [&](int a, int b, int d, int e) { auto * t = ggml_new_tensor_4d(c, GGML_TYPE_F32, a, b, d, e); for (int64_t i = 0; i < ggml_nelements(t); i++) ((float *) t->data)[i] = N(g); return t; };
        auto * q = mk(S, H, T, ns), * k = mk(S, H, T, ns), * vv = mk(S, H, T, ns), * gg = mk(1, H, T, ns), * b = mk(1, H, T, ns), * s = mk(S, S, H, ns);
        auto * pk = mk(S, H, 4, ns), * pv = mk(S, H, 4, ns), * pgb = mk(1, H, 8, ns); auto * nr = ggml_new_tensor_1d(c, GGML_TYPE_I32, ns);
        for (int i = 0; i < ns; i++) ((int *) nr->data)[i] = (rep + 2 * i) % 5;
        auto * r = ggml_gated_delta_net_ext(c, q, k, vv, gg, b, s, pk, pv, pgb, nr, keep);
        auto * gf = ggml_new_graph(c); ggml_build_forward_expand(gf, r); ggml_graph_compute_with_ctx(c, gf, 2);
        fwrite(r->data, 1, ggml_nbytes(r), f); n++; ggml_free(c);
    }
    fclose(f); printf("%d cases\n", n);
}
