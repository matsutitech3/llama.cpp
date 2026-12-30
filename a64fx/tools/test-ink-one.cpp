// the one-token custom ops of Inkling 2 (src/models/inkling2-one.h) against the ggml ops they stand for
#include "../../src/models/inkling2-one.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <random>
#include <vector>
static std::mt19937 rng(9);
static std::vector<float> fill(ggml_tensor * t, float s) { std::uniform_real_distribution<float> u(-s, s); std::vector<float> v(ggml_nelements(t)); for (auto & x : v) x = u(rng); ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t)); return v; }
static double err(ggml_tensor * a, ggml_tensor * b) { std::vector<float> x(ggml_nelements(a)), y(x.size()); ggml_backend_tensor_get(a, x.data(), 0, x.size() * 4); ggml_backend_tensor_get(b, y.data(), 0, y.size() * 4);
    double e = 0, s = 0; for (size_t i = 0; i < x.size(); i++) { e += (x[i] - y[i]) * (double) (x[i] - y[i]); s += x[i] * (double) x[i]; } return std::sqrt(e / s); }
int main() {
    int bad = 0; const float eps = 1e-6f;
    for (int nth : getenv("INK_QUICK") ? std::vector<int>{1, 3} : std::vector<int>{1, 3, 48}) for (int n : {64, 200, 2304}) {
        ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth); ggml_init_params ip = { 4 << 20, nullptr, true }; ggml_context * c = ggml_init(ip); const int R = 64, K = 4, H = 8;
        auto T = [&](int a, int b) { return ggml_new_tensor_2d(c, GGML_TYPE_F32, a, b); };
        ggml_tensor * x = T(n, 1), * m = T(n, 1), * dn = T(2 * n, R), * ga = T(R, n), * fo = T(R, n), * w = T(K, n), * h1 = T(K - 1, n), * h2 = T(K - 1, n), * tp = T(K, H);
        ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(c, be); fill(dn, .1f); fill(fo, .5f); fill(ga, .5f);
        if (n == 200) for (ggml_tensor * z : { dn, ga, fo }) { uint32_t * u = (uint32_t *) z->data; for (int64_t i = 0; i < ggml_nelements(z); i++) u[i] &= 0xFFFF0000u; }   // bf16 weights
        ggml_tensor * g = ggml_concat(c, ggml_rms_norm(c, x, eps), ggml_rms_norm(c, m, eps), 0); g = ggml_mul_mat(c, dn, g);
        ggml_tensor * ref = ggml_add(c, ggml_sub(c, x, ggml_mul(c, ggml_tanh(c, ggml_mul_mat(c, fo, g)), x)), ggml_mul(c, ggml_tanh(c, ggml_mul_mat(c, ga, g)), m)), * got = ink_one::gate(c, x, m, dn, ga, fo);
        ggml_cgraph * gf = ggml_new_graph(c); ggml_build_forward_expand(gf, ref); ggml_build_forward_expand(gf, got); ggml_tensor * cr[2], * cg[2], * sr[2];
        for (int d = 0; d < 2; d++) { ggml_tensor * hh = d ? h2 : h1, * q = ggml_concat(c, hh, ggml_transpose(c, x), 0); sr[d] = ggml_cont(c, ggml_view_2d(c, q, K - 1, n, q->nb[1], 4)); ggml_tensor * o = ggml_reshape_2d(c, ggml_ssm_conv(c, ggml_reshape_3d(c, q, K, n, 1), w), n, 1);
            if (d) for (int l = 0; l < K; l++) { ggml_tensor * win = ggml_reshape_2d(c, ggml_cont(c, ggml_transpose(c, ggml_view_2d(c, q, 1, n, q->nb[1], (K - 1 - l) * 4))), n / H, H); o = ggml_add(c, o, ggml_reshape_2d(c, ggml_mul(c, win, ggml_view_2d(c, tp, 1, H, tp->nb[1], l * 4)), n, 1)); }
            cr[d] = ggml_scale(c, ggml_add(c, x, o), 1.0f / sqrtf((d + 1) * K + 1)); ggml_build_forward_expand(gf, sr[d]); ggml_build_forward_expand(gf, cr[d]); cg[d] = ink_one::convolve(c, x, w, hh, ggml_reshape_2d(c, hh, (K - 1) * n, 1), d ? ggml_reshape_2d(c, tp, K * H, 1) : nullptr); ggml_build_forward_expand(gf, cg[d]); }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be); fill(x, 2); fill(m, 1); fill(w, 1); fill(h1, 2); fill(h2, 2); fill(tp, 1);
        ggml_backend_graph_compute(be, gf); const double e[5] = { err(ref, got), err(cr[0], cg[0]), err(cr[1], cg[1]), err(sr[0], h1), err(sr[1], h2) }; bool f = e[3] > 0 || e[4] > 0; for (int i = 0; i < 3; i++) f |= !(e[i] < 2e-6); bad += f;
        printf("n %d nth %d: gate %.1e conv %.1e with taps %.1e states %.1e %.1e %s\n", n, nth, e[0], e[1], e[2], e[3], e[4], f ? "FAIL" : "OK"); ggml_backend_buffer_free(buf); ggml_backend_buffer_free(bw); ggml_free(c); ggml_backend_free(be);
    }
    // several users in one pass against one pass each: the same bits
    for (int nth : {1, 5}) for (int n : {200, 2304}) for (int U : {2, 5, 8}) {
        ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth); ggml_init_params ip = { 4 << 20, nullptr, true }; ggml_context * c = ggml_init(ip); const int R = 64, K = 4, H = 8;
        auto T = [&](int a, int b) { return ggml_new_tensor_2d(c, GGML_TYPE_F32, a, b); };
        ggml_tensor * x = T(n, U), * mm = T(n, 3 * U), * m = ggml_view_2d(c, mm, n, U, 3 * mm->nb[1], mm->nb[1]), * dn = T(2 * n, R), * ga = T(R, n), * fo = T(R, n), * w = T(K, n), * tp = T(K * H, U), * h = ggml_new_tensor_3d(c, GGML_TYPE_F32, K - 1, n, U), * c1 = T((K - 1) * n, U + 1), * c2 = T((K - 1) * n, U + 1);
        ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(c, be); for (ggml_tensor * t : { x, mm, dn, ga, fo, w, tp, h }) fill(t, .3f);
        ggml_cgraph * gf = ggml_new_graph(c); auto cell = [&](ggml_tensor * s, int u, int k) { return ggml_view_2d(c, s, (K - 1) * n, k, s->nb[1], (u + 1) * s->nb[1]); }; auto of = [&](ggml_tensor * t, int u) { return ggml_view_1d(c, t, t->ne[0], u * t->nb[1]); };
        ggml_tensor * g = ink_one::gate(c, x, m, dn, ga, fo), * v = ink_one::convolve(c, x, w, h, cell(c1, 0, U), tp), * g1[8], * v1[8]; ggml_build_forward_expand(gf, g); ggml_build_forward_expand(gf, v);
        for (int u = 0; u < U; u++) { g1[u] = ink_one::gate(c, of(x, u), of(m, u), dn, ga, fo); v1[u] = ink_one::convolve(c, of(x, u), w, ggml_view_3d(c, h, K - 1, n, 1, h->nb[1], h->nb[2], u * h->nb[2]), cell(c2, u, 1), of(tp, u)); ggml_build_forward_expand(gf, g1[u]); ggml_build_forward_expand(gf, v1[u]); }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be); ggml_backend_graph_compute(be, gf); bool f = memcmp((char *) c1->data + c1->nb[1], (char *) c2->data + c2->nb[1], U * c1->nb[1]) != 0;
        for (int u = 0; u < U; u++) f |= memcmp((char *) g->data + u * g->nb[1], g1[u]->data, n * 4) || memcmp((char *) v->data + u * v->nb[1], v1[u]->data, n * 4);
        printf("n %d nth %d, %d users: %s\n", n, nth, U, f ? "FAIL" : "OK"); bad += f; ggml_backend_buffer_free(buf); ggml_backend_buffer_free(bw); ggml_free(c); ggml_backend_free(be);
    }
    printf(bad ? "FAILED\n" : "ALL OK\n"); return bad;
}
