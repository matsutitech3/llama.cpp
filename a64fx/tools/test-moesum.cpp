// MoE weighted-sum fusion (MUL + chain of ADDs over row views) and the packed-key ARGSORT against references.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::vector<int> nths = {1, 3, 8, 48};
    if (argc > 1) { nths.clear(); for (int i = 1; i < argc; i++) nths.push_back(atoi(argv[i])); }
    std::mt19937 rng(11);
    auto fr = [&] { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); };
    int bad = 0;
    const int shapes[][2] = {{2048, 8}, {2048, 4}, {100, 8}, {2048, 2}, {64, 16}};
    for (auto & sh : shapes) for (int nth : nths) {
        const int E = sh[0], U = sh[1];
        ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
        ggml_init_params ip = { 16 << 20, nullptr, true };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * ex = ggml_new_tensor_2d(c, GGML_TYPE_F32, E, U), * w = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, U);
        ggml_tensor * wt = ggml_mul(c, ex, w);
        ggml_tensor * acc = ggml_view_2d(c, wt, E, 1, wt->nb[2], 0);
        std::vector<ggml_tensor *> vs; for (int i = 1; i < U; i++) vs.push_back(ggml_view_2d(c, wt, E, 1, wt->nb[2], (size_t) i * wt->nb[1]));
        for (int i = 1; i < U; i++) acc = ggml_add(c, acc, vs[i - 1]);
        ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, acc);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
        std::vector<float> xv((size_t) E * U), wv(U); for (auto & v : xv) v = fr(); for (auto & v : wv) v = fr();
        ggml_backend_tensor_set(ex, xv.data(), 0, xv.size() * 4); ggml_backend_tensor_set(w, wv.data(), 0, U * 4);
        ggml_backend_graph_compute(be, g);
        std::vector<float> out(E); ggml_backend_tensor_get(acc, out.data(), 0, E * 4);
        double mx = 0;
        for (int j = 0; j < E; j++) { double ref = 0, sa = 0; for (int e = 0; e < U; e++) { const double t = (double) xv[(size_t) e * E + j] * wv[e]; ref += t; sa += std::fabs(t); } mx = std::max(mx, std::fabs(out[j] - ref) / (sa + 1e-9)); }
        const bool ok = mx < 5e-7;
        printf("MOESUM E=%d U=%d nth=%d max_rel=%.2e %s\n", E, U, nth, mx, ok ? "OK" : "FAIL");
        bad += !ok;
        ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    }
    for (int n : {256, 64, 1000, 1024, 2000}) for (int desc = 0; desc < 2; desc++) {
        ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, 3);
        ggml_init_params ip = { 16 << 20, nullptr, true };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, n, 3);
        ggml_tensor * r = ggml_argsort(c, x, desc ? GGML_SORT_ORDER_DESC : GGML_SORT_ORDER_ASC);
        ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, r);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
        std::vector<float> xv((size_t) n * 3); for (auto & v : xv) v = fr();
        xv[5] = -0.0f; xv[6] = 0.0f;   // sign-of-zero edge
        ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * 4);
        ggml_backend_graph_compute(be, g);
        std::vector<int32_t> out((size_t) n * 3); ggml_backend_tensor_get(r, out.data(), 0, out.size() * 4);
        bool ok = true;
        for (int row = 0; row < 3; row++) {
            const float * d = xv.data() + (size_t) row * n; const int32_t * o = out.data() + (size_t) row * n;
            std::vector<char> seen(n, 0);
            for (int j = 0; j < n; j++) { if (o[j] < 0 || o[j] >= n || seen[o[j]]) { ok = false; break; } seen[o[j]] = 1; }
            for (int j = 1; ok && j < n; j++) { const float a = d[o[j - 1]], b = d[o[j]]; if (desc ? a < b : a > b) ok = false; }
        }
        printf("ARGSORT n=%d %s %s\n", n, desc ? "desc" : "asc", ok ? "OK" : "FAIL");
        bad += !ok;
        ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    }
    // router chain as built by llama-graph build_moe_ffn: softmax, argsort top-k, get_rows, sum_rows, clamp, div
    for (int E : {256, 64, 128, 1000}) for (int K : {8, 4, 2}) for (int nth : {1, 3}) {
        ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
        ggml_init_params ip = { 16 << 20, nullptr, true };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * lg = ggml_new_tensor_2d(c, GGML_TYPE_F32, E, 1);
        ggml_tensor * pr = ggml_soft_max(c, lg);
        ggml_tensor * sel = ggml_argsort_top_k(c, pr, K);
        ggml_tensor * p3 = ggml_reshape_3d(c, pr, 1, E, 1);
        ggml_tensor * wg = ggml_get_rows(c, p3, sel);
        wg = ggml_reshape_2d(c, wg, K, 1);
        ggml_tensor * sm = ggml_sum_rows(c, wg);
        sm = ggml_clamp(c, sm, 6.103515625e-5f, INFINITY);
        ggml_tensor * wn = ggml_div(c, wg, sm);
        ggml_set_output(wn); ggml_set_output(sel);
        ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, wn); ggml_build_forward_expand(g, sel);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
        std::vector<float> lv(E); for (auto & v : lv) v = 3.f * fr();
        ggml_backend_tensor_set(lg, lv.data(), 0, E * 4);
        ggml_backend_graph_compute(be, g);
        std::vector<float> w(K); ggml_backend_tensor_get(wn, w.data(), 0, K * 4);
        std::vector<int32_t> ids(K); ggml_backend_tensor_get(sel, ids.data(), 0, K * 4);
        double mxl = -1e30, den = 0; for (float v : lv) mxl = std::max(mxl, (double) v);
        std::vector<double> p(E); for (int i = 0; i < E; i++) { p[i] = std::exp(lv[i] - mxl); den += p[i]; } for (auto & v : p) v /= den;
        std::vector<int> ord(E); std::iota(ord.begin(), ord.end(), 0); std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return p[a] > p[b]; });
        double ssum = 0; for (int e = 0; e < K; e++) ssum += p[ord[e]];
        bool ok = true; double mxe = 0;
        for (int e = 0; e < K; e++) { if (ids[e] != ord[e]) ok = false; mxe = std::max(mxe, std::fabs(w[e] - p[ord[e]] / ssum) / (p[ord[e]] / ssum)); }
        ok = ok && mxe < 2e-6;
        printf("ROUTER E=%d K=%d nth=%d max_rel=%.2e %s\n", E, K, nth, mxe, ok ? "OK" : "FAIL");
        bad += !ok;
        ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    }
    // deferred table gather (GGML_PLE_DEFER_MIN=1 in the environment makes any table qualify): gather first, long independent chain, consumer last
    for (int nth : {1, 3, 8}) {
        ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
        ggml_init_params ip = { 16 << 20, nullptr, true };
        ggml_context * c = ggml_init(ip);
        const int D = 64, R = 500, NI = 16;
        ggml_tensor * tab = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, R), * idt = ggml_new_tensor_1d(c, GGML_TYPE_I32, NI);
        ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, NI);
        ggml_tensor * rows = ggml_get_rows(c, tab, idt);
        ggml_tensor * y = x;
        for (int i = 0; i < 12; i++) y = ggml_scale_bias(c, y, 1.01f, 0.5f);
        ggml_tensor * fin = ggml_add(c, rows, y);
        ggml_set_output(fin);
        ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, fin);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
        std::vector<float> tv((size_t) D * R), xv((size_t) D * NI); for (auto & v : tv) v = fr(); for (auto & v : xv) v = fr();
        std::vector<int32_t> iv(NI); for (auto & v : iv) v = (int32_t) (rng() % R);
        ggml_backend_tensor_set(tab, tv.data(), 0, tv.size() * 4); ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * 4); ggml_backend_tensor_set(idt, iv.data(), 0, NI * 4);
        ggml_backend_graph_compute(be, g);
        std::vector<float> out((size_t) D * NI); ggml_backend_tensor_get(fin, out.data(), 0, out.size() * 4);
        double mxe = 0;
        for (int r = 0; r < NI; r++) for (int j = 0; j < D; j++) {
            double yy = xv[(size_t) r * D + j]; for (int i = 0; i < 12; i++) yy = yy * 1.01f + 0.5f;
            const double ref = tv[(size_t) iv[r] * D + j] + yy;
            mxe = std::max(mxe, std::fabs(out[(size_t) r * D + j] - ref) / (std::fabs(ref) + 1e-3));
        }
        const bool ok = mxe < 1e-5;
        printf("DEFER nth=%d max_rel=%.2e %s\n", nth, mxe, ok ? "OK" : "FAIL");
        bad += !ok;
        ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    }
    // everything together on one graph: deferred gather first, tiny chain, router chain, MoE sum (as in a decode graph)
    for (int nth : {2, 3, 8}) {
        ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
        ggml_init_params ip = { 16 << 20, nullptr, true };
        ggml_context * c = ggml_init(ip);
        const int D = 64, R = 500, NI = 16, E = 256, K = 8, H = 2048;
        ggml_tensor * tab = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, R), * idt = ggml_new_tensor_1d(c, GGML_TYPE_I32, NI);
        ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, NI), * Wr = ggml_new_tensor_2d(c, GGML_TYPE_F32, H, E), * hx = ggml_new_tensor_1d(c, GGML_TYPE_F32, H);
        ggml_tensor * ex = ggml_new_tensor_2d(c, GGML_TYPE_F32, H, K);
        ggml_tensor * rows = ggml_get_rows(c, tab, idt);
        ggml_tensor * y = x; for (int i = 0; i < 12; i++) y = ggml_scale_bias(c, y, 1.01f, 0.5f);
        ggml_tensor * fin = ggml_add(c, rows, y);
        ggml_tensor * lg = ggml_mul_mat(c, Wr, hx);
        ggml_tensor * pr = ggml_soft_max(c, lg);
        ggml_tensor * sel = ggml_argsort_top_k(c, pr, K);
        ggml_tensor * wg = ggml_reshape_2d(c, ggml_get_rows(c, ggml_reshape_3d(c, pr, 1, E, 1), sel), K, 1);
        ggml_tensor * sm = ggml_clamp(c, ggml_sum_rows(c, wg), 6.103515625e-5f, INFINITY);
        ggml_tensor * wn = ggml_div(c, wg, sm);
        ggml_tensor * w3 = ggml_reshape_3d(c, wn, 1, K, 1);
        ggml_tensor * wt = ggml_mul(c, ggml_reshape_3d(c, ex, H, K, 1), w3);
        ggml_tensor * acc = ggml_view_2d(c, wt, H, 1, wt->nb[2], 0);
        for (int i = 1; i < K; i++) acc = ggml_add(c, acc, ggml_view_2d(c, wt, H, 1, wt->nb[2], (size_t) i * wt->nb[1]));
        ggml_set_output(fin); ggml_set_output(acc); ggml_set_output(sel);
        ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, fin); ggml_build_forward_expand(g, sel); ggml_build_forward_expand(g, acc);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
        std::vector<float> tv((size_t) D * R), xv((size_t) D * NI), wv((size_t) H * E), hv(H), ev((size_t) H * K);
        for (auto & v : tv) v = fr(); for (auto & v : xv) v = fr(); for (auto & v : wv) v = 0.05f * fr(); for (auto & v : hv) v = fr(); for (auto & v : ev) v = fr();
        std::vector<int32_t> iv(NI); for (auto & v : iv) v = (int32_t) (rng() % R);
        ggml_backend_tensor_set(tab, tv.data(), 0, tv.size() * 4); ggml_backend_tensor_set(x, xv.data(), 0, xv.size() * 4); ggml_backend_tensor_set(idt, iv.data(), 0, NI * 4);
        ggml_backend_tensor_set(Wr, wv.data(), 0, wv.size() * 4); ggml_backend_tensor_set(hx, hv.data(), 0, H * 4); ggml_backend_tensor_set(ex, ev.data(), 0, ev.size() * 4);
        for (int rep = 0; rep < 20; rep++) ggml_backend_graph_compute(be, g);
        std::vector<float> o1((size_t) D * NI), o2(H), ww(K); std::vector<int32_t> ids(K);
        ggml_backend_tensor_get(fin, o1.data(), 0, o1.size() * 4); ggml_backend_tensor_get(acc, o2.data(), 0, H * 4); ggml_backend_tensor_get(sel, ids.data(), 0, K * 4); ggml_backend_tensor_get(wn, ww.data(), 0, K * 4);
        double mx1 = 0, mx2 = 0;
        for (int r = 0; r < NI; r++) for (int j = 0; j < D; j++) { double yy = xv[(size_t) r * D + j]; for (int i = 0; i < 12; i++) yy = yy * 1.01f + 0.5f; const double ref = tv[(size_t) iv[r] * D + j] + yy; mx1 = std::max(mx1, std::fabs(o1[(size_t) r * D + j] - ref) / (std::fabs(ref) + 1e-3)); }
        for (int j = 0; j < H; j++) { double ref = 0, sa = 0; for (int e = 0; e < K; e++) { const double t2 = (double) ev[(size_t) e * H + j] * ww[e]; ref += t2; sa += std::fabs(t2); } mx2 = std::max(mx2, std::fabs(o2[j] - ref) / (sa + 1e-9)); }
        const bool ok = mx1 < 1e-5 && mx2 < 1e-6;
        printf("COMBO nth=%d defer_err=%.2e sum_err=%.2e %s\n", nth, mx1, mx2, ok ? "OK" : "FAIL");
        bad += !ok;
        ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    }
    printf("%s\n", bad ? "SOME FAILED" : "ALL OK");
    return bad;
}
