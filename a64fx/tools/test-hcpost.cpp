// GGML_OP_DSV4_HC_POST_X (fork-local) vs the composite it replaces:
//   dsv4_hc_post(x + y * sigmoid(g), residual, 2 * sigmoid(post_logit)) with post_logit a strided view (as hc_inject is).
// Usage: test-hcpost   (prints one line per case, then ALL OK or FAILED n)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static std::mt19937 rng(11);

static int run(int64_t n_embd, int64_t hc, int64_t nt, bool shexp, int nth) {
    ggml_init_params ip = { 64u << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto rnd = [&](ggml_tensor * t, float s) { float * p = (float *) t->data; for (int64_t i = 0; i < ggml_nelements(t); i++) p[i] = nd(rng) * s; };
    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, nt);
    ggml_tensor * res = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, nt);
    ggml_tensor * li  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256 + hc, nt);   // like lo_inject: 256 lo rows + hc inject rows
    ggml_tensor * y   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, nt);
    ggml_tensor * g   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, nt);
    rnd(x, 1.f); rnd(res, 1.f); rnd(li, 2.f); rnd(y, 1.f); rnd(g, 2.f);
    ggml_tensor * inject = ggml_view_2d(ctx, li, hc, nt, li->nb[1], ggml_row_size(li->type, 256));

    // reference: composite ops
    ggml_tensor * b = shexp ? ggml_add(ctx, x, ggml_mul(ctx, y, ggml_sigmoid(ctx, g))) : x;
    // the model passes the inject logits unscaled with logit_scale = 1/hc; the composite scales them first
    const float ls = 1.0f / (float) hc;
    ggml_tensor * w = ggml_scale(ctx, ggml_sigmoid(ctx, ggml_scale(ctx, inject, ls)), 2.0f);
    ggml_tensor * ref = ggml_dsv4_hc_post(ctx, b, res, w, nullptr);
    // fused
    ggml_tensor * fus = ggml_dsv4_hc_post_x(ctx, x, res, inject, 2.0f, ls, shexp ? y : nullptr, shexp ? g : nullptr);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ref);
    ggml_build_forward_expand(gf, fus);
    ggml_graph_compute_with_ctx(ctx, gf, nth);

    double se = 0, sr = 0, mx = 0;
    const float * a = (const float *) ref->data, * c = (const float *) fus->data;
    for (int64_t i = 0; i < ggml_nelements(ref); i++) { const double d = (double) a[i] - c[i]; se += d * d; sr += (double) a[i] * a[i]; mx = std::max(mx, std::fabs(d)); }
    const double rel = std::sqrt(se / std::max(sr, 1e-30));
    const bool ok = rel < 1e-6 && mx < 1e-4;
    printf("hc_post_x n_embd=%lld hc=%lld tokens=%lld shexp=%d nth=%d  rel_rms_err=%.2e max_abs=%.2e  %s\n",
           (long long) n_embd, (long long) hc, (long long) nt, (int) shexp, nth, rel, mx, ok ? "OK" : "FAIL");
    ggml_free(ctx);
    return ok ? 0 : 1;
}

int main() {
    int bad = 0;
    for (int nth : {1, 4})
        for (int64_t nt : {1, 5})
            for (bool sx : {false, true}) bad += run(2048, 4, nt, sx, nth);
    bad += run(2000, 4, 3, true, 3);   // n_embd not a multiple of the vector length
    printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
    return bad != 0;
}
