// test-dconv: GGML_OP_DCONV_CAUSAL (depthwise causal dilated conv over [history | new tokens]) against
//   (a) a double-precision reference, for F32 and F16 weights, dilation 1..3, strided new-token rows, several threads;
//   (b) the graph it replaces in the delta-net: CONCAT(state, transpose(x)) -> SSM_CONV -> SILU (dilation 1, F32 weights);
//       not bit-identical (SSM_CONV sums the taps in another order), within a few ulp.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static std::mt19937 rng(7);
static float frand() { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); }

static int run(int64_t C, int64_t T, int64_t S, int64_t K, int dil, bool f16w, bool silu, int nth, bool vs_ssm) {
    const int64_t hist = (K - 1) * dil, pad = 24;   // new-token rows are strided: pad floats between rows
    std::vector<float> st(hist * C * S), xs((C + pad) * T * S), wf(K * C);
    for (auto & v : st) v = frand(); for (auto & v : xs) v = frand(); for (auto & v : wf) v = frand() * 0.5f;

    ggml_init_params ip = { 64u << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tst = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hist, C, S);
    ggml_tensor * xb  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C + pad, T, S);
    ggml_tensor * x   = ggml_view_3d(ctx, xb, C, T, S, xb->nb[1], xb->nb[2], 0);
    ggml_tensor * w   = f16w ? ggml_new_tensor_3d(ctx, GGML_TYPE_F16, K, 1, C) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, C);
    memcpy(tst->data, st.data(), st.size() * 4); memcpy(xb->data, xs.data(), xs.size() * 4);
    std::vector<float> wr(K * C);   // the weights as the op sees them (F16-rounded when F16)
    for (int64_t c = 0; c < C; c++) for (int64_t k = 0; k < K; k++) {
        if (f16w) { ggml_fp16_t h = ggml_fp32_to_fp16(wf[c * K + k]); ((ggml_fp16_t *) w->data)[c * K + k] = h; wr[c * K + k] = ggml_fp16_to_fp32(h); }
        else      { ((float *) w->data)[c * K + k] = wf[c * K + k]; wr[c * K + k] = wf[c * K + k]; }
    }
    ggml_tensor * y = ggml_dconv_causal(ctx, tst, x, w, dil, silu);
    ggml_tensor * y2 = nullptr;
    if (vs_ssm) {   // the delta-net graph: concat(state, x^T) on dim 0, SSM_CONV, SILU
        ggml_tensor * ci = ggml_concat(ctx, tst, ggml_transpose(ctx, x), 0);
        y2 = ggml_ssm_conv(ctx, ci, w);
        if (silu) y2 = ggml_silu(ctx, y2);
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y); if (y2) ggml_build_forward_expand(gf, y2);
    ggml_graph_compute_with_ctx(ctx, gf, nth);

    double md = 0, mr = 0, mdd = 0;
    for (int64_t s = 0; s < S; s++) for (int64_t t = 0; t < T; t++) for (int64_t c = 0; c < C; c++) {
        double a = 0;
        for (int64_t k = 0; k < K; k++) {
            const int64_t j = t + k * dil - hist;
            const double xv = j >= 0 ? xs[(s * T + j) * (C + pad) + c] : st[(s * C + c) * hist + hist + j];
            a += (double) wr[c * K + k] * xv;
        }
        if (silu) a = a / (1.0 + std::exp(-a));
        const float got = ((float *) y->data)[(s * T + t) * C + c];
        md = std::max(md, std::fabs(got - a)); mr = std::max(mr, std::fabs(a));
        if (y2) mdd = std::max(mdd, (double) std::fabs(got - ((float *) y2->data)[(s * T + t) * C + c]));
    }
    const double rel = md / (mr + 1e-30);
    const double rel2 = mdd / (mr + 1e-30);
    const bool ok = rel < 2e-6 && (!y2 || rel2 < 1e-6);
    printf("DCONV C=%lld T=%lld S=%lld K=%lld dil=%d w=%s silu=%d nth=%d  max rel err %.2e%s  %s\n",
           (long long) C, (long long) T, (long long) S, (long long) K, dil, f16w ? "f16" : "f32", silu, nth, rel,
           "", ok ? "OK" : "FAIL");
    if (y2) printf("    vs CONCAT+SSM_CONV+SILU: max rel diff %.2e\n", rel2);
    ggml_free(ctx);
    return ok ? 0 : 1;
}

int main() {
    int bad = 0;
    for (int nth : {1, 3, 4}) {
        bad += run(8192 / 16, 37, 1, 4, 1, false, true,  nth, true);    // delta-net shape (fewer channels), vs the old graph
        bad += run(520, 5, 2, 4, 1, false, false, nth, true);           // two sequences, no silu, ragged channels
        bad += run(1024, 40, 1, 4, 2, true, true, nth, false);          // PLE: F16 weights, dilation 2
        bad += run(1000, 23, 2, 4, 3, true, true, nth, false);          // dilation 3, two sequences, ragged channels
        bad += run(256, 9, 1, 4, 3, false, true, nth, false);           // exactly hist new tokens
        bad += run(512, 300, 1, 4, 64, true, true, nth, false);         // long history (dilation 64: 192 history tokens)
    }
    printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
    return bad != 0;
}
