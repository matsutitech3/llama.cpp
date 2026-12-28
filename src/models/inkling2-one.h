#pragma once
// Inkling 2, one token on the CPU: the message gate of a looped layer (15 small ops, 96 times per token) and the short convolution with its state (6 - 18 ops, 192 times per
// token) as three custom ops. q194: of 28 ms per token about 12 are these small ops and the waits between them. LLAMA_INK_ONE=0: off
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif

namespace ink_one {
static inline bool on() { static const bool v = !(getenv("LLAMA_INK_ONE") && atoi(getenv("LLAMA_INK_ONE")) == 0); return v; }
static inline bool f32_host(const ggml_tensor * t) { return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && (!t->buffer || ggml_backend_buffer_is_host(t->buffer)); }
static inline void rows(int64_t n, int64_t step, int ith, int nth, int64_t & a, int64_t & b) { const int64_t c = (n + step - 1) / step; a = std::min(n, c * ith / nth * step); b = std::min(n, c * (ith + 1) / nth * step); }

#if defined(__ARM_FEATURE_SVE)
static inline svfloat32_t expv(svbool_t p, svfloat32_t x) {   // as ggml_v_expf (vec.h), for |x| < 87
    const svfloat32_t r = svdup_n_f32(0x1.8p23f), z = svmla_n_f32_x(p, r, x, 0x1.715476p+0f), n = svsub_f32_x(p, z, r);
    const svfloat32_t b = svmls_n_f32_x(p, svmls_n_f32_x(p, x, n, 0x1.62e4p-1f), n, 0x1.7f7d1cp-20f), u = svmul_f32_x(p, b, b);
    const svfloat32_t k = svreinterpret_f32_u32(svadd_n_u32_x(p, svlsl_n_u32_x(p, svreinterpret_u32_f32(z), 23), 0x3f800000));
    const svfloat32_t j = svmla_f32_x(p, svmul_n_f32_x(p, b, 0x1.ffffecp-1f), svmla_f32_x(p, svmla_f32_x(p, svdup_n_f32(0x1.fffdb6p-2f), svdup_n_f32(0x1.555e66p-3f), b),
                                      svmla_f32_x(p, svdup_n_f32(0x1.573e2ep-5f), svdup_n_f32(0x1.0e4020p-7f), b), u), u);
    return svmla_f32_x(p, k, k, j);
}
static inline svfloat32_t tanhv(svbool_t p, svfloat32_t x) {   // 1 - 2 / (1 + exp(2x))
    x = svmin_n_f32_x(p, svmax_n_f32_x(p, x, -20.0f), 20.0f);
    const svfloat32_t d = svadd_n_f32_x(p, expv(p, svadd_f32_x(p, x, x)), 1.0f);
    svfloat32_t r = svrecpe_f32(d); r = svmul_f32_x(p, r, svrecps_f32(d, r)); r = svmul_f32_x(p, r, svrecps_f32(d, r));
    return svmls_n_f32_x(p, svdup_n_f32(1.0f), r, 2.0f);
}
#endif
static inline float dot(const float * a, const float * b, int64_t n) {
#if defined(__ARM_FEATURE_SVE)
    const int64_t w = svcntw(); const svbool_t p = svptrue_b32(); int64_t i = 0;
    svfloat32_t s0 = svdup_n_f32(0), s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;
    for (; i + 8 * w <= n; i += 8 * w) {
        s0 = svmla_f32_x(p, s0, svld1_f32(p, a + i), svld1_f32(p, b + i));                 s1 = svmla_f32_x(p, s1, svld1_f32(p, a + i + w), svld1_f32(p, b + i + w));
        s2 = svmla_f32_x(p, s2, svld1_f32(p, a + i + 2 * w), svld1_f32(p, b + i + 2 * w)); s3 = svmla_f32_x(p, s3, svld1_f32(p, a + i + 3 * w), svld1_f32(p, b + i + 3 * w));
        s4 = svmla_f32_x(p, s4, svld1_f32(p, a + i + 4 * w), svld1_f32(p, b + i + 4 * w)); s5 = svmla_f32_x(p, s5, svld1_f32(p, a + i + 5 * w), svld1_f32(p, b + i + 5 * w));
        s6 = svmla_f32_x(p, s6, svld1_f32(p, a + i + 6 * w), svld1_f32(p, b + i + 6 * w)); s7 = svmla_f32_x(p, s7, svld1_f32(p, a + i + 7 * w), svld1_f32(p, b + i + 7 * w));
    }
    for (; i < n; i += w) { const svbool_t q = svwhilelt_b32_s64(i, n); s0 = svmla_f32_m(q, s0, svld1_f32(q, a + i), svld1_f32(q, b + i)); }
    s0 = svadd_f32_x(p, svadd_f32_x(p, svadd_f32_x(p, s0, s1), svadd_f32_x(p, s2, s3)), svadd_f32_x(p, svadd_f32_x(p, s4, s5), svadd_f32_x(p, s6, s7)));
    return svaddv_f32(p, s0);
#else
    double s = 0; for (int64_t i = 0; i < n; i++) s += (double) a[i] * b[i]; return (float) s;
#endif
}

// down [2 n, R] times (norm(cur); norm(message)) -> [R]
static void gate_down(ggml_tensor * dst, int ith, int nth, void *) {
    const float * x = (const float *) dst->src[0]->data, * m = (const float *) dst->src[1]->data, * w = (const float *) dst->src[2]->data; const int64_t n = dst->src[0]->ne[0], R = dst->ne[0];
    int64_t a, b; rows(R, 1, ith, nth, a, b); if (a >= b) return;
    const float sx = 1.0f / sqrtf(dot(x, x, n) / n + 1e-6f), sm = 1.0f / sqrtf(dot(m, m, n) / n + 1e-6f); float t[256];
    for (int64_t r = a; r < b; r++) t[r - a] = sx * dot(w + r * 2 * n, x, n) + sm * dot(w + r * 2 * n + n, m, n);
    for (int64_t r = a; r < b; r++) ((float *) dst->data)[r] = t[r - a];
}
// cur - tanh(forget g) cur + tanh(gain g) message
static void gate_up(ggml_tensor * dst, int ith, int nth, void *) {
    const float * x = (const float *) dst->src[0]->data, * m = (const float *) dst->src[1]->data, * g = (const float *) dst->src[2]->data, * wg = (const float *) dst->src[3]->data, * wf = (const float *) dst->src[4]->data;
    const int64_t n = dst->ne[0], R = dst->src[2]->ne[0]; float * y = (float *) dst->data; int64_t a, b; rows(n, 64, ith, nth, a, b);
    for (int64_t i = a; i < b; i += 64) {
        const int64_t c = std::min<int64_t>(64, b - i); float tg[64], tf[64];
        for (int64_t j = 0; j < c; j++) { tg[j] = dot(wg + (i + j) * R, g, R); tf[j] = dot(wf + (i + j) * R, g, R); }
#if defined(__ARM_FEATURE_SVE)
        for (int64_t j = 0; j < c; j += svcntw()) { const svbool_t p = svwhilelt_b32_s64(j, c); const svfloat32_t xv = svld1_f32(p, x + i + j);
            svst1_f32(p, y + i + j, svmla_f32_x(p, svmls_f32_x(p, xv, tanhv(p, svld1_f32(p, tf + j)), xv), tanhv(p, svld1_f32(p, tg + j)), svld1_f32(p, m + i + j))); }
#else
        for (int64_t j = 0; j < c; j++) y[i + j] = x[i + j] - tanhf(tf[j]) * x[i + j] + tanhf(tg[j]) * m[i + j];
#endif
    }
}
static ggml_tensor * gate(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * msg, ggml_tensor * down, ggml_tensor * gain, ggml_tensor * forget) {
    const int64_t n = cur->ne[0], R = down->ne[1];
    if (!on() || !f32_host(down) || !f32_host(gain) || !f32_host(forget) || cur->type != GGML_TYPE_F32 || msg->type != GGML_TYPE_F32 || ggml_nelements(cur) != n || ggml_nelements(msg) != n ||
        down->ne[0] != 2 * n || gain->ne[0] != R || gain->ne[1] != n || forget->ne[0] != R || forget->ne[1] != n || R > 256) return nullptr;
    ggml_tensor * a[3] = { cur, msg, down }, * g = ggml_custom_4d(ctx, GGML_TYPE_F32, R, 1, 1, 1, a, 3, gate_down, 12, nullptr), * b[5] = { cur, msg, g, gain, forget };   // 12: one CMG, the result is one cache line
    return ggml_custom_4d(ctx, GGML_TYPE_F32, n, 1, 1, 1, b, 5, gate_up, GGML_N_TASKS_MAX, nullptr);
}

// y = s (x + conv(past, x) [+ taps per head]), and the new past into the cell. The past may be the cell itself: a channel is read before it is written.
// src: x [C], weight [K, C], past [K - 1, C], cell, [taps [K, heads]]
static void conv(ggml_tensor * dst, int ith, int nth, void *) {
    const float * x = (const float *) dst->src[0]->data, * w = (const float *) dst->src[1]->data, * h = (const float *) dst->src[2]->data, * d = dst->src[4] ? (const float *) dst->src[4]->data : nullptr;
    float * st = (float *) dst->src[3]->data, * y = (float *) dst->data; const int64_t C = dst->ne[0], K = dst->src[1]->ne[0], HC = d ? C / (ggml_nelements(dst->src[4]) / K) : C;
    const float s = 1.0f / sqrtf((float) ((d ? 2 : 1) * K + 1)); int64_t a, b; rows(C, 64, ith, nth, a, b);
#if defined(__ARM_FEATURE_SVE)
    if (K == 4) {
        for (int64_t c = a; c < b; ) {
            const int64_t e = std::min(b, (c / HC + 1) * HC); const svbool_t p = svwhilelt_b32_s64(c, e);
            const svfloat32x3_t hv = svld3_f32(p, h + 3 * c); const svfloat32x4_t wv = svld4_f32(p, w + 4 * c);
            const svfloat32_t h0 = svget3_f32(hv, 0), h1 = svget3_f32(hv, 1), h2 = svget3_f32(hv, 2), xv = svld1_f32(p, x + c);
            svfloat32_t w0 = svget4_f32(wv, 0), w1 = svget4_f32(wv, 1), w2 = svget4_f32(wv, 2), w3 = svget4_f32(wv, 3);
            if (d) { const float * t = d + c / HC * 4; w3 = svadd_n_f32_x(p, w3, t[0]); w2 = svadd_n_f32_x(p, w2, t[1]); w1 = svadd_n_f32_x(p, w1, t[2]); w0 = svadd_n_f32_x(p, w0, t[3]); }
            const svfloat32_t o = svadd_f32_x(p, svmla_f32_x(p, svmul_f32_x(p, h0, w0), h1, w1), svmla_f32_x(p, svmul_f32_x(p, h2, w2), xv, w3));
            svst3_f32(p, st + 3 * c, svcreate3_f32(h1, h2, xv)); svst1_f32(p, y + c, svmul_n_f32_x(p, svadd_f32_x(p, xv, o), s));
            c = std::min<int64_t>(e, c + svcntw());
        }
        return;
    }
#endif
    for (int64_t c = a; c < b; c++) {
        float r[16], o = 0; for (int64_t k = 0; k < K - 1; k++) r[k] = h[c * (K - 1) + k]; r[K - 1] = x[c];
        for (int64_t k = 0; k < K; k++) o += r[k] * (w[c * K + k] + (d ? d[c / HC * K + K - 1 - k] : 0.0f));
        for (int64_t k = 0; k < K - 1; k++) st[c * (K - 1) + k] = r[k + 1];
        y[c] = s * (x[c] + o);
    }
}
static ggml_tensor * convolve(ggml_context * ctx, ggml_tensor * x, ggml_tensor * weight, ggml_tensor * past, ggml_tensor * cell, ggml_tensor * taps) {
    const int64_t C = x->ne[0], K = weight->ne[0];
    if (!on() || !f32_host(weight) || !f32_host(cell) || !f32_host(past) || x->type != GGML_TYPE_F32 || ggml_nelements(x) != C || K < 2 || K > 16 || weight->ne[1] != C ||
        ggml_nelements(weight) != K * C || ggml_nelements(past) != (K - 1) * C || ggml_nelements(cell) != (K - 1) * C) return nullptr;
    if (taps && (taps->type != GGML_TYPE_F32 || ggml_nelements(taps) % K || C % (ggml_nelements(taps) / K))) return nullptr;
    ggml_tensor * a[5] = { x, weight, past, cell, taps };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, C, 1, 1, 1, a, taps ? 5 : 4, conv, GGML_N_TASKS_MAX, nullptr);
}
}   // namespace ink_one
