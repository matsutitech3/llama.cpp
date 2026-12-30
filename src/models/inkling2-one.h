#pragma once
// Inkling 2, passes of one token for each of 1 - 8 users on the CPU (LLAMA_INK_ONE_T: the most): the message gate of a looped layer (15 small ops, 96 times per token) and the short convolution with its state (6 - 18 ops, 192 times per
// token) as three custom ops. q194: of 28 ms per token about 12 are these small ops and the waits between them. LLAMA_INK_ONE=0: off
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>
#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#include <sys/mman.h>
#endif

namespace ink_one {
#if defined(__ARM_FEATURE_SVE) || defined(INK_ONE_PLAIN)
static inline bool on() { static const bool v = !(getenv("LLAMA_INK_ONE") && atoi(getenv("LLAMA_INK_ONE")) == 0); return v; }
#else
static inline bool on() { return false; }   // the plain C versions are for tests: slower than the ops that they stand for
#endif
static inline int64_t most() { static const int64_t v = getenv("LLAMA_INK_ONE_T") ? std::min(8, std::max(1, atoi(getenv("LLAMA_INK_ONE_T")))) : 8; return v; }
static inline const float * row(const ggml_tensor * t, int64_t i) { return (const float *) ((const char *) t->data + i * t->nb[1]); }   // of token i
static inline float * row(ggml_tensor * t, int64_t i) { return (float *) ((char *) t->data + i * t->nb[1]); }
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

#if defined(__ARM_FEATURE_SVE)
// q195: the gates got slower (38 us per op): 2.4 MB of f32 weights per gate, read from a page cache on one CMG. Every thread keeps its own part of them in memory that it touched
// first, as the upper 16 bits where the lower ones are 0 (weights that were bf16), in the order in which it reads them. ~55 - 110 MB in all
struct part { char * p = nullptr; int64_t a = -1, b = -1; bool bf = false; };
struct packs { std::vector<part> down, up; packs() : down(512), up(512) {} float tag[4] = {0, 0, 0, 0}; };
static char * arena(size_t n) {
    static thread_local char * at = nullptr; static thread_local size_t left = 0; n = (n + 255) & ~(size_t) 255;
    if (n > left) { const size_t m = std::max(n, (size_t) 4 << 20); void * p = mmap(nullptr, m, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (p == MAP_FAILED) return nullptr; at = (char *) p; left = m; }
    char * r = at; at += n; left -= n; return r;
}
template <class F> static bool pack(part & q, int64_t a, int64_t b, size_t n, const F & value) {   // value(i): the i-th weight of the part
    if (q.a == a && q.b == b) return q.p != nullptr;
    q.a = a; q.b = b; q.bf = true; uint32_t v;
    for (size_t i = 0; i < n && q.bf; i++) { const float f = value(i); memcpy(&v, &f, 4); q.bf = (v & 0xFFFF) == 0; }
    q.p = arena(n * (q.bf ? 2 : 4)); if (!q.p) return false;
    for (size_t i = 0; i < n; i++) { const float f = value(i); memcpy(&v, &f, 4); if (q.bf) ((uint16_t *) q.p)[i] = (uint16_t) (v >> 16); else ((float *) q.p)[i] = f; }
    return true;
}
template <bool BF> static inline svfloat32_t ldw(svbool_t p, const char * w, int64_t i) { if constexpr (BF) return svreinterpret_f32_u32(svlsl_n_u32_x(p, svld1uh_u32(p, (const uint16_t *) w + i), 16)); else return svld1_f32(p, (const float *) w + i); }
template <bool BF> static inline float dotw(const char * w, int64_t o, const float * b, int64_t n) {
    const int64_t v = svcntw(); const svbool_t p = svptrue_b32(); int64_t i = 0; svfloat32_t s0 = svdup_n_f32(0), s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;
#define INK_D(S, J) S = svmla_f32_x(p, S, ldw<BF>(p, w, o + i + J * v), svld1_f32(p, b + i + J * v));
    for (; i + 8 * v <= n; i += 8 * v) { __builtin_prefetch(w + (o + i) * (BF ? 2 : 4) + 2048, 0, 3); INK_D(s0, 0) INK_D(s1, 1) INK_D(s2, 2) INK_D(s3, 3) INK_D(s4, 4) INK_D(s5, 5) INK_D(s6, 6) INK_D(s7, 7) }
#undef INK_D
    for (; i < n; i += v) { const svbool_t q = svwhilelt_b32_s64(i, n); s0 = svmla_f32_m(q, s0, ldw<BF>(q, w, o + i), svld1_f32(q, b + i)); }
    return svaddv_f32(p, svadd_f32_x(p, svadd_f32_x(p, svadd_f32_x(p, s0, s1), svadd_f32_x(p, s2, s3)), svadd_f32_x(p, svadd_f32_x(p, s4, s5), svadd_f32_x(p, s6, s7))));
}
// t[0..127] = 64 rows of gain, then 64 of forget, times g [R]; w: [R][128], 16 lanes
template <bool BF> static inline void upw(const char * w, const float * g, int64_t R, float * t) {
    const svbool_t p = svptrue_b32(); svfloat32_t a = svdup_n_f32(0), b = a, c = a, d = a, e = a, f = a, h = a, i = a;
    for (int64_t k = 0; k < R; k++) { const svfloat32_t x = svdup_n_f32(g[k]); const int64_t o = 128 * k; __builtin_prefetch(w + o * (BF ? 2 : 4) + 1536, 0, 3);
        a = svmla_f32_x(p, a, ldw<BF>(p, w, o), x);      b = svmla_f32_x(p, b, ldw<BF>(p, w, o + 16), x); c = svmla_f32_x(p, c, ldw<BF>(p, w, o + 32), x); d = svmla_f32_x(p, d, ldw<BF>(p, w, o + 48), x);
        e = svmla_f32_x(p, e, ldw<BF>(p, w, o + 64), x); f = svmla_f32_x(p, f, ldw<BF>(p, w, o + 80), x); h = svmla_f32_x(p, h, ldw<BF>(p, w, o + 96), x); i = svmla_f32_x(p, i, ldw<BF>(p, w, o + 112), x); }
    svst1_f32(p, t, a); svst1_f32(p, t + 16, b); svst1_f32(p, t + 32, c); svst1_f32(p, t + 48, d); svst1_f32(p, t + 64, e); svst1_f32(p, t + 80, f); svst1_f32(p, t + 96, h); svst1_f32(p, t + 112, i);
}
static packs * packs_of(const ggml_tensor * down) {   // one set per gate; the tag guards against another model at the same address
    static const bool on = !(getenv("LLAMA_INK_PACK") && atoi(getenv("LLAMA_INK_PACK")) == 0);
    if (!on || !down->data || !down->buffer || svcntw() != 16) return nullptr;
    static std::mutex mu; static std::map<const void *, packs *> m; std::lock_guard<std::mutex> l(mu);
    const float * w = (const float *) down->data; const int64_t n = ggml_nelements(down); const float t[4] = { w[1], w[n / 3], w[n / 2], w[n - 2] };
    packs *& q = m[w]; if (!q || memcmp(q->tag, t, sizeof(t))) { q = new packs(); memcpy(q->tag, t, sizeof(t)); }
    return q;
}
#else
struct packs;
static packs * packs_of(const ggml_tensor *) { return nullptr; }
#endif

// down [2 n, R] times (norm(cur); norm(message)) -> [R, T]
static void gate_down(ggml_tensor * dst, int ith, int nth, void * ud) {
    const float * w = (const float *) dst->src[2]->data; const int64_t n = dst->src[0]->ne[0], R = dst->ne[0], T = dst->ne[1];
    int64_t a, b; rows(R, 1, ith, nth, a, b); if (a >= b) return;
    float t[8][256], sx[8], sm[8]; const float * x[8], * m[8];
    for (int64_t i = 0; i < T; i++) { x[i] = row(dst->src[0], i); m[i] = row(dst->src[1], i); sx[i] = 1.0f / sqrtf(dot(x[i], x[i], n) / n + 1e-6f); sm[i] = 1.0f / sqrtf(dot(m[i], m[i], n) / n + 1e-6f); }
    bool done = false;
#if defined(__ARM_FEATURE_SVE)
    if (ud && nth <= 512) {
        part & q = ((packs *) ud)->down[ith];
        if (pack(q, a, b, (size_t) (b - a) * 2 * n, [&](size_t i) { return w[a * 2 * n + i]; })) {
            done = true;
            for (int64_t r = 0; r < b - a; r++) for (int64_t i = 0; i < T; i++) t[i][r] = q.bf ? sx[i] * dotw<true>(q.p, r * 2 * n, x[i], n) + sm[i] * dotw<true>(q.p, r * 2 * n + n, m[i], n) : sx[i] * dotw<false>(q.p, r * 2 * n, x[i], n) + sm[i] * dotw<false>(q.p, r * 2 * n + n, m[i], n);
        }
    }
#endif
    (void) ud;
    if (!done) for (int64_t r = a; r < b; r++) for (int64_t i = 0; i < T; i++) t[i][r - a] = sx[i] * dot(w + r * 2 * n, x[i], n) + sm[i] * dot(w + r * 2 * n + n, m[i], n);
    for (int64_t i = 0; i < T; i++) memcpy(row(dst, i) + a, t[i], (b - a) * 4);
}
// cur - tanh(forget g) cur + tanh(gain g) message
static void gate_up(ggml_tensor * dst, int ith, int nth, void * ud) {
    const float * wg = (const float *) dst->src[3]->data, * wf = (const float *) dst->src[4]->data;
    const int64_t n = dst->ne[0], T = dst->ne[1], R = dst->src[2]->ne[0]; int64_t a, b; rows(n, 64, ith, nth, a, b);
    const char * pw = nullptr; bool bf = false; (void) ud; (void) pw; (void) bf;
#if defined(__ARM_FEATURE_SVE)
    if (ud && nth <= 512 && a < b) {
        part & q = ((packs *) ud)->up[ith]; const int64_t nb = (b - a + 63) / 64;
        if (pack(q, a, b, (size_t) nb * R * 128, [&](size_t i) { const int64_t bl = i / (R * 128), k = i / 128 % R, j = i % 128, row = a + bl * 64 + j % 64; return row >= n ? 0.0f : (j < 64 ? wg : wf)[row * R + k]; })) { pw = q.p; bf = q.bf; }
    }
#endif
    for (int64_t i = a; i < b; i += 64) for (int64_t u = 0; u < T; u++) {
        const float * x = row(dst->src[0], u), * m = row(dst->src[1], u), * g = row(dst->src[2], u); float * y = row(dst, u);
        const int64_t c = std::min<int64_t>(64, b - i); alignas(256) float tgf[128]; float * tg = tgf, * tf = tgf + 64;
#if defined(__ARM_FEATURE_SVE)
        if (pw) { const int64_t o = (i - a) / 64 * R * 128; if (bf) upw<true>(pw + 2 * o, g, R, tgf); else upw<false>(pw + 4 * o, g, R, tgf); } else
#endif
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
    const int64_t n = cur->ne[0], R = down->ne[1], T = cur->ne[1];
    if (!on() || !f32_host(down) || !f32_host(gain) || !f32_host(forget) || cur->type != GGML_TYPE_F32 || msg->type != GGML_TYPE_F32 || T > most() || ggml_nelements(cur) != n * T || msg->ne[0] != n || msg->ne[1] != T || ggml_nelements(msg) != n * T || cur->nb[0] != 4 || msg->nb[0] != 4 ||
        down->ne[0] != 2 * n || gain->ne[0] != R || gain->ne[1] != n || forget->ne[0] != R || forget->ne[1] != n || R > 256) return nullptr;
    packs * ud = packs_of(down);
    ggml_tensor * a[3] = { cur, msg, down }, * g = ggml_custom_4d(ctx, GGML_TYPE_F32, R, T, 1, 1, a, 3, gate_down, 12, ud), * b[5] = { cur, msg, g, gain, forget };   // 12: one CMG, the result is one cache line
    return ggml_custom_4d(ctx, GGML_TYPE_F32, n, T, 1, 1, b, 5, gate_up, GGML_N_TASKS_MAX, ud);
}

// y = s (x + conv(past, x) [+ taps per head]), and the new past into the cell. The past may be the cell itself: a channel is read before it is written.
// src: x [C, T], weight [K, C], past [K - 1, C, T], cell [(K - 1) C, T], [taps [K heads, T]]; every token is of another user
static void conv_token(ggml_tensor * dst, int ith, int nth, int64_t u) {
    const float * x = row(dst->src[0], u), * w = (const float *) dst->src[1]->data, * h = (const float *) ((const char *) dst->src[2]->data + u * dst->src[2]->nb[2]), * d = dst->src[4] ? row(dst->src[4], u) : nullptr;
    float * st = row(dst->src[3], u), * y = row(dst, u); const int64_t C = dst->ne[0], K = dst->src[1]->ne[0], HC = d ? C / (dst->src[4]->ne[0] / K) : C;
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
static void conv(ggml_tensor * dst, int ith, int nth, void *) { for (int64_t u = 0; u < dst->ne[1]; u++) conv_token(dst, ith, nth, u); }
static ggml_tensor * convolve(ggml_context * ctx, ggml_tensor * x, ggml_tensor * weight, ggml_tensor * past, ggml_tensor * cell, ggml_tensor * taps) {
    const int64_t C = x->ne[0], K = weight->ne[0], T = x->ne[1];
    const auto host = [](const ggml_tensor * t) { return t->type == GGML_TYPE_F32 && t->nb[0] == 4 && (!t->buffer || ggml_backend_buffer_is_host(t->buffer)); };
    if (!on() || T > most() || !f32_host(weight) || !host(cell) || !host(past) || x->type != GGML_TYPE_F32 || x->nb[0] != 4 || ggml_nelements(x) != C * T || K < 2 || K > 16 || weight->ne[1] != C || ggml_nelements(weight) != K * C ||
        past->ne[0] != K - 1 || past->ne[1] != C || past->ne[2] != T || past->nb[1] != (size_t) (K - 1) * 4 || cell->ne[0] != (K - 1) * C || cell->ne[1] != T) return nullptr;
    if (taps && (taps->type != GGML_TYPE_F32 || taps->nb[0] != 4 || taps->ne[0] % K || C % (taps->ne[0] / K) || taps->ne[1] != T || ggml_nelements(taps) != taps->ne[0] * T)) return nullptr;
    ggml_tensor * a[5] = { x, weight, past, cell, taps };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, C, T, 1, 1, a, taps ? 5 : 4, conv, GGML_N_TASKS_MAX, nullptr);
}
}   // namespace ink_one
