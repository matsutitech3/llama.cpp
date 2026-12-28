#include "gemv.h"
#include <cstdlib>
#include <cstdio>
#include <algorithm>

#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE) && defined(__ARM_FEATURE_SVE_BITS) && __ARM_FEATURE_SVE_BITS == 512
#define GEMV_AVAILABLE 1
#endif

#ifndef GEMV_AVAILABLE
bool ggml_f32_gemv_eligible(const struct ggml_tensor *) { return false; }
void ggml_f32_gemv_compute(const struct ggml_compute_params *, struct ggml_tensor *) {}
bool ggml_f32_gemm_eligible(const struct ggml_tensor *) { return false; }
void ggml_f32_gemm_compute(const struct ggml_compute_params *, struct ggml_tensor *) {}
bool ggml_ssm_conv_sve_eligible(const struct ggml_tensor *) { return false; }
void ggml_ssm_conv_sve_compute(const struct ggml_compute_params *, struct ggml_tensor *) {}
void ggml_moe_sum_compute(const struct ggml_compute_params *, const struct ggml_tensor *, struct ggml_tensor *) {}
void ggml_moe_topk_f32(const float * p, int n, int k, int32_t * ids) {
    float t[1024]; for (int i = 0; i < n; i++) t[i] = p[i];
    for (int e = 0; e < k; e++) { int b = 0; for (int i = 1; i < n; i++) if (t[i] > t[b]) b = i; ids[e] = b; t[b] = -__builtin_inff(); }
}
#else

#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include <arm_sve.h>
#include <mutex>
#include <unordered_map>

typedef svfloat32_t v_f32 __attribute__((arm_sve_vector_bits(512)));

static int gemv_maxt() {   // GGML_F32GEMV_MAXT=1: one token only (the previous behaviour)
    static const int v = getenv("GGML_F32GEMV_MAXT") ? atoi(getenv("GGML_F32GEMV_MAXT")) : 16;
    return v < 1 ? 1 : (v > 16 ? 16 : v);
}
bool ggml_f32_gemv_eligible(const struct ggml_tensor * dst) {
    static int en = -1;
    if (en < 0) { const char * e = getenv("GGML_F32GEMV"); en = e ? atoi(e) : 1; }
    if (!en) return false;
    const ggml_tensor * a = dst->src[0], * b = dst->src[1];
    // tokens = all rows of the activation, whatever dims they sit in ([K,T], [K,1,T]: the MoE router of a verification pass)
    const int64_t T = b->ne[1] * b->ne[2] * b->ne[3];
    const bool ok = a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           T >= 1 && T <= gemv_maxt() && a->ne[2] == 1 && a->ne[3] == 1 &&
           a->ne[0] % 64 == 0 && a->nb[0] == 4 && ggml_is_contiguous(b) && ggml_is_contiguous(dst) && dst->ne[0] == a->ne[1];
    if (!ok && T >= 2 && T <= 16 && a->type == GGML_TYPE_F32 && getenv("GGML_FUSE_DEBUG")) {
        static int shown = 0;
        if (shown++ < 4) fprintf(stderr, "f32 gemv not eligible: %s a=[%lld,%lld,%lld,%lld] b=[%lld,%lld,%lld,%lld] nb1=%zu nb2=%zu contig=%d dst contig=%d\n", dst->name,
            (long long) a->ne[0], (long long) a->ne[1], (long long) a->ne[2], (long long) a->ne[3], (long long) b->ne[0], (long long) b->ne[1], (long long) b->ne[2],
            (long long) b->ne[3], b->nb[1], b->nb[2], (int) ggml_is_contiguous(b), (int) ggml_is_contiguous(dst));
    }
    return ok;
}

// two rows per step, four vectors of K per row in flight
static inline void dot2(const float * w0, const float * w1, const float * x, int K, float * o0, float * o1) {
    const svbool_t pg = svptrue_b32();
    v_f32 a0 = svdup_n_f32(0), a1 = svdup_n_f32(0), a2 = svdup_n_f32(0), a3 = svdup_n_f32(0);
    v_f32 b0 = svdup_n_f32(0), b1 = svdup_n_f32(0), b2 = svdup_n_f32(0), b3 = svdup_n_f32(0);
    for (int k = 0; k < K; k += 64) {
        const v_f32 x0 = svld1_f32(pg, x + k), x1 = svld1_f32(pg, x + k + 16), x2 = svld1_f32(pg, x + k + 32), x3 = svld1_f32(pg, x + k + 48);
        a0 = svmla_f32_x(pg, a0, svld1_f32(pg, w0 + k), x0); a1 = svmla_f32_x(pg, a1, svld1_f32(pg, w0 + k + 16), x1);
        a2 = svmla_f32_x(pg, a2, svld1_f32(pg, w0 + k + 32), x2); a3 = svmla_f32_x(pg, a3, svld1_f32(pg, w0 + k + 48), x3);
        b0 = svmla_f32_x(pg, b0, svld1_f32(pg, w1 + k), x0); b1 = svmla_f32_x(pg, b1, svld1_f32(pg, w1 + k + 16), x1);
        b2 = svmla_f32_x(pg, b2, svld1_f32(pg, w1 + k + 32), x2); b3 = svmla_f32_x(pg, b3, svld1_f32(pg, w1 + k + 48), x3);
    }
    *o0 = svaddv_f32(pg, svadd_f32_x(pg, svadd_f32_x(pg, a0, a1), svadd_f32_x(pg, a2, a3)));
    *o1 = svaddv_f32(pg, svadd_f32_x(pg, svadd_f32_x(pg, b0, b1), svadd_f32_x(pg, b2, b3)));
}

// one weight row x TT tokens: each weight vector is loaded once and applied to all TT tokens (2 vectors of K per step)
template <int TT>
static inline void dotT(const float * w, const float * const * x, int K, float * o) {
    const svbool_t pg = svptrue_b32();
    v_f32 a0[TT], a1[TT];
    for (int t = 0; t < TT; t++) { a0[t] = svdup_n_f32(0); a1[t] = svdup_n_f32(0); }
    for (int k = 0; k < K; k += 32) {
        const v_f32 w0 = svld1_f32(pg, w + k), w1 = svld1_f32(pg, w + k + 16);
        for (int t = 0; t < TT; t++) { a0[t] = svmla_f32_x(pg, a0[t], w0, svld1_f32(pg, x[t] + k)); a1[t] = svmla_f32_x(pg, a1[t], w1, svld1_f32(pg, x[t] + k + 16)); }
    }
    for (int t = 0; t < TT; t++) o[t] = svaddv_f32(pg, svadd_f32_x(pg, a0[t], a1[t]));
}

struct alignas(256) gemv_parts { struct alignas(256) { uint32_t v; } n[256]; alignas(256) float o[2][256 * 32][2]; };   // one 256-byte line per thread
static gemv_parts * gemv_parts_get(const void * pool) {
    static thread_local const void * tl_pool = nullptr; static thread_local gemv_parts * tl_q = nullptr;
    if (tl_pool != pool) {
        static std::mutex mu; static std::unordered_map<const void *, gemv_parts *> m;
        std::lock_guard<std::mutex> l(mu);
        gemv_parts * & q = m[pool];
        if (!q) { q = (gemv_parts *) aligned_alloc(256, sizeof(gemv_parts)); for (auto & e : q->n) e.v = 0; }
        tl_pool = pool; tl_q = q;
    }
    return tl_q;
}

void ggml_f32_gemv_compute(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * a = dst->src[0], * b = dst->src[1];
    const int K = (int) a->ne[0], M = (int) a->ne[1];
    if (b->ne[1] * b->ne[2] * b->ne[3] > 1) {
        // several tokens (speculative verification, small batches): the stock f32 path took 745 us at 8 tokens (K=2048 M=256)
        // activation and output are contiguous: token t at t*K and t*M floats
        const int T = (int) (b->ne[1] * b->ne[2] * b->ne[3]), ith = params->ith, nth = params->nth;
        const int lo = (int) ((int64_t) M * ith / nth), hi = (int) ((int64_t) M * (ith + 1) / nth);
        const float * xs[16];
        for (int t = 0; t < T; t++) xs[t] = (const float *) b->data + (size_t) t * K;
        for (int r = lo; r < hi; r++) {
            const float * w = (const float *) ((const char *) a->data + (size_t) r * a->nb[1]);
            float o[16];
            for (int t0 = 0; t0 < T; t0 += 8) {
                const int n = T - t0 < 8 ? T - t0 : 8;
                switch (n) {
                    case 1: dotT<1>(w, xs + t0, K, o + t0); break; case 2: dotT<2>(w, xs + t0, K, o + t0); break;
                    case 3: dotT<3>(w, xs + t0, K, o + t0); break; case 4: dotT<4>(w, xs + t0, K, o + t0); break;
                    case 5: dotT<5>(w, xs + t0, K, o + t0); break; case 6: dotT<6>(w, xs + t0, K, o + t0); break;
                    case 7: dotT<7>(w, xs + t0, K, o + t0); break; default: dotT<8>(w, xs + t0, K, o + t0); break;
                }
            }
            for (int t = 0; t < T; t++) ((float *) dst->data)[(size_t) t * M + r] = o[t];
        }
        return;
    }
    const int items = (M + 1) / 2;
    const int ith = params->ith, nth = params->nth;
    // few long rows (DeepSeek V4.1 hc mixes, 24 x 20480: 12 of 48 threads worked, 13 us): every pair of rows cut into P pieces of K, partial sums
    // added by thread 0 after a barrier. GGML_F32GEMV_SPLITK=0: off
    static const bool split_on = !(getenv("GGML_F32GEMV_SPLITK") && atoi(getenv("GGML_F32GEMV_SPLITK")) == 0);
    const int P = K >= 4096 && items <= 32 ? std::min(std::min(nth / items, 8), K / 1024) : 1;
    if (split_on && P >= 2 && nth <= 256) {
        gemv_parts * q = gemv_parts_get(params->threadpool);
        float (* o)[2] = q->o[q->n[ith].v++ & 1];   // two in turn: without a barrier after this node, others may write the next one's while thread 0 adds
        const int KB = K / 64;
        if (ith < items * P) {
            const int it = ith / P, p = ith % P, k0 = KB * p / P * 64, k1 = KB * (p + 1) / P * 64, r0 = 2 * it, r1 = r0 + 1 < M ? r0 + 1 : r0;
            dot2((const float *) ((const char *) a->data + (size_t) r0 * a->nb[1]) + k0, (const float *) ((const char *) a->data + (size_t) r1 * a->nb[1]) + k0,
                 (const float *) b->data + k0, k1 - k0, &o[ith * 32][0], &o[ith * 32][1]);
        }
        ggml_barrier(params->threadpool);
        if (ith == 0) for (int it = 0; it < items; it++) {
            float s0 = 0, s1 = 0;
            for (int p = 0; p < P; p++) { s0 += o[(it * P + p) * 32][0]; s1 += o[(it * P + p) * 32][1]; }
            ((float *) dst->data)[2 * it] = s0; if (2 * it + 1 < M) ((float *) dst->data)[2 * it + 1] = s1;
        }
        return;
    }
    const int lo = (int) ((int64_t) items * ith / nth), hi = (int) ((int64_t) items * (ith + 1) / nth);
    const char * wb = (const char *) a->data;
    const float * x = (const float *) b->data;
    float * y = (float *) dst->data;
    for (int it = lo; it < hi; it++) {
        const int r0 = 2 * it, r1 = r0 + 1 < M ? r0 + 1 : r0;
        float o0, o1;
        dot2((const float *) (wb + (size_t) r0 * a->nb[1]), (const float *) (wb + (size_t) r1 * a->nb[1]), x, K, &o0, &o1);
        y[r0] = o0;
        if (r1 != r0) y[r1] = o1;
    }
}

void ggml_moe_sum_compute(const struct ggml_compute_params * params, const struct ggml_tensor * mul, struct ggml_tensor * dst) {
    static int dbg = -1;
    if (dbg < 0) { const char * e = getenv("GGML_FUSE_DEBUG"); dbg = e && atoi(e); }
    if (dbg > 0 && params->ith == 0) { static int once = 0; if (!once++) fprintf(stderr, "moe-sum fused (n_used=%d)\n", (int) mul->ne[1]); }
    const ggml_tensor * ex = mul->src[0], * w = mul->src[1];
    const int ne = (int) mul->ne[1];
    const int64_t n = mul->ne[0];
    const float * xp[16]; float wv[16];
    for (int e = 0; e < ne; e++) {
        xp[e] = (const float *) ((const char *) ex->data + (size_t) e * ex->nb[1]);
        wv[e] = *(const float *) ((const char *) w->data + (size_t) e * w->nb[1]);
    }
    float * out = (float *) dst->data;
    const int64_t nunit = (n + 63) / 64;                       // one unit = 4 vectors = 256 B of output = one cache line
    for (int64_t u = params->ith; u < nunit; u += params->nth) {
        for (int v = 0; v < 4; v++) {
            const int64_t j = u * 64 + v * 16;
            if (j >= n) break;
            const svbool_t pg = svwhilelt_b32_s64(j, n);
            svfloat32_t acc = svmul_n_f32_x(pg, svld1_f32(pg, xp[0] + j), wv[0]);
            for (int e = 1; e < ne; e++) acc = svadd_f32_x(pg, acc, svmul_n_f32_x(pg, svld1_f32(pg, xp[e] + j), wv[e]));
            svst1_f32(pg, out + j, acc);
        }
    }
}


// ---------------------------------------------------------------- f32 GEMM (prefill)
bool ggml_f32_gemm_eligible(const struct ggml_tensor * dst) {
    static int en = -1;
    if (en < 0) { const char * e = getenv("GGML_F32GEMM"); en = e ? atoi(e) : 1; }
    if (!en) return false;
    const ggml_tensor * a = dst->src[0], * b = dst->src[1];
    const int64_t T = b->ne[1] * b->ne[2] * b->ne[3];
    return a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && T > gemv_maxt() &&
           a->ne[2] == 1 && a->ne[3] == 1 && a->ne[0] % 16 == 0 && a->nb[0] == 4 && b->nb[0] == 4 &&
           ggml_is_contiguous(b) && ggml_is_contiguous(dst) && dst->ne[0] == a->ne[1];
}

// 4 rows x 6 tokens of dot products over K (multiple of 16): 24 vector accumulators (named: arrays of SVE vectors end up in
// memory), 4 weight + 1 activation vector live, reduced once at the end
static inline void gemm_4x6(const float * const * w, const float * const * x, int K, float * out, size_t os, bool add) {
    const svbool_t pg = svptrue_b32();
    const float * w0 = w[0], * w1 = w[1], * w2 = w[2], * w3 = w[3];
    v_f32 a00 = svdup_n_f32(0), a01 = a00, a02 = a00, a03 = a00, a04 = a00, a05 = a00;
    v_f32 a10 = a00, a11 = a00, a12 = a00, a13 = a00, a14 = a00, a15 = a00;
    v_f32 a20 = a00, a21 = a00, a22 = a00, a23 = a00, a24 = a00, a25 = a00;
    v_f32 a30 = a00, a31 = a00, a32 = a00, a33 = a00, a34 = a00, a35 = a00;
    for (int k = 0; k < K; k += 16) {
        const v_f32 v0 = svld1_f32(pg, w0 + k), v1 = svld1_f32(pg, w1 + k), v2 = svld1_f32(pg, w2 + k), v3 = svld1_f32(pg, w3 + k);
#define G4(U) { const v_f32 xv = svld1_f32(pg, x[U] + k); \
        a0##U = svmla_f32_x(pg, a0##U, v0, xv); a1##U = svmla_f32_x(pg, a1##U, v1, xv); \
        a2##U = svmla_f32_x(pg, a2##U, v2, xv); a3##U = svmla_f32_x(pg, a3##U, v3, xv); }
        G4(0) G4(1) G4(2) G4(3) G4(4) G4(5)
#undef G4
    }
#define S4(U) { float * o = out + U * os; if (!add) o[0] = o[1] = o[2] = o[3] = 0.0f; o[0] += svaddv_f32(pg, a0##U); o[1] += svaddv_f32(pg, a1##U); \
        o[2] += svaddv_f32(pg, a2##U); o[3] += svaddv_f32(pg, a3##U); }
    S4(0) S4(1) S4(2) S4(3) S4(4) S4(5)
#undef S4
}

// edges: up to 4 rows x 1 token, or 1 row x 6 tokens
static inline void gemm_rx1(const float * const * w, int R, const float * x, int K, float * out, bool add) {
    const svbool_t pg = svptrue_b32();
    v_f32 a0 = svdup_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
    for (int k = 0; k < K; k += 16) {
        const v_f32 xv = svld1_f32(pg, x + k);
        a0 = svmla_f32_x(pg, a0, svld1_f32(pg, w[0] + k), xv);
        if (R > 1) a1 = svmla_f32_x(pg, a1, svld1_f32(pg, w[1] + k), xv);
        if (R > 2) a2 = svmla_f32_x(pg, a2, svld1_f32(pg, w[2] + k), xv);
        if (R > 3) a3 = svmla_f32_x(pg, a3, svld1_f32(pg, w[3] + k), xv);
    }
    if (!add) for (int r = 0; r < R; r++) out[r] = 0.0f;
    out[0] += svaddv_f32(pg, a0);
    if (R > 1) out[1] += svaddv_f32(pg, a1);
    if (R > 2) out[2] += svaddv_f32(pg, a2);
    if (R > 3) out[3] += svaddv_f32(pg, a3);
}
static inline void gemm_1x6(const float * w0, const float * const * x, int K, float * out, size_t os, bool add) {
    const svbool_t pg = svptrue_b32();
    v_f32 a0 = svdup_n_f32(0), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0;
    for (int k = 0; k < K; k += 16) {
        const v_f32 v = svld1_f32(pg, w0 + k);
        a0 = svmla_f32_x(pg, a0, v, svld1_f32(pg, x[0] + k)); a1 = svmla_f32_x(pg, a1, v, svld1_f32(pg, x[1] + k));
        a2 = svmla_f32_x(pg, a2, v, svld1_f32(pg, x[2] + k)); a3 = svmla_f32_x(pg, a3, v, svld1_f32(pg, x[3] + k));
        a4 = svmla_f32_x(pg, a4, v, svld1_f32(pg, x[4] + k)); a5 = svmla_f32_x(pg, a5, v, svld1_f32(pg, x[5] + k));
    }
    if (!add) for (int u = 0; u < 6; u++) out[u * os] = 0.0f;
    out[0] += svaddv_f32(pg, a0); out[os] += svaddv_f32(pg, a1); out[2 * os] += svaddv_f32(pg, a2);
    out[3 * os] += svaddv_f32(pg, a3); out[4 * os] += svaddv_f32(pg, a4); out[5 * os] += svaddv_f32(pg, a5);
}

static void gemm_rows(const float * const * w, int R, const float * xb, size_t xs, int64_t t0, int64_t t1, int K, float * d, size_t ds, bool add = false) {
    int64_t t = t0;
    for (; t + 6 <= t1; t += 6) {
        const float * x[6]; for (int u = 0; u < 6; u++) x[u] = xb + (t + u) * xs;
        if (R == 4) gemm_4x6(w, x, K, d + t * ds, ds, add);
        else for (int r = 0; r < R; r++) gemm_1x6(w[r], x, K, d + t * ds + r, ds, add);
    }
    for (; t < t1; t++) gemm_rx1(w, R, xb + t * xs, K, d + t * ds, add);
}


// ---- outer-product form (GGML_F32GEMM=2): weights transposed once to [K][M] and cached per tensor (constant weights); a tile is
// 32 rows (2 vectors, lanes = rows) x 8 tokens: per k, 2 weight-vector loads + 8 broadcast activation loads for 16 FMLAs, ~10
// bytes per FMLA against ~27 for the 4 x 6 dot-product tiles above, which fetch 80 KB from L2 per tile (dsWA: MoE router
// K=2048 M=256 T=1024 at 1.68 TFLOPS, 0.35 s of pp8192). Sums in k order (not the dot form's 16 partial sums): KLD check.
static std::mutex g_wt_mu;
struct wt_ent { float * wt; int64_t K, M; float s[3]; };
static std::unordered_map<const void *, wt_ent> g_wt;
// an entry is valid only for the same shape and the same sampled values (a freed weight buffer can be reused at the same address)
static float * wt_find(const ggml_tensor * a) {
    std::lock_guard<std::mutex> l(g_wt_mu);
    auto it = g_wt.find(a->data);
    if (it == g_wt.end()) return nullptr;
    const wt_ent & e = it->second;
    const float * w = (const float *) a->data;
    const float * wl = (const float *) ((const char *) a->data + (a->ne[1] - 1) * a->nb[1]);
    if (e.K != a->ne[0] || e.M != a->ne[1] || e.s[0] != w[0] || e.s[1] != wl[a->ne[0] - 1] || e.s[2] != w[a->ne[0] / 2]) return nullptr;
    return e.wt;
}
template <int JB>
static inline __attribute__((always_inline)) void gemm_op_tile(const float * wt, int64_t M, int64_t m0, const float * xb, size_t xs,
                                                              int64_t t0, int K, float * d, size_t ds) {
    const svbool_t p = svptrue_b32();
    v_f32 acc[JB][2];
    for (int j = 0; j < JB; j++) { acc[j][0] = svdup_n_f32(0.0f); acc[j][1] = svdup_n_f32(0.0f); }
    const float * x0 = xb + t0 * xs;
    for (int k = 0; k < K; k++) {
        const v_f32 a0 = svld1_f32(p, wt + (size_t) k * M + m0), a1 = svld1_f32(p, wt + (size_t) k * M + m0 + 16);
        for (int j = 0; j < JB; j++) {
            const v_f32 b = svdup_n_f32(x0[(size_t) j * xs + k]);
            acc[j][0] = svmla_f32_x(p, acc[j][0], a0, b);
            acc[j][1] = svmla_f32_x(p, acc[j][1], a1, b);
        }
    }
    for (int j = 0; j < JB; j++) {
        svst1_f32(p, d + (t0 + j) * ds + m0, acc[j][0]); svst1_f32(p, d + (t0 + j) * ds + m0 + 16, acc[j][1]);
    }
}
static void ggml_f32_gemm_op(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * a = dst->src[0], * b = dst->src[1];
    const int K = (int) a->ne[0];
    const int64_t M = a->ne[1], T = b->ne[1] * b->ne[2] * b->ne[3];
    const int nth = params->nth, ith = params->ith;
    // transposed weights: every thread looks first, then one barrier, so all take the same branch (an entry is only inserted
    // after that barrier)
    float * wt = wt_find(a);
    ggml_barrier(params->threadpool);
    if (!wt) {
        if (ith == 0) {
            std::lock_guard<std::mutex> l(g_wt_mu);
            auto it = g_wt.find(a->data);
            if (it != g_wt.end()) free(it->second.wt);
            const float * w0 = (const float *) a->data;
            const float * wl = (const float *) ((const char *) a->data + (M - 1) * a->nb[1]);
            g_wt[a->data] = { (float *) aligned_alloc(256, ((size_t) K * M * sizeof(float) + 255) / 256 * 256), K, M,
                              { w0[0], wl[K - 1], w0[K / 2] } };
        }
        ggml_barrier(params->threadpool);
        { std::lock_guard<std::mutex> l(g_wt_mu); wt = g_wt[a->data].wt; }
        for (int64_t m = ith; m < M; m += nth) {
            const float * row = (const float *) ((const char *) a->data + m * a->nb[1]);
            for (int k = 0; k < K; k++) wt[(size_t) k * M + m] = row[k];
        }
        ggml_barrier(params->threadpool);
    }
    const float * xb = (const float *) b->data;
    const size_t xs = b->nb[1] / 4, ds = dst->nb[1] / 4;
    float * d = (float *) dst->data;
    const int64_t nmb = M / 32, ntb = (T + 7) / 8, items = nmb * ntb;
    for (int64_t i = (items * ith) / nth; i < (items * (ith + 1)) / nth; i++) {
        const int64_t mb = i % nmb, tb = i / nmb, t0 = tb * 8, tn = std::min<int64_t>(8, T - t0);
        if (tn == 8) gemm_op_tile<8>(wt, M, mb * 32, xb, xs, t0, K, d, ds);
        else for (int64_t t = t0; t < t0 + tn; t++) gemm_op_tile<1>(wt, M, mb * 32, xb, xs, t, K, d, ds);
    }
}

// Small K (<= 64: Inkling 2's position-bias table, K 16, M 1025, 24576 rows, and its rank-64 products): one horizontal sum per output is most of the dot form's
// work (q192: 0.10 and 0.35 TFLOPS). Here lanes = rows of the weights: src0 transposed in parallel into panels of 32 rows, tiles of 2 vectors x 8 tokens.
// GGML_F32GEMM_SK=0: off
template <int TT>
static inline void sk_tile(const float * P, const float * x, size_t xs, int K, float * d, size_t ds, svbool_t p0, svbool_t p1) {
    const svbool_t p = svptrue_b32();
    v_f32 a[TT], b[TT];
#pragma GCC unroll 8
    for (int t = 0; t < TT; t++) a[t] = b[t] = svdup_n_f32(0.0f);
    for (int k = 0; k < K; k++) {
        const v_f32 w0 = svld1_f32(p, P + 32 * k), w1 = svld1_f32(p, P + 32 * k + 16);
#pragma GCC unroll 8
        for (int t = 0; t < TT; t++) { const v_f32 v = svdup_n_f32(x[t * xs + k]); a[t] = svmla_f32_x(p, a[t], w0, v); b[t] = svmla_f32_x(p, b[t], w1, v); }
    }
#pragma GCC unroll 8
    for (int t = 0; t < TT; t++) { svst1_f32(p0, d + t * ds, a[t]); svst1_f32(p1, d + t * ds + 16, b[t]); }
}
static bool sk_ok(const ggml_tensor * dst) {
    static const bool on = !(getenv("GGML_F32GEMM_SK") && atoi(getenv("GGML_F32GEMM_SK")) == 0);
    const int64_t K = dst->src[0]->ne[0], M = dst->src[0]->ne[1], T = dst->src[1]->ne[1] * dst->src[1]->ne[2] * dst->src[1]->ne[3];
    return on && K <= 64 && M >= 16 && T >= 64 && K * M * T >= (int64_t) 1 << 22;
}
static void sk_compute(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * a = dst->src[0], * b = dst->src[1];
    const int64_t K = a->ne[0], M = a->ne[1], T = b->ne[1] * b->ne[2] * b->ne[3], NP = (M + 31) / 32; const int ith = params->ith, nth = params->nth;
    static std::mutex mu; static std::unordered_map<const void *, std::pair<float *, size_t>> bufs;   // one buffer per pool, grows
    const auto buf = [&](size_t n) { std::lock_guard<std::mutex> l(mu); auto & e = bufs[params->threadpool];
        if (e.second < n) { free(e.first); e.first = (float *) aligned_alloc(256, (n * 4 + 255) & ~(size_t) 255); GGML_ASSERT(e.first); e.second = n; } return e.first; };
    if (ith == 0) buf((size_t) NP * 32 * K);
    ggml_barrier(params->threadpool);
    float * P = buf(0);
    for (int64_t n = NP * ith / nth; n < NP * (ith + 1) / nth; n++) for (int r = 0; r < 32; r++) {
        const float * w = n * 32 + r < M ? (const float *) ((const char *) a->data + (n * 32 + r) * a->nb[1]) : nullptr;
        for (int64_t k = 0; k < K; k++) P[(n * K + k) * 32 + r] = w ? w[k] : 0.0f;
    }
    ggml_barrier(params->threadpool);
    const int64_t TB = (T + 7) / 8, t0 = std::min(T, TB * ith / nth * 8), t1 = std::min(T, TB * (ith + 1) / nth * 8);
    const float * x = (const float *) b->data; float * d = (float *) dst->data;
    for (int64_t t = t0; t < t1; t += 8) for (int64_t n = 0; n < NP; n++) {
        const svbool_t p0 = svwhilelt_b32_s64(n * 32, M), p1 = svwhilelt_b32_s64(n * 32 + 16, M);
        const float * Pn = P + n * K * 32, * xt = x + t * K; float * dt = d + t * M + n * 32; int64_t u = std::min<int64_t>(8, t1 - t);
        if (u == 8) sk_tile<8>(Pn, xt, K, (int) K, dt, M, p0, p1);
        else for (int64_t i = 0; i < u; i++) sk_tile<1>(Pn, xt + i * K, K, (int) K, dt + i * M, M, p0, p1);
    }
}

void ggml_f32_gemm_compute(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (sk_ok(dst)) { sk_compute(params, dst); return; }
    static const int mode = getenv("GGML_F32GEMM") ? atoi(getenv("GGML_F32GEMM")) : 1;
    if (mode == 2 && dst->src[0]->ne[1] % 32 == 0 && dst->src[0]->ne[0] <= 65536) { ggml_f32_gemm_op(params, dst); return; }
    const ggml_tensor * a = dst->src[0], * b = dst->src[1];
    const int K = (int) a->ne[0];
    const int64_t M = a->ne[1], T = b->ne[1] * b->ne[2] * b->ne[3];
    const int nth = params->nth, ith = params->ith;
    // threads on a gm x gt grid: row groups of >= 32 rows (their weights stay in L2), the rest split the tokens
    int gm = 1;
    while (gm * 2 <= nth && nth % (gm * 2) == 0 && M / (gm * 2) >= 32) gm *= 2;
    const int gt = nth / gm;
    if (ith >= gm * gt) return;
    const int im = ith % gm, it = ith / gm;
    const int64_t nrt = (M + 3) / 4;   // 4-row tiles
    const int64_t r0 = std::min(M, nrt * im / gm * 4), r1 = std::min(M, nrt * (im + 1) / gm * 4);
    const int64_t ntt = (T + 5) / 6;   // 6-token tiles
    const int64_t t0 = std::min(T, ntt * it / gt * 6), t1 = std::min(T, ntt * (it + 1) / gt * 6);
    if (r0 >= r1 || t0 >= t1) return;
    const float * xb = (const float *) b->data;
    const size_t xs = b->nb[1] / 4, ds = dst->nb[1] / 4;
    float * d = (float *) dst->data;
    // K > 2048: a 4 x 6 tile no longer fits L1 (NemoChonk's router, K = 3072: 120 KB, 0.4 TFLOPS): K in blocks of 1024, 6 tokens (24 KB)
    // kept in L1 over all rows of the thread. GGML_F32GEMM_KB=0: off
    static const int kb_max = getenv("GGML_F32GEMM_KB") ? atoi(getenv("GGML_F32GEMM_KB")) / 16 * 16 : 1024;
    if (kb_max > 0 && K > 2048) {
        for (int k0 = 0; k0 < K; k0 += kb_max) {
            const int kn = std::min(kb_max, K - k0);
            for (int64_t t = t0; t < t1; t += 6) for (int64_t q = r0; q < r1; q += 4) {
                const int R = (int) std::min<int64_t>(4, r1 - q);
                const float * w[4]; for (int i = 0; i < R; i++) w[i] = (const float *) ((const char *) a->data + (q + i) * a->nb[1]) + k0;
                gemm_rows(w, R, xb + k0, xs, t, std::min(t + 6, t1), kn, d + q, ds, k0 > 0);
            }
        }
        return;
    }
    int64_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const float * w[4]; for (int i = 0; i < 4; i++) w[i] = (const float *) ((const char *) a->data + (r + i) * a->nb[1]);
        gemm_rows(w, 4, xb, xs, t0, t1, K, d + r, ds);
    }
    for (; r < r1; r++) {
        const float * w[1] = { (const float *) ((const char *) a->data + r * a->nb[1]) };
        gemm_rows(w, 1, xb, xs, t0, t1, K, d + r, ds);
    }
}

// ---------------------------------------------------------------- SSM_CONV, many tokens: src {nc - 1 + T, channels, seqs}, dst {channels, T, seqs}
// The generic loop walks the channels for each token, one 4 KB row of src apart per value (NemoChonk, 16896 channels: 9.9 ms per 1024
// tokens). Here 16 channels x 16 tokens at a time: windows as vectors along the tokens, then a 16 x 16 transpose; four such blocks
// side by side fill whole 256-byte lines of dst.   GGML_SSM_CONV_SVE=0: off
bool ggml_ssm_conv_sve_eligible(const struct ggml_tensor * dst) {
    static const bool on = getenv("GGML_SSM_CONV_SVE") ? atoi(getenv("GGML_SSM_CONV_SVE")) != 0 : true;
    const ggml_tensor * s = dst->src[0], * w = dst->src[1];
    return on && dst->ne[1] >= 16 && s->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           s->nb[0] == 4 && w->nb[0] == 4 && dst->nb[0] == 4 && s->ne[0] == w->ne[0] - 1 + dst->ne[1] && s->ne[1] == dst->ne[0];
}
static inline void transpose16(const float * in, float * out, size_t os) {   // in[16][16] -> out[t * os + c]
    const svbool_t pg = svptrue_b32();
    v_f32 a0 = svld1_f32(pg, in), a1 = svld1_f32(pg, in + 16), a2 = svld1_f32(pg, in + 32), a3 = svld1_f32(pg, in + 48);
    v_f32 a4 = svld1_f32(pg, in + 64), a5 = svld1_f32(pg, in + 80), a6 = svld1_f32(pg, in + 96), a7 = svld1_f32(pg, in + 112);
    v_f32 a8 = svld1_f32(pg, in + 128), a9 = svld1_f32(pg, in + 144), aa = svld1_f32(pg, in + 160), ab = svld1_f32(pg, in + 176);
    v_f32 ac = svld1_f32(pg, in + 192), ad = svld1_f32(pg, in + 208), ae = svld1_f32(pg, in + 224), af = svld1_f32(pg, in + 240);
#define ZP(x, y) { const v_f32 l = svzip1_f32(x, y), h = svzip2_f32(x, y); x = l; y = h; }
    // four rounds of a perfect shuffle of row i with row i + 8 transpose 16 x 16
#define ROUND ZP(a0, a8) ZP(a1, a9) ZP(a2, aa) ZP(a3, ab) ZP(a4, ac) ZP(a5, ad) ZP(a6, ae) ZP(a7, af) \
    { const v_f32 b0 = a0, b1 = a8, b2 = a1, b3 = a9, b4 = a2, b5 = aa, b6 = a3, b7 = ab, b8 = a4, b9 = ac, ba = a5, bb = ad, bc = a6, bd = ae, be = a7, bf = af; \
      a0 = b0; a1 = b1; a2 = b2; a3 = b3; a4 = b4; a5 = b5; a6 = b6; a7 = b7; a8 = b8; a9 = b9; aa = ba; ab = bb; ac = bc; ad = bd; ae = be; af = bf; }
    ROUND ROUND ROUND ROUND
#undef ROUND
#undef ZP
    svst1_f32(pg, out, a0); svst1_f32(pg, out + os, a1); svst1_f32(pg, out + 2 * os, a2); svst1_f32(pg, out + 3 * os, a3);
    svst1_f32(pg, out + 4 * os, a4); svst1_f32(pg, out + 5 * os, a5); svst1_f32(pg, out + 6 * os, a6); svst1_f32(pg, out + 7 * os, a7);
    svst1_f32(pg, out + 8 * os, a8); svst1_f32(pg, out + 9 * os, a9); svst1_f32(pg, out + 10 * os, aa); svst1_f32(pg, out + 11 * os, ab);
    svst1_f32(pg, out + 12 * os, ac); svst1_f32(pg, out + 13 * os, ad); svst1_f32(pg, out + 14 * os, ae); svst1_f32(pg, out + 15 * os, af);
}
void ggml_ssm_conv_sve_compute(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * s = dst->src[0], * w = dst->src[1];
    const int nc = (int) w->ne[0];
    const int64_t C = dst->ne[0], T = dst->ne[1];
    const int nth = params->nth, ith = params->ith;
    const int64_t nb = (C + 15) / 16, c0 = std::min(C, nb * ith / nth * 16), c1 = std::min(C, nb * (ith + 1) / nth * 16);
    const size_t os = dst->nb[1] / 4;
    alignas(256) float tmp[16 * 16];
    for (int64_t q = 0; q < dst->ne[2]; q++) {
        const char * sq = (const char *) s->data + q * s->nb[2];
        float * dq = (float *) ((char *) dst->data + q * dst->nb[2]);
        for (int64_t cc = c0; cc < c1; cc += 64) for (int64_t t = 0; t < T; t += 16) {
            const int tn = (int) std::min<int64_t>(16, T - t);
            const svbool_t pg = svwhilelt_b32_s32(0, tn);
            for (int64_t cb = cc; cb < std::min(cc + 64, c1); cb += 16) {
                const int cn = (int) std::min<int64_t>(16, c1 - cb);
                for (int j = 0; j < cn; j++) {
                    const float * x = (const float *) (sq + (cb + j) * s->nb[1]) + t;
                    const float * h = (const float *) ((const char *) w->data + (cb + j) * w->nb[1]);
                    if (t % 64 == 0) __builtin_prefetch(x + 128);
                    v_f32 a = svmul_n_f32_z(pg, svld1_f32(pg, x), h[0]);
                    for (int k = 1; k < nc; k++) a = svmla_n_f32_m(pg, a, svld1_f32(pg, x + k), h[k]);
                    svst1_f32(svptrue_b32(), tmp + j * 16, a);
                }
                if (cn == 16 && tn == 16) transpose16(tmp, dq + t * os + cb, os);
                else for (int u = 0; u < tn; u++) for (int j = 0; j < cn; j++) dq[(t + u) * os + cb + j] = tmp[j * 16 + u];
            }
        }
    }
}

void ggml_moe_topk_f32(const float * p, int n, int k, int32_t * ids) {
    float t[1024];
    for (int i = 0; i < n; i++) t[i] = p[i];
    const svbool_t pt = svptrue_b32();
    for (int e = 0; e < k; e++) {
        svfloat32_t m = svdup_n_f32(-__builtin_inff());
        for (int j = 0; j < n; j += 16) { const svbool_t pg = svwhilelt_b32_s32(j, n); m = svmax_f32_m(pg, m, svld1_f32(pg, t + j)); }
        const float mx = svmaxv_f32(pt, m);
        int idx = 0;
        for (int j = 0; j < n; j += 16) {
            const svbool_t pg = svwhilelt_b32_s32(j, n);
            const svbool_t eq = svcmpeq_n_f32(pg, svld1_f32(pg, t + j), mx);
            if (svptest_any(pg, eq)) { idx = j + (int) svcntp_b32(pg, svbrkb_b_z(pg, eq)); break; }
        }
        ids[e] = idx; t[idx] = -__builtin_inff();
    }
}

#endif
