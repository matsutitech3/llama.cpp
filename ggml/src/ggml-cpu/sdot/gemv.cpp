#include "gemv.h"
#include <cstdlib>
#include <cstdio>

#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE) && defined(__ARM_FEATURE_SVE_BITS) && __ARM_FEATURE_SVE_BITS == 512
#define GEMV_AVAILABLE 1
#endif

#ifndef GEMV_AVAILABLE
bool ggml_f32_gemv_eligible(const struct ggml_tensor *) { return false; }
void ggml_f32_gemv_compute(const struct ggml_compute_params *, struct ggml_tensor *) {}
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
