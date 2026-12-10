#include "fa.h"
#include <cstdio>
#include <cstdlib>

#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE) && defined(__ARM_FEATURE_SVE_BITS) && __ARM_FEATURE_SVE_BITS == 512
#define FA_AVAILABLE 1
#endif

#ifndef FA_AVAILABLE
bool   ggml_fa_sve_eligible(const struct ggml_tensor *) { return false; }
size_t ggml_fa_sve_wsize(const struct ggml_tensor *, int) { return 0; }
void   ggml_fa_sve_compute(const struct ggml_compute_params *, struct ggml_tensor *) {}
#else

#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "vec.h"

#include <arm_sve.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(__clang__)
#define UNR _Pragma("clang loop unroll(full)")
#else
#define UNR _Pragma("GCC unroll 16")
#endif

typedef svfloat32_t v_f32 __attribute__((arm_sve_vector_bits(512)));

namespace {

constexpr int KVT = 64;   // kv tile
constexpr int RQ  = 32;   // rows per unit: QB query positions x G heads

struct fa_cfg {
    int64_t DK, DV, N, Nkv, H, Hkv, G, QB, Npad;
    float scale;
};

static bool fa_enabled() {
    static int v = -1;
    if (v < 0) { const char * e = getenv("GGML_SDOT_FA"); v = (e && !atoi(e)) ? 0 : 1; }
    return v;
}

static bool fa_get_cfg(const ggml_tensor * dst, fa_cfg & c) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3];
    if (!q || !k || !v) return false;
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16) return false;
    if (dst->src[5] || dst->src[6] || dst->src[7]) return false;      // kv_rows, bias
    if (mask && mask->type != GGML_TYPE_F16) return false;
    float scale, max_bias, softcap;
    memcpy(&scale, (const float *) dst->op_params + 0, 4);
    memcpy(&max_bias, (const float *) dst->op_params + 1, 4);
    memcpy(&softcap, (const float *) dst->op_params + 2, 4);
    if (max_bias != 0.0f || softcap != 0.0f) return false;
    c.DK = k->ne[0]; c.DV = v->ne[0]; c.N = q->ne[1]; c.Nkv = k->ne[1]; c.H = q->ne[2]; c.Hkv = k->ne[2];
    if (q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 || q->ne[0] != c.DK) return false;
    if (v->ne[1] != c.Nkv || v->ne[2] != c.Hkv || c.Hkv < 1 || c.H % c.Hkv) return false;
    if (q->nb[0] != 4 || k->nb[0] != 2 || v->nb[0] != 2) return false;
    c.G = c.H / c.Hkv;
    if (c.G > RQ || RQ % c.G) return false;
    c.QB = RQ / c.G;
    if (c.DV % 64 || c.DK < 16 || c.DK > 512 || c.DV > 512) return false;
    // decode and short verification passes (N < 16) too, with the KV range split over threads (GGML_SDOT_FA_SMALL=0: stock path)
    static const bool small = !(getenv("GGML_SDOT_FA_SMALL") && atoi(getenv("GGML_SDOT_FA_SMALL")) == 0);
    if ((c.N < 16 && !small) || c.N < 1 || c.Nkv > 16384) return false;
    if (dst->nb[0] != 4 || dst->ne[0] != c.DV) return false;
    c.Npad = (c.Nkv + KVT - 1) / KVT * KVT;
    c.scale = scale;
    return true;
}

static size_t align256(size_t x) { return (x + 255) & ~(size_t) 255; }

// partial results of the KV-split units: per unit [RQ] max, [RQ] sum, [RQ][DV] unnormalized output
static int64_t fa_nsplit(const fa_cfg & c, int nth) {
    const int64_t nqb = (c.N + c.QB - 1) / c.QB, units = nqb * c.Hkv, ntiles = c.Npad / KVT;
    if (units * 2 > nth || ntiles < 2) return 1;   // enough units already, or nothing to split
    return std::max<int64_t>(1, std::min<int64_t>(ntiles, nth / units));
}
static size_t part_size(const fa_cfg & c, int nth) {
    const int64_t nqb = (c.N + c.QB - 1) / c.QB;
    return sizeof(float) * (size_t) nqb * c.Hkv * fa_nsplit(c, std::max(nth, 1)) * ((size_t) RQ * c.DV + 2 * RQ);
}
static size_t thread_scratch(const fa_cfg & c) {
    return align256(sizeof(float) * ((size_t) RQ * c.DK + 2 * (size_t) RQ * KVT + (size_t) RQ * c.DV + 2 * RQ));
}

// C[MR x 16NV] (+)= A[MR x K] (row-major, lda) * B[K x 16NV] (row stride ldb); A elements are broadcast.
template <int MR, int NV, bool ACC>
static inline __attribute__((always_inline)) void gemm_blk(float * C, int ldc, const float * A, int lda, const float * B, int ldb, int K) {
    const svbool_t p = svptrue_b32();
    v_f32 acc[MR][NV];
    UNR for (int m = 0; m < MR; m++)
        UNR for (int v = 0; v < NV; v++) acc[m][v] = ACC ? svld1_f32(p, C + (size_t) m * ldc + 16 * v) : svdup_n_f32(0.0f);
    for (int k = 0; k < K; k++) {
        v_f32 b[NV];
        UNR for (int v = 0; v < NV; v++) b[v] = svld1_f32(p, B + (size_t) k * ldb + 16 * v);
        UNR for (int m = 0; m < MR; m++) {
            const v_f32 a = svdup_n_f32(A[(size_t) m * lda + k]);
            UNR for (int v = 0; v < NV; v++) acc[m][v] = svmla_f32_x(p, acc[m][v], b[v], a);
        }
    }
    UNR for (int m = 0; m < MR; m++)
        UNR for (int v = 0; v < NV; v++) svst1_f32(p, C + (size_t) m * ldc + 16 * v, acc[m][v]);
}

}  // namespace

extern "C" bool ggml_fa_sve_eligible(const struct ggml_tensor * dst) {
    fa_cfg c;
    return fa_enabled() && fa_get_cfg(dst, c);
}

extern "C" size_t ggml_fa_sve_wsize(const struct ggml_tensor * dst, int n_threads) {
    fa_cfg c;
    if (!fa_enabled() || !fa_get_cfg(dst, c)) return 0;
    return 256 + align256(sizeof(float) * c.Hkv * c.DK * c.Npad) + align256(sizeof(float) * c.Hkv * c.Npad * c.DV) +
           (size_t) n_threads * thread_scratch(c) + align256(part_size(c, n_threads));
}

extern "C" void ggml_fa_sve_compute(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (params->ith == 0) {
        static long calls = 0;
        static const bool reg = [] { if (getenv("GGML_SDOT_STATS")) atexit([] { fprintf(stderr, "SDOT_STATS fa_sve calls=%ld\n", calls); }); return true; }();
        (void) reg; calls++;
    }
    fa_cfg c; fa_get_cfg(dst, c);
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3], * sinks = dst->src[4];
    const int ith = params->ith, nth = params->nth;
    const int64_t DK = c.DK, DV = c.DV, N = c.N, Nkv = c.Nkv, G = c.G, QB = c.QB, Npad = c.Npad, Hkv = c.Hkv;

    uint8_t * w = (uint8_t *) (((uintptr_t) params->wdata + 255) & ~(uintptr_t) 255);
    float * Kt = (float *) w;                                   // [Hkv][DK][Npad]
    float * Vf = (float *) (w + align256(sizeof(float) * Hkv * DK * Npad));   // [Hkv][Npad][DV]
    uint8_t * ts = w + align256(sizeof(float) * Hkv * DK * Npad) + align256(sizeof(float) * Hkv * Npad * DV);

    // ---- phase 1: convert K (transposed) and V to f32, zero padded to Npad
    if (ith == 0) ggml_threadpool_chunk_set(params->threadpool, nth);
    {
        const int64_t njb = Npad / 16, items = Hkv * njb;
        for (int64_t it = ith; it < items; it += nth) {
            const int64_t kvh = it / njb, jb = it % njb;
            float * kt = Kt + (size_t) kvh * DK * Npad + jb * 16;
            for (int jj = 0; jj < 16; jj++) {
                const int64_t j = jb * 16 + jj;
                float * vr = Vf + ((size_t) kvh * Npad + j) * DV;
                if (j < Nkv) {
                    const ggml_fp16_t * kr = (const ggml_fp16_t *) ((const char *) k->data + j * k->nb[1] + kvh * k->nb[2]);
                    for (int64_t d = 0; d < DK; d++) kt[(size_t) d * Npad + jj] = GGML_CPU_FP16_TO_FP32(kr[d]);
                    ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) ((const char *) v->data + j * v->nb[1] + kvh * v->nb[2]), vr, DV);
                } else {
                    for (int64_t d = 0; d < DK; d++) kt[(size_t) d * Npad + jj] = 0.0f;
                    memset(vr, 0, sizeof(float) * DV);
                }
            }
        }
    }
    ggml_barrier(params->threadpool);

    // ---- phase 2: units = (kv head, block of QB query positions x G heads[, KV slice]); heavy (late, causal) blocks first
    float * sc = (float *) (ts + (size_t) ith * thread_scratch(c));
    float * Qs = sc;                       // [RQ][DK]
    float * S  = Qs + (size_t) RQ * DK;    // [RQ][KVT]
    float * Mk = S + RQ * KVT;             // [RQ][KVT] mask (f32)
    float * O  = Mk + RQ * KVT;            // [RQ][DV]
    float * Mr = O + (size_t) RQ * DV;     // [RQ] running max
    float * Lr = Mr + RQ;                  // [RQ] running sum

    const int64_t nqb = (N + QB - 1) / QB, ns = fa_nsplit(c, nth), ntiles = Npad / KVT, nunits = nqb * Hkv * ns;
    float * part = (float *) (ts + (size_t) nth * thread_scratch(c));
    const size_t pstride = (size_t) RQ * DV + 2 * RQ;

    // one unit: rows of query block qb x kv head kvh over the KV tiles [t_lo, t_hi) -> Mr, Lr, O (unnormalized)
    auto run_unit = [&](int64_t qb, int64_t kvh, int64_t t_lo, int64_t t_hi) {
        const int64_t q0 = qb * QB, qn = std::min<int64_t>(QB, N - q0), nrow = qn * G;
        const int r8 = (int) ((nrow + 7) & ~7), r4 = (int) ((nrow + 3) & ~3);   // rows actually computed (decode: G of RQ)
        for (int r = 0; r < RQ; r++) {
            float * dstq = Qs + (size_t) r * DK;
            if (r < nrow) {
                const int64_t iq1 = q0 + r / G, iq2 = kvh * G + r % G;
                memcpy(dstq, (const char *) q->data + iq1 * q->nb[1] + iq2 * q->nb[2], sizeof(float) * DK);
            } else if (r < r8) {
                memset(dstq, 0, sizeof(float) * DK);
            }
            Mr[r] = -INFINITY; Lr[r] = 0.0f;
        }
        memset(O, 0, sizeof(float) * r4 * DV);
        const float * kt = Kt + (size_t) kvh * DK * Npad;
        const float * vf = Vf + (size_t) kvh * Npad * DV;

        for (int64_t ic = t_lo * KVT; ic < std::min<int64_t>(Nkv, t_hi * KVT); ic += KVT) {
            const int kvn = (int) std::min<int64_t>(KVT, Nkv - ic);
            bool any = false;
            for (int r = 0; r < r8; r++) {
                float * mr = Mk + r * KVT;
                if (r < nrow && mask) {
                    const int64_t iq1 = q0 + r / G, iq2 = kvh * G + r % G;
                    const ggml_fp16_t * mp = (const ggml_fp16_t *) ((const char *) mask->data + iq1 * mask->nb[1] + (iq2 % mask->ne[2]) * mask->nb[2] + (0) * mask->nb[3]) + ic;
                    ggml_cpu_fp16_to_fp32(mp, mr, kvn);
                } else if (r < nrow) {
                    for (int j = 0; j < kvn; j++) mr[j] = 0.0f;
                }
                const int lo = (r < nrow) ? kvn : 0;
                for (int j = lo; j < KVT; j++) mr[j] = -INFINITY;
                if (!any && r < nrow) for (int j = 0; j < kvn; j++) if (mr[j] != -INFINITY) { any = true; break; }
            }
            if (!any) continue;

            for (int jc = 0; jc < KVT; jc += 32)
                for (int r0 = 0; r0 < r8; r0 += 8)
                    gemm_blk<8, 2, false>(S + (size_t) r0 * KVT + jc, KVT, Qs + (size_t) r0 * DK, (int) DK, kt + ic + jc, (int) Npad, (int) DK);

            for (int r = 0; r < nrow; r++) {
                float * sr = S + r * KVT; const float * mr = Mk + r * KVT;
                float tmax = -INFINITY;
                for (int j = 0; j < KVT; j++) { sr[j] = sr[j] * c.scale + mr[j]; tmax = std::max(tmax, sr[j]); }
                if (tmax == -INFINITY) { memset(sr, 0, sizeof(float) * KVT); continue; }
                const float Mold = Mr[r], Mnew = std::max(Mold, tmax);
                if (Mnew > Mold) {
                    const float ms = Mold == -INFINITY ? 0.0f : expf(Mold - Mnew);
                    ggml_vec_scale_f32((int) DV, O + (size_t) r * DV, ms);
                    Lr[r] *= ms;
                    Mr[r] = Mnew;
                }
                Lr[r] += (float) ggml_vec_soft_max_f32(KVT, sr, sr, Mnew);
            }
            for (int r = (int) nrow; r < r4; r++) memset(S + r * KVT, 0, sizeof(float) * KVT);

            for (int c0 = 0; c0 < DV; c0 += 64)
                for (int r0 = 0; r0 < r4; r0 += 4)
                    gemm_blk<4, 4, true>(O + (size_t) r0 * DV + c0, (int) DV, S + (size_t) r0 * KVT, KVT, vf + (size_t) ic * DV + c0, (int) DV, KVT);
        }
        return nrow;
    };
    // normalize (with the attention sink) and store one row
    auto finish_row = [&](int64_t qb, int64_t kvh, int r, float * orow, float Mx, float L) {
        const int64_t iq1 = qb * QB + r / G, iq2 = kvh * G + r % G;
        if (sinks) {
            const float s = ((const float *) sinks->data)[iq2];
            float ms = 1.0f, vs = 1.0f;
            if (s > Mx) { ms = Mx == -INFINITY ? 0.0f : expf(Mx - s); ggml_vec_scale_f32((int) DV, orow, ms); } else { vs = expf(s - Mx); }
            L = L * ms + vs;
        }
        ggml_vec_scale_f32((int) DV, orow, L == 0.0f ? 0.0f : 1.0f / L);
        memcpy((char *) dst->data + (iq1 * c.H + iq2) * dst->nb[1], orow, sizeof(float) * DV);
    };

    if (ns == 1) {
        int cur = ith;
        while (cur < nunits) {
            const int64_t qb = nqb - 1 - cur / Hkv, kvh = cur % Hkv;
            const int64_t nrow = run_unit(qb, kvh, 0, ntiles);
            for (int r = 0; r < nrow; r++) finish_row(qb, kvh, r, O + (size_t) r * DV, Mr[r], Lr[r]);
            cur = ggml_threadpool_chunk_add(params->threadpool, 1);
        }
        return;
    }
    // KV split (decode, short passes): each unit leaves (max, sum, unnormalized O) of its slice; after a barrier the slices of
    // each row are merged with the usual rescaling by exp(m_slice - m)
    for (int64_t u = ith; u < nunits; u += nth) {
        const int64_t sp = u % ns, hb = u / ns, qb = hb / Hkv, kvh = hb % Hkv;
        const int64_t nrow = run_unit(qb, kvh, ntiles * sp / ns, ntiles * (sp + 1) / ns);
        float * pp = part + (size_t) u * pstride;
        memcpy(pp, Mr, sizeof(float) * RQ); memcpy(pp + RQ, Lr, sizeof(float) * RQ);
        memcpy(pp + 2 * RQ, O, sizeof(float) * (size_t) nrow * DV);
    }
    ggml_barrier(params->threadpool);
    const int64_t nrows_all = nqb * Hkv * RQ;
    for (int64_t it = ith; it < nrows_all; it += nth) {
        const int64_t hb = it / RQ, r = it % RQ, qb = hb / Hkv, kvh = hb % Hkv;
        const int64_t nrow = std::min<int64_t>(QB, N - qb * QB) * G;
        if (r >= nrow) continue;
        float Mx = -INFINITY;
        for (int64_t sp = 0; sp < ns; sp++) Mx = std::max(Mx, part[(size_t) (hb * ns + sp) * pstride + r]);
        float L = 0.0f;
        float * orow = O;   // this thread's scratch row
        memset(orow, 0, sizeof(float) * DV);
        if (Mx != -INFINITY) {
            for (int64_t sp = 0; sp < ns; sp++) {
                const float * pp = part + (size_t) (hb * ns + sp) * pstride;
                if (pp[r] == -INFINITY) continue;
                const float w = expf(pp[r] - Mx);
                L += pp[RQ + r] * w;
                const float * po = pp + 2 * RQ + (size_t) r * DV;
                for (int64_t d = 0; d < DV; d++) orow[d] += po[d] * w;
            }
        }
        finish_row(qb, kvh, (int) r, orow, Mx, L);
    }
}
#endif  // FA_AVAILABLE
