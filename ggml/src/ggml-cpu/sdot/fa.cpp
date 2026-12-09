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
    if (c.N < 16 || c.Nkv > 16384) return false;
    if (dst->nb[0] != 4 || dst->ne[0] != c.DV) return false;
    c.Npad = (c.Nkv + KVT - 1) / KVT * KVT;
    c.scale = scale;
    return true;
}

static size_t align256(size_t x) { return (x + 255) & ~(size_t) 255; }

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
           (size_t) n_threads * thread_scratch(c);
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

    // ---- phase 2: units = (kv head, block of QB query positions x G heads); heavy (late, causal) blocks first
    float * sc = (float *) (ts + (size_t) ith * thread_scratch(c));
    float * Qs = sc;                       // [RQ][DK]
    float * S  = Qs + (size_t) RQ * DK;    // [RQ][KVT]
    float * Mk = S + RQ * KVT;             // [RQ][KVT] mask (f32)
    float * O  = Mk + RQ * KVT;            // [RQ][DV]
    float * Mr = O + (size_t) RQ * DV;     // [RQ] running max
    float * Lr = Mr + RQ;                  // [RQ] running sum

    const int64_t nqb = (N + QB - 1) / QB, nunits = nqb * Hkv;
    int cur = ith;
    while (cur < nunits) {
        const int64_t qb = nqb - 1 - cur / Hkv, kvh = cur % Hkv;
        const int64_t q0 = qb * QB, qn = std::min<int64_t>(QB, N - q0), nrow = qn * G;

        for (int r = 0; r < RQ; r++) {
            float * dstq = Qs + (size_t) r * DK;
            if (r < nrow) {
                const int64_t iq1 = q0 + r / G, iq2 = kvh * G + r % G;
                memcpy(dstq, (const char *) q->data + iq1 * q->nb[1] + iq2 * q->nb[2], sizeof(float) * DK);
                Mr[r] = -INFINITY; Lr[r] = 0.0f;
            } else {
                memset(dstq, 0, sizeof(float) * DK);
                Mr[r] = -INFINITY; Lr[r] = 0.0f;
            }
        }
        memset(O, 0, sizeof(float) * RQ * DV);
        const float * kt = Kt + (size_t) kvh * DK * Npad;
        const float * vf = Vf + (size_t) kvh * Npad * DV;

        for (int64_t ic = 0; ic < Nkv; ic += KVT) {
            const int kvn = (int) std::min<int64_t>(KVT, Nkv - ic);
            // mask tile (f32), -inf for padded rows / columns; skip when everything is -inf
            bool any = false;
            for (int r = 0; r < RQ; r++) {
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

            // S = Q * K^T   (8 rows x 32 cols blocks)
            for (int jc = 0; jc < KVT; jc += 32)
                for (int r0 = 0; r0 < RQ; r0 += 8)
                    gemm_blk<8, 2, false>(S + (size_t) r0 * KVT + jc, KVT, Qs + (size_t) r0 * DK, (int) DK, kt + ic + jc, (int) Npad, (int) DK);

            // online softmax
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
            for (int r = nrow; r < RQ; r++) memset(S + r * KVT, 0, sizeof(float) * KVT);

            // O += P * V
            for (int c0 = 0; c0 < DV; c0 += 64)
                for (int r0 = 0; r0 < RQ; r0 += 4)
                    gemm_blk<4, 4, true>(O + (size_t) r0 * DV + c0, (int) DV, S + (size_t) r0 * KVT, KVT, vf + (size_t) ic * DV + c0, (int) DV, KVT);
        }

        for (int r = 0; r < nrow; r++) {
            const int64_t iq1 = q0 + r / G, iq2 = kvh * G + r % G;
            float * orow = O + (size_t) r * DV;
            float L = Lr[r];
            if (sinks) {
                const float s = ((const float *) sinks->data)[iq2];
                float ms = 1.0f, vs = 1.0f;
                if (s > Mr[r]) { ms = expf(Mr[r] - s); ggml_vec_scale_f32((int) DV, orow, ms); } else { vs = expf(s - Mr[r]); }
                L = L * ms + vs;
            }
            ggml_vec_scale_f32((int) DV, orow, L == 0.0f ? 0.0f : 1.0f / L);
            memcpy((char *) dst->data + (iq1 * c.H + iq2) * dst->nb[1], orow, sizeof(float) * DV);
        }
        cur = ggml_threadpool_chunk_add(params->threadpool, 1);
    }
}
#endif  // FA_AVAILABLE
