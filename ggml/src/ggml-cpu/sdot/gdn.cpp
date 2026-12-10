#include "gdn.h"
#include <cstdio>
#include <cstdlib>

#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE) && defined(__ARM_FEATURE_SVE_BITS) && __ARM_FEATURE_SVE_BITS == 512
#define GDN_AVAILABLE 1
#endif

#ifndef GDN_AVAILABLE
bool ggml_gdn_sve_eligible(const struct ggml_tensor *) { return false; }
void ggml_gdn_sve_compute(const struct ggml_compute_params *, struct ggml_tensor *) {}
#else

#include "ggml-cpu-impl.h"
#include "../ops.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"

#include <arm_sve.h>
#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__clang__)
#define UNR _Pragma("clang loop unroll(full)")
#else
#define UNR _Pragma("GCC unroll 16")
#endif

typedef svfloat32_t v_f32 __attribute__((arm_sve_vector_bits(512)));

namespace {

constexpr int VL = 16;      // floats per vector
constexpr int RB = 16;      // state rows per work item
constexpr int TB = 16;      // tokens per block (k, q of a block stay in L1 across the row loop)
constexpr int NVMAX = 8;    // S_v <= 128

static bool gdn_enabled() {
    static int v = -1;
    if (v < 0) { const char * e = getenv("GGML_GDN_SVE"); v = (e && !atoi(e)) ? 0 : 1; }
    return v;
}

struct tok_t {
    const float * k; const float * q; const float * v;   // q == nullptr: replay token (state update only)
    float g;        // exp(gate)
    float beta;
    float kq;       // dot(k, q)
};

template <int NV>
static void gdn_items(const ggml_compute_params * params, ggml_tensor * dst, int64_t it0, int64_t it1) {
    const ggml_tensor * src_q = dst->src[0], * src_k = dst->src[1], * src_v = dst->src[2];
    const ggml_tensor * src_g = dst->src[3], * src_beta = dst->src[4], * src_state = dst->src[5];
    const ggml_tensor * src_pk = dst->src[6], * src_pv = dst->src[7], * src_pgb = dst->src[8], * src_n_rep = dst->src[9];

    const int64_t S_v = src_v->ne[0], H = src_v->ne[1], n_tokens = src_v->ne[2];
    const int64_t K = ggml_get_op_params_i32(dst, 0);
    const int64_t n_pend = src_pk ? ggml_get_op_params_i32(dst, 1) : 0;
    const bool keep = src_pk && ggml_get_op_params_i32(dst, 2) != 0;
    const bool direct = (K == 1 && !keep);          // the final state is written straight to its output slot
    const float scale = 1.0f / sqrtf((float) S_v);

    const int64_t neq1 = src_q->ne[1], nek1 = src_k->ne[1], neq3 = src_q->ne[3], nek3 = src_k->ne[3], nev3 = src_v->ne[3];
    const int64_t rq3 = nev3 / neq3, rk3 = nev3 / nek3;
    const int64_t state_seq_stride = src_state->nb[3] / sizeof(float);
    const int64_t attn_elems = S_v * H * n_tokens * nev3;
    const int64_t snap_size  = S_v * S_v * H * nev3;
    float * attn_base  = (float *) dst->data;
    float * state_base = (float *) dst->data + attn_elems;
    const float * state_in = (const float *) src_state->data;

    // thread scratch for the evolving rows when the output slot cannot hold them (K > 1 or keep): the planner reserved S_v*S_v per thread
    float * scratch = direct ? nullptr : (float *) params->wdata + params->ith * (S_v + S_v * S_v) + CACHE_LINE_SIZE_F32 + S_v;

    const svbool_t pg = svptrue_b32();
    const int64_t groups = S_v / RB;
    tok_t toks[TB];

    for (int64_t it = it0; it < it1; ++it) {
        const int64_t ir = it / groups, j0 = (it % groups) * RB;
        const int64_t iv1 = ir % H, iv3 = ir / H;
        const int64_t iq1 = iv1 % neq1, ik1 = iv1 % nek1, iq3 = iv3 / rq3, ik3 = iv3 / rk3;

        const float * s_in = state_in + iv3 * state_seq_stride + iv1 * S_v * S_v;
        float * s_cur = direct ? state_base + (iv3 * H + iv1) * S_v * S_v : scratch;   // evolving rows (row j at j * S_v)
        float * s_committed = state_base + (iv3 * H + iv1) * S_v * S_v;                // keep: state after the replay
        float * snap_base = state_base + (iv3 * H + iv1) * S_v * S_v;                  // + slot * snap_size

        int64_t n_r = 0;
        const char * pk = nullptr, * pv = nullptr, * pgb = nullptr;
        if (src_pk) {
            n_r = ((const int32_t *) src_n_rep->data)[iv3];
            pk  = (const char *) src_pk->data  + iv3 * src_pk->nb[3]  + ik1 * src_pk->nb[1];
            pv  = (const char *) src_pv->data  + iv3 * src_pv->nb[3]  + iv1 * src_pv->nb[1];
            pgb = (const char *) src_pgb->data + iv3 * src_pgb->nb[3] + iv1 * src_pgb->nb[1];
        }
        const int64_t n_u = n_r + n_tokens;
        float * attn_head = attn_base + (iv3 * n_tokens * H + iv1) * S_v;

        for (int64_t u0 = 0; u0 < n_u; u0 += TB) {
            const int64_t u1 = std::min(u0 + (int64_t) TB, n_u);
            const bool first = (u0 == 0), last = (u1 == n_u);
            // token descriptors of this block
            for (int64_t u = u0; u < u1; ++u) {
                tok_t & T = toks[u - u0];
                if (u < n_r) {
                    T.k = (const float *) (pk + u * src_pk->nb[2]);
                    T.v = (const float *) (pv + u * src_pv->nb[2]);
                    T.g = expf(*(const float *) (pgb + u * src_pgb->nb[2]));
                    T.beta = *(const float *) (pgb + (n_pend + u) * src_pgb->nb[2]);
                    T.q = nullptr; T.kq = 0.0f;
                } else {
                    const int64_t t = u - n_r;
                    T.q = (const float *) ((const char *) src_q->data + iq3 * src_q->nb[3] + t * src_q->nb[2] + iq1 * src_q->nb[1]);
                    T.k = (const float *) ((const char *) src_k->data + ik3 * src_k->nb[3] + t * src_k->nb[2] + ik1 * src_k->nb[1]);
                    T.v = (const float *) ((const char *) src_v->data + iv3 * src_v->nb[3] + t * src_v->nb[2] + iv1 * src_v->nb[1]);
                    T.beta = *(const float *) ((const char *) src_beta->data + iv3 * src_beta->nb[3] + t * src_beta->nb[2] + iv1 * src_beta->nb[1]);
                    T.g = expf(*(const float *) ((const char *) src_g->data + iv3 * src_g->nb[3] + t * src_g->nb[2] + iv1 * src_g->nb[1]));
                    v_f32 a = svdup_n_f32(0.0f);
                    UNR for (int v = 0; v < NV; ++v) a = svmla_f32_x(pg, a, svld1_f32(pg, T.k + v * VL), svld1_f32(pg, T.q + v * VL));
                    T.kq = svaddv_f32(pg, a);
                }
            }

            for (int jj = 0; jj < RB; jj += 2) {
                const int64_t ja = j0 + jj, jb = ja + 1;
                const float * ra = first ? s_in + ja * S_v : s_cur + ja * S_v;
                const float * rb = first ? s_in + jb * S_v : s_cur + jb * S_v;
                v_f32 a[NV], b[NV];
                UNR for (int v = 0; v < NV; ++v) { a[v] = svld1_f32(pg, ra + v * VL); b[v] = svld1_f32(pg, rb + v * VL); }

                for (int64_t u = u0; u < u1; ++u) {
                    if (keep && u == n_r) {
                        UNR for (int v = 0; v < NV; ++v) { svst1_f32(pg, s_committed + ja * S_v + v * VL, a[v]); svst1_f32(pg, s_committed + jb * S_v + v * VL, b[v]); }
                    }
                    const tok_t & T = toks[u - u0];
                    v_f32 da0 = svdup_n_f32(0.0f), da1 = da0, db0 = da0, db1 = da0, ea0 = da0, ea1 = da0, eb0 = da0, eb1 = da0;
                    const bool out = T.q != nullptr;
                    UNR for (int v = 0; v < NV; v += 2) {
                        const v_f32 k0 = svld1_f32(pg, T.k + v * VL), k1 = svld1_f32(pg, T.k + (v + 1) * VL);
                        da0 = svmla_f32_x(pg, da0, a[v], k0);     da1 = svmla_f32_x(pg, da1, a[v + 1], k1);
                        db0 = svmla_f32_x(pg, db0, b[v], k0);     db1 = svmla_f32_x(pg, db1, b[v + 1], k1);
                        if (out) {
                            const v_f32 q0 = svld1_f32(pg, T.q + v * VL), q1 = svld1_f32(pg, T.q + (v + 1) * VL);
                            ea0 = svmla_f32_x(pg, ea0, a[v], q0); ea1 = svmla_f32_x(pg, ea1, a[v + 1], q1);
                            eb0 = svmla_f32_x(pg, eb0, b[v], q0); eb1 = svmla_f32_x(pg, eb1, b[v + 1], q1);
                        }
                    }
                    const float dota = svaddv_f32(pg, svadd_f32_x(pg, da0, da1)), dotb = svaddv_f32(pg, svadd_f32_x(pg, db0, db1));
                    const float deltaa = (T.v[ja] - T.g * dota) * T.beta, deltab = (T.v[jb] - T.g * dotb) * T.beta;
                    if (out) {
                        const float qa = svaddv_f32(pg, svadd_f32_x(pg, ea0, ea1)), qb = svaddv_f32(pg, svadd_f32_x(pg, eb0, eb1));
                        float * o = attn_head + (u - n_r) * (S_v * H);
                        o[ja] = (T.g * qa + deltaa * T.kq) * scale;
                        o[jb] = (T.g * qb + deltab * T.kq) * scale;
                    }
                    const v_f32 g = svdup_n_f32(T.g), dla = svdup_n_f32(deltaa), dlb = svdup_n_f32(deltab);
                    UNR for (int v = 0; v < NV; ++v) {
                        const v_f32 kv = svld1_f32(pg, T.k + v * VL);
                        a[v] = svmla_f32_x(pg, svmul_f32_x(pg, a[v], g), kv, dla);
                        b[v] = svmla_f32_x(pg, svmul_f32_x(pg, b[v], g), kv, dlb);
                    }
                    if (K > 1 && u >= n_r) {
                        const int64_t slot = n_tokens - 1 - (u - n_r);
                        if (slot >= 0 && slot < K) {
                            float * so = snap_base + slot * snap_size;
                            UNR for (int v = 0; v < NV; ++v) { svst1_f32(pg, so + ja * S_v + v * VL, a[v]); svst1_f32(pg, so + jb * S_v + v * VL, b[v]); }
                        }
                    }
                }
                if (keep && n_r == n_u) {   // no new tokens: the committed state is the final state
                    UNR for (int v = 0; v < NV; ++v) { svst1_f32(pg, s_committed + ja * S_v + v * VL, a[v]); svst1_f32(pg, s_committed + jb * S_v + v * VL, b[v]); }
                }
                if (!last || direct) {
                    float * wa = s_cur + ja * S_v, * wb = s_cur + jb * S_v;
                    UNR for (int v = 0; v < NV; ++v) { svst1_f32(pg, wa + v * VL, a[v]); svst1_f32(pg, wb + v * VL, b[v]); }
                }
            }
        }
        if (n_u == 0 && direct) {
            memcpy(s_cur + j0 * S_v, s_in + j0 * S_v, RB * S_v * sizeof(float));
        }
    }
}

} // namespace

bool ggml_gdn_sve_eligible(const struct ggml_tensor * dst) {
    if (!gdn_enabled()) return false;
    const ggml_tensor * v = dst->src[2], * g = dst->src[3], * q = dst->src[0], * k = dst->src[1];
    if (!q || !k || !v || !g || !dst->src[4] || !dst->src[5]) return false;
    const int64_t S_v = v->ne[0];
    if (S_v % (2 * VL) || S_v > NVMAX * VL || S_v % RB) return false;      // 2 vectors per accumulator pair
    if (g->ne[0] != 1) return false;                                       // KDA (vector gate) stays on the generic kernel
    if (q->nb[0] != 4 || k->nb[0] != 4 || v->nb[0] != 4 || q->ne[0] != S_v || k->ne[0] != S_v) return false;
    if (ggml_get_op_params_i32(dst, 0) < 1) return false;
    return true;
}

void ggml_gdn_sve_compute(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * V = dst->src[2];
    const int64_t S_v = V->ne[0], nr = V->ne[1] * V->ne[3];
    if (params->ith == 0) {
        static int shown = 0;
        if (!shown) { shown = 1; const char * e = getenv("GGML_GDN_SVE"); if (e && atoi(e) == 2) fprintf(stderr, "gdn: SVE-512 register kernel active (S_v=%ld)\n", (long) S_v); }
    }
    const int64_t items = nr * (S_v / RB);
    const int64_t nth = params->nth, ith = params->ith;
    const int64_t it0 = items * ith / nth, it1 = items * (ith + 1) / nth;
    switch (S_v / VL) {
        case 4: gdn_items<4>(params, dst, it0, it1); break;
        case 6: gdn_items<6>(params, dst, it0, it1); break;
        case 8: gdn_items<8>(params, dst, it0, it1); break;
        default: GGML_ABORT("gdn: unsupported S_v");
    }
}

#endif
