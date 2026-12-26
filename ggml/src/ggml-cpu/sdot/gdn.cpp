#include "gdn.h"
#include <cstdio>
#include <cstdlib>

#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE) && defined(__ARM_FEATURE_SVE_BITS) && __ARM_FEATURE_SVE_BITS == 512
#define GDN_AVAILABLE 1
#endif

#ifndef GDN_AVAILABLE
bool ggml_gdn_sve_eligible(const struct ggml_tensor *) { return false; }
void ggml_gdn_sve_compute(const struct ggml_compute_params *, struct ggml_tensor *) {}
size_t ggml_gdn_sve_work_size(const struct ggml_tensor *, int) { return 0; }
#else

#include "ggml-cpu-impl.h"
#include "../ops.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"

#include <arm_sve.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <unordered_set>
#include <vector>
#include <sys/syscall.h>
#include <unistd.h>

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
constexpr int GDN_PFT = 4;  // column form: tokens of prefetch distance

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
static void gdn_items(const ggml_compute_params * params, ggml_tensor * dst, int64_t it0, int64_t it1, int64_t gb, int64_t groups) {   // items: groups gb .. gb + groups of every head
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
    tok_t toks[TB];
    static const bool cols_on = [] { const char * e = getenv("GGML_GDN_COLS"); return e ? atoi(e) != 0 : true; }();   // 0 = row form only
    // GGML_GDN_PFW (default 8, 0 off): prefetch-for-store of the output line PFW tokens ahead. Each token's output is a fresh
    // 256 B line 16 KB from the last; its write miss (line fill from HBM) held the 128-256 state stores behind it in the store buffer
    // (dsTT: ~1200 cycles per token per row block against a ~260-cycle compute bound).
    static const int pfw = [] { const char * e = getenv("GGML_GDN_PFW"); return e ? atoi(e) : 8; }();
    // pair kernel: GGML_GDN_BC (default 1) scalar-broadcast FMAs instead of ld1rq + indexed FMLA;
    // GGML_GDN_NOOUT=1 skips the output stores (wrong results: timing only)
    static const bool bc = [] { const char * e = getenv("GGML_GDN_BC"); return e ? atoi(e) != 0 : true; }();   // dsTW: 778 vs 843 cycles (1 thread), pp512 775.3 vs 772.4
    static const bool noout = [] { const char * e = getenv("GGML_GDN_NOOUT"); return e && atoi(e) != 0; }();

    // GGML_GDN_PAIR=1 (default): column form for two items (row blocks) of the same head at once. One item's token step is a
    // ~300-cycle chain (32 dependent FMAs per accumulator); two independent items fill the FP pipes, and a thread's 5 or 6
    // items become 3 pair steps either way (dsTQ: 5 vs 6 items per thread, max/mean busy 1.20).
    static const bool pair_on = [] { const char * e = getenv("GGML_GDN_PAIR"); return e ? atoi(e) != 0 : true; }();
    // GGML_GDN_COLS_RP (default 1): the column forms also take a replay op that commits (K == 1, not keep: a prefill ubatch under
    // rollback, LLAMA_N_RS_SEQ / server MTP): the 0..n_pend kept pending tokens are applied to the transposed rows first. Without
    // this every such ubatch ran the row form (dsWX: GATED_DELTA_NET 1389 vs 511 ms per pp2048).
    static const bool cols_rp = [] { const char * e = getenv("GGML_GDN_COLS_RP"); return e ? atoi(e) != 0 : true; }();
    const bool cols_ok = !src_pk || cols_rp;
    auto replay_cols = [&](float (*St)[VL], int64_t j0, int64_t iv1, int64_t iv3, int64_t ik1) {
        if (!src_pk) return;
        const int64_t n_r = ((const int32_t *) src_n_rep->data)[iv3];
        const char * pk  = (const char *) src_pk->data  + iv3 * src_pk->nb[3]  + ik1 * src_pk->nb[1];
        const char * pv  = (const char *) src_pv->data  + iv3 * src_pv->nb[3]  + iv1 * src_pv->nb[1];
        const char * pgb = (const char *) src_pgb->data + iv3 * src_pgb->nb[3] + iv1 * src_pgb->nb[1];
        for (int64_t u = 0; u < n_r; ++u) {
            const float * k = (const float *) (pk + u * src_pk->nb[2]);
            const float * v = (const float *) (pv + u * src_pv->nb[2]);
            const float g = expf(*(const float *) (pgb + u * src_pgb->nb[2]));
            const float beta = *(const float *) (pgb + (n_pend + u) * src_pgb->nb[2]);
            v_f32 acc = svdup_n_f32(0.0f);
            for (int64_t c = 0; c < S_v; ++c) acc = svmla_n_f32_x(pg, acc, svld1_f32(pg, St[c]), k[c]);
            const v_f32 delta = svmul_n_f32_x(pg, svsub_f32_x(pg, svld1_f32(pg, v + j0), svmul_n_f32_x(pg, acc, g)), beta);
            const v_f32 gv = svdup_n_f32(g);
            for (int64_t c = 0; c < S_v; ++c) svst1_f32(pg, St[c], svmla_n_f32_x(pg, svmul_f32_x(pg, svld1_f32(pg, St[c]), gv), delta, k[c]));
        }
    };
    for (int64_t it = it0; it < it1; ++it) {
        const int64_t ir = it / groups, j0 = (gb + it % groups) * RB;
        const int64_t iv1 = ir % H, iv3 = ir / H;
        if (pair_on && cols_on && direct && cols_ok && n_tokens >= 16 && RB == VL && it + 1 < it1 && (it + 1) / groups == ir) {
            const int64_t iq1 = iv1 % neq1, ik1 = iv1 % nek1, iq3 = iv3 / rq3, ik3 = iv3 / rk3;
            const float * s_in = state_in + iv3 * state_seq_stride + iv1 * S_v * S_v;
            const int64_t jA = j0, jB = j0 + RB;
            alignas(256) float SA[NVMAX * VL][VL], SB[NVMAX * VL][VL];
            for (int r = 0; r < RB; ++r) for (int64_t c = 0; c < S_v; ++c) { SA[c][r] = s_in[(jA + r) * S_v + c]; SB[c][r] = s_in[(jB + r) * S_v + c]; }
            replay_cols(SA, jA, iv1, iv3, ik1); replay_cols(SB, jB, iv1, iv3, ik1);
            float * attn_head = attn_base + (iv3 * n_tokens * H + iv1) * S_v;
            auto tk = [&](int64_t t) { return (const float *) ((const char *) src_k->data + ik3 * src_k->nb[3] + t * src_k->nb[2] + ik1 * src_k->nb[1]); };
            auto tq = [&](int64_t t) { return (const float *) ((const char *) src_q->data + iq3 * src_q->nb[3] + t * src_q->nb[2] + iq1 * src_q->nb[1]); };
            auto tv = [&](int64_t t) { return (const float *) ((const char *) src_v->data + iv3 * src_v->nb[3] + t * src_v->nb[2] + iv1 * src_v->nb[1]); };
            auto tb = [&](int64_t t) { return *(const float *) ((const char *) src_beta->data + iv3 * src_beta->nb[3] + t * src_beta->nb[2] + iv1 * src_beta->nb[1]); };
            auto tg = [&](int64_t t) { return expf(*(const float *) ((const char *) src_g->data + iv3 * src_g->nb[3] + t * src_g->nb[2] + iv1 * src_g->nb[1])); };
            const v_f32 zero = svdup_n_f32(0.0f);
            v_f32 a0 = zero, a1 = zero, a2 = zero, a3 = zero, b0 = zero, b1 = zero, b2 = zero, b3 = zero;   // k.S, items A / B
            v_f32 c0 = zero, c1 = zero, c2 = zero, c3 = zero, d0 = zero, d1 = zero, d2 = zero, d3 = zero;   // q.S, items A / B
            {
                const float * k = tk(0), * q = tq(0);
                for (int64_t c = 0; c < S_v; c += 4) {
                    const v_f32 k4 = svld1rq_f32(pg, k + c), q4 = svld1rq_f32(pg, q + c);
                    v_f32 s0 = svld1_f32(pg, SA[c]), s1 = svld1_f32(pg, SA[c + 1]), s2 = svld1_f32(pg, SA[c + 2]), s3 = svld1_f32(pg, SA[c + 3]);
                    a0 = svmla_lane_f32(a0, s0, k4, 0); a1 = svmla_lane_f32(a1, s1, k4, 1); a2 = svmla_lane_f32(a2, s2, k4, 2); a3 = svmla_lane_f32(a3, s3, k4, 3);
                    c0 = svmla_lane_f32(c0, s0, q4, 0); c1 = svmla_lane_f32(c1, s1, q4, 1); c2 = svmla_lane_f32(c2, s2, q4, 2); c3 = svmla_lane_f32(c3, s3, q4, 3);
                    s0 = svld1_f32(pg, SB[c]); s1 = svld1_f32(pg, SB[c + 1]); s2 = svld1_f32(pg, SB[c + 2]); s3 = svld1_f32(pg, SB[c + 3]);
                    b0 = svmla_lane_f32(b0, s0, k4, 0); b1 = svmla_lane_f32(b1, s1, k4, 1); b2 = svmla_lane_f32(b2, s2, k4, 2); b3 = svmla_lane_f32(b3, s3, k4, 3);
                    d0 = svmla_lane_f32(d0, s0, q4, 0); d1 = svmla_lane_f32(d1, s1, q4, 1); d2 = svmla_lane_f32(d2, s2, q4, 2); d3 = svmla_lane_f32(d3, s3, q4, 3);
                }
            }
            for (int64_t t = 0; t < n_tokens; ++t) {
                const float * k = tk(t), * q = tq(t);
                if (t + GDN_PFT < n_tokens) {
                    const float * kp = tk(t + GDN_PFT), * qp = tq(t + GDN_PFT);
                    __builtin_prefetch(kp); __builtin_prefetch(kp + 64); __builtin_prefetch(qp); __builtin_prefetch(qp + 64);
                    __builtin_prefetch(tv(t + GDN_PFT) + jA);
                }
                if (pfw && t + pfw < n_tokens) __asm__ volatile("prfm pstl2keep, [%0]" :: "r"(attn_head + (t + pfw) * (S_v * H) + jA));
                const float g = tg(t), beta = tb(t);
                v_f32 kqv = zero;
                UNR for (int v = 0; v < NV; ++v) kqv = svmla_f32_x(pg, kqv, svld1_f32(pg, k + v * VL), svld1_f32(pg, q + v * VL));
                const float kq = svaddv_f32(pg, kqv);
                const v_f32 gv = svdup_n_f32(g);
                const v_f32 kSA = svadd_f32_x(pg, svadd_f32_x(pg, a0, a1), svadd_f32_x(pg, a2, a3));
                const v_f32 kSB = svadd_f32_x(pg, svadd_f32_x(pg, b0, b1), svadd_f32_x(pg, b2, b3));
                const v_f32 qSA = svadd_f32_x(pg, svadd_f32_x(pg, c0, c1), svadd_f32_x(pg, c2, c3));
                const v_f32 qSB = svadd_f32_x(pg, svadd_f32_x(pg, d0, d1), svadd_f32_x(pg, d2, d3));
                const float * vt = tv(t);
                const v_f32 dA = svmul_n_f32_x(pg, svmls_f32_x(pg, svld1_f32(pg, vt + jA), gv, kSA), beta);
                const v_f32 dB = svmul_n_f32_x(pg, svmls_f32_x(pg, svld1_f32(pg, vt + jB), gv, kSB), beta);
                float * ao = attn_head + t * (S_v * H);
                if (!noout) {
                    svst1_f32(pg, ao + jA, svmul_n_f32_x(pg, svmla_n_f32_x(pg, svmul_f32_x(pg, gv, qSA), dA, kq), scale));
                    svst1_f32(pg, ao + jB, svmul_n_f32_x(pg, svmla_n_f32_x(pg, svmul_f32_x(pg, gv, qSB), dB, kq), scale));
                }
                a0 = a1 = a2 = a3 = b0 = b1 = b2 = b3 = c0 = c1 = c2 = c3 = d0 = d1 = d2 = d3 = zero;
                const bool nx = t + 1 < n_tokens;
                const float * kn = nx ? tk(t + 1) : k, * qn = nx ? tq(t + 1) : q;
                if (bc) {
                    // same arithmetic, each k / kn / qn element as a broadcast scalar (ld1rw) and plain FMLA
#define GDN_BC_COL(cc, AA, CC, SS, DD) { \
                        v_f32 x = svld1_f32(pg, SS[cc]); x = svmla_n_f32_x(pg, svmul_f32_x(pg, x, gv), DD, k[cc]); svst1_f32(pg, SS[cc], x); \
                        AA = svmla_n_f32_x(pg, AA, x, kn[cc]); CC = svmla_n_f32_x(pg, CC, x, qn[cc]); }
                    for (int64_t c = 0; c < S_v; c += 4) {
                        GDN_BC_COL(c, a0, c0, SA, dA) GDN_BC_COL(c + 1, a1, c1, SA, dA) GDN_BC_COL(c + 2, a2, c2, SA, dA) GDN_BC_COL(c + 3, a3, c3, SA, dA)
                        GDN_BC_COL(c, b0, d0, SB, dB) GDN_BC_COL(c + 1, b1, d1, SB, dB) GDN_BC_COL(c + 2, b2, d2, SB, dB) GDN_BC_COL(c + 3, b3, d3, SB, dB)
                    }
#undef GDN_BC_COL
                } else
                for (int64_t c = 0; c < S_v; c += 4) {
                    const v_f32 k4 = svld1rq_f32(pg, k + c), kn4 = svld1rq_f32(pg, kn + c), qn4 = svld1rq_f32(pg, qn + c);
                    v_f32 s0 = svld1_f32(pg, SA[c]), s1 = svld1_f32(pg, SA[c + 1]), s2 = svld1_f32(pg, SA[c + 2]), s3 = svld1_f32(pg, SA[c + 3]);
                    s0 = svmla_lane_f32(svmul_f32_x(pg, s0, gv), dA, k4, 0); s1 = svmla_lane_f32(svmul_f32_x(pg, s1, gv), dA, k4, 1);
                    s2 = svmla_lane_f32(svmul_f32_x(pg, s2, gv), dA, k4, 2); s3 = svmla_lane_f32(svmul_f32_x(pg, s3, gv), dA, k4, 3);
                    svst1_f32(pg, SA[c], s0); svst1_f32(pg, SA[c + 1], s1); svst1_f32(pg, SA[c + 2], s2); svst1_f32(pg, SA[c + 3], s3);
                    a0 = svmla_lane_f32(a0, s0, kn4, 0); a1 = svmla_lane_f32(a1, s1, kn4, 1); a2 = svmla_lane_f32(a2, s2, kn4, 2); a3 = svmla_lane_f32(a3, s3, kn4, 3);
                    c0 = svmla_lane_f32(c0, s0, qn4, 0); c1 = svmla_lane_f32(c1, s1, qn4, 1); c2 = svmla_lane_f32(c2, s2, qn4, 2); c3 = svmla_lane_f32(c3, s3, qn4, 3);
                    s0 = svld1_f32(pg, SB[c]); s1 = svld1_f32(pg, SB[c + 1]); s2 = svld1_f32(pg, SB[c + 2]); s3 = svld1_f32(pg, SB[c + 3]);
                    s0 = svmla_lane_f32(svmul_f32_x(pg, s0, gv), dB, k4, 0); s1 = svmla_lane_f32(svmul_f32_x(pg, s1, gv), dB, k4, 1);
                    s2 = svmla_lane_f32(svmul_f32_x(pg, s2, gv), dB, k4, 2); s3 = svmla_lane_f32(svmul_f32_x(pg, s3, gv), dB, k4, 3);
                    svst1_f32(pg, SB[c], s0); svst1_f32(pg, SB[c + 1], s1); svst1_f32(pg, SB[c + 2], s2); svst1_f32(pg, SB[c + 3], s3);
                    b0 = svmla_lane_f32(b0, s0, kn4, 0); b1 = svmla_lane_f32(b1, s1, kn4, 1); b2 = svmla_lane_f32(b2, s2, kn4, 2); b3 = svmla_lane_f32(b3, s3, kn4, 3);
                    d0 = svmla_lane_f32(d0, s0, qn4, 0); d1 = svmla_lane_f32(d1, s1, qn4, 1); d2 = svmla_lane_f32(d2, s2, qn4, 2); d3 = svmla_lane_f32(d3, s3, qn4, 3);
                }
            }
            float * s_out = state_base + (iv3 * H + iv1) * S_v * S_v;
            for (int r = 0; r < RB; ++r) for (int64_t c = 0; c < S_v; ++c) { s_out[(jA + r) * S_v + c] = SA[c][r]; s_out[(jB + r) * S_v + c] = SB[c][r]; }
            ++it;   // the second item of the pair
            continue;
        }
        const int64_t iq1 = iv1 % neq1, ik1 = iv1 % nek1, iq3 = iv3 / rq3, ik3 = iv3 / rk3;

        const float * s_in = state_in + iv3 * state_seq_stride + iv1 * S_v * S_v;
        float * s_cur = direct ? state_base + (iv3 * H + iv1) * S_v * S_v : scratch;   // evolving rows (row j at j * S_v)
        float * s_committed = state_base + (iv3 * H + iv1) * S_v * S_v;                // keep: state after the replay
        float * snap_base = state_base + (iv3 * H + iv1) * S_v * S_v;                  // + slot * snap_size

        // many tokens, plain state update (no replay, no snapshots): column form. The 16 rows of this item are one vector per
        // state column, so k.S and q.S are FMAs into lane accumulators with no horizontal reductions, and the update of token t
        // is fused with the dot products of token t+1. The row form below waits on two reductions per row pair per token.
        if (cols_on && direct && cols_ok && n_tokens >= 16 && RB == VL) {
            alignas(256) float St[NVMAX * VL][VL];
            for (int r = 0; r < RB; ++r) for (int64_t c = 0; c < S_v; ++c) St[c][r] = s_in[(j0 + r) * S_v + c];
            replay_cols(St, j0, iv1, iv3, ik1);
            float * attn_head = attn_base + (iv3 * n_tokens * H + iv1) * S_v;
            auto tk = [&](int64_t t) { return (const float *) ((const char *) src_k->data + ik3 * src_k->nb[3] + t * src_k->nb[2] + ik1 * src_k->nb[1]); };
            auto tq = [&](int64_t t) { return (const float *) ((const char *) src_q->data + iq3 * src_q->nb[3] + t * src_q->nb[2] + iq1 * src_q->nb[1]); };
            auto tv = [&](int64_t t) { return (const float *) ((const char *) src_v->data + iv3 * src_v->nb[3] + t * src_v->nb[2] + iv1 * src_v->nb[1]); };
            auto tb = [&](int64_t t) { return *(const float *) ((const char *) src_beta->data + iv3 * src_beta->nb[3] + t * src_beta->nb[2] + iv1 * src_beta->nb[1]); };
            auto tg = [&](int64_t t) { return expf(*(const float *) ((const char *) src_g->data + iv3 * src_g->nb[3] + t * src_g->nb[2] + iv1 * src_g->nb[1])); };
            const v_f32 zero = svdup_n_f32(0.0f);
            // dot products of token 0 with the incoming state
            v_f32 ka0 = zero, ka1 = zero, ka2 = zero, ka3 = zero, qa0 = zero, qa1 = zero, qa2 = zero, qa3 = zero;
            {
                const float * k = tk(0), * q = tq(0);
                for (int64_t c = 0; c < S_v; c += 4) {
                    const v_f32 k4 = svld1rq_f32(pg, k + c), q4 = svld1rq_f32(pg, q + c);
                    const v_f32 s0 = svld1_f32(pg, St[c]), s1 = svld1_f32(pg, St[c + 1]), s2 = svld1_f32(pg, St[c + 2]), s3 = svld1_f32(pg, St[c + 3]);
                    ka0 = svmla_lane_f32(ka0, s0, k4, 0); ka1 = svmla_lane_f32(ka1, s1, k4, 1); ka2 = svmla_lane_f32(ka2, s2, k4, 2); ka3 = svmla_lane_f32(ka3, s3, k4, 3);
                    qa0 = svmla_lane_f32(qa0, s0, q4, 0); qa1 = svmla_lane_f32(qa1, s1, q4, 1); qa2 = svmla_lane_f32(qa2, s2, q4, 2); qa3 = svmla_lane_f32(qa3, s3, q4, 3);
                }
            }
            for (int64_t t = 0; t < n_tokens; ++t) {
                const float * k = tk(t), * q = tq(t);
                // k, q, v of a later token: tokens are 16 KB+ apart in the activation buffer, which the hardware prefetcher
                // does not follow, so without this every token waits on ~5 cache-line misses to memory
                if (t + GDN_PFT < n_tokens) {
                    const float * kp = tk(t + GDN_PFT), * qp = tq(t + GDN_PFT);
                    __builtin_prefetch(kp); __builtin_prefetch(kp + 64); __builtin_prefetch(qp); __builtin_prefetch(qp + 64);
                    __builtin_prefetch(tv(t + GDN_PFT) + j0);
                }
                if (pfw && t + pfw < n_tokens) __asm__ volatile("prfm pstl2keep, [%0]" :: "r"(attn_head + (t + pfw) * (S_v * H) + j0));
                const float g = tg(t), beta = tb(t);
                v_f32 kqv = zero;
                UNR for (int v = 0; v < NV; ++v) kqv = svmla_f32_x(pg, kqv, svld1_f32(pg, k + v * VL), svld1_f32(pg, q + v * VL));
                const float kq = svaddv_f32(pg, kqv);
                const v_f32 kS = svadd_f32_x(pg, svadd_f32_x(pg, ka0, ka1), svadd_f32_x(pg, ka2, ka3));
                const v_f32 qS = svadd_f32_x(pg, svadd_f32_x(pg, qa0, qa1), svadd_f32_x(pg, qa2, qa3));
                const v_f32 gv = svdup_n_f32(g);
                // delta = (v - g kS) beta ; o = (g qS + delta kq) scale
                const v_f32 delta = svmul_n_f32_x(pg, svmls_f32_x(pg, svld1_f32(pg, tv(t) + j0), gv, kS), beta);
                svst1_f32(pg, attn_head + t * (S_v * H) + j0, svmul_n_f32_x(pg, svmla_n_f32_x(pg, svmul_f32_x(pg, gv, qS), delta, kq), scale));
                ka0 = ka1 = ka2 = ka3 = qa0 = qa1 = qa2 = qa3 = zero;
                const bool nx = t + 1 < n_tokens;
                const float * kn = nx ? tk(t + 1) : k, * qn = nx ? tq(t + 1) : q;
                for (int64_t c = 0; c < S_v; c += 4) {
                    const v_f32 k4 = svld1rq_f32(pg, k + c), kn4 = svld1rq_f32(pg, kn + c), qn4 = svld1rq_f32(pg, qn + c);
                    v_f32 s0 = svld1_f32(pg, St[c]), s1 = svld1_f32(pg, St[c + 1]), s2 = svld1_f32(pg, St[c + 2]), s3 = svld1_f32(pg, St[c + 3]);
                    s0 = svmla_lane_f32(svmul_f32_x(pg, s0, gv), delta, k4, 0); s1 = svmla_lane_f32(svmul_f32_x(pg, s1, gv), delta, k4, 1);
                    s2 = svmla_lane_f32(svmul_f32_x(pg, s2, gv), delta, k4, 2); s3 = svmla_lane_f32(svmul_f32_x(pg, s3, gv), delta, k4, 3);
                    svst1_f32(pg, St[c], s0); svst1_f32(pg, St[c + 1], s1); svst1_f32(pg, St[c + 2], s2); svst1_f32(pg, St[c + 3], s3);
                    ka0 = svmla_lane_f32(ka0, s0, kn4, 0); ka1 = svmla_lane_f32(ka1, s1, kn4, 1); ka2 = svmla_lane_f32(ka2, s2, kn4, 2); ka3 = svmla_lane_f32(ka3, s3, kn4, 3);
                    qa0 = svmla_lane_f32(qa0, s0, qn4, 0); qa1 = svmla_lane_f32(qa1, s1, qn4, 1); qa2 = svmla_lane_f32(qa2, s2, qn4, 2); qa3 = svmla_lane_f32(qa3, s3, qn4, 3);
                }
            }
            float * s_out = state_base + (iv3 * H + iv1) * S_v * S_v;
            for (int r = 0; r < RB; ++r) for (int64_t c = 0; c < S_v; ++c) s_out[(j0 + r) * S_v + c] = St[c][r];
            continue;
        }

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

// Rows of the state that belong to values padded with zeros (NemoChonk: v has 64 entries, k and q 128, and the op wants a square state):
// with v = 0 and zero rows at the start they stay zero and so does their output. Returns the 16-row groups that can be non-zero
// (GGML_GDN_DEAD=0: all of them).
static int64_t gdn_live_groups(const ggml_tensor * dst) {
    static const bool on = [] { const char * e = getenv("GGML_GDN_DEAD"); return e ? atoi(e) != 0 : true; }();
    const ggml_tensor * v = dst->src[2];
    const int64_t groups = v->ne[0] / RB;
    if (!on || ggml_get_op_params_i32(dst, 0) != 1) return groups;
    for (int i = 0; i < 4 && v && (v->op == GGML_OP_RESHAPE || v->op == GGML_OP_CONT); i++) { if (v->src[0] && v->src[0]->ne[0] != dst->src[2]->ne[0]) return groups; v = v->src[0]; }
    if (!v || v->op != GGML_OP_PAD || !v->src[0] || v->ne[0] != dst->src[2]->ne[0]) return groups;
    for (int i = 0; i < 9; i++) if (i != 1 && ggml_get_op_params_i32(v, i) != 0) return groups;   // zeros behind dimension 0 and nothing else
    const int64_t live = (v->src[0]->ne[0] + 2 * RB - 1) / (2 * RB) * 2;                          // whole pairs of groups
    return live < groups ? live : groups;
}
// one dead 16-row group of a head: false if its state (or a pending value of a replay) is not zero after all
static bool gdn_dead_item(ggml_tensor * dst, int64_t ir, int64_t j0) {
    const ggml_tensor * src_v = dst->src[2], * src_state = dst->src[5], * src_pk = dst->src[6], * src_pv = dst->src[7], * src_n_rep = dst->src[9];
    const int64_t S_v = src_v->ne[0], H = src_v->ne[1], n_tokens = src_v->ne[2], iv1 = ir % H, iv3 = ir / H;
    const svbool_t pg = svptrue_b32();
    const float * s_in = (const float *) src_state->data + iv3 * (src_state->nb[3] / sizeof(float)) + (iv1 * S_v + j0) * S_v;
    svuint32_t any = svdup_n_u32(0);
    for (int64_t i = 0; i < RB * S_v; i += VL) any = svorr_u32_x(pg, any, svld1_u32(pg, (const uint32_t *) s_in + i));
    if (src_pk) {
        const int64_t n_r = ((const int32_t *) src_n_rep->data)[iv3];
        const char * pv = (const char *) src_pv->data + iv3 * src_pv->nb[3] + iv1 * src_pv->nb[1];
        for (int64_t u = 0; u < n_r; u++) any = svorr_u32_x(pg, any, svld1_u32(pg, (const uint32_t *) (pv + u * src_pv->nb[2]) + j0));
    }
    if (svptest_any(pg, svcmpne_n_u32(pg, svlsl_n_u32_x(pg, any, 1), 0))) return false;   // -0.0 counts as zero
    float * o = (float *) dst->data + (iv3 * n_tokens * H + iv1) * S_v + j0;
    for (int64_t t = 0; t < n_tokens; t++) svst1_f32(pg, o + t * S_v * H, svdup_n_f32(0.0f));
    memset((float *) dst->data + S_v * H * n_tokens * src_v->ne[3] + ((iv3 * H + iv1) * S_v + j0) * S_v, 0, RB * S_v * sizeof(float));
    return true;
}

// ---------------------------------------------------------------- NUMA placement of the recurrent state
// The state (2 MB per layer, read and written every token) is allocated and first touched by one thread, so it sits in one CMG's HBM
// and 3/4 of the threads read it remotely (about 90 GB/s for 48 threads on one node's memory). Each thread owns a fixed contiguous
// range of state rows (items it0..it1), so it moves those pages to its own node once, for the input state (cache) and the output slot.
// GGML_GDN_NUMA=0 off, 1 move (default), 2 only count where the pages are (printed at exit).
static int gdn_numa_mode() {
    static int m = [] { const char * e = getenv("GGML_GDN_NUMA"); return e ? atoi(e) : 1; }();
    return m;
}
static std::atomic<long> g_gdn_pg[2][8];       // [in/out][node]; node 7 = not resident / unknown
static std::atomic<long> g_gdn_local[2];
static void gdn_report() {
    fprintf(stderr, "GDN_NUMA state pages (before placement) by node 0..3, 7=unknown; local = on the owning CMG's node\n");
    for (int w = 0; w < 2; w++) {
        long tot = 0; fprintf(stderr, "GDN_NUMA  %s:", w ? "out slot" : "in (cache)");
        for (int n = 0; n < 8; n++) if (n < 4 || n == 7) { fprintf(stderr, " %6ld", g_gdn_pg[w][n].load()); }
        for (int n = 0; n < 8; n++) tot += g_gdn_pg[w][n].load();
        fprintf(stderr, "   local %.1f%%\n", tot ? 100.0 * g_gdn_local[w].load() / tot : 0.0);
    }
}
static void gdn_place_range(const void * lo, const void * hi, int which, int mode) {
    static const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGESIZE);
    const uintptr_t a = ((uintptr_t) lo + pg - 1) & ~(pg - 1), b = (uintptr_t) hi & ~(pg - 1);   // whole pages only
    if (a >= b) return;
    std::vector<void *> pages;
    for (uintptr_t q = a; q < b; q += pg) pages.push_back((void *) q);
    std::vector<int> st(pages.size(), -1);
    unsigned cpu = 0, node = 0;
    syscall(SYS_getcpu, &cpu, &node, nullptr);
    syscall(SYS_move_pages, 0, (unsigned long) pages.size(), pages.data(), nullptr, st.data(), 0);
    for (int s : st) { g_gdn_pg[which][(s >= 0 && s < 7) ? s : 7]++; if (s == (int) node) g_gdn_local[which]++; }
    if (mode == 1) {
        std::vector<int> nd(pages.size(), (int) node);
        syscall(SYS_move_pages, 0, (unsigned long) pages.size(), pages.data(), nd.data(), st.data(), 2 /* MPOL_MF_MOVE */);
    }
}
// once per CMG group and state address (the graph, and so the addresses, repeat every token). A thread's own rows are smaller than
// a 64 KiB page, so the first thread of each group of nth/4 threads moves the pages of the whole group's row range to its node.
static void gdn_place(const ggml_tensor * dst, int64_t items, int64_t nth, int64_t ith) {
    const int mode = gdn_numa_mode();
    if (!mode) return;
    const int64_t gs = (nth >= 4 && nth % 4 == 0) ? nth / 4 : nth;
    if (ith % gs) return;
    const int64_t it0 = items * ith / nth, it1 = items * (ith + gs) / nth;
    if (it1 <= it0) return;
    const ggml_tensor * src_v = dst->src[2], * src_state = dst->src[5];
    if (src_v->ne[3] != 1) return;                                        // one sequence only
    static thread_local std::unordered_set<uintptr_t> seen;
    const uintptr_t key = (uintptr_t) dst->data ^ ((uintptr_t) src_state->data << 3);
    if (seen.size() > 4096 || !seen.insert(key).second) return;
    static std::atomic<int> reg{0};
    if (reg.exchange(1) == 0) atexit(gdn_report);
    const int64_t S_v = src_v->ne[0], H = src_v->ne[1], n_tokens = src_v->ne[2], groups = S_v / RB;
    auto off = [&](int64_t it) { return (it / groups) * S_v * S_v + (it % groups) * RB * S_v; };   // floats, head-major rows
    const int64_t f0 = off(it0), f1 = off(it1 - 1) + RB * S_v;
    const float * in = (const float *) src_state->data;
    gdn_place_range(in + f0, in + f1, 0, mode);
    const bool direct = ggml_get_op_params_i32(dst, 0) == 1 && !(dst->src[6] && ggml_get_op_params_i32(dst, 2) != 0);
    if (direct) {
        const float * out = (const float *) dst->data + S_v * H * n_tokens;
        gdn_place_range(out + f0, out + f1, 1, mode);
    }
}

// ---------------------------------------------------------------- chunked prefill form (GGML_GDN_CHUNK=64 to enable; off by default, slower)
// The per-token column form is a dependent chain per token (dsTW: ~780 cycles per token per 16-row block on one thread with all
// data in cache, ~1340 at the model shape, against ~260 for its FMAs). Chunks of CH tokens: with lg = cumulative log decay,
// gamma_i = exp(lg_i), A_ij = beta_i exp(lg_i - lg_j) (k_i . k_j) for j < i,
//   U = (I + A)^-1 diag(beta) V,  W = (I + A)^-1 diag(beta gamma) K           (forward substitution, phase 1)
//   D = U - W S0^T                    (D_i = delta_i of the recurrence)
//   O = diag(gamma) Q S0^T + P D,     P_ij = exp(lg_i - lg_j) (q_i . k_j), j <= i
//   S = gamma_C S0 + D^T K',          K'_i = exp(lg_C - lg_i) k_i
// Phase 1: one task per (head, chunk); barrier; phase 2: one task per (head, 16-row block of S), its rows as vector lanes as in
// the column form, chunk after chunk. Same arithmetic up to rounding (test-gdn tolerance 3e-5).
constexpr int CH = 64;
static int gdn_chunk_min() {
    // default OFF (dsTX): 1641 vs 780 cycles per token per block on one thread in cache, 3009 vs 1338 at the model shape.
    // GGML_GDN_CHUNK=64 on (minimum tokens).
    static const int v = [] { const char * e = getenv("GGML_GDN_CHUNK"); return e ? atoi(e) : 0; }();
    return v;
}
static bool gdn_chunk_eligible(const ggml_tensor * dst) {
    const int m = gdn_chunk_min();
    if (m <= 0) return false;
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2];
    const int64_t S = v->ne[0], T = v->ne[2];
    if (T < m || S % VL || S > NVMAX * VL || q->ne[0] != S || k->ne[0] != S) return false;
    if (v->ne[3] != 1 || q->ne[3] != 1 || k->ne[3] != 1) return false;            // one sequence
    if (dst->src[6] || ggml_get_op_params_i32(dst, 0) != 1) return false;          // plain state update (direct)
    if (v->ne[1] % q->ne[1] || v->ne[1] % k->ne[1]) return false;
    return true;
}
struct chunk_lay {   // floats
    int64_t S, H, nc, hc, base_tmp, tmp, total;
    int64_t U, W, KP, P, G;   // offsets inside one (head, chunk) block
};
static chunk_lay chunk_layout(const ggml_tensor * dst, int nth) {
    chunk_lay L;
    L.S = dst->src[2]->ne[0]; L.H = dst->src[2]->ne[1]; L.nc = (dst->src[2]->ne[2] + CH - 1) / CH;
    L.U = 0; L.W = L.U + CH * L.S; L.KP = L.W + CH * L.S; L.P = L.KP + CH * L.S; L.G = L.P + CH * CH;
    L.hc = (L.G + CH + 16 + 63) & ~(int64_t) 63;
    L.base_tmp = L.H * L.nc * L.hc;
    L.tmp = (2 * L.S * CH + CH * CH + 63) & ~(int64_t) 63;   // per thread: Kt, Qt (S x CH), A (CH x CH)
    L.total = L.base_tmp + (int64_t) nth * L.tmp + 64;
    return L;
}

static void gdn_chunked(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src_q = dst->src[0], * src_k = dst->src[1], * src_v = dst->src[2];
    const ggml_tensor * src_g = dst->src[3], * src_beta = dst->src[4], * src_state = dst->src[5];
    const int64_t S = src_v->ne[0], H = src_v->ne[1], T = src_v->ne[2], NV = S / VL;
    const int64_t neq1 = src_q->ne[1], nek1 = src_k->ne[1];
    const int ith = params->ith, nth = params->nth;
    const chunk_lay L = chunk_layout(dst, nth);
    float * ws = (float *) (((uintptr_t) params->wdata + 255) & ~(uintptr_t) 255);
    const float scale = 1.0f / sqrtf((float) S);
    const svbool_t pg = svptrue_b32();
    const v_f32 zero = svdup_n_f32(0.0f);
    auto rk = [&](int64_t h, int64_t t) { return (const float *) ((const char *) src_k->data + t * src_k->nb[2] + (h % nek1) * src_k->nb[1]); };
    auto rq = [&](int64_t h, int64_t t) { return (const float *) ((const char *) src_q->data + t * src_q->nb[2] + (h % neq1) * src_q->nb[1]); };
    auto rv = [&](int64_t h, int64_t t) { return (const float *) ((const char *) src_v->data + t * src_v->nb[2] + h * src_v->nb[1]); };
    auto sg = [&](int64_t h, int64_t t) { return *(const float *) ((const char *) src_g->data + t * src_g->nb[2] + h * src_g->nb[1]); };
    auto sb = [&](int64_t h, int64_t t) { return *(const float *) ((const char *) src_beta->data + t * src_beta->nb[2] + h * src_beta->nb[1]); };

    // ---- phase 1: per (head, chunk)
    {
        float * Kt = ws + L.base_tmp + (int64_t) ith * L.tmp, * Qt = Kt + S * CH, * A = Qt + S * CH;
        const int64_t ntask = H * L.nc, a0 = ntask * ith / nth, a1 = ntask * (ith + 1) / nth;
        for (int64_t task = a0; task < a1; task++) {
            const int64_t h = task / L.nc, c = task % L.nc, t0 = c * CH, cc = std::min<int64_t>(CH, T - t0);
            float * blk = ws + task * L.hc;
            float * U = blk + L.U, * W = blk + L.W, * KP = blk + L.KP, * P = blk + L.P, * G = blk + L.G;
            float lg[CH], be[CH];
            double acc = 0.0;
            for (int i = 0; i < cc; i++) { acc += sg(h, t0 + i); lg[i] = (float) acc; be[i] = sb(h, t0 + i); G[i] = expf(lg[i]); }
            G[CH] = expf(lg[cc - 1]);   // gamma_C
            // transposes: Kt[c][i], Qt[c][i] (i < CH, zero past cc)
            for (int64_t x = 0; x < S; x++) for (int i = cc; i < CH; i++) { Kt[x * CH + i] = 0.0f; Qt[x * CH + i] = 0.0f; }
            for (int i = 0; i < cc; i++) {
                const float * k = rk(h, t0 + i), * q = rq(h, t0 + i);
                for (int64_t x = 0; x < S; x++) { Kt[x * CH + i] = k[x]; Qt[x * CH + i] = q[x]; }
            }
            // A (strictly lower) and P (lower incl. diagonal): row i, 16 columns j at a time
            for (int i = 0; i < cc; i++) {
                const float * k = rk(h, t0 + i), * q = rq(h, t0 + i);
                for (int jb = 0; jb <= i / VL; jb++) {
                    v_f32 ak0 = zero, ak1 = zero, aq0 = zero, aq1 = zero;
                    for (int64_t x = 0; x < S; x += 2) {
                        const v_f32 t0v = svld1_f32(pg, Kt + x * CH + jb * VL), t1v = svld1_f32(pg, Kt + (x + 1) * CH + jb * VL);
                        ak0 = svmla_n_f32_x(pg, ak0, t0v, k[x]); ak1 = svmla_n_f32_x(pg, ak1, t1v, k[x + 1]);
                        aq0 = svmla_n_f32_x(pg, aq0, t0v, q[x]); aq1 = svmla_n_f32_x(pg, aq1, t1v, q[x + 1]);
                    }
                    alignas(64) float kk[VL], qk[VL];
                    svst1_f32(pg, kk, svadd_f32_x(pg, ak0, ak1)); svst1_f32(pg, qk, svadd_f32_x(pg, aq0, aq1));
                    for (int l = 0; l < VL; l++) {
                        const int j = jb * VL + l;
                        const float dec = j <= i ? expf(lg[i] - lg[j]) : 0.0f;
                        A[i * CH + j] = j < i ? be[i] * dec * kk[l] : 0.0f;
                        P[i * CH + j] = j <= i ? dec * qk[l] : 0.0f;
                    }
                }
                for (int j = (i / VL + 1) * VL; j < CH; j++) { A[i * CH + j] = 0.0f; P[i * CH + j] = 0.0f; }
            }
            // forward substitution for U and W (rows of S floats), K'
            for (int i = 0; i < cc; i++) {
                const float * k = rk(h, t0 + i), * v = rv(h, t0 + i);
                v_f32 u[NVMAX], w[NVMAX];
                const float bg = be[i] * G[i];
                for (int n = 0; n < NV; n++) { u[n] = svmul_n_f32_x(pg, svld1_f32(pg, v + n * VL), be[i]); w[n] = svmul_n_f32_x(pg, svld1_f32(pg, k + n * VL), bg); }
                for (int j = 0; j < i; j++) {
                    const float a = A[i * CH + j];
                    const float * uj = U + j * S, * wj = W + j * S;
                    for (int n = 0; n < NV; n++) { u[n] = svmls_n_f32_x(pg, u[n], svld1_f32(pg, uj + n * VL), a); w[n] = svmls_n_f32_x(pg, w[n], svld1_f32(pg, wj + n * VL), a); }
                }
                const float dc = expf(lg[cc - 1] - lg[i]);
                for (int n = 0; n < NV; n++) {
                    svst1_f32(pg, U + i * S + n * VL, u[n]); svst1_f32(pg, W + i * S + n * VL, w[n]);
                    svst1_f32(pg, KP + i * S + n * VL, svmul_n_f32_x(pg, svld1_f32(pg, k + n * VL), dc));
                }
            }
        }
    }
    ggml_barrier(params->threadpool);

    // ---- phase 2: per (head, 16-row block of S)
    const int64_t groups = S / VL, items = H * groups, i0 = items * ith / nth, i1 = items * (ith + 1) / nth;
    const float * state_in = (const float *) src_state->data;
    float * attn_base = (float *) dst->data, * state_base = (float *) dst->data + S * H * T;
    for (int64_t it = i0; it < i1; it++) {
        const int64_t h = it / groups, j0 = (it % groups) * VL;
        alignas(256) float St[NVMAX * VL][VL];   // St[c] = column c of the 16 rows (lane r = row j0 + r)
        const float * s_in = state_in + h * S * S;
        for (int r = 0; r < VL; ++r) for (int64_t x = 0; x < S; ++x) St[x][r] = s_in[(j0 + r) * S + x];
        alignas(256) float Dl[CH][VL];
        for (int64_t c = 0; c < L.nc; c++) {
            const int64_t t0 = c * CH, cc = std::min<int64_t>(CH, T - t0);
            const float * blk = ws + (h * L.nc + c) * L.hc;
            const float * U = blk + L.U, * W = blk + L.W, * KP = blk + L.KP, * P = blk + L.P, * G = blk + L.G;
            // D_i = U_i - W_i S0^T ; Y_i = q_i S0^T ; 8 tokens at a time
            for (int ib = 0; ib < cc; ib += 8) {
                const int nb8 = (int) std::min<int64_t>(8, cc - ib);
                v_f32 X[8], Y[8];
                const float * wr[8], * qr[8];
                for (int u = 0; u < 8; u++) { X[u] = zero; Y[u] = zero; const int i = ib + (u < nb8 ? u : 0); wr[u] = W + i * S; qr[u] = rq(h, t0 + i); }
                for (int64_t x = 0; x < S; x++) {
                    const v_f32 sv = svld1_f32(pg, St[x]);
                    UNR for (int u = 0; u < 8; u++) { X[u] = svmla_n_f32_x(pg, X[u], sv, wr[u][x]); Y[u] = svmla_n_f32_x(pg, Y[u], sv, qr[u][x]); }
                }
                for (int u = 0; u < nb8; u++) {
                    const int i = ib + u;
                    const v_f32 d = svsub_f32_x(pg, svld1_f32(pg, U + i * S + j0), X[u]);
                    svst1_f32(pg, Dl[i], d);
                    Y[u] = svmul_n_f32_x(pg, Y[u], G[i]);
                }
                // O_i = gamma_i Y_i + sum_{j <= i} P_ij D_j (D_j for j < ib + 8 are final: rows of this block were just stored)
                for (int u = 0; u < nb8; u++) {
                    const int i = ib + u;
                    v_f32 o0 = Y[u], o1 = zero;
                    const float * pr = P + i * CH;
                    int j = 0;
                    for (; j + 1 <= i; j += 2) { o0 = svmla_n_f32_x(pg, o0, svld1_f32(pg, Dl[j]), pr[j]); o1 = svmla_n_f32_x(pg, o1, svld1_f32(pg, Dl[j + 1]), pr[j + 1]); }
                    if (j == i) o0 = svmla_n_f32_x(pg, o0, svld1_f32(pg, Dl[j]), pr[j]);
                    svst1_f32(pg, attn_base + (t0 + i) * (S * H) + h * S + j0, svmul_n_f32_x(pg, svadd_f32_x(pg, o0, o1), scale));
                }
            }
            // S = gamma_C S0 + D^T K' : columns x of St, 8 at a time
            const float gC = G[CH];
            for (int64_t x0 = 0; x0 < S; x0 += 8) {
                v_f32 a[8];
                UNR for (int u = 0; u < 8; u++) a[u] = svmul_n_f32_x(pg, svld1_f32(pg, St[x0 + u]), gC);
                for (int i = 0; i < cc; i++) {
                    const v_f32 d = svld1_f32(pg, Dl[i]);
                    const float * kp = KP + i * S + x0;
                    UNR for (int u = 0; u < 8; u++) a[u] = svmla_n_f32_x(pg, a[u], d, kp[u]);
                }
                UNR for (int u = 0; u < 8; u++) svst1_f32(pg, St[x0 + u], a[u]);
            }
        }
        float * s_out = state_base + h * S * S;
        for (int r = 0; r < VL; ++r) for (int64_t x = 0; x < S; ++x) s_out[(j0 + r) * S + x] = St[x][r];
    }
}

// ---------------------------------------------------------------- GGML_GDN_STAT=1: multi-token (prefill) calls, per-thread busy time
// of the delta rule (state placement included) and items per thread, printed at exit: is the 27% wait in the prefill op table
// static imbalance (some threads own more rows) or something else?
namespace gstat {
static inline uint64_t now() { uint64_t v; __asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(v)); return v; }
static bool on() { static const bool v = getenv("GGML_GDN_STAT") && atoi(getenv("GGML_GDN_STAT")); return v; }
struct alignas(256) acc { double busy; uint64_t calls, items, tok; };
static acc g[64];
static std::atomic<int> g_nth{0};
static void dump() {
    const int nth = g_nth.load(); if (!nth || !g[0].calls) return;
    uint64_t f; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f)); const double tu = 1e6 / (double) f;
    double mn = 1e30, mx = 0, sm = 0; uint64_t imn = ~0ull, imx = 0;
    for (int t = 0; t < nth; t++) {
        const double v = g[t].calls ? g[t].busy * tu / g[t].calls : 0; mn = std::min(mn, v); mx = std::max(mx, v); sm += v;
        const uint64_t i = g[t].calls ? g[t].items / g[t].calls : 0; imn = std::min(imn, i); imx = std::max(imx, i);
    }
    fprintf(stderr, "== GGML_GDN_STAT: %llu multi-token delta-rule calls, %.1f tokens per call, %d threads\n",
            (unsigned long long) g[0].calls, (double) g[0].tok / g[0].calls, nth);
    fprintf(stderr, "   busy us per call: mean %.1f  min %.1f  max %.1f  (max/mean %.2f); items per thread min %llu max %llu\n",
            sm / nth, mn, mx, sm > 0 ? mx / (sm / nth) : 0.0, (unsigned long long) imn, (unsigned long long) imx);
    fprintf(stderr, "   busy us per call by thread:");
    for (int t = 0; t < nth; t++) fprintf(stderr, "%s%.0f", t % 12 ? " " : "\n     ", g[t].calls ? g[t].busy * tu / g[t].calls : 0.0);
    fprintf(stderr, "\n");
}
static void add(int ith, int nth, double ticks, int64_t items, int64_t tok) {
    static std::atomic<bool> reg{false};
    if (!reg.exchange(true)) atexit(dump);
    if (nth > g_nth.load()) g_nth.store(nth);
    if (ith >= 64) return;
    g[ith].busy += ticks; g[ith].calls++; g[ith].items += (uint64_t) items; g[ith].tok += (uint64_t) tok;
}
} // namespace gstat

} // namespace

size_t ggml_gdn_sve_work_size(const struct ggml_tensor * dst, int n_tasks) {
    if (!gdn_enabled() || !ggml_gdn_sve_eligible(dst) || !gdn_chunk_eligible(dst)) return 0;
    return (size_t) chunk_layout(dst, n_tasks).total * sizeof(float) + 512;
}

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
    const int64_t ntok = V->ne[2];
    const bool st = ntok > 1 && gstat::on();
    const uint64_t t0 = st ? gstat::now() : 0;
    if (gdn_chunk_eligible(dst)) {
        gdn_chunked(params, dst);
        if (st) gstat::add((int) ith, (int) nth, (double) (gstat::now() - t0), it1 - it0, ntok);
        return;
    }
    gdn_place(dst, items, nth, ith);
    auto run = [&](int64_t i0, int64_t i1, int64_t gb, int64_t gn) {
        switch (S_v / VL) {
            case 4: gdn_items<4>(params, dst, i0, i1, gb, gn); break;
            case 6: gdn_items<6>(params, dst, i0, i1, gb, gn); break;
            case 8: gdn_items<8>(params, dst, i0, i1, gb, gn); break;
            default: GGML_ABORT("gdn: unsupported S_v");
        }
    };
    const int64_t groups = S_v / RB, live = gdn_live_groups(dst), dead = groups - live;
    run(nr * live * ith / nth, nr * live * (ith + 1) / nth, 0, live);
    for (int64_t i = nr * dead * ith / nth; i < nr * dead * (ith + 1) / nth; i++) {
        if (!gdn_dead_item(dst, i / dead, (live + i % dead) * RB)) run(i, i + 1, live, dead);
    }
    if (st) gstat::add((int) ith, (int) nth, (double) (gstat::now() - t0), it1 - it0, ntok);
}

#endif
