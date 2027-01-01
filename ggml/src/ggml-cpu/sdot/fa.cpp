#include <optional>
#include "fa.h"
#include <unistd.h>
#include <cstdio>
#include <cstdlib>

#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE) && defined(__ARM_FEATURE_SVE_BITS) && __ARM_FEATURE_SVE_BITS == 512
#define FA_AVAILABLE 1
#endif

#ifndef FA_AVAILABLE
bool   ggml_fa_sve_eligible(const struct ggml_tensor *) { return false; }
size_t ggml_fa_sve_wsize(const struct ggml_tensor *, int) { return 0; }
void   ggml_fa_sve_compute(const struct ggml_compute_params *, struct ggml_tensor *) {}
bool   ggml_li_sve_try(const struct ggml_compute_params *, struct ggml_tensor *) { return false; }
#else

#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "vec.h"

#include <arm_sve.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <atomic>

#if defined(__clang__)
#define UNR _Pragma("clang loop unroll(full)")
#else
#define UNR _Pragma("GCC unroll 16")
#endif

typedef svfloat32_t v_f32 __attribute__((arm_sve_vector_bits(512)));
typedef svint32_t v_s32 __attribute__((arm_sve_vector_bits(512)));

namespace {

constexpr int KVT = 64;   // kv tile
constexpr int RQ  = 32;   // rows per unit: QB query positions x G heads

struct fa_cfg {
    int64_t DK, DV, N, Nkv, H, Hkv, G, QB, Npad, KS, VS, KR, GS;   // GS: lanes that a query takes; KS / VS: row strides (floats) of the f32 K^T / V copies
    float scale;
};

static bool fa_enabled() {
    static int v = -1;
    if (v < 0) { const char * e = getenv("GGML_SDOT_FA"); v = (e && !atoi(e)) ? 0 : 1; }
    return v;
}

// GGML_SDOT_FA_ODDG=0: head counts that do not divide 32 go to the stock kernel (p119: 255 ms for 508 tokens and layer behind 512, 0.03 TOPS)
static bool fa_oddg_on() { static const bool v = !(getenv("GGML_SDOT_FA_ODDG") && atoi(getenv("GGML_SDOT_FA_ODDG")) == 0); return v; }
static bool fa_psparse(const fa_cfg & c, const ggml_tensor * dst);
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
    // KV streams (non-unified cache, one stream per sequence: q / k / v ne[3] = n_stream; dsZL: a 2-sequence prefill fell to the
    // stock kernel, 509 ms per call): each stream is an independent problem, run one after another (ggml_fa_sve_compute)
    if (q->ne[3] < 1 || k->ne[3] != q->ne[3] || v->ne[3] != q->ne[3] || q->ne[0] != c.DK) return false;
    if (mask && mask->ne[3] != 1 && mask->ne[3] != q->ne[3]) return false;
    if (v->ne[1] != c.Nkv || v->ne[2] != c.Hkv || c.Hkv < 1 || c.H % c.Hkv) return false;
    if (q->nb[0] != 4 || k->nb[0] != 2 || v->nb[0] != 2) return false;
    c.G = c.H / c.Hkv;
    if (c.G > RQ || (RQ % c.G && !(fa_oddg_on() && c.G >= 2))) return false;   // 12 query heads on a key head (Qwen3.8-Flash-Next: 24 on 2): two queries, 24 of the 32 lanes
    c.QB = RQ / c.G; c.GS = c.G;
    // passes of a few tokens, fewer than 16 query heads on a key head: a query takes the 16 lanes of the lane kernel (GGML_FA_LANES), the rest are zero. Shares of the heads in tensor parallelism have 6 or 3:
    // no multiple of 4, so neither the list of the visible keys nor the tiles of 16 keys were used (p128: 559 us per call behind 100k with 2048 keys to read, 53 us behind 2k)
    static const bool lanes = !(getenv("GGML_FA_LANES") && atoi(getenv("GGML_FA_LANES")) == 0);
    if (lanes && c.N < 16 && c.G < 16 && c.G != 8 && c.DK % 32 == 0 && c.DV % 32 == 0 && RQ == 32 && svcntw() == 16) { c.GS = 16; c.QB = 2; }
    if (c.DV % 64 || c.DK < 16 || c.DK > 512 || c.DV > 512) return false;
    // decode and short verification passes (N < 16) too, with the KV range split over threads (GGML_SDOT_FA_SMALL=0: stock path)
    static const bool small = !(getenv("GGML_SDOT_FA_SMALL") && atoi(getenv("GGML_SDOT_FA_SMALL")) == 0);
    if ((c.N < 16 && (!small || c.DK % 32)) || c.N < 1) return false;
    if (dst->nb[0] != 4 || dst->ne[0] != c.DV) return false;
    c.Npad = (c.Nkv + KVT - 1) / KVT * KVT;
    // dsVQ: FA is 17% of pp2048 at ~18% of f32 peak. K^T rows were Npad floats apart (8 KB at Npad 2048): the QK gemm walks 256 of
    // them per column block, and with 64 sets of 256 B lines (A64FX L1D: 64 KB, 4-way) they all fell into 2 sets -> conflict misses
    // on every B load. Pad both strides to an odd number of 256 B lines so consecutive rows land in different sets.
    // GGML_SDOT_FA_PAD=0: unpadded (as before). Same arithmetic, bit-identical.
    static const bool pad = !(getenv("GGML_SDOT_FA_PAD") && atoi(getenv("GGML_SDOT_FA_PAD")) == 0);
    auto odd_lines = [](int64_t n) { int64_t l = (n * 4 + 255) / 256; if (!(l & 1)) l++; return l * 64; };
    c.KS = pad ? odd_lines(c.Npad) : c.Npad;
    c.VS = pad ? odd_lines(c.DV) : c.DV;
    c.KR = pad ? odd_lines(c.DK) : c.DK;   // row stride of the row-major f32 K copy (FA-T)
    c.scale = scale;
    // dense paths keep an f32 copy of the whole KV (O(Nkv) work buffer): above 16k context only the sparse prefill path (or the
    // decode path, which reads f16 rows directly) is taken here, else the stock kernel
    if (c.Nkv > 16384 && c.N >= 16) {
        if (!fa_psparse(c, dst)) return false;
    }
    return true;
}

static size_t align256(size_t x) { return (x + 255) & ~(size_t) 255; }
// GGML_FA_PSPARSE (prefill, N >= 16): the top-k selection mask (one row per query, shared by all heads: mask ne2 1) leaves each
// query ~top_k visible keys however long the context. Per block of QB queries the union of their visible keys is listed once
// (f16 mask scan, svcompact), and FA-T runs over that list only: K / V rows gathered and converted f16 -> f32 tile by tile into
// thread scratch (no whole-KV f32 copy, so no 16k context limit and no O(Nkv) work buffer), mask values gathered for the tile.
// Cost per unit ~ |union| instead of the causal range. GGML_FA_PSPARSE_MIN: smallest Nkv that takes it (default 4096).
static bool fa_psparse(const fa_cfg & c, const ggml_tensor * dst) {
    // default on above 16k context (dsZF: pp1024 at depth 16k 569.7 tok/s vs 4.20 with the stock kernel the dense path fell
    // back to; at depth 4k the union is 69% of the keys and dense is 2.4% faster, so below 16k the dense path stays)
    static const int on = getenv("GGML_FA_PSPARSE") ? atoi(getenv("GGML_FA_PSPARSE")) : 1;
    static const int64_t mn = getenv("GGML_FA_PSPARSE_MIN") ? atoll(getenv("GGML_FA_PSPARSE_MIN")) : 16385;
    const ggml_tensor * mask = dst->src[3];
    return on && c.N >= 16 && mask && mask->ne[2] == 1 && (mask->ne[3] == 1 || mask->ne[3] == dst->src[0]->ne[3]) && c.Nkv >= mn && c.DV % 8 == 0 && c.DK % 16 == 0 &&
           (int64_t) KVT * 320 >= 0;
}
// f32 K area: K^T [Hkv][DK][KS] (row kernel) or K [Hkv][Npad][KR] (FA-T); sized for either
static size_t k_area(const fa_cfg & c) { return align256(sizeof(float) * std::max(c.Hkv * c.DK * c.KS, c.Hkv * c.Npad * c.KR)); }
// FA-T (GGML_SDOT_FA_T=1): a unit's 32 rows (QB queries x G heads) are the vector lanes (2 vectors); Q^T [DK][32] and the
// output O^T [DV][32] stay in the thread's scratch, K and V rows are read with broadcast loads. dsVS (PMU): the row kernel runs
// FA at IPC 1.05, 70% backend stalls, ~1800 L1D refills per 64-row KV tile (its Q, O, K^T and V working sets, ~208 KB, cycle
// through the 64 KB L1). Here a tile touches Q^T 32 KB + K 64 KB (streamed) in QK and O^T 32 KB + V 64 KB (streamed) in PV, and
// the online softmax is vectorized across rows. Not bit-identical (row sums in another order): KLD check.
// dsVT: FA 21.9 -> 11.4 ms per layer (Nkv 2048), pp2048 852.9 vs 807.5, pp4096 775.0 vs 699.9, KLD 0.039 (below this model's
// rounding-noise floor 0.047-0.051): default on
static bool fa_t_on() { static const int v = getenv("GGML_SDOT_FA_T") ? atoi(getenv("GGML_SDOT_FA_T")) : 1; return v != 0; }
// FA-T thread groups: with nth % Hkv == 0, thread group g = ith / (nth / Hkv) takes only KV head g (convert + units), so a CMG's
// L2 (8 MB) holds one head's f32 K and V (5.2 MB at Nkv 2048) instead of both (dsVT: 3.0 TFLOPS at Nkv 2048 vs 5.0 at 1024).
// GGML_SDOT_FA_GRP=0: shared queue over both heads
static bool fa_grp_on() { static const int v = getenv("GGML_SDOT_FA_GRP") ? atoi(getenv("GGML_SDOT_FA_GRP")) : 1; return v != 0; }
static std::atomic<int64_t> g_fa_next[8];
// FA-T CMG superblocks: within a head group, the 12 threads of a CMG take 12 consecutive query blocks at once (static, heavy
// first) and walk the same KV tiles at about the same pace, so a tile comes from HBM into that CMG's L2 once for 12 units.
// dsVV (pp8192): FA falls to 2.1 TFLOPS at Nkv 5-8k (3.5 at 2k): one head's f32 K + V is 21 MB at 8k, and units streamed it
// independently. GGML_SDOT_FA_SB=0: dynamic queue per head
// dsVW: no gain (FA per call unchanged at 8k): off by default
static bool fa_sb_on() { static const int v = getenv("GGML_SDOT_FA_SB") ? atoi(getenv("GGML_SDOT_FA_SB")) : 0; return v != 0; }

// partial results of the KV-split units: per unit [RQ] max, [RQ] sum, [RQ][DV] unnormalized output
static int64_t fa_nsplit(const fa_cfg & c, int nth) {
    const int64_t nqb = (c.N + c.QB - 1) / c.QB, units = nqb * c.Hkv, ntiles = c.Npad / KVT;
    if (c.N < 16) {
        // decode: split the KV rows (not 64-row tiles) so every thread gets a unit. dsAE: 4 tiles x 2 KV heads = 8 units for 48
        // threads, 64 rows x 8 query rows each, 75 us per call at 256 context
        static const int64_t minrows = [] { const char * e = getenv("GGML_SDOT_FA_ROWS"); return e ? std::max(1, atoi(e)) : 8; }();
        return std::max<int64_t>(1, std::min<int64_t>((c.Nkv + minrows - 1) / minrows, nth / units));
    }
    if (units * 2 > nth || ntiles < 2) return 1;   // enough units already, or nothing to split
    return std::max<int64_t>(1, std::min<int64_t>(ntiles, nth / units));
}
static size_t part_size(const fa_cfg & c, int nth) {
    const int64_t nqb = (c.N + c.QB - 1) / c.QB;
    return sizeof(float) * (size_t) nqb * c.Hkv * fa_nsplit(c, std::max(nth, 1)) * ((size_t) RQ * c.DV + 2 * RQ);
}
constexpr int FA_NU_MAX = 4;   // FA-T units per pass (GGML_SDOT_FA_NU); each has a scratch slot
static size_t thread_scratch(const fa_cfg & c) {
    return (size_t) FA_NU_MAX * align256(sizeof(float) * ((size_t) RQ * c.DK + 2 * (size_t) RQ * KVT + (size_t) RQ * c.DV + 2 * RQ));
}
// dsVZ: NU 4 at Nkv 8k: FA 62.2 -> 48.1 ms per call (L2D refills / 4, IPC 1.31 -> 1.84), pp8192 718.0 vs 684.8, pp4096 809.0 vs
// 780.3; at Nkv 2k NU 4 is slower (10.07 vs 9.52 ms), pp2048 861 vs 869, pp512 887 vs 901. Default: NU 4 from Nkv 3072, else 1
// (bit-identical either way). GGML_SDOT_FA_NU=n fixes it
static int fa_nu(int64_t nkv) {
    static const int v = getenv("GGML_SDOT_FA_NU") ? std::max(1, std::min(FA_NU_MAX, atoi(getenv("GGML_SDOT_FA_NU")))) : 0;
    return v > 0 ? v : (nkv >= 3072 ? 4 : 1);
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


// FA-T blocks: JB KV rows (QK) or JB output columns (PV) x 2 lane vectors = 2*JB accumulators. JB 8: 16 accumulators, short of
// the 18 that hide the 9-cycle FMLA latency on 2 pipes; JB 12: 24 (GGML_SDOT_FA_T_BLK)
template <int JB>
static inline __attribute__((always_inline)) void fa_t_qk(float * ST, const float * QT, const float * kr0, int64_t KR, int64_t DK,
                                                         float scale, const float * MT, bool mt) {
    const svbool_t p = svptrue_b32();
    v_f32 acc[JB][2];
    UNR for (int jj = 0; jj < JB; jj++) { acc[jj][0] = svdup_n_f32(0.0f); acc[jj][1] = svdup_n_f32(0.0f); }
    for (int64_t d = 0; d < DK; d++) {
        const v_f32 a0 = svld1_f32(p, QT + d * 32), a1 = svld1_f32(p, QT + d * 32 + 16);
        UNR for (int jj = 0; jj < JB; jj++) {
            const v_f32 b = svdup_n_f32(kr0[(size_t) jj * KR + d]);
            acc[jj][0] = svmla_f32_x(p, acc[jj][0], a0, b);
            acc[jj][1] = svmla_f32_x(p, acc[jj][1], a1, b);
        }
    }
    UNR for (int jj = 0; jj < JB; jj++) {
        v_f32 s0 = svmul_n_f32_x(p, acc[jj][0], scale), s1 = svmul_n_f32_x(p, acc[jj][1], scale);
        if (mt) { s0 = svadd_f32_x(p, s0, svld1_f32(p, MT + jj * 32)); s1 = svadd_f32_x(p, s1, svld1_f32(p, MT + jj * 32 + 16)); }
        svst1_f32(p, ST + jj * 32, s0); svst1_f32(p, ST + jj * 32 + 16, s1);
    }
}
template <int JB>
static inline __attribute__((always_inline)) void fa_t_pv(float * OT, const float * ST, const float * vr, int64_t VS, int kvn) {
    const svbool_t p = svptrue_b32();
    v_f32 acc[JB][2];
    UNR for (int cc = 0; cc < JB; cc++) { acc[cc][0] = svld1_f32(p, OT + cc * 32); acc[cc][1] = svld1_f32(p, OT + cc * 32 + 16); }
    for (int j = 0; j < kvn; j++) {
        const v_f32 p0 = svld1_f32(p, ST + j * 32), p1 = svld1_f32(p, ST + j * 32 + 16);
        UNR for (int cc = 0; cc < JB; cc++) {
            const v_f32 b = svdup_n_f32(vr[(size_t) j * VS + cc]);
            acc[cc][0] = svmla_f32_x(p, acc[cc][0], p0, b);
            acc[cc][1] = svmla_f32_x(p, acc[cc][1], p1, b);
        }
    }
    UNR for (int cc = 0; cc < JB; cc++) { svst1_f32(p, OT + cc * 32, acc[cc][0]); svst1_f32(p, OT + cc * 32 + 16, acc[cc][1]); }
}
// 16-row (one lane vector) variants for the 2-query sparse-prefill block (PSPARSE_QB2)
template <int JB>
static inline __attribute__((always_inline)) void fa_t_qk16(float * ST, const float * QT, const float * kr0, int64_t KR, int64_t DK,
                                                           float scale, const float * MT) {
    const svbool_t p = svptrue_b32();
    v_f32 acc[JB];
    UNR for (int jj = 0; jj < JB; jj++) acc[jj] = svdup_n_f32(0.0f);
    for (int64_t d = 0; d < DK; d++) {
        const v_f32 a0 = svld1_f32(p, QT + d * 16);
        UNR for (int jj = 0; jj < JB; jj++) acc[jj] = svmla_f32_x(p, acc[jj], a0, svdup_n_f32(kr0[(size_t) jj * KR + d]));
    }
    UNR for (int jj = 0; jj < JB; jj++) svst1_f32(p, ST + jj * 16, svadd_f32_x(p, svmul_n_f32_x(p, acc[jj], scale), svld1_f32(p, MT + jj * 16)));
}
template <int JB>
static inline __attribute__((always_inline)) void fa_t_pv16(float * OT, const float * ST, const float * vr, int64_t VS, int kvn) {
    const svbool_t p = svptrue_b32();
    v_f32 acc[JB];
    UNR for (int cc = 0; cc < JB; cc++) acc[cc] = svld1_f32(p, OT + cc * 16);
    for (int j = 0; j < kvn; j++) {
        const v_f32 p0 = svld1_f32(p, ST + j * 16);
        UNR for (int cc = 0; cc < JB; cc++) acc[cc] = svmla_f32_x(p, acc[cc], p0, svdup_n_f32(vr[(size_t) j * VS + cc]));
    }
    UNR for (int cc = 0; cc < JB; cc++) svst1_f32(p, OT + cc * 16, acc[cc]);
}
// QK over a slice [d0, d0 + dn) of the head dimension: partial sums kept in ST between slices (exact f32 store / load, same
// addition order as one pass: bit-identical). GGML_SDOT_FA_T_DC=64: the 32 KB Q^T is read 64 rows (8 KB) at a time, so a
// slice stays in L1 across the 8 KV-row blocks of a tile instead of being re-read from L2 per block (O^T, the K / V streams and
// Q^T together exceed the 64 KB L1)
template <int JB>
static inline __attribute__((always_inline)) void fa_t_qk_part(float * ST, const float * QT, const float * kr0, int64_t KR, int64_t dn,
                                                              bool first, bool last, float scale, const float * MT, bool mt) {
    const svbool_t p = svptrue_b32();
    v_f32 acc[JB][2];
    UNR for (int jj = 0; jj < JB; jj++) {
        acc[jj][0] = first ? svdup_n_f32(0.0f) : svld1_f32(p, ST + jj * 32);
        acc[jj][1] = first ? svdup_n_f32(0.0f) : svld1_f32(p, ST + jj * 32 + 16);
    }
    for (int64_t d = 0; d < dn; d++) {
        const v_f32 a0 = svld1_f32(p, QT + d * 32), a1 = svld1_f32(p, QT + d * 32 + 16);
        UNR for (int jj = 0; jj < JB; jj++) {
            const v_f32 b = svdup_n_f32(kr0[(size_t) jj * KR + d]);
            acc[jj][0] = svmla_f32_x(p, acc[jj][0], a0, b);
            acc[jj][1] = svmla_f32_x(p, acc[jj][1], a1, b);
        }
    }
    UNR for (int jj = 0; jj < JB; jj++) {
        v_f32 s0 = acc[jj][0], s1 = acc[jj][1];
        if (last) {
            s0 = svmul_n_f32_x(p, s0, scale); s1 = svmul_n_f32_x(p, s1, scale);
            if (mt) { s0 = svadd_f32_x(p, s0, svld1_f32(p, MT + jj * 32)); s1 = svadd_f32_x(p, s1, svld1_f32(p, MT + jj * 32 + 16)); }
        }
        svst1_f32(p, ST + jj * 32, s0); svst1_f32(p, ST + jj * 32 + 16, s1);
    }
}
static int fa_t_dc() { static const int v = getenv("GGML_SDOT_FA_T_DC") ? atoi(getenv("GGML_SDOT_FA_T_DC")) : 0; return v > 0 ? v : 0; }
static int fa_t_blk() { static const int v = getenv("GGML_SDOT_FA_T_BLK") ? atoi(getenv("GGML_SDOT_FA_T_BLK")) : 8; return v == 12 ? 12 : 8; }
}  // namespace

// ---------------------------------------------------------------- one shared key head, many query heads (DeepSeek V4.x: D 512, 64 heads)
// Every query lists the keys its mask row leaves visible (window + top-k: ~640 of any number) and packs only those, f16 -> f32, in panels
// of 32 columns. Scores: 64 heads as 4 vectors x 6 keys (24 chains); values: 12 (8) heads x 2 vectors over the keys. Softmax per
// head in chunks of KC keys (online: the running maximum rescales what is summed so far). s002: the generic loop took 2-9 s per
// 1024 tokens and layer and 3.9-4.8 ms per decoded token and layer. GGML_FA_MQA=0: off
namespace mqa {
// keys per chunk (one thread per query): the buffers of 12 threads must fit the 8 MB L2 of a CMG beside q, k and dst (256 keys: ~1 MB per
// thread; 96: ~0.45 MB, and a panel of 12 KB stays in L1). GGML_FA_MQA_KC=n
static const int64_t KC = [] { const char * e = getenv("GGML_FA_MQA_KC"); const int64_t v = e ? atoll(e) : 96; return std::min<int64_t>(std::max<int64_t>(v, 6), 1024); }();
constexpr int64_t KD = 2048, KB = 256;   // most keys of a query that all threads share; keys per pass of the shared values step
static bool ok(const ggml_tensor * dst) {
    static const bool on = !(getenv("GGML_FA_MQA") && atoi(getenv("GGML_FA_MQA")) == 0);
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * m = dst->src[3];
    if (!on || svcntw() != 16 || !m || dst->src[5] || dst->src[6] || dst->src[7]) return false;
    float p[3]; memcpy(p, dst->op_params, sizeof(p));
    if (p[1] != 0.0f || p[2] != 0.0f) return false;
    const int64_t D = q->ne[0];
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || m->type != GGML_TYPE_F16) return false;
    if (k->ne[2] != 1 || v->ne[2] != 1 || q->ne[2] != 64 || D % 32 || D < 64 || k->ne[0] != D || v->ne[0] != D || m->ne[2] != 1) return false;
    if (k->ne[1] != v->ne[1] || k->ne[3] != q->ne[3] || v->ne[3] != q->ne[3] || m->ne[1] < q->ne[1]) return false;
    return q->nb[0] == 4 && k->nb[0] == 2 && v->nb[0] == 2 && dst->nb[0] == 4 && dst->nb[1] == (size_t) D * 4;
}
static bool same_kv(const ggml_tensor * dst) { const ggml_tensor * k = dst->src[1], * v = dst->src[2]; return k->data == v->data && k->nb[1] == v->nb[1] && k->nb[3] == v->nb[3]; }
static size_t wsize(const ggml_tensor * dst, int nth) {
    const size_t D = dst->src[0]->ne[0], Nkv = dst->src[1]->ne[1];
    const size_t one = align256(D * 64 * 4) + 2 * align256(KC * D * 4) + align256(KC * 64 * 4) + align256(Nkv * 4) + 1024;
    const size_t all = align256(D * 64 * 4) + 2 * align256(KD * D * 4) + align256(KD * 64 * 4) + (size_t) nth * 1024;
    return 256 + (size_t) nth * (one + align256(Nkv * 4)) + all;
}
// Qt[d][64] = q of head h, column d, times scale
static void q_t(const char * q, size_t nbh, int64_t d0, int64_t d1, float scale, float * Qt) {
    const svbool_t p = svptrue_b32();
    const svint32_t ix = svindex_s32(0, (int32_t) (nbh / 4));
    for (int64_t d = d0; d < d1; d++) UNR for (int g = 0; g < 4; g++)
        svst1_f32(p, Qt + d * 64 + 16 * g, svmul_n_f32_x(p, svld1_gather_s32index_f32(p, (const float *) (q + (size_t) (16 * g) * nbh) + d, ix), scale));
}
// rows L[j0, j1) of k -> panels P[c * stride * 32 + j * 32 + (0..31)]
static void pack(const char * k, size_t nb1, const int32_t * L, int64_t j0, int64_t j1, int64_t D, int64_t stride, float * P) {
    const svbool_t p = svptrue_b32();
    for (int64_t j = j0; j < j1; j++) {
        const uint16_t * r = (const uint16_t *) (k + (size_t) L[j] * nb1);
        if (j + 4 < j1) for (int64_t b = 0; b < D * 2; b += 256) __builtin_prefetch(k + (size_t) L[j + 4] * nb1 + b);
        for (int64_t c = 0; c < D / 32; c++) {
            float * o = P + (size_t) (c * stride + j) * 32;
            svst1_f32(p, o,      svcvt_f32_f16_x(p, svreinterpret_f16_u32(svld1uh_u32(p, r + c * 32))));
            svst1_f32(p, o + 16, svcvt_f32_f16_x(p, svreinterpret_f16_u32(svld1uh_u32(p, r + c * 32 + 16))));
        }
    }
}
template <int JB> static __attribute__((noinline)) void ka(const float * Qt, const float * P, float * S, bool first) {   // one panel: S[j][64] += sum_d Qt[d][64] * P[j][d]
    const svbool_t p = svptrue_b32();
    v_f32 a[JB][4];
    UNR for (int j = 0; j < JB; j++) UNR for (int g = 0; g < 4; g++) a[j][g] = first ? svdup_n_f32(0.0f) : svld1_f32(p, S + j * 64 + g * 16);
    for (int d = 0; d < 32; d++) {
        v_f32 q[4]; UNR for (int g = 0; g < 4; g++) q[g] = svld1_f32(p, Qt + d * 64 + g * 16);
        UNR for (int j = 0; j < JB; j++) { const v_f32 b = svdup_n_f32(P[j * 32 + d]); UNR for (int g = 0; g < 4; g++) a[j][g] = svmla_f32_x(p, a[j][g], q[g], b); }
    }
    UNR for (int j = 0; j < JB; j++) UNR for (int g = 0; g < 4; g++) svst1_f32(p, S + j * 64 + g * 16, a[j][g]);
}
static void scores(const float * Qt, const float * P, int64_t j0, int64_t j1, int64_t D, int64_t stride, float * S) {
    for (int64_t c = 0; c < D / 32; c++) {
        const float * q = Qt + (size_t) c * 32 * 64;
        int64_t j = j0;
        const auto at = [&](int64_t i) { return P + (size_t) (c * stride + i) * 32; };
        for (; j + 6 <= j1; j += 6) ka<6>(q, at(j), S + j * 64, c == 0);
        switch (j1 - j) { case 5: ka<5>(q, at(j), S + j * 64, c == 0); break; case 4: ka<4>(q, at(j), S + j * 64, c == 0); break; case 3: ka<3>(q, at(j), S + j * 64, c == 0); break;
                          case 2: ka<2>(q, at(j), S + j * 64, c == 0); break; case 1: ka<1>(q, at(j), S + j * 64, c == 0); break; default: break; }
    }
}
template <int HB> static __attribute__((noinline)) void kb(const float * P, const float * S, int64_t n, float * o, size_t od, bool first) {   // o[h][32] += sum_j S[j][h] * P[j][32]
    const svbool_t p = svptrue_b32();
    v_f32 a[HB][2];
    UNR for (int h = 0; h < HB; h++) UNR for (int g = 0; g < 2; g++) a[h][g] = first ? svdup_n_f32(0.0f) : svld1_f32(p, o + (size_t) h * od + g * 16);
    for (int64_t j = 0; j < n; j++) {
        const v_f32 v0 = svld1_f32(p, P + j * 32), v1 = svld1_f32(p, P + j * 32 + 16);
        UNR for (int h = 0; h < HB; h++) { const v_f32 b = svdup_n_f32(S[j * 64 + h]); a[h][0] = svmla_f32_x(p, a[h][0], v0, b); a[h][1] = svmla_f32_x(p, a[h][1], v1, b); }
    }
    UNR for (int h = 0; h < HB; h++) UNR for (int g = 0; g < 2; g++) svst1_f32(p, o + (size_t) h * od + g * 16, a[h][g]);
}
static const int H0[6] = { 0, 12, 24, 36, 48, 56 };   // head tiles: 4 x 12, 2 x 8
static inline void values(int t, const float * P, const float * S, int64_t n, float * o, size_t od, bool first) {
    if (t < 4) kb<12>(P, S + H0[t], n, o + (size_t) H0[t] * od, od, first); else kb<8>(P, S + H0[t], n, o + (size_t) H0[t] * od, od, first);
}
static inline int64_t visible(const uint16_t * m, int64_t n, int32_t * L) {
    int64_t c = 0; int64_t j = 0;
    for (; j + 32 <= n; j += 32) {   // most blocks are masked out as a whole
        if (!svptest_any(svptrue_b16(), svcmpne_n_u16(svptrue_b16(), svld1_u16(svptrue_b16(), m + j), 0xFC00))) continue;
        for (int i = 0; i < 32; i++) { L[c] = (int32_t) (j + i); c += m[j + i] != 0xFC00; }
    }
    for (; j < n; j++) { L[c] = (int32_t) j; c += m[j] != 0xFC00; }
    return c;
}
static inline void add_mask(const uint16_t * m, const int32_t * L, int64_t j0, int64_t j1, float * S) {   // 0 for every visible key as a rule
    const svbool_t p = svptrue_b32();
    for (int64_t j = j0; j < j1; j++) if (m[L[j]] & 0x7FFF) { const float a = ggml_fp16_to_fp32(m[L[j]]); for (int g = 0; g < 4; g++) svst1_f32(p, S + j * 64 + g * 16, svadd_n_f32_x(p, svld1_f32(p, S + j * 64 + g * 16), a)); }
}
static void compute(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * m = dst->src[3];
    const float * sink = dst->src[4] ? (const float *) dst->src[4]->data : nullptr;
    const int64_t D = q->ne[0], N = q->ne[1], NS = q->ne[3], Nkv = k->ne[1], NQ = N * NS;
    const int ith = params->ith, nth = params->nth;
    const bool same = same_kv(dst);
    float scale; memcpy(&scale, dst->op_params, 4);
    const svbool_t p = svptrue_b32();
    uint8_t * wd = (uint8_t *) (((uintptr_t) params->wdata + 255) & ~(uintptr_t) 255);
    const size_t zq = align256((size_t) D * 64 * 4), zk = align256((size_t) KC * D * 4), zs = align256((size_t) KC * 64 * 4), zl = align256((size_t) Nkv * 4);
    const size_t one = zq + 2 * zk + zs + zl + 1024;
    int32_t * L0 = (int32_t *) (wd + (size_t) nth * one + (size_t) ith * zl);
    struct qry { const char * q, * k, * v; const uint16_t * m; float * o; };
    const auto get = [&](int64_t i) {
        const int64_t s = i / N, t = i % N;
        return qry{ (const char *) q->data + t * q->nb[1] + s * q->nb[3], (const char *) k->data + s * k->nb[3], (const char *) v->data + s * v->nb[3],
                    (const uint16_t *) ((const char *) m->data + t * m->nb[1] + (s % m->ne[3]) * m->nb[3]), (float *) ((char *) dst->data + t * dst->nb[2] + s * dst->nb[3]) };
    };
    // one query on this thread
    const auto solo = [&](const qry & x, const int32_t * L, int64_t n) {
        uint8_t * w = wd + (size_t) ith * one;
        float * Qt = (float *) w, * KP = (float *) (w + zq), * VP = same ? KP : (float *) (w + zq + zk), * S = (float *) (w + zq + 2 * zk);
        alignas(256) float M[64], Z[64];
        for (int h = 0; h < 64; h++) { M[h] = -INFINITY; Z[h] = 0.0f; }
        if (n == 0) memset(x.o, 0, (size_t) D * 64 * 4);
        q_t(x.q, q->nb[2], 0, D, scale, Qt);
        for (int64_t a = 0; a < n; a += KC) {
            const int64_t nc = std::min<int64_t>(KC, n - a);
            pack(x.k, k->nb[1], L + a, 0, nc, D, KC, KP); if (!same) pack(x.v, v->nb[1], L + a, 0, nc, D, KC, VP);
            scores(Qt, KP, 0, nc, D, KC, S);
            add_mask(x.m, L + a, 0, nc, S);
            alignas(256) float f[64];
            for (int g = 0; g < 4; g++) {
                const v_f32 m0 = svld1_f32(p, M + 16 * g); v_f32 mx = m0;
                for (int64_t j = 0; j < nc; j++) mx = svmax_f32_x(p, mx, svld1_f32(p, S + j * 64 + 16 * g));
                const v_f32 r = a ? ggml_v_expf(p, svsub_f32_x(p, m0, mx)) : svdup_n_f32(0.0f);
                v_f32 z = svmul_f32_x(p, svld1_f32(p, Z + 16 * g), r);
                for (int64_t j = 0; j < nc; j++) { const v_f32 e = ggml_v_expf(p, svsub_f32_x(p, svld1_f32(p, S + j * 64 + 16 * g), mx)); svst1_f32(p, S + j * 64 + 16 * g, e); z = svadd_f32_x(p, z, e); }
                svst1_f32(p, M + 16 * g, mx); svst1_f32(p, Z + 16 * g, z); svst1_f32(p, f + 16 * g, r);
            }
            if (a) for (int h = 0; h < 64; h++) if (f[h] != 1.0f) for (int64_t d = 0; d < D; d += 16) svst1_f32(p, x.o + h * D + d, svmul_n_f32_x(p, svld1_f32(p, x.o + h * D + d), f[h]));
            for (int64_t c = 0; c < D / 32; c++) for (int t = 0; t < 6; t++) values(t, VP + (size_t) c * KC * 32, S, nc, x.o + c * 32, (size_t) D, a == 0);
        }
        for (int h = 0; h < 64; h++) {
            float r = 1.0f, z = Z[h];
            if (sink) { const float s = sink[h]; if (s > M[h]) { r = expf(M[h] - s); z = z * r + 1.0f; } else z += expf(s - M[h]); }
            r = z > 0.0f ? r / z : 0.0f;
            for (int64_t d = 0; d < D; d += 16) svst1_f32(p, x.o + h * D + d, svmul_n_f32_x(p, svld1_f32(p, x.o + h * D + d), r));
        }
    };
    if (nth == 1 || NQ >= nth) {
        for (int64_t i = NQ * ith / nth; i < NQ * (ith + 1) / nth; i++) { const qry x = get(i); const int64_t n = visible(x.m, Nkv, L0); solo(x, L0, n); }
        return;
    }
    // fewer queries than threads: one after the other, each on all threads. Split: columns (transposed query) and keys (pack, scores,
    // softmax), then column panel x head tile (values)
    uint8_t * w = wd + (size_t) nth * (one + zl);
    const size_t yk = align256((size_t) KD * D * 4);
    float * Qt = (float *) w, * KP = (float *) (w + zq), * VP = same ? KP : (float *) (w + zq + yk), * S = (float *) (w + zq + 2 * yk);
    float * MZ = (float *) (w + zq + 2 * yk + align256((size_t) KD * 64 * 4));   // per thread: 64 maxima, 64 sums (1 KB apart)
    for (int64_t i = 0; i < NQ; i++) {
        const qry x = get(i);
        const int64_t n = visible(x.m, Nkv, L0);
        if (n > KD || n == 0) { if (i % nth == ith) solo(x, L0, n); ggml_barrier(params->threadpool); continue; }
        const int64_t j0 = n * ith / nth, j1 = n * (ith + 1) / nth;
        q_t(x.q, q->nb[2], D * ith / nth, D * (ith + 1) / nth, scale, Qt);
        pack(x.k, k->nb[1], L0, j0, j1, D, KD, KP); if (!same) pack(x.v, v->nb[1], L0, j0, j1, D, KD, VP);
        ggml_barrier(params->threadpool);
        float * mz = MZ + (size_t) ith * 256;
        scores(Qt, KP, j0, j1, D, KD, S); add_mask(x.m, L0, j0, j1, S);
        for (int g = 0; g < 4; g++) { v_f32 mx = svdup_n_f32(-INFINITY); for (int64_t j = j0; j < j1; j++) mx = svmax_f32_x(p, mx, svld1_f32(p, S + j * 64 + 16 * g)); svst1_f32(p, mz + 16 * g, mx); }
        ggml_barrier(params->threadpool);
        alignas(256) float M[64], Z[64];
        for (int g = 0; g < 4; g++) {
            v_f32 mx = sink ? svld1_f32(p, sink + 16 * g) : svdup_n_f32(-INFINITY);
            for (int t = 0; t < nth; t++) mx = svmax_f32_x(p, mx, svld1_f32(p, MZ + (size_t) t * 256 + 16 * g));
            svst1_f32(p, M + 16 * g, mx); v_f32 z = svdup_n_f32(0.0f);
            for (int64_t j = j0; j < j1; j++) { const v_f32 e = ggml_v_expf(p, svsub_f32_x(p, svld1_f32(p, S + j * 64 + 16 * g), mx)); svst1_f32(p, S + j * 64 + 16 * g, e); z = svadd_f32_x(p, z, e); }
            svst1_f32(p, mz + 64 + 16 * g, z);
        }
        ggml_barrier(params->threadpool);
        for (int g = 0; g < 4; g++) {
            v_f32 z = sink ? ggml_v_expf(p, svsub_f32_x(p, svld1_f32(p, sink + 16 * g), svld1_f32(p, M + 16 * g))) : svdup_n_f32(0.0f);
            for (int t = 0; t < nth; t++) z = svadd_f32_x(p, z, svld1_f32(p, MZ + (size_t) t * 256 + 64 + 16 * g));
            svst1_f32(p, Z + 16 * g, svdiv_f32_x(p, svdup_n_f32(1.0f), z));
        }
        const int64_t P2 = D % 64 ? 1 : 2, C = D / 32 / P2;   // two panels at a time: 64 values are one cache line of the output
        for (int64_t u = ith; u < 6 * C; u += nth) for (int64_t c2 = 0; c2 < P2; c2++) {   // the 12-head tiles first, so that the short ones fill up the threads
            const int t = (int) (u < 4 * C ? u % 4 : 4 + (u - 4 * C) % 2); const int64_t c = (u < 4 * C ? u / 4 : (u - 4 * C) / 2) * P2 + c2;
            for (int64_t a = 0; a < n; a += KB) values(t, VP + (size_t) (c * KD + a) * 32, S + a * 64, std::min<int64_t>(KB, n - a), x.o + c * 32, (size_t) D, a == 0);
            for (int h = H0[t]; h < (t == 5 ? 64 : H0[t + 1]); h++) for (int g = 0; g < 2; g++) { float * o = x.o + h * D + c * 32 + 16 * g; svst1_f32(p, o, svmul_n_f32_x(p, svld1_f32(p, o), Z[h])); }
        }
        ggml_barrier(params->threadpool);
    }
}
}  // namespace mqa

typedef svfloat16_t v_f16 __attribute__((arm_sve_vector_bits(512)));
static inline v_f32 even16(v_f16 x) { return svcvt_f32_f16_x(svptrue_b32(), x); }
static inline v_f32 odd16 (v_f16 x) { const svbool_t p = svptrue_b32(); return svcvt_f32_f16_x(p, svreinterpret_f16_u32(svlsr_n_u32_x(p, svreinterpret_u32_f16(x), 16))); }
typedef svuint32_t v_u32_ __attribute__((arm_sve_vector_bits(512)));
struct fz16 { uint64_t o; fz16() { __asm__ volatile("mrs %0, fpcr" : "=r"(o)); __asm__ volatile("msr fpcr, %0" :: "r"(o | (1ull << 19))); } ~fz16() { __asm__ volatile("msr fpcr, %0" :: "r"(o)); } };   // fp16 subnormals (below 6e-5) are zero in the arithmetic: they are slow
// GGML_FA_PROF=1: time of the phases of fa_dec3h over all threads (timer ticks), printed at exit
namespace fa_prof { static const bool on = getenv("GGML_FA_PROF") && atoi(getenv("GGML_FA_PROF")) != 0; static std::atomic<uint64_t> t[8]; static std::atomic<uint64_t> keys;
static inline uint64_t now() { uint64_t x; __asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(x)); return x; }
static const int reg = [] { if (on) atexit([] { uint64_t f; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f)); const char * nm[] = { "prefetch", "zip K", "zip V", "K x Q", "softmax", "P x V" }; const double k = 1e9 / f / std::max<uint64_t>(1, keys.load()); double a = 0;
    fprintf(stderr, "FA_PROF ns per key and thread:"); for (int i = 0; i < 6; i++) { fprintf(stderr, " %s %.1f,", nm[i], t[i].load() * k); a += t[i].load() * k; } fprintf(stderr, " all %.1f\n", a); }); return 0; }(); }
// e^x of 32 fp16 values <= 0 with FEXPA (a table of 2^(i / 32) in the core); 0 below e^-9.7, the smallest normal fp16
static inline v_f16 expneg16(v_f16 x) {
    const svbool_t p = svptrue_b16(); const v_f16 z = svmla_n_f16_x(p, svdup_n_f16(47.0f), x, 1.4426950f), t = svsub_n_f16_x(p, z, 47.0f);   // 47 = 32 + bias: the low 10 bits of z are (exponent, i)
    const v_f16 e = svmls_n_f16_x(p, svmls_n_f16_x(p, x, t, 0.69335938f), t, -0.00021219444f), s = svexpa_f16(svreinterpret_u16_f16(z));
    return svsel_f16(svcmpgt_n_f16(p, x, -9.7f), svmla_f16_x(p, s, s, e), svdup_n_f16(0.0f));
}
static bool fa_f16() { static const bool v = !(getenv("GGML_FA_F16") && atoi(getenv("GGML_FA_F16")) == 0); return v; }   // on: perplexity of Muse and Inkling 2 the same (s024, s026)
static int fa_env(const char * n, int d) { const char * e = getenv(n); return e ? atoi(e) : d; }
static bool fa_q8(int64_t G, int64_t N, int64_t DK, int64_t DV) { static const bool on = fa_env("GGML_FA_Q8", 1) != 0; return on && G == 8 && N == 1 && fa_f16() && DK % 32 == 0 && DK <= 128 && DV % 128 == 0; }   // rows of 256 (Qwen4): 1 - 2% slower than the tiles (q208)
// ---------------------------------------------------------------- prefill attention with an indexed position bias (Inkling 2: score += bias[query][head][bin(query, key)], sinks)
// q191: 764 ms per call of 1024 queries, 2048 keys, 24 heads on 8 key heads: the generic tiles gather the bias and pack K by scalar code, again for every head and query tile.
// Here a unit is 16 queries x up to 3 heads of one key head = 48 vector lanes, and the keys go by in chunks of 32: f16 -> f32 once per unit, scores as K (broadcast) x Q^T,
// mask and bins of the 16 queries transposed once for all heads, the bias by gathers, online softmax per lane, O^T += V (broadcast) x P. GGML_SDOT_FA_BIAS=0: off
namespace rba {
constexpr int KC = 32, NVM = 3, JB = 8, RD = 48;   // RD: most rows (tokens x heads of a key head) of a decode unit
static bool on() { static const bool v = !(getenv("GGML_SDOT_FA_BIAS") && atoi(getenv("GGML_SDOT_FA_BIAS")) == 0); return v; }
static bool ok(const ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * m = dst->src[3], * b = dst->src[6], * ix = dst->src[7];
    if (!on() || !q || !k || !v || !m || !b || !ix || dst->src[5]) return false;
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || m->type != GGML_TYPE_F16 || b->type != GGML_TYPE_F32 || ix->type != GGML_TYPE_I32) return false;
    if (q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 || (q->ne[1] < 4 && q->ne[1] * q->ne[2] / k->ne[2] > RD)) return false;
    if (k->ne[0] % 16 || v->ne[0] % 16 || k->ne[0] > 1024 || v->ne[0] > 1024 || k->ne[0] != q->ne[0] || k->ne[2] != v->ne[2] || k->ne[1] != v->ne[1] || q->ne[2] % k->ne[2]) return false;
    if (q->nb[0] != 4 || k->nb[0] != 2 || v->nb[0] != 2 || dst->nb[0] != 4 || q->nb[1] % 4 || q->nb[1] > (1u << 26) || m->ne[2] != 1) return false;
    if (b->ne[0] * b->ne[1] * b->ne[2] > INT32_MAX) return false;
    float mb, sc; memcpy(&mb, (const float *) dst->op_params + 1, 4); memcpy(&sc, (const float *) dst->op_params + 2, 4);
    return mb == 0.0f && sc == 0.0f;
}
// decode units (slices of the keys) for up to 8 tokens, if their rows fit (GGML_FA_BIAS_DEC); s043: with 4 tokens the prefill units (16 queries x a key head) gave 8 of 48 threads work, 330 - 500 us
static bool few(const ggml_tensor * dst) {
    static const int64_t most = getenv("GGML_FA_BIAS_DEC") ? std::min(16, std::max(3, atoi(getenv("GGML_FA_BIAS_DEC")))) : 8;
    const int64_t N = dst->src[0]->ne[1]; return N < 4 || (N <= most && N * dst->src[0]->ne[2] / dst->src[1]->ne[2] <= RD);
}
static size_t scratch(const ggml_tensor * dst) {
    const size_t DK = dst->src[1]->ne[0], DV = dst->src[2]->ne[0];
    return align256(4 * (DK * 48)) + align256(4 * (DV * 48)) + align256(4 * (KC * 48)) + align256(4 * KC * DK) + align256(4 * KC * DV) + 2 * align256(4 * KC * 16) + 1024;
}
// decode, 1 - 3 tokens: units of one key head and a slice of the keys; a partial result of each ([DV] sum, maximum, weight sum per row), joined after a barrier
static int64_t dec_ns(const ggml_tensor * dst, int nth) { const int64_t Hk = dst->src[1]->ne[2], NK = dst->src[1]->ne[1]; return std::max<int64_t>(1, std::min<int64_t>((nth + Hk - 1) / Hk, (NK + 15) / 16)); }
static size_t dec_part(const ggml_tensor * dst) { return align256(4 * (dst->src[0]->ne[1] * dst->src[0]->ne[2] / dst->src[1]->ne[2]) * (dst->src[2]->ne[0] + 16)); }
static size_t dec_scratch(const ggml_tensor * dst) { return align256(4 * RD * dst->src[1]->ne[0]); }
// long caches (GGML_FA_BIAS_PG: from that many keys on, default 4096, 0: never): the units are pages of the key cache, all key heads of a row together (they lie side by side), and a page is read
// by a thread of the memory node that it is on. s022: one key head per thread, 256 of every 2048 bytes of all pages, reached 110 GB/s (8.9 ms for 240k keys, 8 key heads)
static int64_t pg_min() { static const int64_t v = getenv("GGML_FA_BIAS_PG") ? atoll(getenv("GGML_FA_BIAS_PG")) : 4096; return v; }
static size_t pg_area(const ggml_tensor * dst) {   // of a thread: the scaled queries, then [DV] sum, maximum and weight sum per row, all key heads
    const size_t rows = (size_t) (dst->src[0]->ne[1] * dst->src[0]->ne[2]); return align256(4 * rows * dst->src[1]->ne[0]) + align256(4 * rows * (dst->src[2]->ne[0] + 2)) + align256(2 * rows * dst->src[1]->ne[0]);
}
static size_t wsize(const ggml_tensor * dst, int nth) {
    if (few(dst)) return 512 + std::max((size_t) nth * dec_scratch(dst) + (size_t) (dec_ns(dst, nth) * dst->src[1]->ne[2]) * dec_part(dst), (size_t) nth * pg_area(dst));
    return 256 + (size_t) nth * scratch(dst);
}

static inline void tr16(v_s32 (& a)[16]) {   // 16 x 16 words
    v_s32 b[16];
    for (int s = 0; s < 4; s++) {
        UNR for (int i = 0; i < 8; i++) { b[2 * i] = svzip1_s32(a[i], a[i + 8]); b[2 * i + 1] = svzip2_s32(a[i], a[i + 8]); }
        UNR for (int i = 0; i < 16; i++) a[i] = b[i];
    }
}
static inline void to_f32(float * d, const char * s, int64_t n) {
    const svbool_t p = svptrue_b32();
    for (int64_t i = 0; i < n; i += 16) svst1_f32(p, d + i, svcvt_f32_f16_x(p, svreinterpret_f16_u32(svld1uh_u32(p, (const uint16_t *) s + i))));
}
template <int NV> static void unit(const ggml_tensor * dst, int64_t h0, int64_t hk, int64_t q0, float * w) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * m = dst->src[3], * sk = dst->src[4], * bi = dst->src[6], * ix = dst->src[7];
    const int64_t DK = k->ne[0], DV = v->ne[0], N = q->ne[1], NK = k->ne[1]; const int nq = (int) std::min<int64_t>(16, N - q0), L = 16 * NV;
    float scale; memcpy(&scale, dst->op_params, 4);
    const svbool_t p = svptrue_b32(), pq = svwhilelt_b32_s32(0, nq); const v_s32 lane = svindex_s32(0, 1);
    float * QT = w, * OT = QT + align256(4 * DK * 48) / 4, * ST = OT + align256(4 * DV * 48) / 4, * KF = ST + align256(4 * KC * 48) / 4, * VF = KF + align256(4 * KC * DK) / 4, * MT = VF + align256(4 * KC * DV) / 4;
    int32_t * BT = (int32_t *) (MT + align256(4 * KC * 16) / 4);
    v_s32 roff[NV]; v_f32 M[NV], S[NV];
    for (int g = 0; g < NV; g++) {
        const float * qb = (const float *) ((const char *) q->data + q0 * q->nb[1] + (h0 + g) * q->nb[2]); const v_s32 qi = svmul_n_s32_x(p, lane, (int32_t) (q->nb[1] / 4));
        for (int64_t d = 0; d < DK; d++) svst1_f32(p, QT + d * L + 16 * g, svmul_n_f32_z(pq, svld1_gather_s32index_f32(pq, qb + d, qi), scale));
        roff[g] = svmla_n_s32_x(p, svdup_n_s32((int32_t) ((q0 * bi->nb[2] + (h0 + g) * bi->nb[1]) / 4)), svsel_s32(pq, lane, svdup_n_s32(0)), (int32_t) (bi->nb[2] / 4));
        M[g] = svdup_n_f32(-FLT_MAX); S[g] = svdup_n_f32(0.0f);
    }
    memset(OT, 0, sizeof(float) * DV * L);
    for (int64_t c = 0; c < NK; c += KC) {
        const int kn = (int) std::min<int64_t>(KC, NK - c), kp = (kn + JB - 1) / JB * JB;
        svbool_t any = svpfalse_b();
        for (int j0 = 0; j0 < kp; j0 += 16) {
            const svbool_t pk = svwhilelt_b32_s32(j0, kn); v_s32 a[16], t[16];
            UNR for (int i = 0; i < 16; i++) {
                if (i >= nq) { a[i] = svdup_n_s32(0); t[i] = svdup_n_s32(0); continue; }
                const v_f32 mv = svcvt_f32_f16_x(p, svreinterpret_f16_u32(svld1uh_u32(pk, (const uint16_t *) ((const char *) m->data + (q0 + i) * m->nb[1]) + c + j0)));
                const v_f32 ms = svsel_f32(pk, mv, svdup_n_f32(-INFINITY));
                any = svorr_b_z(p, any, svcmpgt_n_f32(p, ms, -INFINITY)); a[i] = svreinterpret_s32_f32(ms);
                t[i] = svld1_s32(pk, (const int32_t *) ((const char *) ix->data + (q0 + i) * ix->nb[1]) + c + j0);
            }
            tr16(a); tr16(t);
            UNR for (int j = 0; j < 16; j++) { svst1_s32(p, (int32_t *) MT + 16 * (j0 + j), a[j]); svst1_s32(p, BT + 16 * (j0 + j), t[j]); }
        }
        if (!svptest_any(p, any)) continue;
        for (int j = 0; j < kn; j++) to_f32(KF + j * DK, (const char *) k->data + (c + j) * k->nb[1] + hk * k->nb[2], DK);
        if (kp > kn) memset(KF + kn * DK, 0, sizeof(float) * (kp - kn) * DK);
        v_f32 mx[NV]; UNR for (int g = 0; g < NV; g++) mx[g] = M[g];
        for (int j = 0; j < kp; j += JB) {
            v_f32 acc[JB][NV]; UNR for (int i = 0; i < JB; i++) UNR for (int g = 0; g < NV; g++) acc[i][g] = svdup_n_f32(0.0f);
            const float * kr = KF + j * DK;
            for (int64_t d = 0; d < DK; d++) {
                v_f32 a[NV]; UNR for (int g = 0; g < NV; g++) a[g] = svld1_f32(p, QT + d * L + 16 * g);
                UNR for (int i = 0; i < JB; i++) { const v_f32 x = svdup_n_f32(kr[i * DK + d]); UNR for (int g = 0; g < NV; g++) acc[i][g] = svmla_f32_x(p, acc[i][g], a[g], x); }
            }
            UNR for (int i = 0; i < JB; i++) UNR for (int g = 0; g < NV; g++) svst1_f32(p, ST + (j + i) * L + 16 * g, acc[i][g]);
            for (int i = 0; i < JB; i++) {
                const v_f32 mv = svld1_f32(p, MT + 16 * (j + i)); const v_s32 bv = svld1_s32(p, BT + 16 * (j + i));
                UNR for (int g = 0; g < NV; g++) {
                    float * sp = ST + (j + i) * L + 16 * g;
                    const v_f32 s = svadd_f32_x(p, svadd_f32_x(p, svld1_f32(p, sp), svld1_gather_s32index_f32(p, (const float *) bi->data, svadd_s32_x(p, bv, roff[g]))), mv);
                    svst1_f32(p, sp, s); mx[g] = svmaxnm_f32_x(p, mx[g], s);
                }
            }
        }
        svbool_t up = svpfalse_b(); v_f32 r[NV];
        UNR for (int g = 0; g < NV; g++) { up = svorr_b_z(p, up, svcmpgt_f32(p, mx[g], M[g])); r[g] = ggml_v_expf(p, svsub_f32_x(p, M[g], mx[g])); M[g] = mx[g]; S[g] = svmul_f32_x(p, S[g], r[g]); }
        if (svptest_any(p, up)) for (int64_t d = 0; d < DV; d++) UNR for (int g = 0; g < NV; g++) { float * o = OT + d * L + 16 * g; svst1_f32(p, o, svmul_f32_x(p, svld1_f32(p, o), r[g])); }
        for (int j = 0; j < kn; j++) {
            UNR for (int g = 0; g < NV; g++) { float * sp = ST + j * L + 16 * g; const v_f32 e = ggml_v_expf(p, svsub_f32_x(p, svld1_f32(p, sp), M[g])); svst1_f32(p, sp, e); S[g] = svadd_f32_x(p, S[g], e); }
            to_f32(VF + j * DV, (const char *) v->data + (c + j) * v->nb[1] + hk * v->nb[2], DV);
        }
        for (int64_t d = 0; d < DV; d += JB) {
            v_f32 acc[JB][NV]; UNR for (int i = 0; i < JB; i++) UNR for (int g = 0; g < NV; g++) acc[i][g] = svld1_f32(p, OT + (d + i) * L + 16 * g);
            for (int j = 0; j < kn; j++) {
                v_f32 a[NV]; UNR for (int g = 0; g < NV; g++) a[g] = svld1_f32(p, ST + j * L + 16 * g);
                UNR for (int i = 0; i < JB; i++) { const v_f32 x = svdup_n_f32(VF[j * DV + d + i]); UNR for (int g = 0; g < NV; g++) acc[i][g] = svmla_f32_x(p, acc[i][g], a[g], x); }
            }
            UNR for (int i = 0; i < JB; i++) UNR for (int g = 0; g < NV; g++) svst1_f32(p, OT + (d + i) * L + 16 * g, acc[i][g]);
        }
    }
    for (int g = 0; g < NV; g++) {
        v_f32 f = svdup_n_f32(1.0f), s = S[g];
        if (sk) {
            const v_f32 z = svdup_n_f32(((const float *) sk->data)[h0 + g]), n = svmaxnm_f32_x(p, M[g], z);
            f = ggml_v_expf(p, svsub_f32_x(p, M[g], n)); s = svmla_f32_x(p, ggml_v_expf(p, svsub_f32_x(p, z, n)), s, f);
        }
        f = svsel_f32(svcmpgt_n_f32(p, s, 0.0f), svdiv_f32_x(p, f, s), svdup_n_f32(0.0f));
        float * out = (float *) ((char *) dst->data + q0 * dst->nb[2] + (h0 + g) * dst->nb[1]); const v_s32 oi = svmul_n_s32_x(p, lane, (int32_t) (dst->nb[2] / 4));
        for (int64_t d = 0; d < DV; d++) svst1_scatter_s32index_f32(pq, out + d, oi, svmul_f32_x(p, svld1_f32(p, OT + d * L + 16 * g), f));
    }
}
static inline v_f32 ld16(const uint16_t * x) { const svbool_t p = svptrue_b32(); return svcvt_f32_f16_x(p, svreinterpret_f16_u32(svld1uh_u32(p, x))); }
// S[r][16] = Q[r] . K[j], G rows, 16 keys (kn of them there)
template <int G> static inline void dec_qk(const float * Q, const char * kb, size_t nbk, int kn, int64_t DK, float * S) {
    const svbool_t p = svptrue_b32(); v_f32 h[G][4];
    UNR for (int k4 = 0; k4 < 4; k4++) {
        v_f32 a[G][4]; const uint16_t * kr[4];
        UNR for (int j = 0; j < 4; j++) kr[j] = (const uint16_t *) (kb + (size_t) std::min(4 * k4 + j, kn - 1) * nbk);
        UNR for (int g = 0; g < G; g++) UNR for (int j = 0; j < 4; j++) a[g][j] = svdup_n_f32(0.0f);
        for (int64_t d = 0; d < DK; d += 16) {
            v_f32 q[G]; UNR for (int g = 0; g < G; g++) q[g] = svld1_f32(p, Q + g * DK + d);
            UNR for (int j = 0; j < 4; j++) { const v_f32 k = ld16(kr[j] + d); UNR for (int g = 0; g < G; g++) a[g][j] = svmla_f32_x(p, a[g][j], q[g], k); }
        }
        UNR for (int g = 0; g < G; g++) {
            const v_f32 x = svadd_f32_x(p, svuzp1_f32(a[g][0], a[g][1]), svuzp2_f32(a[g][0], a[g][1])), y = svadd_f32_x(p, svuzp1_f32(a[g][2], a[g][3]), svuzp2_f32(a[g][2], a[g][3]));
            h[g][k4] = svadd_f32_x(p, svuzp1_f32(x, y), svuzp2_f32(x, y));
        }
    }
    UNR for (int g = 0; g < G; g++) {
        const v_f32 x = svadd_f32_x(p, svuzp1_f32(h[g][0], h[g][1]), svuzp2_f32(h[g][0], h[g][1])), y = svadd_f32_x(p, svuzp1_f32(h[g][2], h[g][3]), svuzp2_f32(h[g][2], h[g][3]));
        svst1_f32(p, S + 16 * g, svadd_f32_x(p, svuzp1_f32(x, y), svuzp2_f32(x, y)));
    }
}
// O[r] += sum over the keys of P[r][j] * V[j], C vectors of columns
template <int G, int C> static inline void dec_pv(const float * P, const char * vb, size_t nbv, int kn, int64_t DV, float * O) {
    const svbool_t p = svptrue_b32(); v_f32 o[G][C];
    UNR for (int g = 0; g < G; g++) UNR for (int c = 0; c < C; c++) o[g][c] = svld1_f32(p, O + g * DV + 16 * c);
    for (int j = 0; j < kn; j++) {
        const uint16_t * vr = (const uint16_t *) (vb + (size_t) j * nbv); v_f32 w[G]; UNR for (int g = 0; g < G; g++) w[g] = svdup_n_f32(P[16 * g + j]);
        UNR for (int c = 0; c < C; c++) { const v_f32 x = ld16(vr + 16 * c); UNR for (int g = 0; g < G; g++) o[g][c] = svmla_f32_x(p, o[g][c], x, w[g]); }
    }
    UNR for (int g = 0; g < G; g++) UNR for (int c = 0; c < C; c++) svst1_f32(p, O + g * DV + 16 * c, o[g][c]);
}
static inline v_f16 pair16(v_f16 a, v_f16 b) { return svadd_f16_x(svptrue_b16(), svuzp1_f16(a, b), svuzp2_f16(a, b)); }
// the same as dec_qk and dec_pv with fp16 arithmetic (GGML_FA_F16): twice the lanes, no conversion of the cache. An accumulator takes DK / 32 products, or the 16 keys of a block, before it is widened
template <int G> static inline void dec_qk16(const float16_t * Q, const char * kb, size_t nbk, int kn, int64_t DK, float * S) {
    const svbool_t p = svptrue_b16(); v_f16 h[G][4];
    UNR for (int k4 = 0; k4 < 4; k4++) {
        v_f16 a[G][4]; const float16_t * kr[4];
        UNR for (int j = 0; j < 4; j++) kr[j] = (const float16_t *) (kb + (size_t) std::min(4 * k4 + j, kn - 1) * nbk);
        UNR for (int g = 0; g < G; g++) UNR for (int j = 0; j < 4; j++) a[g][j] = svdup_n_f16(0.0f);
        for (int64_t d = 0; d < DK; d += 32) {
            v_f16 q[G]; UNR for (int g = 0; g < G; g++) q[g] = svld1_f16(p, Q + g * DK + d);
            UNR for (int j = 0; j < 4; j++) { const v_f16 k = svld1_f16(p, kr[j] + d); UNR for (int g = 0; g < G; g++) a[g][j] = svmla_f16_x(p, a[g][j], q[g], k); }
        }
        UNR for (int g = 0; g < G; g++) h[g][k4] = pair16(pair16(a[g][0], a[g][1]), pair16(a[g][2], a[g][3]));
    }
    UNR for (int g = 0; g < G; g++) { const v_f16 x = pair16(pair16(h[g][0], h[g][1]), pair16(h[g][2], h[g][3])); svst1_f32(svptrue_b32(), S + 16 * g, svadd_f32_x(svptrue_b32(), even16(x), odd16(x))); }
}
template <int G, int C> static inline void dec_pv16(const float * P, const float * F, const char * vb, size_t nbv, int kn, int64_t DV, float * O) {
    const svbool_t p = svptrue_b16(), p3 = svptrue_b32(); v_f16 o[G][C];
    UNR for (int g = 0; g < G; g++) UNR for (int c = 0; c < C; c++) o[g][c] = svdup_n_f16(0.0f);
    for (int j = 0; j < kn; j++) {
        const float16_t * vr = (const float16_t *) (vb + (size_t) j * nbv); v_f16 w[G]; UNR for (int g = 0; g < G; g++) w[g] = svdup_n_f16((float16_t) P[16 * g + j]);
        UNR for (int c = 0; c < C; c++) { const v_f16 x = svld1_f16(p, vr + 32 * c); UNR for (int g = 0; g < G; g++) o[g][c] = svmla_f16_x(p, o[g][c], x, w[g]); }
    }
    UNR for (int g = 0; g < G; g++) UNR for (int c = 0; c < C; c++) { const v_f32 e = svmul_n_f32_x(p3, even16(o[g][c]), F[g]), d = svmul_n_f32_x(p3, odd16(o[g][c]), F[g]); float * t = O + g * DV + 32 * c;
        svst1_f32(p3, t, svadd_f32_x(p3, svld1_f32(p3, t), svzip1_f32(e, d))); svst1_f32(p3, t + 16, svadd_f32_x(p3, svld1_f32(p3, t + 16), svzip2_f32(e, d))); }
}
template <int G> static void dec_rows(const ggml_tensor * dst, int64_t hk, int64_t j0, int kn, int r0, int HG, const float * Q, float * O, float * M, float * L, const float16_t * Q16 = nullptr, uint64_t * T = nullptr) {
    uint64_t t0 = T ? fa_prof::now() : 0; const auto lap = [&](int i) { if (T) { const uint64_t x = fa_prof::now(); T[i] += x - t0; t0 = x; } };
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * m = dst->src[3], * bi = dst->src[6], * ix = dst->src[7];
    const int64_t DK = k->ne[0], DV = v->ne[0]; (void) q;
    const svbool_t p = svptrue_b32(), pk = svwhilelt_b32_s32(0, kn); alignas(256) float S[16 * G]; float F[G];
    if (Q16) dec_qk16<G>(Q16 + r0 * DK, (const char *) k->data + j0 * k->nb[1] + hk * k->nb[2], k->nb[1], kn, DK, S); else
    dec_qk<G>(Q + r0 * DK, (const char *) k->data + j0 * k->nb[1] + hk * k->nb[2], k->nb[1], kn, DK, S);
    lap(3);
    for (int g = 0; g < G; g++) {
        const int r = r0 + g, t = r / HG; const int64_t h = hk * HG + r % HG; const v_f32 ninf = svdup_n_f32(-INFINITY);
        const v_s32 b = svld1_s32(pk, (const int32_t *) ((const char *) ix->data + t * ix->nb[1]) + j0);
        const v_f32 mk = svcvt_f32_f16_x(p, svreinterpret_f16_u32(svld1uh_u32(pk, (const uint16_t *) ((const char *) m->data + t * m->nb[1]) + j0)));
        const v_f32 bv = svld1_gather_s32index_f32(pk, (const float *) ((const char *) bi->data + t * bi->nb[2] + h * bi->nb[1]), b);
        const v_f32 s = svsel_f32(pk, svadd_f32_x(p, svadd_f32_x(p, svld1_f32(p, S + 16 * g), bv), mk), ninf);
        const float mx = svmaxv_f32(p, s);
        F[g] = 0.0f; if (mx == -INFINITY) { svst1_f32(p, S + 16 * g, svdup_n_f32(0.0f)); continue; }
        if (mx > M[r]) {
            const float f = M[r] == -INFINITY ? 0.0f : expf(M[r] - mx);
            for (int64_t d = 0; d < DV; d += 16) svst1_f32(p, O + r * DV + d, svmul_n_f32_x(p, svld1_f32(p, O + r * DV + d), f));
            L[r] *= f; M[r] = mx;
        }
        const svbool_t live = svcmpgt_n_f32(p, s, -INFINITY); const v_f32 e = svsel_f32(live, ggml_v_expf(p, svsub_n_f32_x(p, svsel_f32(live, s, svdup_n_f32(M[r])), M[r])), svdup_n_f32(0.0f));
        if (Q16) { F[g] = expf(mx - M[r]); const v_f32 e1 = svsel_f32(live, ggml_v_expf(p, svsub_n_f32_x(p, svsel_f32(live, s, svdup_n_f32(mx)), mx)), svdup_n_f32(0.0f)); svst1_f32(p, S + 16 * g, e1); L[r] += F[g] * svaddv_f32(p, e1); continue; }   // fp16 cannot hold weights far below the maximum of all keys: 240k of them count
        svst1_f32(p, S + 16 * g, e); L[r] += svaddv_f32(p, e);
    }
    lap(4);
    const char * vb = (const char *) v->data + j0 * v->nb[1] + hk * v->nb[2]; int64_t d = 0;
    if (Q16) { for (; d + 128 <= DV; d += 128) dec_pv16<G, 4>(S, F, vb + 2 * d, v->nb[1], kn, DV, O + r0 * DV + d); for (; d + 32 <= DV; d += 32) dec_pv16<G, 1>(S, F, vb + 2 * d, v->nb[1], kn, DV, O + r0 * DV + d); }
    for (; d + 128 <= DV; d += 128) dec_pv<G, 8>(S, vb + 2 * d, v->nb[1], kn, DV, O + r0 * DV + d);
    for (; d < DV; d += 16) dec_pv<G, 1>(S, vb + 2 * d, v->nb[1], kn, DV, O + r0 * DV + d);
    lap(5);
}
// up to 32 keys at once in fp16 (GGML_FA_BIAS_32): tiles of 8 keys x G rows, one maximum and one sum per 32 keys, FEXPA; where all 32 keys lie in one distance bin (far keys do) the bias is one value, no gather.
// dpH: of 92 ns per key and head 34 went to the bias / softmax step on 16 keys, 28 to K, 21 to V, with the keys in L1 as well
template <int G> static __attribute__((noinline)) void dec_rows32(const ggml_tensor * dst, int64_t hk, int64_t j0, int kn, int r0, int HG, float * O, float * M, float * L, const float16_t * Q16, uint64_t * T) {
    uint64_t t0 = T ? fa_prof::now() : 0; const auto lap = [&](int i) { if (T) { const uint64_t x = fa_prof::now(); T[i] += x - t0; t0 = x; } };
    const ggml_tensor * k = dst->src[1], * v = dst->src[2], * m = dst->src[3], * bi = dst->src[6], * ix = dst->src[7]; const int64_t DK = k->ne[0], DV = v->ne[0];
    const svbool_t p = svptrue_b32(), ph = svptrue_b16(), pa = svwhilelt_b32_s32(0, kn), pb = svwhilelt_b32_s32(16, kn); const v_f32 ninf = svdup_n_f32(-INFINITY);
    const char * kb = (const char *) k->data + j0 * k->nb[1] + hk * k->nb[2]; const float16_t * q0 = Q16 + r0 * DK; v_f16 h[G][4];
    UNR for (int g = 0; g < G; g++) UNR for (int i = 0; i < 4; i++) h[g][i] = svdup_n_f16(0.0f);
    for (int k8 = 0; k8 * 8 < kn; k8++) {
        v_f16 a[G][8]; const float16_t * kr[8]; UNR for (int j = 0; j < 8; j++) kr[j] = (const float16_t *) (kb + (size_t) std::min(8 * k8 + j, kn - 1) * k->nb[1]);
        UNR for (int g = 0; g < G; g++) UNR for (int j = 0; j < 8; j++) a[g][j] = svdup_n_f16(0.0f);
        for (int64_t d = 0; d < DK; d += 32) { v_f16 q[G]; UNR for (int g = 0; g < G; g++) q[g] = svld1_f16(ph, q0 + g * DK + d); UNR for (int j = 0; j < 8; j++) { const v_f16 x = svld1_f16(ph, kr[j] + d); UNR for (int g = 0; g < G; g++) a[g][j] = svmla_f16_x(ph, a[g][j], q[g], x); } }
        UNR for (int g = 0; g < G; g++) h[g][k8] = pair16(pair16(pair16(a[g][0], a[g][1]), pair16(a[g][2], a[g][3])), pair16(pair16(a[g][4], a[g][5]), pair16(a[g][6], a[g][7])));
    }
    lap(3);
    alignas(256) float16_t P[G][32]; float F[G]; int tl = -1; v_f32 ma = ninf, mb = ninf; v_s32 ba = svdup_n_s32(0), bb = ba; bool one = false;
    for (int g = 0; g < G; g++) {
        const int r = r0 + g, t = r / HG; const float * bt = (const float *) ((const char *) bi->data + t * bi->nb[2] + (hk * HG + r % HG) * bi->nb[1]);
        if (t != tl) { tl = t; const int32_t * b = (const int32_t *) ((const char *) ix->data + t * ix->nb[1]) + j0; const uint16_t * mr = (const uint16_t *) ((const char *) m->data + t * m->nb[1]) + j0;
            ba = svld1_s32(pa, b); bb = svld1_s32(pb, b + 16); one = !svptest_any(pa, svcmpne_n_s32(pa, ba, b[0])) && !svptest_any(pb, svcmpne_n_s32(pb, bb, b[0]));
            ma = svcvt_f32_f16_x(p, svreinterpret_f16_u32(svld1uh_u32(pa, mr))); mb = svcvt_f32_f16_x(p, svreinterpret_f16_u32(svld1uh_u32(pb, mr + 16))); }
        const v_f16 y0 = pair16(h[g][0], h[g][1]), y1 = pair16(h[g][2], h[g][3]); v_f32 s0 = svadd_f32_x(p, svadd_f32_x(p, even16(y0), odd16(y0)), ma), s1 = svadd_f32_x(p, svadd_f32_x(p, even16(y1), odd16(y1)), mb);
        if (one) { const v_f32 x = svdup_n_f32(bt[((const int32_t *) ((const char *) ix->data + t * ix->nb[1]))[j0]]); s0 = svadd_f32_x(p, s0, x); s1 = svadd_f32_x(p, s1, x); }
        else { s0 = svadd_f32_x(p, s0, svld1_gather_s32index_f32(pa, bt, ba)); s1 = svadd_f32_x(p, s1, svld1_gather_s32index_f32(pb, bt, bb)); }
        s0 = svsel_f32(pa, s0, ninf); s1 = svsel_f32(pb, s1, ninf); const float mx = svmaxv_f32(p, svmax_f32_x(p, s0, s1));
        if (mx == -INFINITY) { F[g] = 0.0f; svst1_f16(ph, P[g], svdup_n_f16(0.0f)); continue; }
        if (mx > M[r]) { const float f = M[r] == -INFINITY ? 0.0f : expf(M[r] - mx); for (int64_t d = 0; d < DV; d += 16) svst1_f32(p, O + r * DV + d, svmul_n_f32_x(p, svld1_f32(p, O + r * DV + d), f)); L[r] *= f; M[r] = mx; F[g] = 1.0f; }
        else F[g] = expf(mx - M[r]);
        const v_f16 e = expneg16(svuzp1_f16(svcvt_f16_f32_x(p, svsub_n_f32_x(p, s0, mx)), svcvt_f16_f32_x(p, svsub_n_f32_x(p, s1, mx)))); svst1_f16(ph, P[g], e); L[r] += F[g] * svaddv_f32(p, svadd_f32_x(p, even16(e), odd16(e)));
    }
    lap(4);
    const char * vb = (const char *) v->data + j0 * v->nb[1] + hk * v->nb[2];
    for (int64_t d0 = 0; d0 < DV; d0 += 128) {
        v_f16 o[G][4]; UNR for (int g = 0; g < G; g++) UNR for (int c = 0; c < 4; c++) o[g][c] = svdup_n_f16(0.0f);
        for (int j = 0; j < kn; j++) { const float16_t * vr = (const float16_t *) (vb + (size_t) j * v->nb[1]) + d0; v_f16 w[G]; UNR for (int g = 0; g < G; g++) w[g] = svdup_n_f16(P[g][j]);
            UNR for (int c = 0; c < 4; c++) { const v_f16 x = svld1_f16(ph, vr + 32 * c); UNR for (int g = 0; g < G; g++) o[g][c] = svmla_f16_x(ph, o[g][c], x, w[g]); } }
        UNR for (int g = 0; g < G; g++) UNR for (int c = 0; c < 4; c++) { const v_f32 e = even16(o[g][c]), d = odd16(o[g][c]); float * y = O + (r0 + g) * DV + d0 + 32 * c; svst1_f32(p, y, svmla_n_f32_x(p, svld1_f32(p, y), svzip1_f32(e, d), F[g])); svst1_f32(p, y + 16, svmla_n_f32_x(p, svld1_f32(p, y + 16), svzip2_f32(e, d), F[g])); }
    }
    lap(5);
}
static void compute_pg(const ggml_compute_params * params, ggml_tensor * dst, int64_t lo, int64_t hi) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * sk = dst->src[4];
    const int ith = params->ith, nth = params->nth; const int64_t Hk = k->ne[2], HG = q->ne[2] / Hk, N = q->ne[1], DK = k->ne[0], DV = v->ne[0]; const int R = (int) (HG * N), W = (int) Hk * R;
    char * w = (char *) (((uintptr_t) params->wdata + 255) & ~(uintptr_t) 255); const size_t area = pg_area(dst), oq = align256(4 * (size_t) W * DK);
    float * Q = (float *) (w + ith * area), * O = (float *) (w + ith * area + oq), * M = O + W * DV, * L = M + W; float scale; memcpy(&scale, dst->op_params, 4); const svbool_t p = svptrue_b32();
    const bool f16 = fa_f16(); static const bool l1 = getenv("GGML_FA_BIAS_L1") && atoi(getenv("GGML_FA_BIAS_L1")) != 0; /* s024: 4.23 -> 4.52 ms with it */
    float16_t * Qh16 = f16 && DK % 32 == 0 ? (float16_t *) (w + (ith + 1) * area - align256(2 * (size_t) W * DK)) : nullptr;
    memset(O, 0, sizeof(float) * W * DV);
    for (int x = 0; x < W; x++) {
        const int64_t hk = x / R, r = x % R; const float * qr = (const float *) ((const char *) q->data + (r / HG) * q->nb[1] + (hk * HG + r % HG) * q->nb[2]); M[x] = -INFINITY; L[x] = 0.0f;
        for (int64_t d = 0; d < DK; d += 16) svst1_f32(p, Q + x * DK + d, svmul_n_f32_x(p, svld1_f32(p, qr + d), scale));
    }
    if (Qh16) for (int64_t i = 0; i < W * DK; i++) Qh16[i] = (float16_t) Q[i];
    std::optional<fz16> fz; if (Qh16) fz.emplace();
    const char * kb = (const char *) k->data, * vb = (const char *) v->data; const size_t nk = k->nb[1], nv = v->nb[1]; static const size_t PG = (size_t) sysconf(_SC_PAGESIZE) >= 65536 ? (size_t) sysconf(_SC_PAGESIZE) : 65536;
    static const int ahead = getenv("GGML_FA_BIAS_PF") ? std::min(7, std::max(0, atoi(getenv("GGML_FA_BIAS_PF")))) : 1;
    const int64_t p0 = (int64_t) (((uintptr_t) kb + lo * nk) / PG), p1 = (int64_t) (((uintptr_t) kb + (hi - 1) * nk) / PG) + 1; const int nn = nth % 4 == 0 && nth >= 16 ? 4 : 1, per = nth / nn;
    // the thread's pages: node (page mod 4) of the interleaved cache, there one of its threads after the other
    const auto next = [&](int64_t a) { while (a < p1 && !((int) (a % nn) == ith / per && (int) (a / nn % per) == ith % per)) a++; return a; };
    const auto first = [&](int64_t a) { const uintptr_t x = (uintptr_t) a * PG, b = (uintptr_t) kb; const int64_t j = x <= b ? 0 : (int64_t) ((x - b + nk - 1) / nk); return std::max(lo, std::min(hi, j)); };   // of the rows that begin in page a
    static const bool b32 = !(getenv("GGML_FA_BIAS_32") && atoi(getenv("GGML_FA_BIAS_32")) == 0); const bool big = b32 && Qh16 && DV % 128 == 0; const int BK = big ? 32 : 16;
    int64_t blk[8]; int nb = 0; int64_t pg = next(p0), at = pg < p1 ? first(pg) : hi, end = pg < p1 ? first(pg + 1) : hi;   // the next blocks of up to 16 keys: a small queue, so that memory can be asked for early
    const auto fill = [&](void) { while (nb <= ahead) { while (at >= end) { if (pg >= p1) return; pg = next(pg + 1); if (pg >= p1) return; at = first(pg); end = first(pg + 1); } const int kn = (int) std::min<int64_t>(BK, end - at); blk[nb++] = at * 64 + kn; at += kn; } };
    uint64_t tt[6] = {}, * T = fa_prof::on ? tt : nullptr, nkeys = 0;
    for (fill(); nb; ) {
        const int64_t j = blk[0] / 64; const int kn = (int) (blk[0] % 64); for (int i = 1; i < nb; i++) blk[i - 1] = blk[i]; nb--; fill(); nkeys += kn * Hk;
        for (int64_t hk = 0; hk < Hk; hk++) {
            const uint64_t t1 = T ? fa_prof::now() : 0;
            if (nb >= ahead && ahead) { const int64_t f = blk[ahead - 1] / 64; const int fn = (int) (blk[ahead - 1] % 64); for (int x = 0; x < fn; x++) { for (int64_t o = 0; o < 2 * DK; o += 256) __builtin_prefetch(kb + (f + x) * nk + hk * k->nb[2] + o, 0, 2);
                for (int64_t o = 0; o < 2 * DV; o += 256) __builtin_prefetch(vb + (f + x) * nv + hk * v->nb[2] + o, 0, 2); } }
            if (l1) { const bool last = hk + 1 == Hk; const int64_t f = last ? (nb ? blk[0] / 64 : j) : j, h = last ? 0 : hk + 1;   // the next rows from L2 to L1
                for (int x = 0; x < 16; x++) { for (int64_t o = 0; o < 2 * DK; o += 256) __builtin_prefetch(kb + (f + x) * nk + h * k->nb[2] + o, 0, 3); for (int64_t o = 0; o < 2 * DV; o += 256) __builtin_prefetch(vb + (f + x) * nv + h * v->nb[2] + o, 0, 3); } }
            if (T) T[0] += fa_prof::now() - t1;
            float * Oh = O + hk * R * DV, * Mh = M + hk * R, * Lh = L + hk * R; const float * Qh = Q + hk * R * DK; int r = 0;
            const float16_t * Q16 = Qh16 ? Qh16 + hk * R * DK : nullptr;
            if (big) { for (; r + 3 <= R; r += 3) dec_rows32<3>(dst, hk, j, kn, r, (int) HG, Oh, Mh, Lh, Q16, T); if (R - r == 2) dec_rows32<2>(dst, hk, j, kn, r, (int) HG, Oh, Mh, Lh, Q16, T); else if (R - r == 1) dec_rows32<1>(dst, hk, j, kn, r, (int) HG, Oh, Mh, Lh, Q16, T); continue; }
            for (; r + 3 <= R; r += 3) dec_rows<3>(dst, hk, j, kn, r, (int) HG, Qh, Oh, Mh, Lh, Q16, T);
            if (R - r == 2) dec_rows<2>(dst, hk, j, kn, r, (int) HG, Qh, Oh, Mh, Lh, Q16, T); else if (R - r == 1) dec_rows<1>(dst, hk, j, kn, r, (int) HG, Qh, Oh, Mh, Lh, Q16, T);
        }
    }
    if (T) { for (int i = 0; i < 6; i++) fa_prof::t[i] += tt[i]; fa_prof::keys += nkeys; }
    ggml_barrier(params->threadpool);
    for (int x = ith; x < W; x += nth) {
        const int64_t hk = x / R, r = x % R, h = hk * HG + r % HG; const float z = sk ? ((const float *) sk->data)[h] : -INFINITY; float mx = z; const auto part = [&](int t) { return (const float *) (w + t * area + oq); };
        for (int t = 0; t < nth; t++) mx = std::max(mx, part(t)[W * DV + x]);
        float * out = (float *) ((char *) dst->data + (r / HG) * dst->nb[2] + h * dst->nb[1]), sum = z == -INFINITY ? 0.0f : expf(z - mx), acc[1024]; memset(acc, 0, sizeof(float) * DV);
        for (int t = 0; t < nth; t++) { const float * o = part(t), m = o[W * DV + x]; if (m == -INFINITY) continue; const float f = expf(m - mx); sum += f * o[W * DV + W + x]; for (int64_t d = 0; d < DV; d += 16) svst1_f32(p, acc + d, svmla_n_f32_x(p, svld1_f32(p, acc + d), svld1_f32(p, o + x * DV + d), f)); }
        const float inv = sum > 0 ? 1.0f / sum : 0.0f; for (int64_t d = 0; d < DV; d += 16) svst1_f32(p, out + d, svmul_n_f32_x(p, svld1_f32(p, acc + d), inv));
    }
}
static void compute_dec(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * m = dst->src[3], * sk = dst->src[4];
    const int ith = params->ith, nth = params->nth; const int64_t Hk = k->ne[2], HG = q->ne[2] / Hk, N = q->ne[1], DK = k->ne[0], DV = v->ne[0], NK = k->ne[1], ns = dec_ns(dst, nth); const int R = (int) (HG * N);
    char * w = (char *) (((uintptr_t) params->wdata + 255) & ~(uintptr_t) 255); float * Q = (float *) (w + ith * dec_scratch(dst)); char * parts = w + nth * dec_scratch(dst); const size_t ps = dec_part(dst);
    float scale; memcpy(&scale, dst->op_params, 4); const svbool_t p = svptrue_b32();
    // the keys that some token sees: slices of that range (the rest of the cache, and what left a sliding window, is masked)
    int64_t lo = NK, hi = 0;
    for (int64_t t = 0; t < N; t++) { const uint16_t * mr = (const uint16_t *) ((const char *) m->data + t * m->nb[1]); int64_t a = 0, b = NK; while (a < lo && mr[a] == 0xFC00) a++; while (b > hi && mr[b - 1] == 0xFC00) b--; lo = std::min(lo, a); hi = std::max(hi, b); }
    if (pg_min() > 0 && hi - lo >= pg_min()) { compute_pg(params, dst, lo, hi); return; }
    lo &= ~(int64_t) 15; const int64_t nc = hi > lo ? (hi - lo + 15) / 16 : 0;
    for (int64_t u = ith; u < Hk * ns; u += nth) {
        const int64_t hk = u / ns, sp = u % ns, c0 = nc * sp / ns, c1 = nc * (sp + 1) / ns;
        float * O = (float *) (parts + u * ps), * M = O + R * DV, * L = M + R; memset(O, 0, sizeof(float) * R * DV);
        for (int r = 0; r < R; r++) {
            const float * qr = (const float *) ((const char *) q->data + (r / HG) * q->nb[1] + (hk * HG + r % HG) * q->nb[2]); M[r] = -INFINITY; L[r] = 0.0f;
            for (int64_t d = 0; d < DK; d += 16) svst1_f32(p, Q + r * DK + d, svmul_n_f32_x(p, svld1_f32(p, qr + d), scale));
        }
        for (int64_t c = c0; c < c1; c++) {
            const int64_t j = lo + 16 * c; const int kn = (int) std::min<int64_t>(16, hi - j);
            for (int64_t f = j + 32; f < std::min(hi, j + 48); f++) for (int64_t o = 0; o < 2 * std::max(DK, DV); o += 256) {
                __builtin_prefetch((const char *) k->data + f * k->nb[1] + hk * k->nb[2] + o, 0, 3); __builtin_prefetch((const char *) v->data + f * v->nb[1] + hk * v->nb[2] + o, 0, 3); }
            int r = 0;
            for (; r + 3 <= R; r += 3) dec_rows<3>(dst, hk, j, kn, r, (int) HG, Q, O, M, L);
            if (R - r == 2) dec_rows<2>(dst, hk, j, kn, r, (int) HG, Q, O, M, L); else if (R - r == 1) dec_rows<1>(dst, hk, j, kn, r, (int) HG, Q, O, M, L);
        }
    }
    ggml_barrier(params->threadpool);
    for (int64_t i = ith; i < Hk * R; i += nth) {
        const int64_t hk = i / R, r = i % R, h = hk * HG + r % HG; const float z = sk ? ((const float *) sk->data)[h] : -INFINITY; float mx = z;
        for (int64_t s = 0; s < ns; s++) mx = std::max(mx, ((const float *) (parts + (hk * ns + s) * ps))[R * DV + r]);
        float * out = (float *) ((char *) dst->data + (r / HG) * dst->nb[2] + h * dst->nb[1]), sum = z == -INFINITY ? 0.0f : expf(z - mx); float f[256]; GGML_ASSERT(ns <= 256);
        for (int64_t s = 0; s < ns; s++) { const float * O = (const float *) (parts + (hk * ns + s) * ps); const float M = O[R * DV + r]; f[s] = M == -INFINITY ? 0.0f : expf(M - mx); sum += f[s] * O[R * DV + R + r]; }
        const float inv = sum > 0 ? 1.0f / sum : 0.0f;
        for (int64_t d = 0; d < DV; d += 16) { v_f32 a = svdup_n_f32(0.0f); for (int64_t s = 0; s < ns; s++) a = svmla_n_f32_x(p, a, svld1_f32(p, (const float *) (parts + (hk * ns + s) * ps) + r * DV + d), f[s] * inv); svst1_f32(p, out + d, a); }
    }
}
static void compute(const ggml_compute_params * params, ggml_tensor * dst) {
    if (few(dst)) { compute_dec(params, dst); return; }
    const int64_t Hk = dst->src[1]->ne[2], G = dst->src[0]->ne[2] / Hk, NB = (dst->src[0]->ne[1] + 15) / 16, GB = (G + NVM - 1) / NVM, U = Hk * GB * NB;
    if (params->ith == 0) ggml_threadpool_chunk_set(params->threadpool, 0);
    ggml_barrier(params->threadpool);
    float * w = (float *) (((uintptr_t) params->wdata + 255) & ~(uintptr_t) 255) + params->ith * scratch(dst) / 4;
    for (int64_t u; (u = ggml_threadpool_chunk_add(params->threadpool, 1)) < U; ) {
        const int64_t hk = u / (GB * NB), gb = u / NB % GB, qb = u % NB, h0 = hk * G + gb * NVM;
        switch (std::min<int64_t>(NVM, G - gb * NVM)) { case 1: unit<1>(dst, h0, hk, qb * 16, w); break; case 2: unit<2>(dst, h0, hk, qb * 16, w); break; default: unit<3>(dst, h0, hk, qb * 16, w); }
    }
}
}   // namespace rba

extern "C" bool ggml_fa_sve_eligible(const struct ggml_tensor * dst) {
    fa_cfg c;
    if (fa_enabled() && (mqa::ok(dst) || rba::ok(dst))) return true;
    return fa_enabled() && fa_get_cfg(dst, c);
}

// decode (N < 16) reads K / V in place and only needs the list of visible keys here: per-thread counts, then up to Npad indices.
// It used to reserve the f32 K / V areas of the prefill path without touching them: 658 MiB at 131k cells, 1.3 GiB at 256k (first
// decode step +0.12 / +0.17 s per stage; twice that size and ~0.29 s more when the next graph, 256 cells later, needed slightly more)
static size_t dec_area(const fa_cfg & c, int nth) {
    return align256(sizeof(int64_t) * (size_t) (nth + 1)) + align256(sizeof(int32_t) * (size_t) std::max(c.Npad, c.Nkv));
}

// each thread's list of the keys its unit reads. It used to lie in the second scratch slot (some 12k keys): past ~12k keys per unit it ran into the lane kernel's copies and out of the
// work buffer (s022: Muse, dense attention, passes of 2 - 15 tokens behind 50k - 150k keys: segmentation fault)
static size_t kidx_size(const fa_cfg & c, int nth) { return align256(sizeof(int32_t) * (size_t) (c.Nkv / fa_nsplit(c, std::max(nth, 1)) + KVT)); }

// Passes of a few tokens behind a long cache that every token sees whole (Muse's full layers): each thread reads the pages of the key cache that lie on its own memory node, for all key heads and
// queries, with the lane kernel; the threads' partial results are joined after a barrier. GGML_FA_PG: from that many keys on (default 16384, 0: never). The other way (a slice of the keys per
// thread) reads pages of all nodes
static int64_t fa_pg_min() { static const int64_t v = getenv("GGML_FA_PG") ? atoll(getenv("GGML_FA_PG")) : 16384; return v; }
// passes of 1 - 2 tokens (GGML_FA_PG_N): from 4 on the slices of keys per thread are as fast or faster (a001 dpB)
static int fa_pg_n() { static const int v = getenv("GGML_FA_PG_N") ? std::min(15, atoi(getenv("GGML_FA_PG_N"))) : 2; return v; }
static bool fa_pg_shape(const fa_cfg & c, const ggml_tensor * dst) {
    const ggml_tensor * k = dst->src[1], * m = dst->src[3];
    return fa_pg_min() > 0 && c.N <= fa_pg_n() && c.Nkv >= fa_pg_min() && svcntw() == 16 && (c.G == 16 || c.G == 32 || fa_q8(c.G, c.N, c.DK, c.DV)) && c.DK % 16 == 0 && c.DV % 16 == 0 && m && m->type == GGML_TYPE_F16 && m->ne[2] == 1 &&
           k->nb[1] >= (size_t) (c.DK * 2 * c.Hkv);
}
static size_t fa_pg_part(const fa_cfg & c) { return align256(sizeof(float) * (size_t) RQ * (c.DV + 2)); }   // of a thread and a unit: [DV][R] sum, [R] maximum, [R] weight sum
static size_t fa_pg_list(const fa_cfg & c, int nth) { return align256(sizeof(int32_t) * (size_t) (c.Nkv / std::max(nth, 1) + 3 * (65536 / (c.DK * 2 * c.Hkv) + 1) + 64)); }
static size_t fa_pg_size(const fa_cfg & c, int nth) {
    const size_t units = (size_t) ((c.N + c.QB - 1) / c.QB * c.Hkv); return (size_t) nth * (thread_scratch(c) + fa_pg_list(c, nth) + units * fa_pg_part(c));
}

// Tokens of different users in one pass see different keys. Together every query was multiplied with the keys of all of them and the others' masked away: with two users the attention of each cost twice
// as much. Such queries go one group after the other. GGML_FA_SPLIT: from that many keys on (default 1024, 0: never)
struct fa_part { ggml_tensor d, s[8]; };
static void fa_queries(fa_part & x, const ggml_tensor * dst, int64_t t, int64_t n) {   // queries t .. t + n - 1 of dst
    x.d = *dst; for (int i = 0; i < 8; i++) if (dst->src[i]) { x.s[i] = *dst->src[i]; x.d.src[i] = &x.s[i]; }
    const auto cut = [&](ggml_tensor & y, int d) { y.data = (char *) y.data + t * y.nb[d]; y.ne[d] = n; };
    cut(x.d, 2); cut(x.s[0], 1); cut(x.s[3], 1); if (dst->src[7]) { cut(x.s[7], 1); cut(x.s[6], 2); }
}
static bool fa_split_ok(const ggml_tensor * dst) {
    static const int64_t mn = getenv("GGML_FA_SPLIT") ? atoll(getenv("GGML_FA_SPLIT")) : 1024;
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * m = dst->src[3];
    return mn > 0 && q && k && m && q->ne[1] > 1 && q->ne[1] <= 8 && q->ne[3] == 1 && k->ne[1] >= mn && m->type == GGML_TYPE_F16 && m->nb[0] == 2 && m->ne[1] >= q->ne[1] && m->ne[2] == 1 && m->ne[3] == 1 &&
           !dst->src[5] && (dst->src[6] != nullptr) == (dst->src[7] != nullptr) && dst->ne[2] == q->ne[1];
}
// ---------------------------------------------------------------- prompts whose queries each see a few of many keys (top-k selection), several query heads on a key head: fp16, a query at a time
// s056 (Flash-Next, 512 queries, 2048 visible keys of 60k, 24 heads on 2 key heads): 32 - 41 ms per call. The pair kernel works on the union of the keys of two queries (1.6 x those of one), has 24 of its
// 32 f32 lanes in use, and converts every key and value row to f32 for every pair. Here a unit is one query: its visible keys in chunks of 32, scores as dot products in fp16 (tiles of NH heads x NK keys,
// one accumulator each over DK / 32 products, summed up by pairs), online softmax per head, values in tiles of NH heads x 2 vectors, widened to f32 after every chunk. The cache is read in place.
// GGML_FA_SP16=0: off; GGML_FA_SP16_MIN: from that many cached keys on
namespace fa_sp {
constexpr int KC = 32, MAXG = 12;
static inline v_f16 pr(v_f16 a, v_f16 b) { return svadd_f16_x(svptrue_b16(), svuzp1_f16(a, b), svuzp2_f16(a, b)); }
static bool ok(const fa_cfg & c, const ggml_tensor * dst) {
    static const bool on = fa_f16() && fa_env("GGML_FA_SP16", 1) != 0; static const int64_t mn = fa_env("GGML_FA_SP16_MIN", 1024);
    const ggml_tensor * m = dst->src[3];
    return on && c.N >= 16 && c.Nkv >= mn && m && m->nb[0] == 2 && m->ne[2] == 1 && (m->ne[3] == 1 || m->ne[3] == dst->src[0]->ne[3]) && !dst->src[4] && (c.G == 12 || c.G == 6 || c.G == 3 || c.G == 8 || c.G == 4) &&
           c.DK % 32 == 0 && c.DK <= 512 && c.DV % 64 == 0 && c.DV <= 512 && svcnth() == 32;
}
static size_t wsize(const fa_cfg & c, int nth) { return 256 + (size_t) nth * align256(sizeof(int32_t) * (c.Nkv + 64)); }
// S[h][0 .. NK) = Q[h] . K[j], NH * NK = 24 (one result vector)
template <int NH, int NK> static inline __attribute__((always_inline)) void qk(const float16_t * Q, int64_t qs, const float16_t * const * K, int64_t D, float16_t * S, int64_t ss) {
    const svbool_t p = svptrue_b16(); v_f16 a[32];
    _Pragma("GCC unroll 32") for (int i = 0; i < 32; i++) a[i] = svdup_n_f16(0.0f);
    for (int64_t d = 0; d < D; d += 32) {
        v_f16 k[NK]; _Pragma("GCC unroll 32") for (int j = 0; j < NK; j++) k[j] = svld1_f16(p, K[j] + d);
        _Pragma("GCC unroll 32") for (int h = 0; h < NH; h++) { const v_f16 q = svld1_f16(p, Q + h * qs + d); _Pragma("GCC unroll 32") for (int j = 0; j < NK; j++) a[h * NK + j] = svmla_f16_x(p, a[h * NK + j], q, k[j]); }
    }
    _Pragma("GCC unroll 32") for (int i = 0; i < 12; i++) a[i] = pr(a[2 * i], a[2 * i + 1]);
    _Pragma("GCC unroll 32") for (int i = 0; i < 6; i++) a[i] = pr(a[2 * i], a[2 * i + 1]);
    _Pragma("GCC unroll 32") for (int i = 0; i < 3; i++) a[i] = pr(a[2 * i], a[2 * i + 1]);
    const v_f16 z = svdup_n_f16(0.0f); const v_f16 r = pr(pr(a[0], a[1]), pr(a[2], z));
    alignas(64) float16_t o[32]; svst1_f16(p, o, r);
    for (int h = 0; h < NH; h++) memcpy(S + h * ss, o + h * NK, NK * sizeof(float16_t));
}
// O (split into even and odd elements, f32) += P^T V for n keys and the columns [c, c + 64)
template <int NH> static inline __attribute__((always_inline)) void pv(const float16_t * P, int64_t ps, const float16_t * const * V, int n, int64_t c, float * O, int64_t os) {
    const svbool_t p = svptrue_b16(), p32 = svptrue_b32(); v_f16 a[NH][2];
    _Pragma("GCC unroll 32") for (int h = 0; h < NH; h++) { a[h][0] = svdup_n_f16(0.0f); a[h][1] = svdup_n_f16(0.0f); }
    for (int j = 0; j < n; j++) {
        const v_f16 v0 = svld1_f16(p, V[j] + c), v1 = svld1_f16(p, V[j] + c + 32);
        _Pragma("GCC unroll 32") for (int h = 0; h < NH; h++) { const v_f16 w = svdup_n_f16(P[h * ps + j]); a[h][0] = svmla_f16_x(p, a[h][0], v0, w); a[h][1] = svmla_f16_x(p, a[h][1], v1, w); }
    }
    _Pragma("GCC unroll 32") for (int h = 0; h < NH; h++) _Pragma("GCC unroll 32") for (int x = 0; x < 2; x++) {
        float * o = O + h * os + c + 32 * x; svst1_f32(p32, o, svadd_f32_x(p32, svld1_f32(p32, o), even16(a[h][x]))); svst1_f32(p32, o + 16, svadd_f32_x(p32, svld1_f32(p32, o + 16), odd16(a[h][x])));
    }
}
template <int G> static void unit(const ggml_tensor * dst, const fa_cfg & c, int64_t iq, int32_t * L) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3]; const int64_t DK = c.DK, DV = c.DV, Nkv = c.Nkv;
    const svbool_t p = svptrue_b16(), p32 = svptrue_b32(); const uint16_t * mr = (const uint16_t *) ((const char *) mask->data + iq * mask->nb[1]);
    #define SPT(i) do { if (fa_prof::on) { const uint64_t n_ = fa_prof::now(); tk[i] += n_ - t_; t_ = n_; } } while (0)
    uint64_t tk[6] = {}, t_ = fa_prof::on ? fa_prof::now() : 0;   // GGML_FA_PROF: list, heads and prefetch, K x Q, softmax, P x V, output
    int64_t nk = 0; bool vals = false;
    for (int64_t j0 = 0; j0 < Nkv; j0 += 32) {
        const svbool_t pj = svwhilelt_b16(j0, Nkv); const svuint16_t m = svld1_u16(pj, mr + j0); const svbool_t live = svcmpne_n_u16(pj, m, 0xFC00);
        if (!svptest_any(pj, live)) continue;
        vals = vals || svptest_any(live, svcmpne_n_u16(live, svlsl_n_u16_x(live, m, 1), 0));
        const svbool_t lo = svunpklo_b(live), hi = svunpkhi_b(live);
        svst1_s32(p32, L + nk, svcompact_s32(lo, svindex_s32((int32_t) j0, 1))); nk += (int64_t) svcntp_b32(p32, lo);
        svst1_s32(p32, L + nk, svcompact_s32(hi, svindex_s32((int32_t) j0 + 16, 1))); nk += (int64_t) svcntp_b32(p32, hi);
    }
    SPT(0);
    alignas(256) float16_t Q[MAXG][512], S[MAXG][KC]; alignas(256) float O[MAXG][512 + 64]; constexpr int NH = G == 12 || G == 6 ? 6 : G == 3 ? 3 : 4, NK = 24 / NH;
    for (int64_t kvh = 0; kvh < c.Hkv; kvh++) {
        for (int h = 0; h < G; h++) { const float * qr = (const float *) ((const char *) q->data + iq * q->nb[1] + (kvh * G + h) * q->nb[2]);
            for (int64_t d = 0; d < DK; d += 16) svst1h_u32(p32, (uint16_t *) (Q[h] + d), svreinterpret_u32_f16(svcvt_f16_f32_x(p32, svmul_n_f32_x(p32, svld1_f32(p32, qr + d), c.scale)))); }
        memset(O, 0, sizeof(O)); float M[G], W[G]; for (int h = 0; h < G; h++) { M[h] = -INFINITY; W[h] = 0.0f; }
        const char * kb = (const char *) k->data + kvh * k->nb[2], * vb = (const char *) v->data + kvh * v->nb[2];
        for (int64_t t0 = 0; t0 < nk; t0 += KC) {
            const int n = (int) std::min<int64_t>(KC, nk - t0); const float16_t * K[KC + 8], * V[KC];
            for (int j = 0; j < n; j++) { K[j] = (const float16_t *) (kb + (size_t) L[t0 + j] * k->nb[1]); V[j] = (const float16_t *) (vb + (size_t) L[t0 + j] * v->nb[1]); }
            for (int j = n; j < KC + 8; j++) K[j] = K[n - 1];
            for (int64_t j = t0 + 3 * KC, e = std::min<int64_t>(nk, j + KC); j < e; j++) for (int64_t o = 0; o < std::max(DK, DV) * 2; o += 256) {   // (rows of 512 B, rarely more than four next to each other: no stream for the hardware)
                if (o < DK * 2) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(kb + (size_t) L[j] * k->nb[1] + o)); if (o < DV * 2) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(vb + (size_t) L[j] * v->nb[1] + o)); }
            SPT(1);
            for (int j = 0; j < n; j += NK) {
                if (j + NK < n) for (int i = 0; i < NK; i++) for (int64_t o = 0; o < DK * 2; o += 256) __builtin_prefetch((const char *) K[std::min(j + NK + i, n - 1)] + o, 0, 3);
                alignas(64) float16_t T[MAXG][8]; for (int h = 0; h < G; h += NH) qk<NH, NK>(Q[h], 512, K + j, DK, T[h], 8);
                for (int h = 0; h < G; h++) memcpy(S[h] + j, T[h], std::min(NK, KC - j) * sizeof(float16_t));
            }
            SPT(2);
            const svbool_t pn = svwhilelt_b16(0, n);
            if (vals) for (int h = 0; h < G; h++) for (int j = 0; j < n; j++) { const uint16_t b = mr[L[t0 + j]]; float16_t f; memcpy(&f, &b, 2); S[h][j] += f; }
            for (int h = 0; h < G; h++) {
                const v_f16 sv = svld1_f16(p, S[h]); const float tm = (float) svmaxv_f16(pn, sv);
                if (tm > M[h]) { const float f = M[h] == -INFINITY ? 0.0f : expf(M[h] - tm); M[h] = tm; W[h] *= f; if (t0) for (int64_t d = 0; d < DV; d += 16) svst1_f32(p32, O[h] + d, svmul_n_f32_x(p32, svld1_f32(p32, O[h] + d), f)); }
                const v_f16 e = svsel_f16(pn, expneg16(svsub_n_f16_x(p, sv, (float16_t) M[h])), svdup_n_f16(0.0f)); svst1_f16(p, S[h], e); W[h] += svaddv_f32(p32, svadd_f32_x(p32, even16(e), odd16(e)));
            }
            SPT(3);
            for (int64_t cc = 0; cc < DV; cc += 64) pv<G>(S[0], KC, V, n, cc, O[0], 512 + 64);
            SPT(4);
        }
        for (int h = 0; h < G; h++) {
            float * o = (float *) ((char *) dst->data + (iq * c.H + kvh * G + h) * dst->nb[1]); const float f = W[h] == 0.0f ? 0.0f : 1.0f / W[h];
            for (int64_t d = 0; d < DV; d += 32) { const v_f32 a = svmul_n_f32_x(p32, svld1_f32(p32, O[h] + d), f), b = svmul_n_f32_x(p32, svld1_f32(p32, O[h] + d + 16), f); svst1_f32(p32, o + d, svzip1_f32(a, b)); svst1_f32(p32, o + d + 16, svzip2_f32(a, b)); }
        }
        SPT(5);
    }
    #undef SPT
    if (fa_prof::on) { for (int i = 0; i < 6; i++) fa_prof::t[i] += tk[i]; fa_prof::keys += nk * c.H; }
}
static void compute(const fa_cfg & c, const ggml_compute_params * params, ggml_tensor * dst) {
    static std::atomic<int64_t> next{0}; const int ith = params->ith;
    int32_t * L = (int32_t *) ((((uintptr_t) params->wdata + 255) & ~(uintptr_t) 255) + (size_t) ith * align256(sizeof(int32_t) * (c.Nkv + 64)));
    if (ith == 0) next.store(0, std::memory_order_relaxed);
    ggml_barrier(params->threadpool);
    const fz16 fz;   // weights times values are often below the smallest normal half: without this 28 - 39 ms per call (a040)
    for (int64_t i = next.fetch_add(1, std::memory_order_relaxed); i < c.N; i = next.fetch_add(1, std::memory_order_relaxed)) {
        const int64_t iq = c.N - 1 - i;
        switch (c.G) { case 12: unit<12>(dst, c, iq, L); break; case 8: unit<8>(dst, c, iq, L); break; case 6: unit<6>(dst, c, iq, L); break; case 4: unit<4>(dst, c, iq, L); break; default: unit<3>(dst, c, iq, L); break; }
    }
}
}  // namespace fa_sp
static size_t fa_wsize_one(const struct ggml_tensor * dst, int n_threads);
constexpr size_t FA_CNT = 16;   // int64 per thread: visible keys of each query, then those that query i shares with query i + 1
extern "C" size_t ggml_fa_sve_wsize(const struct ggml_tensor * dst, int n_threads) {
    size_t n = fa_wsize_one(dst, n_threads); if (!n || !fa_split_ok(dst)) return n;
    for (int64_t g = 1; g < dst->src[0]->ne[1]; g++) { fa_part x; fa_queries(x, dst, 0, g); if (ggml_fa_sve_eligible(&x.d)) n = std::max(n, fa_wsize_one(&x.d, n_threads)); }
    return align256(n) + 256 + (size_t) n_threads * FA_CNT * sizeof(int64_t);
}
static size_t fa_wsize_one(const struct ggml_tensor * dst, int n_threads) {
    fa_cfg c;
    if (fa_enabled() && mqa::ok(dst)) return mqa::wsize(dst, n_threads);
    if (fa_enabled() && rba::ok(dst)) return rba::wsize(dst, n_threads);
    if (!fa_enabled() || !fa_get_cfg(dst, c)) return 0;
    if (c.N < 16) return 256 + std::max(dec_area(c, n_threads) + (size_t) n_threads * (thread_scratch(c) + kidx_size(c, n_threads)) + align256(part_size(c, n_threads)), fa_pg_shape(c, dst) ? fa_pg_size(c, n_threads) : 0);
    if (fa_sp::ok(c, dst)) return fa_sp::wsize(c, n_threads);
    if (fa_psparse(c, dst)) return 256 + (size_t) n_threads * (thread_scratch(c) + align256(sizeof(int32_t) * c.Npad));
    return 256 + k_area(c) + align256(sizeof(float) * c.Hkv * c.Npad * c.VS) +
           (size_t) n_threads * thread_scratch(c) + align256(part_size(c, n_threads));
}

static void fa_compute_one(const struct ggml_compute_params * params, struct ggml_tensor * dst);
static void fa_compute_whole(const struct ggml_compute_params * params, struct ggml_tensor * dst);
// Only the part of a shared cache in which the query's user has cells: the cache's mask says it in its op_params (set_input_attn_mask of llama-kv-cache.cpp). With 4 windows of 249k in one cache every
// thread looked for that part in up to 1M mask entries, in every layer
static bool fa_range(const ggml_tensor * dst, int64_t t, int64_t n, int64_t & lo, int64_t & hi) {   // of queries t .. t + n - 1
    const ggml_tensor * m = dst->src[3], * k = dst->src[1], * q = dst->src[0], * ix = dst->src[7];
    if (!m || m->op_params[0] != 0x4b565247 || m->op_params[1] != q->ne[1] || q->ne[3] != 1 || m->ne[2] != 1 || m->ne[0] != k->ne[1] || k->ne[1] < 1024 || dst->src[5] || (dst->src[6] && !ix) || (ix && ix->ne[0] != k->ne[1])) return false;
    lo = k->ne[1]; hi = 0; for (int64_t i = t; i < t + n; i++) { const uint32_t r = (uint32_t) m->op_params[2 + i]; lo = std::min<int64_t>(lo, (int64_t) (r >> 16) * 256); hi = std::max<int64_t>(hi, (int64_t) (r & 0xFFFF) * 256); }
    hi = std::min<int64_t>(hi, k->ne[1]); return lo < hi;
}
static void fa_compute_range(const struct ggml_compute_params * params, struct ggml_tensor * dst, size_t room, int64_t lo, int64_t hi) {
    if (lo == 0 && hi == dst->src[1]->ne[1]) { fa_compute_whole(params, dst); return; }
    fa_part x; fa_queries(x, dst, 0, dst->src[0]->ne[1]); x.d.src[5] = nullptr;
    for (int i : { 1, 2 }) { x.s[i].data = (char *) x.s[i].data + lo * x.s[i].nb[1]; x.s[i].ne[1] = hi - lo; }
    for (int i : { 3, 7 }) if (dst->src[i]) { x.s[i].data = (char *) x.s[i].data + lo * x.s[i].nb[0]; x.s[i].ne[0] = hi - lo; }
    if (ggml_fa_sve_eligible(&x.d) && fa_wsize_one(&x.d, params->nth) <= room) fa_compute_whole(params, &x.d); else fa_compute_whole(params, dst);
}
extern "C" void ggml_fa_sve_compute(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    int64_t lo = 0, hi = 0; const bool rg = fa_range(dst, 0, dst->src[0]->ne[1], lo, hi);
    if (!fa_split_ok(dst)) { if (rg) fa_compute_range(params, dst, ggml_fa_sve_wsize(dst, params->nth), lo, hi); else fa_compute_whole(params, dst); return; }
    const size_t room = ggml_fa_sve_wsize(dst, params->nth) - 256 - (size_t) params->nth * FA_CNT * sizeof(int64_t);
    if (rg) {   // users with parts of their own: nothing to count
        const int N = (int) dst->src[0]->ne[1]; bool apart = true; int64_t a[2], b[2];
        for (int t = 0; t + 1 < N && apart; t++) apart = fa_range(dst, t, 1, a[0], b[0]) && fa_range(dst, t + 1, 1, a[1], b[1]) && (b[0] <= a[1] || b[1] <= a[0]);
        if (apart) {
            for (int t = 0; t < N; t++) { fa_part x; fa_queries(x, dst, t, 1); fa_range(dst, t, 1, lo, hi); x.s[3].op_params[0] = 0; if (!ggml_fa_sve_eligible(&x.d)) { apart = false; GGML_ASSERT(t == 0); break; }
                fa_compute_range(params, &x.d, room, lo, hi); if (t + 1 < N) ggml_barrier(params->threadpool); }
            if (apart) return;
        }
    }
    const ggml_tensor * m = dst->src[3]; const int N = (int) dst->src[0]->ne[1], ith = params->ith, nth = params->nth; const int64_t L0 = rg ? lo : 0, NK = (rg ? hi : dst->src[1]->ne[1]) - L0, a = L0 + NK * ith / nth, b = L0 + NK * (ith + 1) / nth;
    int64_t * cnt = (int64_t *) (((uintptr_t) params->wdata + ggml_fa_sve_wsize(dst, nth) - (size_t) nth * FA_CNT * sizeof(int64_t)) & ~(uintptr_t) 255), * me = cnt + ith * FA_CNT;
    for (int t = 0; t < N; t++) {
        const uint16_t * x = (const uint16_t *) ((const char *) m->data + t * m->nb[1]), * y = t + 1 < N ? (const uint16_t *) ((const char *) m->data + (t + 1) * m->nb[1]) : nullptr; int64_t v = 0, w = 0;
        for (int64_t j = a; j < b; j += svcnth()) {
            const svbool_t p = svwhilelt_b16_s64(j, b), px = svcmpne_n_u16(p, svld1_u16(p, x + j), 0xFC00); v += svcntp_b16(p, px);
            if (y) w += svcntp_b16(p, svcmpne_n_u16(px, svld1_u16(p, y + j), 0xFC00));
        }
        me[t] = v; me[8 + t] = w;
    }
    ggml_barrier(params->threadpool);
    int64_t s[FA_CNT] = {}; for (int i = 0; i < nth; i++) for (size_t j = 0; j < FA_CNT; j++) s[j] += cnt[i * FA_CNT + j];
    for (int t0 = 0; t0 < N; ) {
        int t1 = t0 + 1; while (t1 < N && 2 * s[8 + t1 - 1] >= std::min(s[t1 - 1], s[t1])) t1++;
        if (t0 == 0 && t1 == N) { if (rg) fa_compute_range(params, dst, room, lo, hi); else fa_compute_whole(params, dst); return; }
        fa_part x; fa_queries(x, dst, t0, t1 - t0); if (!ggml_fa_sve_eligible(&x.d)) { GGML_ASSERT(t0 == 0); fa_compute_whole(params, dst); return; }
        if (rg && fa_range(dst, t0, t1 - t0, lo, hi)) fa_compute_range(params, &x.d, room, lo, hi); else fa_compute_whole(params, &x.d);
        t0 = t1; if (t0 < N) ggml_barrier(params->threadpool);
    }
}
static void fa_compute_whole(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (mqa::ok(dst)) { mqa::compute(params, dst); return; }
    if (rba::ok(dst)) { rba::compute(params, dst); return; }
    const ggml_tensor * q = dst->src[0];
    if (q->ne[3] == 1) { fa_compute_one(params, dst); return; }
    // one stream at a time on shallow copies (data offset by the stream's stride, ne[3] = 1); the workspace is reused, so all
    // threads finish a stream before the next starts
    for (int64_t is = 0; is < q->ne[3]; is++) {
        ggml_tensor ds = *dst, qs = *dst->src[0], ks = *dst->src[1], vs = *dst->src[2], ms;
        qs.data = (char *) qs.data + is * qs.nb[3]; qs.ne[3] = 1;
        ks.data = (char *) ks.data + is * ks.nb[3]; ks.ne[3] = 1;
        vs.data = (char *) vs.data + is * vs.nb[3]; vs.ne[3] = 1;
        ds.data = (char *) ds.data + is * ds.nb[3]; ds.ne[3] = 1;
        ds.src[0] = &qs; ds.src[1] = &ks; ds.src[2] = &vs;
        if (dst->src[3]) {
            ms = *dst->src[3];
            if (ms.ne[3] > 1) { ms.data = (char *) ms.data + is * ms.nb[3]; ms.ne[3] = 1; }
            ds.src[3] = &ms;
        }
        fa_compute_one(params, &ds);
        ggml_barrier(params->threadpool);
    }
}


// Decode attention over a list of keys, all 16 * NV query rows of a unit as vector lanes (GGML_FA_DEC3, default 1). Chunks of 32 / NV keys: K and V rows f16 -> f32
// into L1 while the rows PFK keys ahead are requested into L2, scores as K (broadcast) x Q^T, softmax per lane, O^T += V (broadcast) x P. Against the 16-key tiles
// (dec2): no horizontal sums, no scatter, and memory is asked for early (q176: 219 us per call at 8448 keys, 32 heads on 2 key heads, 128 wide; its FMAs are ~22 us).
// QT [DK][16 NV] scaled; OT [DV][16 NV], M, L [16 NV]: running result, not normalized
template <int NV>
static __attribute__((noinline)) void fa_dec3(const int32_t * kidx, int64_t nk, const char * kb, size_t nbk, const char * vb, size_t nbv, int64_t DK, int64_t DV,
                                              const uint16_t * const * mv, const float * QT, float * OT, float * M, float * L, float * KB, float * VB, float * ST, int64_t pfk) {
    const svbool_t p = svptrue_b32();
    constexpr int R = 16 * NV, JT = 32 / NV, JB = 16 / NV;
    const v_f32 ninf = svdup_n_f32(-INFINITY);
    for (int i = 0; i < NV; i++) { svst1_f32(p, M + 16 * i, ninf); svst1_f32(p, L + 16 * i, svdup_n_f32(0.0f)); }
    memset(OT, 0, sizeof(float) * (size_t) DV * R);
    const auto ask = [&](int64_t j) {
        const char * kr = kb + (size_t) kidx[j] * nbk, * vr = vb + (size_t) kidx[j] * nbv;
        for (int64_t o = 0; o < DK * 2; o += 256) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(kr + o));
        for (int64_t o = 0; o < DV * 2; o += 256) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(vr + o));
    };
    for (int64_t j = 0; j < std::min(nk, pfk); j++) ask(j);
    for (int64_t a = 0; a < nk; a += JT) {
        const int n = (int) std::min<int64_t>(JT, nk - a);
        for (int64_t j = a + pfk; j < std::min<int64_t>(nk, a + pfk + JT); j++) ask(j);
        for (int j = 0; j < n; j++) {
            const uint16_t * kr = (const uint16_t *) (kb + (size_t) kidx[a + j] * nbk), * vr = (const uint16_t *) (vb + (size_t) kidx[a + j] * nbv);
            for (int64_t d = 0; d < DK; d += 16) svst1_f32(p, KB + j * DK + d, svcvt_f32_f16_x(p, svreinterpret_f16_u32(svld1uh_u32(p, kr + d))));
            for (int64_t d = 0; d < DV; d += 16) svst1_f32(p, VB + j * DV + d, svcvt_f32_f16_x(p, svreinterpret_f16_u32(svld1uh_u32(p, vr + d))));
        }
        for (int j = n; j < (n + JB - 1) / JB * JB; j++) memset(KB + j * DK, 0, sizeof(float) * (size_t) DK);
        for (int j0 = 0; j0 < n; j0 += JB) {
            const float * k0 = KB + j0 * DK;
            v_f32 c[JB][NV];
            UNR for (int j = 0; j < JB; j++) UNR for (int i = 0; i < NV; i++) c[j][i] = svdup_n_f32(0.0f);
            for (int64_t d = 0; d < DK; d++) {
                v_f32 q[NV]; UNR for (int i = 0; i < NV; i++) q[i] = svld1_f32(p, QT + d * R + 16 * i);
                UNR for (int j = 0; j < JB; j++) { const v_f32 b = svdup_n_f32(k0[j * DK + d]); UNR for (int i = 0; i < NV; i++) c[j][i] = svmla_f32_x(p, c[j][i], q[i], b); }
            }
            UNR for (int j = 0; j < JB; j++) UNR for (int i = 0; i < NV; i++) svst1_f32(p, ST + (j0 + j) * R + 16 * i, c[j][i]);
        }
        // mask: one row per vector of queries; 0 for every visible key as a rule
        for (int i = 0; i < NV; i++) if (mv[i]) for (int j = 0; j < n; j++) {
            const uint16_t h = mv[i][kidx[a + j]];
            if (h & 0x7FFF) svst1_f32(p, ST + j * R + 16 * i, h == 0xFC00 ? ninf : (v_f32) svadd_n_f32_x(p, svld1_f32(p, ST + j * R + 16 * i), ggml_fp16_to_fp32(h)));
        }
        for (int i = 0; i < NV; i++) {
            const v_f32 m0 = svld1_f32(p, M + 16 * i); v_f32 mx = m0;
            for (int j = 0; j < n; j++) mx = svmax_f32_x(p, mx, svld1_f32(p, ST + j * R + 16 * i));
            const svbool_t some = svcmpgt_f32(p, mx, ninf), had = svcmpgt_f32(p, m0, ninf);
            const v_f32 ref = svsel_f32(some, mx, svdup_n_f32(0.0f));
            v_f32 l = svld1_f32(p, L + 16 * i);
            if (svptest_any(p, svcmpgt_f32(p, mx, m0))) {   // a new maximum: what is summed so far shrinks
                const v_f32 f = svsel_f32(had, ggml_v_expf(p, svsub_f32_x(p, svsel_f32(had, m0, ref), ref)), svdup_n_f32(0.0f));
                l = svmul_f32_x(p, l, f);
                for (int64_t d = 0; d < DV; d++) svst1_f32(p, OT + d * R + 16 * i, svmul_f32_x(p, svld1_f32(p, OT + d * R + 16 * i), f));
            }
            for (int j = 0; j < n; j++) {
                const v_f32 x = svld1_f32(p, ST + j * R + 16 * i);
                const svbool_t live = svcmpgt_f32(p, x, ninf);
                const v_f32 e = svsel_f32(live, ggml_v_expf(p, svsub_f32_x(p, svsel_f32(live, x, ref), ref)), svdup_n_f32(0.0f));
                svst1_f32(p, ST + j * R + 16 * i, e); l = svadd_f32_x(p, l, e);
            }
            svst1_f32(p, M + 16 * i, mx); svst1_f32(p, L + 16 * i, l);
        }
        for (int64_t d0 = 0; d0 < DV; d0 += JB) {
            v_f32 c[JB][NV];
            UNR for (int d = 0; d < JB; d++) UNR for (int i = 0; i < NV; i++) c[d][i] = svld1_f32(p, OT + (d0 + d) * R + 16 * i);
            for (int j = 0; j < n; j++) {
                v_f32 q[NV]; UNR for (int i = 0; i < NV; i++) q[i] = svld1_f32(p, ST + j * R + 16 * i);
                const float * v0 = VB + j * DV + d0;
                UNR for (int d = 0; d < JB; d++) { const v_f32 b = svdup_n_f32(v0[d]); UNR for (int i = 0; i < NV; i++) c[d][i] = svmla_f32_x(p, c[d][i], q[i], b); }
            }
            UNR for (int d = 0; d < JB; d++) UNR for (int i = 0; i < NV; i++) svst1_f32(p, OT + (d0 + d) * R + 16 * i, c[d][i]);
        }
    }
}



// fa_dec3 with fp16 arithmetic (GGML_FA_F16): 32 lanes = 16 queries x 2 keys. Two keys' rows are zipped, so that a 32-bit broadcast holds both keys' element d; Q^T has every query twice. No widening of the cache.
// Partial scores are widened every 32 elements; weights are relative to the maximum of their own 32 keys and the chunk's sum is widened with that factor, so that the many keys far below the maximum still count
template <int NV>
static __attribute__((noinline)) void fa_dec3h(const int32_t * kidx, int64_t nk, const char * kb, size_t nbk, const char * vb, size_t nbv, int64_t DK, int64_t DV,
                                               const uint16_t * const * mv, const float * QT, float * OT, float * M, float * L, float * KB, float * VB, float * ST, float16_t * Q16, int64_t pfk) {
    const svbool_t p = svptrue_b32(), ph = svptrue_b16(); constexpr int R = 16 * NV, JT = 32; const v_f32 ninf = svdup_n_f32(-INFINITY), zero = svdup_n_f32(0.0f); const fz16 fz;
    float16_t * ZK = (float16_t *) KB, * ZV = (float16_t *) VB; alignas(256) float16_t P16[16 * 32]; alignas(256) float E[32 * 16];
    for (int i = 0; i < NV; i++) { svst1_f32(p, M + 16 * i, ninf); svst1_f32(p, L + 16 * i, zero); }
    memset(OT, 0, sizeof(float) * (size_t) DV * R);
    for (int i = 0; i < NV; i++) for (int64_t d = 0; d < DK; d++) { const svuint32_t h = svreinterpret_u32_f16(svcvt_f16_f32_x(p, svld1_f32(p, QT + d * R + 16 * i))); svst1_f16(ph, Q16 + (i * DK + d) * 32, svreinterpret_f16_u32(svorr_u32_x(p, h, svlsl_n_u32_x(p, h, 16)))); }
    const auto ask = [&](int64_t j) {
        const char * kr = kb + (size_t) kidx[j] * nbk, * vr = vb + (size_t) kidx[j] * nbv;
        for (int64_t o = 0; o < DK * 2; o += 256) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(kr + o));
        for (int64_t o = 0; o < DV * 2; o += 256) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(vr + o));
    };
    const auto zip = [&](const char * base, size_t nbr, int64_t D, int64_t a, int n, float16_t * Z) {
        for (int x = 0; x < 16; x++) {
            const float16_t * r0 = (const float16_t *) (base + (size_t) kidx[a + std::min(2 * x, n - 1)] * nbr), * r1 = (const float16_t *) (base + (size_t) kidx[a + std::min(2 * x + 1, n - 1)] * nbr);
            for (int64_t d = 0; d < D; d += 32) { const v_f16 u = svld1_f16(ph, r0 + d), w = svld1_f16(ph, r1 + d); svst1_f16(ph, Z + (size_t) x * 2 * D + 2 * d, svzip1_f16(u, w)); svst1_f16(ph, Z + (size_t) x * 2 * D + 2 * d + 32, svzip2_f16(u, w)); }
        }
    };
    const auto two = [](const float16_t * z) { return (v_f16) svreinterpret_f16_f32(svdup_n_f32(*(const float *) z)); };
    static const int l1 = fa_env("GGML_FA_DEC3_L1", 0), wd = fa_env("GGML_FA_DEC3_W", 32) >= 64 && DK % 64 == 0 ? 64 : 32; static const bool xa = fa_env("GGML_FA_DEC3_EXPA", 1) != 0;
    uint64_t T[6] = {}, t0 = 0; const bool pr = fa_prof::on; const auto lap = [&](int i) { if (pr) { const uint64_t x = fa_prof::now(); T[i] += x - t0; t0 = x; } };
    for (int64_t j = 0; j < std::min(nk, pfk); j++) ask(j);
    for (int64_t a = 0; a < nk; a += JT) {
        const int n = (int) std::min<int64_t>(JT, nk - a);
        if (pr) t0 = fa_prof::now();
        for (int64_t j = a + pfk; j < std::min<int64_t>(nk, a + pfk + JT); j++) ask(j);
        lap(0); zip(kb, nbk, DK, a, n, ZK); lap(1); zip(vb, nbv, DV, a, n, ZV);
        if (l1) for (int64_t j = a + JT; j < std::min<int64_t>(nk, a + 2 * JT); j++) { const char * kr = kb + (size_t) kidx[j] * nbk, * vr = vb + (size_t) kidx[j] * nbv; for (int64_t o = 0; o < DK * 2; o += 256) __asm__ volatile("prfm pldl1keep, [%0]" :: "r"(kr + o)); if (l1 > 1) for (int64_t o = 0; o < DV * 2; o += 256) __asm__ volatile("prfm pldl1keep, [%0]" :: "r"(vr + o)); }
        lap(2);
        for (int i = 0; i < NV; i++) {
            for (int64_t d0 = 0; d0 < DK; d0 += wd) {
                v_f16 c[16]; UNR for (int x = 0; x < 16; x++) c[x] = svdup_n_f16(0.0f);
                const float16_t * z = ZK + 2 * d0, * q = Q16 + (i * DK + d0) * 32;
                for (int d = 0; d < wd; d++) { const v_f16 qd = svld1_f16(ph, q + 32 * d); UNR for (int x = 0; x < 16; x++) c[x] = svmla_f16_x(ph, c[x], qd, two(z + (size_t) x * 2 * DK + 2 * d)); }
                UNR for (int x = 0; x < 16; x++) {
                    v_f32 u = even16(c[x]), w = odd16(c[x]);
                    if (d0) { u = svadd_f32_x(p, u, svld1_f32(p, E + 32 * x)); w = svadd_f32_x(p, w, svld1_f32(p, E + 32 * x + 16)); }
                    svst1_f32(p, E + 32 * x, u); svst1_f32(p, E + 32 * x + 16, w);
                }
            }
            lap(3);
            if (mv[i]) for (int j = 0; j < n; j++) { const uint16_t h = mv[i][kidx[a + j]]; if (h & 0x7FFF) svst1_f32(p, E + 16 * j, h == 0xFC00 ? ninf : (v_f32) svadd_n_f32_x(p, svld1_f32(p, E + 16 * j), ggml_fp16_to_fp32(h))); }
            for (int j = n; j < 32; j++) svst1_f32(p, E + 16 * j, ninf);
            const v_f32 m0 = svld1_f32(p, M + 16 * i); v_f32 cm = svld1_f32(p, E); for (int j = 1; j < n; j++) cm = svmax_f32_x(p, cm, svld1_f32(p, E + 16 * j));
            const v_f32 mx = svmax_f32_x(p, cm, m0); const svbool_t here = svcmpgt_f32(p, cm, ninf), had = svcmpgt_f32(p, m0, ninf);
            const v_f32 ref = svsel_f32(svcmpgt_f32(p, mx, ninf), mx, zero), top = svsel_f32(here, cm, zero);
            v_f32 l = svld1_f32(p, L + 16 * i);
            if (svptest_any(p, svcmpgt_f32(p, mx, m0))) {
                const v_f32 f = svsel_f32(had, ggml_v_expf(p, svsub_f32_x(p, svsel_f32(had, m0, ref), ref)), zero); l = svmul_f32_x(p, l, f);
                for (int64_t d = 0; d < DV; d++) svst1_f32(p, OT + d * R + 16 * i, svmul_f32_x(p, svld1_f32(p, OT + d * R + 16 * i), f));
            }
            const v_f32 g = svsel_f32(here, ggml_v_expf(p, svsub_f32_x(p, svsel_f32(here, cm, ref), ref)), zero); v_f32 cs = zero;
            const auto w1 = [&](int j) { const v_f32 x = svld1_f32(p, E + 16 * j); const svbool_t live = svcmpgt_f32(p, x, ninf); return (v_f32) svsel_f32(live, ggml_v_expf(p, svsub_f32_x(p, svsel_f32(live, x, top), top)), zero); };
            if (xa) {
                v_f16 sum = svdup_n_f16(0.0f);
                for (int x = 0; x < 16; x++) {
                    const v_u32_ u = svreinterpret_u32_f16(svcvt_f16_f32_x(p, svsub_f32_x(p, svld1_f32(p, E + 32 * x), top))), w = svreinterpret_u32_f16(svcvt_f16_f32_x(p, svsub_f32_x(p, svld1_f32(p, E + 32 * x + 16), top)));
                    const v_f16 e = expneg16(svreinterpret_f16_u32(svorr_u32_x(p, u, svlsl_n_u32_x(p, w, 16)))); svst1_f16(ph, P16 + 32 * x, e); sum = svadd_f16_x(ph, sum, e);
                }
                cs = svadd_f32_x(p, even16(sum), odd16(sum));
            } else for (int x = 0; x < 16; x++) {
                const v_f32 u = w1(2 * x), w = w1(2 * x + 1); cs = svadd_f32_x(p, cs, svadd_f32_x(p, u, w));
                svst1_f16(ph, P16 + 32 * x, svreinterpret_f16_u32(svorr_u32_x(p, svreinterpret_u32_f16(svcvt_f16_f32_x(p, u)), svlsl_n_u32_x(p, svreinterpret_u32_f16(svcvt_f16_f32_x(p, w)), 16))));
            }
            svst1_f32(p, M + 16 * i, mx); svst1_f32(p, L + 16 * i, svmla_f32_x(p, l, cs, g)); lap(4);
            for (int64_t d0 = 0; d0 < DV; d0 += 16) {
                v_f16 o[16]; UNR for (int t = 0; t < 16; t++) o[t] = svdup_n_f16(0.0f);
                for (int x = 0; x < 16; x++) { const v_f16 pv = svld1_f16(ph, P16 + 32 * x); const float16_t * z = ZV + (size_t) x * 2 * DV + 2 * d0; UNR for (int t = 0; t < 16; t++) o[t] = svmla_f16_x(ph, o[t], pv, two(z + 2 * t)); }
                UNR for (int t = 0; t < 16; t++) { float * y = OT + (d0 + t) * R + 16 * i; svst1_f32(p, y, svmla_f32_x(p, svld1_f32(p, y), svadd_f32_x(p, even16(o[t]), odd16(o[t])), g)); }
            }
            lap(5);
        }
    }
    if (pr) { for (int i = 0; i < 6; i++) fa_prof::t[i] += T[i]; fa_prof::keys += nk; }
    (void) ST;
}

// The same without rearranging the cache (GGML_FA_DEC3_DIRECT): K x Q: lanes = 16 queries x elements d, d + 1, so a 32-bit broadcast comes straight from the key's row, an accumulator per key;
// P x V: 4 queries x 128 values, the row of a key used for 4 queries, its weights broadcast. The sum of a query is kept as rows [q][DV] (even elements of 32, then odd) and turned at the end
template <int NV>
static __attribute__((noinline)) void fa_dec3d(const int32_t * kidx, int64_t nk, const char * kb, size_t nbk, const char * vb, size_t nbv, int64_t DK, int64_t DV,
                                               const uint16_t * const * mv, const float * QT, float * OT, float * M, float * L, float * O2, float16_t * Q16, int64_t pfk) {
    const svbool_t p = svptrue_b32(), ph = svptrue_b16(); constexpr int R = 16 * NV, JT = 32; const v_f32 ninf = svdup_n_f32(-INFINITY), zero = svdup_n_f32(0.0f); const fz16 fz;
    alignas(256) float16_t P16[16 * 32]; alignas(256) float E[32 * 16];
    for (int i = 0; i < NV; i++) { svst1_f32(p, M + 16 * i, ninf); svst1_f32(p, L + 16 * i, zero); }
    memset(O2, 0, sizeof(float) * (size_t) DV * R);
    for (int i = 0; i < NV; i++) for (int64_t d = 0; d < DK; d += 2) {
        const svuint32_t a = svreinterpret_u32_f16(svcvt_f16_f32_x(p, svld1_f32(p, QT + d * R + 16 * i))), b = svreinterpret_u32_f16(svcvt_f16_f32_x(p, svld1_f32(p, QT + (d + 1) * R + 16 * i)));
        svst1_f16(ph, Q16 + (i * DK / 2 + d / 2) * 32, svreinterpret_f16_u32(svorr_u32_x(p, a, svlsl_n_u32_x(p, b, 16)))); }
    const auto ask = [&](int64_t j) {
        const char * kr = kb + (size_t) kidx[j] * nbk, * vr = vb + (size_t) kidx[j] * nbv;
        for (int64_t o = 0; o < DK * 2; o += 256) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(kr + o));
        for (int64_t o = 0; o < DV * 2; o += 256) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(vr + o));
    };
    const auto two = [](const char * z) { return (v_f16) svreinterpret_f16_f32(svdup_n_f32(*(const float *) z)); };
    static const int l1 = fa_env("GGML_FA_DEC3_L1", 0), wd = fa_env("GGML_FA_DEC3_W", 64) >= 64 && DK % 64 == 0 ? 64 : 32;
    uint64_t T[6] = {}, t0 = 0; const bool pr = fa_prof::on; const auto lap = [&](int i) { if (pr) { const uint64_t x = fa_prof::now(); T[i] += x - t0; t0 = x; } };
    for (int64_t j = 0; j < std::min(nk, pfk); j++) ask(j);
    for (int64_t a = 0; a < nk; a += JT) {
        const int n = (int) std::min<int64_t>(JT, nk - a); const char * kr[32], * vr[32];
        if (pr) t0 = fa_prof::now();
        for (int64_t j = a + pfk; j < std::min<int64_t>(nk, a + pfk + JT); j++) ask(j);
        for (int j = 0; j < 32; j++) { const size_t x = (size_t) kidx[a + std::min(j, n - 1)]; kr[j] = kb + x * nbk; vr[j] = vb + x * nbv; }
        if (l1) for (int j = 0; j < 32; j++) { for (int64_t o = 0; o < DK * 2; o += 256) __asm__ volatile("prfm pldl1keep, [%0]" :: "r"(kr[j] + o)); for (int64_t o = 0; o < DV * 2; o += 256) __asm__ volatile("prfm pldl1keep, [%0]" :: "r"(vr[j] + o)); }
        lap(0);
        for (int i = 0; i < NV; i++) {
            for (int j0 = 0; j0 < n; j0 += 16) for (int64_t d0 = 0; d0 < DK; d0 += wd) {
                v_f16 c[16]; UNR for (int x = 0; x < 16; x++) c[x] = svdup_n_f16(0.0f);
                const char * r[16]; UNR for (int x = 0; x < 16; x++) r[x] = kr[j0 + x] + 2 * d0;
                const float16_t * q = Q16 + (i * DK / 2 + d0 / 2) * 32;
                for (int d = 0; d < wd / 2; d++) { const v_f16 qd = svld1_f16(ph, q + 32 * d); UNR for (int x = 0; x < 16; x++) c[x] = svmla_f16_x(ph, c[x], qd, two(r[x] + 4 * d)); }
                UNR for (int x = 0; x < 16; x++) { v_f32 u = svadd_f32_x(p, even16(c[x]), odd16(c[x])); if (d0) u = svadd_f32_x(p, u, svld1_f32(p, E + 16 * (j0 + x))); svst1_f32(p, E + 16 * (j0 + x), u); }
            }
            lap(3);
            if (mv[i]) for (int j = 0; j < n; j++) { const uint16_t h = mv[i][kidx[a + j]]; if (h & 0x7FFF) svst1_f32(p, E + 16 * j, h == 0xFC00 ? ninf : (v_f32) svadd_n_f32_x(p, svld1_f32(p, E + 16 * j), ggml_fp16_to_fp32(h))); }
            for (int j = n; j < 32; j++) svst1_f32(p, E + 16 * j, ninf);
            const v_f32 m0 = svld1_f32(p, M + 16 * i); v_f32 cm = svld1_f32(p, E); for (int j = 1; j < n; j++) cm = svmax_f32_x(p, cm, svld1_f32(p, E + 16 * j));
            const v_f32 mx = svmax_f32_x(p, cm, m0); const svbool_t here = svcmpgt_f32(p, cm, ninf), had = svcmpgt_f32(p, m0, ninf);
            const v_f32 ref = svsel_f32(svcmpgt_f32(p, mx, ninf), mx, zero), top = svsel_f32(here, cm, zero);
            v_f32 l = svld1_f32(p, L + 16 * i); float * O = O2 + (size_t) i * 16 * DV;
            if (svptest_any(p, svcmpgt_f32(p, mx, m0))) {
                const v_f32 f = svsel_f32(had, ggml_v_expf(p, svsub_f32_x(p, svsel_f32(had, m0, ref), ref)), zero); l = svmul_f32_x(p, l, f); alignas(64) float fq[16]; svst1_f32(p, fq, f);
                for (int q = 0; q < 16; q++) if (fq[q] != 1.0f) for (int64_t d = 0; d < DV; d += 16) svst1_f32(p, O + q * DV + d, svmul_n_f32_x(p, svld1_f32(p, O + q * DV + d), fq[q]));
            }
            alignas(64) float g[16]; const v_f32 gv = svsel_f32(here, ggml_v_expf(p, svsub_f32_x(p, svsel_f32(here, cm, ref), ref)), zero); svst1_f32(p, g, gv);
            v_f16 sum = svdup_n_f16(0.0f);
            for (int x = 0; x < 16; x++) {
                const v_u32_ u = svreinterpret_u32_f16(svcvt_f16_f32_x(p, svsub_f32_x(p, svld1_f32(p, E + 32 * x), top))), w = svreinterpret_u32_f16(svcvt_f16_f32_x(p, svsub_f32_x(p, svld1_f32(p, E + 32 * x + 16), top)));
                const v_f16 e = expneg16(svreinterpret_f16_u32(svorr_u32_x(p, u, svlsl_n_u32_x(p, w, 16)))); svst1_f16(ph, P16 + 32 * x, e); sum = svadd_f16_x(ph, sum, e);
            }
            svst1_f32(p, M + 16 * i, mx); svst1_f32(p, L + 16 * i, svmla_f32_x(p, l, svadd_f32_x(p, even16(sum), odd16(sum)), gv)); lap(4);
            for (int64_t d0 = 0; d0 < DV; d0 += 128) for (int q0 = 0; q0 < 16; q0 += 4) {
                v_f16 o[4][4]; UNR for (int q = 0; q < 4; q++) UNR for (int t = 0; t < 4; t++) o[q][t] = svdup_n_f16(0.0f);
                for (int j = 0; j < n; j++) {
                    const float16_t * v0 = (const float16_t *) (vr[j] + 2 * d0), * pw = P16 + 32 * (j >> 1) + 2 * q0 + (j & 1); v_f16 v[4]; UNR for (int t = 0; t < 4; t++) v[t] = svld1_f16(ph, v0 + 32 * t);
                    UNR for (int q = 0; q < 4; q++) { const v_f16 w = svdup_n_f16(pw[2 * q]); UNR for (int t = 0; t < 4; t++) o[q][t] = svmla_f16_x(ph, o[q][t], v[t], w); }
                }
                UNR for (int q = 0; q < 4; q++) UNR for (int t = 0; t < 4; t++) { float * y = O + (q0 + q) * DV + d0 + 32 * t;
                    svst1_f32(p, y, svmla_n_f32_x(p, svld1_f32(p, y), even16(o[q][t]), g[q0 + q])); svst1_f32(p, y + 16, svmla_n_f32_x(p, svld1_f32(p, y + 16), odd16(o[q][t]), g[q0 + q])); }
            }
            lap(5);
        }
    }
    const svint32_t ix = svindex_s32(0, 2 * R);   // element d of query x to OT[d][x]
    for (int x = 0; x < R; x++) for (int64_t d = 0; d < DV; d += 32) { svst1_scatter_s32index_f32(p, OT + d * R + x, ix, svld1_f32(p, O2 + x * DV + d)); svst1_scatter_s32index_f32(p, OT + (d + 1) * R + x, ix, svld1_f32(p, O2 + x * DV + d + 16)); }
    if (pr) { for (int i = 0; i < 6; i++) fa_prof::t[i] += T[i]; fa_prof::keys += nk; }
}
static bool fa_dec3_direct(int64_t DK, int64_t DV) { static const bool on = fa_env("GGML_FA_DEC3_DIRECT", 1) != 0; return on && DK % 32 == 0 && DV % 128 == 0; }
// 8 queries on a key head (tensor parallelism over 4 nodes: a key head's 16 queries on two nodes): lanes = 8 queries x elements d .. d + 3 (a 64-bit broadcast from the key's row), scores of two keys to a
// vector of 16, weights of four keys to one of 32: half the arithmetic of fa_dec3d<1>. QT, OT have 16 columns, 8 - 15 unused (M there: -inf)
static __attribute__((noinline)) void fa_dec3q8(const int32_t * kidx, int64_t nk, const char * kb, size_t nbk, const char * vb, size_t nbv, int64_t DK, int64_t DV,
                                                const uint16_t * mr, const float * QT, float * OT, float * M, float * L, float * O2, float16_t * Q16, int64_t pfk) {
    const svbool_t p = svptrue_b32(), ph = svptrue_b16(), p8 = svwhilelt_b32_s32(0, 8); constexpr int R = 16, JT = 32; const v_f32 ninf = svdup_n_f32(-INFINITY), zero = svdup_n_f32(0.0f); const fz16 fz;
    alignas(256) float16_t P16[8 * 32]; alignas(256) float E[16 * 16];
    memset(O2, 0, sizeof(float) * (size_t) DV * 8); v_f32 m0 = ninf, l = zero;   // both halves alike
    for (int64_t d = 0; d < DK; d++) for (int x = 0; x < 8; x++) Q16[d / 4 * 32 + 4 * x + d % 4] = (float16_t) QT[d * R + x];
    const auto ask = [&](int64_t j) { const char * kr = kb + (size_t) kidx[j] * nbk, * vr = vb + (size_t) kidx[j] * nbv; for (int64_t o = 0; o < DK * 2; o += 256) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(kr + o)); for (int64_t o = 0; o < DV * 2; o += 256) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(vr + o)); };
    const auto four = [](const char * z) { return (v_f16) svreinterpret_f16_f64(svdup_n_f64(*(const double *) z)); };
    const auto pair = [&](v_f32 a, v_f32 b) { return (v_f32) svadd_f32_x(p, svuzp1_f32(a, b), svuzp2_f32(a, b)); };
    for (int64_t j = 0; j < std::min(nk, pfk); j++) ask(j);
    for (int64_t a = 0; a < nk; a += JT) {
        const int n = (int) std::min<int64_t>(JT, nk - a); const char * kr[32], * vr[32];
        for (int64_t j = a + pfk; j < std::min<int64_t>(nk, a + pfk + JT); j++) ask(j);
        for (int j = 0; j < 32; j++) { const size_t x = (size_t) kidx[a + std::min(j, n - 1)]; kr[j] = kb + x * nbk; vr[j] = vb + x * nbv; }
        for (int j0 = 0; j0 < n; j0 += 16) {
            v_f16 c[16]; UNR for (int x = 0; x < 16; x++) c[x] = svdup_n_f16(0.0f);
            for (int64_t d = 0; d < DK; d += 4) { const v_f16 qd = svld1_f16(ph, Q16 + d * 8); UNR for (int x = 0; x < 16; x++) c[x] = svmla_f16_x(ph, c[x], qd, four(kr[j0 + x] + 2 * d)); }
            UNR for (int x = 0; x < 16; x += 2) svst1_f32(p, E + 8 * (j0 + x), pair(svadd_f32_x(p, even16(c[x]), odd16(c[x])), svadd_f32_x(p, even16(c[x + 1]), odd16(c[x + 1]))));
        }
        if (mr) for (int j = 0; j < n; j++) { const uint16_t h = mr[kidx[a + j]]; if (h & 0x7FFF) svst1_f32(p8, E + 8 * j, h == 0xFC00 ? ninf : (v_f32) svadd_n_f32_x(p8, svld1_f32(p8, E + 8 * j), ggml_fp16_to_fp32(h))); }
        for (int j = n; j < 32; j++) svst1_f32(p8, E + 8 * j, ninf);
        v_f32 cm = svld1_f32(p, E); for (int y = 1; y < 16; y++) cm = svmax_f32_x(p, cm, svld1_f32(p, E + 16 * y)); cm = svmax_f32_x(p, cm, svext_f32(cm, cm, 8));
        const v_f32 mx = svmax_f32_x(p, cm, m0); const svbool_t here = svcmpgt_f32(p, cm, ninf), had = svcmpgt_f32(p, m0, ninf); const v_f32 ref = svsel_f32(svcmpgt_f32(p, mx, ninf), mx, zero), top = svsel_f32(here, cm, zero);
        if (svptest_any(p, svcmpgt_f32(p, mx, m0))) {
            const v_f32 f = svsel_f32(had, ggml_v_expf(p, svsub_f32_x(p, svsel_f32(had, m0, ref), ref)), zero); l = svmul_f32_x(p, l, f); alignas(64) float fq[16]; svst1_f32(p, fq, f);
            for (int q = 0; q < 8; q++) if (fq[q] != 1.0f) for (int64_t d = 0; d < DV; d += 16) svst1_f32(p, O2 + q * DV + d, svmul_n_f32_x(p, svld1_f32(p, O2 + q * DV + d), fq[q]));
        }
        alignas(64) float g[16]; const v_f32 gv = svsel_f32(here, ggml_v_expf(p, svsub_f32_x(p, svsel_f32(here, cm, ref), ref)), zero); svst1_f32(p, g, gv); v_f16 sum = svdup_n_f16(0.0f);
        for (int y = 0; y < 8; y++) { const v_f16 e = expneg16(svuzp1_f16(svcvt_f16_f32_x(p, svsub_f32_x(p, svld1_f32(p, E + 32 * y), top)), svcvt_f16_f32_x(p, svsub_f32_x(p, svld1_f32(p, E + 32 * y + 16), top)))); svst1_f16(ph, P16 + 32 * y, e); sum = svadd_f16_x(ph, sum, e); }
        v_f32 cs = svadd_f32_x(p, svcvt_f32_f16_x(p, svreinterpret_f16_u32(svunpklo_u32(svreinterpret_u16_f16(sum)))), svcvt_f32_f16_x(p, svreinterpret_f16_u32(svunpkhi_u32(svreinterpret_u16_f16(sum))))); cs = svadd_f32_x(p, cs, svext_f32(cs, cs, 8)); l = svmla_f32_x(p, l, cs, gv); m0 = mx;
        for (int64_t d0 = 0; d0 < DV; d0 += 128) for (int q0 = 0; q0 < 8; q0 += 4) {
            v_f16 o[4][4]; UNR for (int q = 0; q < 4; q++) UNR for (int t = 0; t < 4; t++) o[q][t] = svdup_n_f16(0.0f);
            for (int j = 0; j < n; j++) {
                const float16_t * v0 = (const float16_t *) (vr[j] + 2 * d0), * pw = P16 + 8 * j + q0; v_f16 v[4]; UNR for (int t = 0; t < 4; t++) v[t] = svld1_f16(ph, v0 + 32 * t);
                UNR for (int q = 0; q < 4; q++) { const v_f16 w = svdup_n_f16(pw[q]); UNR for (int t = 0; t < 4; t++) o[q][t] = svmla_f16_x(ph, o[q][t], v[t], w); }
            }
            UNR for (int q = 0; q < 4; q++) UNR for (int t = 0; t < 4; t++) { float * y = O2 + (q0 + q) * DV + d0 + 32 * t;
                svst1_f32(p, y, svmla_n_f32_x(p, svld1_f32(p, y), even16(o[q][t]), g[q0 + q])); svst1_f32(p, y + 16, svmla_n_f32_x(p, svld1_f32(p, y + 16), odd16(o[q][t]), g[q0 + q])); }
        }
    }
    svst1_f32(p, M, svsel_f32(p8, m0, ninf)); svst1_f32(p, L, svsel_f32(p8, l, zero)); memset(OT, 0, sizeof(float) * (size_t) DV * R);
    const svint32_t ix = svindex_s32(0, 2 * R);
    for (int x = 0; x < 8; x++) for (int64_t d = 0; d < DV; d += 32) { svst1_scatter_s32index_f32(p, OT + d * R + x, ix, svld1_f32(p, O2 + x * DV + d)); svst1_scatter_s32index_f32(p, OT + (d + 1) * R + x, ix, svld1_f32(p, O2 + x * DV + d + 16)); }
}


static bool fa_pg_dense(const fa_cfg & c, const ggml_tensor * m) {   // every thread finds the same: does the first token see nearly all of the cache?
    const uint16_t * x = (const uint16_t *) m->data; int64_t n = 0, a = 0; for (int64_t j = 37; j < c.Nkv; j += 61) { a++; n += x[j] != 0xFC00; } return n * 4 >= a * 3;
}
static void fa_pg_compute(const fa_cfg & c, const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3], * sinks = dst->src[4]; const int ith = params->ith, nth = params->nth;
    const int64_t DK = c.DK, DV = c.DV, N = c.N, G = c.G, QB = c.QB, nqb = (N + QB - 1) / QB, units = nqb * c.Hkv; const svbool_t p = svptrue_b32();
    char * w = (char *) (((uintptr_t) params->wdata + 255) & ~(uintptr_t) 255); const size_t area = fa_pg_size(c, nth) / nth, slot = thread_scratch(c) / FA_NU_MAX / sizeof(float), res = thread_scratch(c) + fa_pg_list(c, nth), ps = fa_pg_part(c);
    float * sc = (float *) (w + ith * area); int32_t * kidx = (int32_t *) (w + ith * area + thread_scratch(c)); int64_t nk = 0;
    static const size_t PG = 65536; const uintptr_t kb = (uintptr_t) k->data; const size_t nb = k->nb[1]; const int nn = nth % 4 == 0 && nth >= 16 ? 4 : 1, per = nth / nn;
    const auto first = [&](int64_t a) { const uintptr_t x = (uintptr_t) a * PG; return x <= kb ? (int64_t) 0 : std::min<int64_t>(c.Nkv, (int64_t) ((x - kb + nb - 1) / nb)); };   // of the rows that begin in page a
    for (int64_t a = (int64_t) (kb / PG), b = (int64_t) ((kb + (size_t) (c.Nkv - 1) * nb) / PG); a <= b; a++) if ((int) (a % nn) == ith / per && (int) (a / nn % per) == ith % per) for (int64_t j = first(a), e = first(a + 1); j < e; j++) kidx[nk++] = (int32_t) j;
    static const int64_t pfk = getenv("GGML_FA_DEC3_PF") ? std::max(0, atoi(getenv("GGML_FA_DEC3_PF"))) : 64;
    float * QT = sc + 2 * slot, * ST = QT + (size_t) RQ * DK + (size_t) RQ * DV, * KBf = sc + 3 * slot, * VBf = KBf + (size_t) RQ * DK;
    for (int64_t u = 0; u < units; u++) {
        const int64_t qb = u / c.Hkv, hk = u % c.Hkv, q0 = qb * QB, qn = std::min<int64_t>(QB, N - q0); const int Rq = (int) (qn * G), R = std::max(Rq, 16); float * OT = (float *) (w + ith * area + res + u * ps), * M = OT + (size_t) RQ * DV, * L = M + RQ;
        if (Rq < R) memset(QT, 0, sizeof(float) * (size_t) DK * R);   // 8 queries: columns 8 - 15 stay empty
        for (int x = 0; x < Rq; x++) { const float * qr = (const float *) ((const char *) q->data + (q0 + x / G) * q->nb[1] + (hk * G + x % G) * q->nb[2]); for (int64_t d = 0; d < DK; d++) QT[d * R + x] = qr[d] * c.scale; }
        const uint16_t * mv[2]; for (int i = 0; i < R / 16; i++) mv[i] = (const uint16_t *) ((const char *) mask->data + (q0 + 16 * i / G) * mask->nb[1]);
        const char * kd = (const char *) k->data + hk * k->nb[2], * vd = (const char *) v->data + hk * v->nb[2];
        if (Rq == 8) { if (nk > 0) fa_dec3q8(kidx, nk, kd, nb, vd, v->nb[1], DK, DV, mv[0], QT, OT, M, L, VBf, (float16_t *) sc, pfk); else { memset(OT, 0, sizeof(float) * (size_t) DV * R); for (int x = 0; x < R; x++) { M[x] = -INFINITY; L[x] = 0.0f; } } continue; }
        if (fa_f16() && DK % 32 == 0 && DV % 32 == 0 && nk > 0) { float16_t * Q16 = (float16_t *) sc; if (fa_dec3_direct(DK, DV)) { if (R == 16) fa_dec3d<1>(kidx, nk, kd, nb, vd, v->nb[1], DK, DV, mv, QT, OT, M, L, VBf, Q16, pfk); else fa_dec3d<2>(kidx, nk, kd, nb, vd, v->nb[1], DK, DV, mv, QT, OT, M, L, VBf, Q16, pfk); }
            else if (R == 16) fa_dec3h<1>(kidx, nk, kd, nb, vd, v->nb[1], DK, DV, mv, QT, OT, M, L, KBf, VBf, ST, Q16, pfk); else fa_dec3h<2>(kidx, nk, kd, nb, vd, v->nb[1], DK, DV, mv, QT, OT, M, L, KBf, VBf, ST, Q16, pfk); }
        else if (R == 16) fa_dec3<1>(kidx, nk, kd, nb, vd, v->nb[1], DK, DV, mv, QT, OT, M, L, KBf, VBf, ST, pfk); else fa_dec3<2>(kidx, nk, kd, nb, vd, v->nb[1], DK, DV, mv, QT, OT, M, L, KBf, VBf, ST, pfk);
    }
    ggml_barrier(params->threadpool);
    const int64_t nd = (DV + 15) / 16; alignas(256) float o[16 * RQ], f[RQ];   // join: 16 columns of a unit at a time
    for (int64_t it = ith; it < units * nd; it += nth) {
        const int64_t u = it / nd, d0 = it % nd * 16, qb = u / c.Hkv, hk = u % c.Hkv, q0 = qb * QB, qn = std::min<int64_t>(QB, N - q0); const int Rq = (int) (qn * G), R = std::max(Rq, 16), nv = R / 16;
        const auto part = [&](int t) { return (const float *) (w + t * area + res + u * ps); };
        v_f32 mx[2], sum[2], sk[2]; const v_f32 ninf = svdup_n_f32(-INFINITY), zero = svdup_n_f32(0.0f);
        for (int i = 0; i < nv; i++) { alignas(256) float z[16]; for (int x = 0; x < 16; x++) z[x] = sinks ? ((const float *) sinks->data)[hk * G + (16 * i + x) % G] : -INFINITY; sk[i] = svld1_f32(p, z); mx[i] = sk[i]; for (int t = 0; t < nth; t++) mx[i] = svmax_f32_x(p, mx[i], svld1_f32(p, part(t) + (size_t) RQ * DV + 16 * i)); }
        const auto weight = [&](v_f32 m, v_f32 top) { const svbool_t l = svcmpgt_f32(p, m, ninf); return (v_f32) svsel_f32(l, ggml_v_expf(p, svsub_f32_x(p, svsel_f32(l, m, top), svsel_f32(l, top, zero))), zero); };
        for (int i = 0; i < nv; i++) sum[i] = weight(sk[i], mx[i]);
        memset(o, 0, sizeof(float) * 16 * R);
        for (int t = 0; t < nth; t++) { const float * a = part(t); for (int i = 0; i < nv; i++) {
            const v_f32 g = weight(svld1_f32(p, a + (size_t) RQ * DV + 16 * i), mx[i]); sum[i] = svmla_f32_x(p, sum[i], g, svld1_f32(p, a + (size_t) RQ * DV + RQ + 16 * i));
            for (int d = 0; d < 16; d++) svst1_f32(p, o + d * R + 16 * i, svmla_f32_x(p, svld1_f32(p, o + d * R + 16 * i), g, svld1_f32(p, a + (d0 + d) * R + 16 * i))); } }
        for (int i = 0; i < nv; i++) { const svbool_t l = svcmpgt_n_f32(p, sum[i], 0.0f); svst1_f32(p, f + 16 * i, svsel_f32(l, svdiv_f32_x(p, svdup_n_f32(1.0f), svsel_f32(l, sum[i], svdup_n_f32(1.0f))), zero)); }
        for (int x = 0; x < Rq; x++) { float * out = (float *) ((char *) dst->data + ((q0 + x / G) * c.H + hk * G + x % G) * dst->nb[1]) + d0; for (int d = 0; d < 16; d++) out[d] = o[d * R + x] * f[x]; }
    }
}

static void fa_compute_one(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    if (params->ith == 0) {
        static long calls = 0;
        static const bool reg = [] { if (getenv("GGML_SDOT_STATS")) atexit([] { fprintf(stderr, "SDOT_STATS fa_sve calls=%ld\n", calls); }); return true; }();
        (void) reg; calls++;
    }
    fa_cfg c; fa_get_cfg(dst, c);
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2], * mask = dst->src[3], * sinks = dst->src[4];
    const int ith = params->ith, nth = params->nth;
    const int64_t DK = c.DK, DV = c.DV, N = c.N, Nkv = c.Nkv, G = c.G, QB = c.QB, Npad = c.Npad, Hkv = c.Hkv, KS = c.KS, VS = c.VS, GS = c.GS;

    if (N < 16 && fa_pg_shape(c, dst) && fa_pg_dense(c, mask)) { fa_pg_compute(c, params, dst); return; }
    if (N < 16) {
        // decode / short verification passes: no f32 conversion of the whole KV (that pass and its barrier cost ~250 us per call,
        // whatever N): each unit reads its slice of f16 K / V rows directly (SVE fp16 -> f32 per row), KV split over threads
        uint8_t * wd = (uint8_t *) (((uintptr_t) params->wdata + 255) & ~(uintptr_t) 255);
        uint8_t * tsd = wd + dec_area(c, nth);
        float * sc = (float *) (tsd + (size_t) ith * thread_scratch(c));
        float * kb = sc;                        // [DK] one K row in f32, then [DV] one V row (Qs area: RQ*DK >= DK + DV)
        float * vb = sc + DK;
        float * S  = sc + (size_t) RQ * DK;     // [RQ][KVT]
        float * Mk = S + RQ * KVT;              // [RQ][KVT]
        float * O  = Mk + RQ * KVT;             // [RQ][DV]
        float * Mr = O + (size_t) RQ * DV;
        float * Lr = Mr + RQ;
        const svbool_t p32 = svptrue_b32();
        const int64_t nqb = (N + QB - 1) / QB, ns = fa_nsplit(c, nth), ntiles = Npad / KVT, nunits = nqb * Hkv * ns;
        float * part = (float *) (tsd + (size_t) nth * thread_scratch(c));
        const size_t pstride = (size_t) RQ * DV + 2 * RQ;
        // dsY2: 148.0 -> 97.0 us per call at Nkv 4352, 247.3 -> 171.2 at 8448, 54.1 -> 48.1 at 256; tg d4096 80.86/81.29 vs
        // 78.02/77.95; test-fa decode 22 OK. Default on (GGML_FA_DEC2=0: per-key kernel)
        static const bool dec2 = [] { const char * e = getenv("GGML_FA_DEC2"); return !e || atoi(e) != 0; }();
        const bool dec2_ok = dec2 && svcntw() == 16 && DK % 16 == 0 && DV % 32 == 0 && RQ * 16 * 2 <= RQ * KVT;
        auto cvt_row = [&](const ggml_fp16_t * src, float * dstf, int64_t n) {
            for (int64_t d = 0; d < n; d += 16)
                svst1_f32(p32, dstf + d, svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, (const uint16_t *) src + d))));
        };
        // GGML_FA_SPARSE_BAL (default 1): one decode token under a mask shared by all heads (N 1, mask ne2 1): the visible keys are
        // listed once for the whole op (each thread scans Nkv / nth keys, counts, barrier, prefix offsets, copies, barrier), and the
        // ns KV-split units of a head take equal shares of that list instead of equal key ranges (top-k picks cluster, e.g. near
        // the newest tokens: a range split leaves one unit with most of the visible keys)
        static const bool fa_sparse_g = !(getenv("GGML_FA_SPARSE") && atoi(getenv("GGML_FA_SPARSE")) == 0);
        static const bool bal_on = !(getenv("GGML_FA_SPARSE_BAL") && atoi(getenv("GGML_FA_SPARSE_BAL")) == 0);
        const int32_t * bl = nullptr; int64_t bT = 0;
        if (bal_on && fa_sparse_g && dec2_ok && mask && (N == 1 || GS == 16) && mask->ne[2] == 1 && (GS == 16 || G % 4 == 0) && ns > 1 && nth > 1) {   // several queries: the keys that any of them sees
            int64_t * cnt = (int64_t *) wd;
            int32_t * L = (int32_t *) (wd + align256(sizeof(int64_t) * (size_t) (nth + 1)));
            int32_t * loc = (int32_t *) (sc + thread_scratch(c) / FA_NU_MAX / sizeof(float));
            const int64_t a = Nkv * ith / nth, b = Nkv * (ith + 1) / nth;
            int64_t n = 0;
            for (int64_t j = a; j < b; j += 16) {
                const svbool_t p = svwhilelt_b32_s64(j, b); svbool_t vis = svpfalse_b();
                for (int64_t t = 0; t < N; t++) vis = svorr_b_z(p, vis, svcmpne_n_u32(p, svld1uh_u32(p, (const uint16_t *) ((const char *) mask->data + t * mask->nb[1]) + j), 0xFC00));
                const int64_t m = (int64_t) svcntp_b32(p, vis); svst1_s32(svwhilelt_b32_s64(0, m), loc + n, svcompact_s32(vis, svindex_s32((int32_t) j, 1))); n += m;
            }
            cnt[ith] = n;
            ggml_barrier(params->threadpool);
            int64_t off = 0, T = 0;
            for (int t = 0; t < nth; t++) { if (t < ith) off += cnt[t]; T += cnt[t]; }
            if (n) memcpy(L + off, loc, sizeof(int32_t) * (size_t) n);
            ggml_barrier(params->threadpool);
            bl = L; bT = T;
        }
        // GGML_FA_DEC_LOG=1 (diagnosis, dsZX: decode FA 18.5 ms per layer at Nkv 131k under llama-bench vs ~1.6 ms in the server at
        // 120k): every 64th decode call with Nkv >= 16384, thread 0 prints the path taken and how many keys the mask leaves visible
        static const bool dec_log = getenv("GGML_FA_DEC_LOG") && atoi(getenv("GGML_FA_DEC_LOG")) != 0;
        if (dec_log && ith == 0 && Nkv >= 16384) {
            static int64_t ncall = 0;
            if (ncall++ % 64 == 0) {
                int64_t vis = -1;
                if (mask && mask->type == GGML_TYPE_F16) { vis = 0; const uint16_t * m0 = (const uint16_t *) mask->data;
                    for (int64_t j = 0; j < Nkv; j++) vis += m0[j] != 0xFC00; }
                fprintf(stderr, "FA_DEC: call %lld N %lld Nkv %lld G %lld Hkv %lld ns %lld nth %d dec2_ok %d bal %d list %lld visible %lld "
                        "mask %s [%lld,%lld,%lld,%lld]\n", (long long) ncall - 1, (long long) N, (long long) Nkv, (long long) G,
                        (long long) Hkv, (long long) ns, nth, (int) dec2_ok, bl != nullptr, (long long) bT, (long long) vis,
                        mask ? ggml_type_name(mask->type) : "none", mask ? (long long) mask->ne[0] : 0LL, mask ? (long long) mask->ne[1] : 0LL,
                        mask ? (long long) mask->ne[2] : 0LL, mask ? (long long) mask->ne[3] : 0LL);
            }
        }
        alignas(256) static const float zero_row[512] = {};
        for (int64_t u = ith; u < nunits; u += nth) {
            const int64_t sp = u % ns, hb = u / ns, qb = hb / Hkv, kvh = hb % Hkv;
            const int64_t q0 = qb * QB, qn = std::min<int64_t>(QB, N - q0), nrow = qn * GS;
            const float * qr[RQ];
            for (int r = 0; r < nrow; r++)
                qr[r] = r % GS < G ? (const float *) ((const char *) q->data + (q0 + r / GS) * q->nb[1] + (kvh * G + r % GS) * q->nb[2]) : zero_row;
            for (int r = 0; r < RQ; r++) { Mr[r] = -INFINITY; Lr[r] = 0.0f; }
            memset(O, 0, sizeof(float) * (size_t) nrow * DV);
            const int64_t j_lo = Nkv * sp / ns, j_hi = Nkv * (sp + 1) / ns;   // row-granular split (fa_nsplit)
            (void) ntiles;
            // GGML_FA_DEC2=1: register-blocked decode tiles of 16 keys (dsY1: the per-key kernel runs ~1 us per key per thread at
            // d4096, 210 us per call = 42 GB/s, compute bound: 8 FADDV per key, Q rows reloaded per key, O loaded + stored per key
            // and row). QK: 4 rows x 4 keys in 16 accumulators, one 4-level uzp tree for the 16 dot products (no FADDV), Q scaled
            // once; softmax vectorized over the tile's 16 keys (row sums kept as vectors); PV: P transposed by a scatter, 8 rows x
            // 32 columns of O in registers over the tile's keys, FMLA by lane from a replicated quadword of P. Not bit-identical
            // (scale folded into Q, other summation order): test-fa + KLD
            const bool use2 = dec2_ok && nrow % 4 == 0;
            if (use2) {
                const int r8 = (int) ((nrow + 7) & ~7);
                float * Qs = sc;                          // [nrow][DK] scaled query rows
                float * St = S;                           // [r8][16] tile scores
                float * Lv = S + RQ * 16;                 // [RQ][16] row sums (vector)
                float * PT = Mk;                          // [16][r8] probabilities, key-major
                for (int r = 0; r < nrow; r++)
                    for (int64_t d = 0; d < DK; d += 16) svst1_f32(p32, Qs + r * DK + d, svmul_n_f32_x(p32, svld1_f32(p32, qr[r] + d), c.scale));
                memset(O + (size_t) nrow * DV, 0, sizeof(float) * (size_t) (r8 - nrow) * DV);
                memset(Lv, 0, sizeof(float) * (size_t) r8 * 16);
                memset(PT, 0, sizeof(float) * (size_t) 16 * r8);
                const svint32_t pidx = svmul_n_s32_x(p32, svindex_s32(0, 1), r8);
                typedef svbool_t v_b __attribute__((arm_sve_vector_bits(512)));
                v_b pq[4];
                for (int i = 0; i < 4; i++) pq[i] = svbic_b_z(p32, svwhilelt_b32_s32(0, 4 * i + 4), svwhilelt_b32_s32(0, 4 * i));
                const char * kbase = (const char *) k->data + kvh * k->nb[2];
                const char * vbase = (const char *) v->data + kvh * v->nb[2];
                // GGML_FA_SPARSE (default 1): only the keys some row of the unit can see. Decode under the indexer's top-k mask sees
                // k = 2048 of Nkv keys (dsY3: FA 262 us per call at d8192 read all 8448 rows). The unit's distinct mask rows are
                // scanned once; their union of finite entries is the key list (mask values then gathered per tile)
                static const bool sparse_on = !(getenv("GGML_FA_SPARSE") && atoi(getenv("GGML_FA_SPARSE")) == 0);
                int32_t * kidx = (int32_t *) (tsd + (size_t) nth * thread_scratch(c) + align256(part_size(c, nth)) + (size_t) ith * kidx_size(c, nth));
                const uint16_t * mrow[RQ];
                for (int r = 0; r < nrow; r++)
                    mrow[r] = mask ? (const uint16_t *) ((const char *) mask->data + (q0 + r / GS) * mask->nb[1] + ((kvh * G + std::min<int64_t>(r % GS, G - 1)) % mask->ne[2]) * mask->nb[2]) : nullptr;
                int64_t nk = 0;
                if (bl) {
                    const int64_t b0 = bT * sp / ns, b1 = bT * (sp + 1) / ns;
                    kidx = const_cast<int32_t *>(bl) + b0; nk = b1 - b0;
                } else if (mask && sparse_on) {
                    const uint16_t * um[RQ]; int nu = 0;
                    for (int r = 0; r < nrow; r++) { bool seen = false; for (int u2 = 0; u2 < nu; u2++) seen |= um[u2] == mrow[r]; if (!seen) um[nu++] = mrow[r]; }
                    for (int64_t j = j_lo; j < j_hi; j++) {
                        bool vis = false;
                        for (int u2 = 0; u2 < nu && !vis; u2++) vis = um[u2][j] != 0xFC00;   // f16 -inf
                        kidx[nk] = (int32_t) j; nk += vis;
                    }
                } else {
                    for (int64_t j = j_lo; j < j_hi; j++) kidx[nk++] = (int32_t) j;
                }
                // GGML_FA_SPARSE_LOG=1: thread 0 prints the visible share of its units' keys every 2000 units
                static const bool slog = getenv("GGML_FA_SPARSE_LOG") && atoi(getenv("GGML_FA_SPARSE_LOG")) != 0;
                if (slog && ith == 0) {
                    static int64_t s_vis = 0, s_all = 0, s_n = 0, s_nu = 0;
                    s_vis += nk; s_all += j_hi - j_lo; s_n++;
                    if (mask) { const uint16_t * um0 = mrow[0]; int nu = 1; for (int r = 1; r < nrow; r++) nu += mrow[r] != um0; s_nu += nu; }
                    if (s_n % 100 == 0) {
                        // balance: visible keys of row 0's mask in each of the ns slices (max / mean)
                        double vmax = 0, vsum = 0, vall = 0;
                        if (mask) for (int64_t q = 0; q < ns; q++) {
                            int64_t a = Nkv * q / ns, b = Nkv * (q + 1) / ns, cnt = 0;
                            for (int64_t j = a; j < b; j++) cnt += mrow[0][j] != 0xFC00;
                            vmax = std::max(vmax, (double) cnt); vsum += cnt;
                        }
                        vall = vsum;
                        fprintf(stderr, "fa sparse: Nkv %lld, units %lld, visible %.3f of unit keys, rows %lld, mask rows/unit %.2f, mask ne2 %lld, row-0 visible %.0f, slice max/mean %.2f\n",
                            (long long) Nkv, (long long) s_n, (double) s_vis / std::max<int64_t>(1, s_all), (long long) nrow, (double) s_nu / s_n, mask ? (long long) mask->ne[2] : -1LL,
                            vall, vsum > 0 ? vmax * ns / vsum : 0.0);
                    }
                }
                // GGML_FA_KPF (default 1): the visible keys are scattered rows (the top-k picks), which the hardware prefetcher
                // does not follow: prefetch the next tile's K and V rows while this tile computes
                static const bool kpf = !(getenv("GGML_FA_KPF") && atoi(getenv("GGML_FA_KPF")) == 0);
                // q178: 24-30% faster alone at 8k-16k keys and 1.8 times with 8 tokens, but decode in the model lost 4-8% at every depth: 0: off, 1: all, 2: passes of several tokens,
                // 3 (default): those from 1024 keys on (q180, q182, Muse, ms per pass of 4 / 8 / 12 tokens: depth 0 52.6 / 55.9 / 65.7 -> 53.3 / 56.5 / 66.3, 2048 65.0 / 74.9 / 90.3 -> 62.1 / 69.1 / 82.0; 8192, 4 tokens 72.7 -> 65.6)
                // 1 (default) since the fp16 kernel without rearranging: Muse on one node, no drafts, 8k - 240k: 32 / 29 / 26 / 21 / 16 -> 32 / 30 / 27 / 23 / 19 tok/s together with the page variant (s029)
                static const int dec3v = getenv("GGML_FA_DEC3") ? atoi(getenv("GGML_FA_DEC3")) : fa_f16() ? 1 : 3;
                const bool dec3 = dec3v == 1 || (dec3v == 2 && N > 1) || (dec3v == 3 && N > 1 && Nkv >= 1024);
                static const int64_t pfk = getenv("GGML_FA_DEC3_PF") ? std::max(0, atoi(getenv("GGML_FA_DEC3_PF"))) : 64;
                const bool q8 = dec3 && nrow == 8 && nk > 0 && Nkv >= 16384 && fa_q8(G, N, DK, DV);   // fewer keys: its fixed cost is more than it saves (s032: Muse on 4 nodes 50 -> 53 tok/s at 0, 47 -> 50 at 8k; 42 -> 44 with it at 64k)
                bool one = dec3 && (nrow == 16 || nrow == 32) && DK % 16 == 0 && DV % 16 == 0;
                const uint16_t * mv[2] = { nullptr, nullptr };
                for (int i = 0; one && i < (int) nrow / 16; i++) { mv[i] = mrow[16 * i]; for (int x = 1; x < 16; x++) one &= mrow[16 * i + x] == mv[i]; }
                if (q8) {
                    const size_t slot = thread_scratch(c) / FA_NU_MAX / sizeof(float); float * QT = sc + 2 * slot, * OT = QT + (size_t) RQ * DK; alignas(256) float M3[16], L3[16];
                    for (int64_t d = 0; d < DK; d++) for (int x = 0; x < 8; x++) QT[d * 16 + x] = Qs[(size_t) x * DK + d];
                    fa_dec3q8(kidx, nk, kbase, k->nb[1], vbase, v->nb[1], DK, DV, mrow[0], QT, OT, M3, L3, sc + 3 * slot + (size_t) RQ * DK, (float16_t *) (sc + slot), pfk);
                    const svint32_t ix = svindex_s32(0, 16); for (int x = 0; x < 8; x++) for (int64_t d = 0; d < DV; d += 16) svst1_f32(p32, O + (size_t) x * DV + d, svld1_gather_s32index_f32(p32, OT + d * 16 + x, ix));
                    memset(Lv, 0, sizeof(float) * (size_t) r8 * 16); for (int x = 0; x < 8; x++) { Mr[x] = M3[x]; Lv[x * 16] = L3[x]; }
                } else if (one) {
                    const size_t slot = thread_scratch(c) / FA_NU_MAX / sizeof(float);
                    float * QT = sc + 2 * slot, * OT = QT + (size_t) RQ * DK, * ST = OT + (size_t) RQ * DV, * KBf = sc + 3 * slot, * VBf = KBf + (size_t) RQ * DK;
                    alignas(256) float M3[32], L3[32];
                    const int R = (int) nrow;
                    for (int64_t d = 0; d < DK; d++) for (int x = 0; x < R; x++) QT[d * R + x] = Qs[(size_t) x * DK + d];
                    if (fa_f16() && DK % 32 == 0 && DV % 32 == 0 && nk > 0) { float16_t * Q16 = (float16_t *) (sc + slot); if (fa_dec3_direct(DK, DV)) { if (R == 16) fa_dec3d<1>(kidx, nk, kbase, k->nb[1], vbase, v->nb[1], DK, DV, mv, QT, OT, M3, L3, VBf, Q16, pfk); else fa_dec3d<2>(kidx, nk, kbase, k->nb[1], vbase, v->nb[1], DK, DV, mv, QT, OT, M3, L3, VBf, Q16, pfk); }
            else if (R == 16) fa_dec3h<1>(kidx, nk, kbase, k->nb[1], vbase, v->nb[1], DK, DV, mv, QT, OT, M3, L3, KBf, VBf, ST, Q16, pfk); else fa_dec3h<2>(kidx, nk, kbase, k->nb[1], vbase, v->nb[1], DK, DV, mv, QT, OT, M3, L3, KBf, VBf, ST, Q16, pfk); }
                    else if (R == 16) fa_dec3<1>(kidx, nk, kbase, k->nb[1], vbase, v->nb[1], DK, DV, mv, QT, OT, M3, L3, KBf, VBf, ST, pfk);
                    else         fa_dec3<2>(kidx, nk, kbase, k->nb[1], vbase, v->nb[1], DK, DV, mv, QT, OT, M3, L3, KBf, VBf, ST, pfk);
                    const svint32_t ix = svindex_s32(0, R);
                    for (int x = 0; x < R; x++) for (int64_t d = 0; d < DV; d += 16) svst1_f32(p32, O + (size_t) x * DV + d, svld1_gather_s32index_f32(p32, OT + d * R + x, ix));
                    memset(Lv, 0, sizeof(float) * (size_t) r8 * 16);
                    for (int x = 0; x < R; x++) { Mr[x] = M3[x]; Lv[x * 16] = L3[x]; }
                } else
                for (int64_t ic = 0; ic < nk; ic += 16) {
                    const int kvn = (int) std::min<int64_t>(16, nk - ic);
                    const svbool_t pk = svwhilelt_b32_s32(0, kvn);
                    const svuint32_t kiv = svld1_u32(pk, (const uint32_t *) kidx + ic);
                    if (kpf && ic + 16 < nk) {
                        const int64_t nn = std::min<int64_t>(16, nk - ic - 16);
                        for (int64_t j = 0; j < nn; j++) {
                            const char * kr = kbase + (int64_t) kidx[ic + 16 + j] * k->nb[1];
                            const char * vr = vbase + (int64_t) kidx[ic + 16 + j] * v->nb[1];
                            for (int64_t o = 0; o < DK * 2; o += 256) __builtin_prefetch(kr + o, 0, 3);
                            for (int64_t o = 0; o < DV * 2; o += 256) __builtin_prefetch(vr + o, 0, 3);
                        }
                    }
                    // S = Qs K^T, 4 x 4 blocks
                    for (int rg = 0; rg < nrow; rg += 4) {
                        for (int kq = 0; kq < 16; kq += 4) {
                            const uint16_t * kr[4];
                            for (int jj = 0; jj < 4; jj++) kr[jj] = (const uint16_t *) (kbase + (int64_t) kidx[std::min<int64_t>(ic + kq + jj, nk - 1)] * k->nb[1]);
                            const float * qp = Qs + (size_t) rg * DK;
                            v_f32 a[16];
                            for (int i = 0; i < 16; i++) a[i] = svdup_n_f32(0.0f);
                            for (int64_t d = 0; d < DK; d += 16) {
                                v_f32 kv[4];
                                for (int jj = 0; jj < 4; jj++) kv[jj] = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, kr[jj] + d)));
                                for (int i = 0; i < 4; i++) {
                                    const v_f32 qv = svld1_f32(p32, qp + (size_t) i * DK + d);
                                    for (int jj = 0; jj < 4; jj++) a[i * 4 + jj] = svmla_f32_x(p32, a[i * 4 + jj], qv, kv[jj]);
                                }
                            }
                            // lane l of the result = horizontal sum of a[l]
                            for (int w = 16; w > 1; w /= 2)
                                for (int m = 0; m < w / 2; m++) a[m] = svadd_f32_x(p32, svuzp1_f32(a[2 * m], a[2 * m + 1]), svuzp2_f32(a[2 * m], a[2 * m + 1]));
                            for (int i = 0; i < 4; i++) svst1_f32(pq[i], St + (rg + i) * 16 + kq - 4 * i, a[0]);
                        }
                    }
                    // online softmax per row over the tile's 16 keys
                    for (int r = 0; r < nrow; r++) {
                        v_f32 sv = svld1_f32(p32, St + r * 16);
                        if (mask) sv = svadd_f32_x(p32, sv, svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_gather_u32index_u32(pk, mrow[r], kiv))));
                        sv = svsel_f32(pk, sv, svdup_n_f32(-INFINITY));
                        const float tmax = svmaxv_f32(p32, sv);
                        v_f32 pv = svdup_n_f32(0.0f);
                        if (tmax != -INFINITY) {
                            const float Mold = Mr[r], Mnew = std::max(Mold, tmax);
                            if (Mnew > Mold) {
                                const float ms = Mold == -INFINITY ? 0.0f : expf(Mold - Mnew);
                                ggml_vec_scale_f32((int) DV, O + (size_t) r * DV, ms);
                                svst1_f32(p32, Lv + r * 16, svmul_n_f32_x(p32, svld1_f32(p32, Lv + r * 16), ms));
                                Mr[r] = Mnew;
                            }
                            const svbool_t live = svcmpgt_n_f32(p32, sv, -INFINITY);
                            pv = svsel_f32(live, ggml_v_expf(p32, svsub_n_f32_x(p32, svsel_f32(live, sv, svdup_n_f32(Mnew)), Mnew)), svdup_n_f32(0.0f));
                            svst1_f32(p32, Lv + r * 16, svadd_f32_x(p32, svld1_f32(p32, Lv + r * 16), pv));
                        }
                        svst1_scatter_s32index_f32(p32, PT + r, pidx, pv);
                    }
                    // O += P V: 8 rows x 32 columns in registers over the tile's keys
                    for (int rb = 0; rb < r8; rb += 8) {
                        for (int64_t d = 0; d < DV; d += 32) {
                            v_f32 o[8][2];
                            for (int i = 0; i < 8; i++) { o[i][0] = svld1_f32(p32, O + (size_t) (rb + i) * DV + d); o[i][1] = svld1_f32(p32, O + (size_t) (rb + i) * DV + d + 16); }
                            for (int j = 0; j < kvn; j++) {
                                const uint16_t * vr = (const uint16_t *) (vbase + (int64_t) kidx[ic + j] * v->nb[1]) + d;
                                const v_f32 v0 = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, vr)));
                                const v_f32 v1 = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, vr + 16)));
                                const v_f32 b0 = svld1rq_f32(p32, PT + j * r8 + rb), b1 = svld1rq_f32(p32, PT + j * r8 + rb + 4);
#define FA_ML(I, B, L) o[I][0] = svmla_lane_f32(o[I][0], v0, B, L); o[I][1] = svmla_lane_f32(o[I][1], v1, B, L);
                                FA_ML(0, b0, 0) FA_ML(1, b0, 1) FA_ML(2, b0, 2) FA_ML(3, b0, 3)
                                FA_ML(4, b1, 0) FA_ML(5, b1, 1) FA_ML(6, b1, 2) FA_ML(7, b1, 3)
#undef FA_ML
                            }
                            for (int i = 0; i < 8; i++) { svst1_f32(p32, O + (size_t) (rb + i) * DV + d, o[i][0]); svst1_f32(p32, O + (size_t) (rb + i) * DV + d + 16, o[i][1]); }
                        }
                    }
                }
                for (int r = 0; r < nrow; r++) Lr[r] = svaddv_f32(p32, svld1_f32(p32, Lv + r * 16));
            } else
            for (int64_t ic = j_lo; ic < j_hi; ic += KVT) {
                const int kvn = (int) std::min<int64_t>(KVT, j_hi - ic);
                // mask / scale rows; skip the tile if every entry is masked
                bool any = false;
                for (int r = 0; r < nrow; r++) {
                    float * mr = Mk + r * KVT;
                    if (mask) {
                        const ggml_fp16_t * mp = (const ggml_fp16_t *) ((const char *) mask->data + (q0 + r / GS) * mask->nb[1] + ((kvh * G + std::min<int64_t>(r % GS, G - 1)) % mask->ne[2]) * mask->nb[2]) + ic;
                        ggml_cpu_fp16_to_fp32(mp, mr, kvn);
                    } else {
                        for (int j = 0; j < kvn; j++) mr[j] = 0.0f;
                    }
                    for (int j = kvn; j < KVT; j++) mr[j] = -INFINITY;
                    if (!any) for (int j = 0; j < kvn; j++) if (mr[j] != -INFINITY) { any = true; break; }
                }
                if (!any) continue;
                // S = Q K^T: one f16 K row converted once, dotted with every query row of the unit
                // GGML_FA_DPF=n (default 0): prefetch the K / V rows n keys ahead (dsY1: decode FA ~1 us per key per thread at d4096,
                // 210 us per call, 42 GB/s; placement made no difference)
                static const int dpf = [] { const char * e = getenv("GGML_FA_DPF"); return e ? atoi(e) : 0; }();
                if (dpf > 0) {
                    for (int j = 0; j < dpf && j < kvn; j++) {
                        const char * kr = (const char *) k->data + (ic + j) * k->nb[1] + kvh * k->nb[2];
                        for (int64_t o = 0; o < DK * 2; o += 256) __builtin_prefetch(kr + o, 0, 3);
                    }
                }
                for (int j = 0; j < kvn; j++) {
                    if (dpf > 0) {
                        const int64_t jn = ic + j + dpf;
                        if (jn < j_hi) {
                            const char * kr = (const char *) k->data + jn * k->nb[1] + kvh * k->nb[2];
                            const char * vr = (const char *) v->data + jn * v->nb[1] + kvh * v->nb[2];
                            for (int64_t o = 0; o < DK * 2; o += 256) __builtin_prefetch(kr + o, 0, 3);
                            for (int64_t o = 0; o < DV * 2; o += 256) __builtin_prefetch(vr + o, 0, 3);
                        }
                    }
                    cvt_row((const ggml_fp16_t *) ((const char *) k->data + (ic + j) * k->nb[1] + kvh * k->nb[2]), kb, DK);
                    int r = 0;
                    for (; r + 4 <= nrow; r += 4) {   // 4 query rows at once: 8 independent FMA chains hide the 9-cycle latency
                        v_f32 a[4][2];
                        for (int i = 0; i < 4; i++) { a[i][0] = svdup_n_f32(0.0f); a[i][1] = svdup_n_f32(0.0f); }
                        for (int64_t d = 0; d < DK; d += 32) {
                            const v_f32 k0 = svld1_f32(p32, kb + d), k1 = svld1_f32(p32, kb + d + 16);
                            for (int i = 0; i < 4; i++) {
                                a[i][0] = svmla_f32_x(p32, a[i][0], svld1_f32(p32, qr[r + i] + d), k0);
                                a[i][1] = svmla_f32_x(p32, a[i][1], svld1_f32(p32, qr[r + i] + d + 16), k1);
                            }
                        }
                        for (int i = 0; i < 4; i++) S[(r + i) * KVT + j] = svaddv_f32(p32, svadd_f32_x(p32, a[i][0], a[i][1]));
                    }
                    for (; r < nrow; r++) {
                        v_f32 a0 = svdup_n_f32(0.0f), a1 = svdup_n_f32(0.0f);
                        for (int64_t d = 0; d < DK; d += 32) {
                            a0 = svmla_f32_x(p32, a0, svld1_f32(p32, qr[r] + d), svld1_f32(p32, kb + d));
                            a1 = svmla_f32_x(p32, a1, svld1_f32(p32, qr[r] + d + 16), svld1_f32(p32, kb + d + 16));
                        }
                        S[r * KVT + j] = svaddv_f32(p32, svadd_f32_x(p32, a0, a1));
                    }
                }
                // online softmax per row (as in the prefill kernel)
                for (int r = 0; r < nrow; r++) {
                    float * sr = S + r * KVT; const float * mr = Mk + r * KVT;
                    float tmax = -INFINITY;
                    for (int j = 0; j < KVT; j++) { sr[j] = (j < kvn ? sr[j] * c.scale : 0.0f) + mr[j]; tmax = std::max(tmax, sr[j]); }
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
                // O += P V: one f16 V row converted once, accumulated into every query row
                for (int j = 0; j < kvn; j++) {
                    cvt_row((const ggml_fp16_t *) ((const char *) v->data + (ic + j) * v->nb[1] + kvh * v->nb[2]), vb, DV);
                    for (int r = 0; r < nrow; r++) {
                        const float pj = S[r * KVT + j];
                        if (pj == 0.0f) continue;
                        float * orow = O + (size_t) r * DV;
                        for (int64_t d = 0; d < DV; d += 16) svst1_f32(p32, orow + d, svmla_n_f32_x(p32, svld1_f32(p32, orow + d), svld1_f32(p32, vb + d), pj));
                    }
                }
            }
            if (ns == 1) {
                for (int r = 0; r < nrow; r++) {
                    if (r % GS >= G) continue;
                    const int64_t iq1 = q0 + r / GS, iq2 = kvh * G + r % GS;
                    float * orow = O + (size_t) r * DV; float L = Lr[r];
                    if (sinks) {
                        const float s0 = ((const float *) sinks->data)[iq2];
                        float ms = 1.0f, vs = 1.0f;
                        if (s0 > Mr[r]) { ms = Mr[r] == -INFINITY ? 0.0f : expf(Mr[r] - s0); ggml_vec_scale_f32((int) DV, orow, ms); } else { vs = expf(s0 - Mr[r]); }
                        L = L * ms + vs;
                    }
                    ggml_vec_scale_f32((int) DV, orow, L == 0.0f ? 0.0f : 1.0f / L);
                    memcpy((char *) dst->data + (iq1 * c.H + iq2) * dst->nb[1], orow, sizeof(float) * DV);
                }
            } else {
                float * pp = part + (size_t) u * pstride;
                memcpy(pp, Mr, sizeof(float) * RQ); memcpy(pp + RQ, Lr, sizeof(float) * RQ);
                memcpy(pp + 2 * RQ, O, sizeof(float) * (size_t) nrow * DV);
            }
        }
        if (ns == 1) return;
        ggml_barrier(params->threadpool);
        const int64_t nrows_all = nqb * Hkv * RQ;
        for (int64_t it = ith; it < nrows_all; it += nth) {
            const int64_t hb = it / RQ, r = it % RQ, qb = hb / Hkv, kvh = hb % Hkv;
            const int64_t nrow = std::min<int64_t>(QB, N - qb * QB) * GS;
            if (r >= nrow || r % GS >= G) continue;
            float Mx = -INFINITY;
            for (int64_t sp = 0; sp < ns; sp++) Mx = std::max(Mx, part[(size_t) (hb * ns + sp) * pstride + r]);
            float L = 0.0f;
            float * orow = O;
            memset(orow, 0, sizeof(float) * DV);
            if (Mx != -INFINITY) {
                for (int64_t sp = 0; sp < ns; sp++) {
                    const float * pp = part + (size_t) (hb * ns + sp) * pstride;
                    if (pp[r] == -INFINITY) continue;
                    const float wgt = expf(pp[r] - Mx);
                    L += pp[RQ + r] * wgt;
                    const float * po = pp + 2 * RQ + (size_t) r * DV;
                    for (int64_t d = 0; d < DV; d += 16) svst1_f32(p32, orow + d, svmla_n_f32_x(p32, svld1_f32(p32, orow + d), svld1_f32(p32, po + d), wgt));
                }
            }
            const int64_t iq1 = qb * QB + r / GS, iq2 = kvh * G + r % GS;
            if (sinks) {
                const float s0 = ((const float *) sinks->data)[iq2];
                float ms = 1.0f, vs = 1.0f;
                if (s0 > Mx) { ms = Mx == -INFINITY ? 0.0f : expf(Mx - s0); ggml_vec_scale_f32((int) DV, orow, ms); } else { vs = expf(s0 - Mx); }
                L = L * ms + vs;
            }
            ggml_vec_scale_f32((int) DV, orow, L == 0.0f ? 0.0f : 1.0f / L);
            memcpy((char *) dst->data + (iq1 * c.H + iq2) * dst->nb[1], orow, sizeof(float) * DV);
        }
        return;
    }

    if (fa_sp::ok(c, dst)) { fa_sp::compute(c, params, dst); return; }
    if (fa_psparse(c, dst)) {
        // ---- sparse prefill (GGML_FA_PSPARSE): unit = one block of QB queries, both KV heads, over the union of visible keys
        static std::atomic<int64_t> next{0};
        uint8_t * wp = (uint8_t *) (((uintptr_t) params->wdata + 255) & ~(uintptr_t) 255);
        float * sc = (float *) (wp + (size_t) ith * thread_scratch(c));
        const size_t slot = thread_scratch(c) / sizeof(float) / FA_NU_MAX;
        float * QT = sc, * ST = QT + (size_t) RQ * DK, * MT = ST + RQ * KVT, * OT = MT + RQ * KVT, * orow = ST;
        float * Kg = sc + slot, * Vg = sc + 2 * slot;                 // [KVT][KR], [KVT][VS] (64 x 320 floats each fit a slot)
        float * mq = sc + 3 * slot;                                    // [QB][KVT] mask values of the tile per query
        int32_t * kidx = (int32_t *) (wp + (size_t) nth * thread_scratch(c) + (size_t) ith * align256(sizeof(int32_t) * Npad));
        const int64_t KR = c.KR, nqb = (N + QB - 1) / QB;
        const svbool_t p = svptrue_b32();
        const v_f32 ninf = svdup_n_f32(-INFINITY), zero = svdup_n_f32(0.0f);
        static const bool plog = getenv("GGML_FA_PSPARSE_LOG") && atoi(getenv("GGML_FA_PSPARSE_LOG")) != 0;
        int64_t ulive = 0, uunits = 0, u1 = 0, u2 = 0;
        if (ith == 0) next.store(0, std::memory_order_relaxed);
        ggml_barrier(params->threadpool);
        // PSPARSE_QB2 (GGML_FA_PSPARSE_QB2, default on when G == 8): blocks of 2 queries x 8 heads = 16 rows, one lane vector.
        // dsZm: visible keys per query 2049, per query pair ~3300, per 4-query block ~5500: a 4-query block computes each query over
        // 2.7x its own keys, a pair over 1.6x; per query the vector work falls 5500/2 -> 3300/2 per lane vector (1.67x)
        static const bool qb2 = !(getenv("GGML_FA_PSPARSE_QB2") && atoi(getenv("GGML_FA_PSPARSE_QB2")) == 0);
        if (qb2 && G == 8 && DV % 8 == 0) {
            const int64_t QB2 = 2, nqb2 = (N + QB2 - 1) / QB2;
            for (int64_t i = next.fetch_add(1, std::memory_order_relaxed); i < nqb2; i = next.fetch_add(1, std::memory_order_relaxed)) {
                const int64_t qb = nqb2 - 1 - i, q0 = qb * QB2, qn = std::min<int64_t>(QB2, N - q0), nrow = qn * G;
                const uint16_t * mrows[2];
                for (int64_t qi = 0; qi < qn; qi++) mrows[qi] = (const uint16_t *) ((const char *) mask->data + (q0 + qi) * mask->nb[1]);
                int64_t nk = 0;
                const svuint32_t ninf16 = svdup_n_u32(0xFC00);
                for (int64_t j0 = 0; j0 < Nkv; j0 += 16) {
                    const svbool_t pj = svwhilelt_b32(j0, Nkv);
                    svbool_t live = svpfalse();
                    for (int64_t qi = 0; qi < qn; qi++) live = svorr_z(pj, live, svcmpne(pj, svld1uh_u32(pj, mrows[qi] + j0), ninf16));
                    if (!svptest_any(pj, live)) continue;
                    svst1_s32(svwhilelt_b32((int64_t) 0, (int64_t) svcntp_b32(pj, live)), kidx + nk, svcompact_s32(live, svindex_s32((int32_t) j0, 1)));
                    nk += (int64_t) svcntp_b32(pj, live);
                }
                ulive += nk; uunits++;
                for (int64_t kvh = 0; kvh < Hkv; kvh++) {
                    for (int r = 0; r < 16; r++) {
                        if (r < nrow) {
                            const float * qr = (const float *) ((const char *) q->data + (q0 + r / G) * q->nb[1] + (kvh * G + r % G) * q->nb[2]);
                            for (int64_t d = 0; d < DK; d++) QT[d * 16 + r] = qr[d];
                        } else for (int64_t d = 0; d < DK; d++) QT[d * 16 + r] = 0.0f;
                    }
                    memset(OT, 0, sizeof(float) * DV * 16);
                    v_f32 m0 = ninf, l0 = zero;
                    for (int64_t t0 = 0; t0 < nk; t0 += KVT) {
                        const int kvn = (int) std::min<int64_t>(KVT, nk - t0);
                        const int32_t * ix = kidx + t0;
                        for (int jj = 0; jj < kvn; jj++) {
                            const int64_t j = ix[jj];
                            ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) ((const char *) k->data + j * k->nb[1] + kvh * k->nb[2]), Kg + (size_t) jj * KR, DK);
                            ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) ((const char *) v->data + j * v->nb[1] + kvh * v->nb[2]), Vg + (size_t) jj * VS, DV);
                        }
                        for (int jj = kvn; jj < KVT; jj++) { memset(Kg + (size_t) jj * KR, 0, sizeof(float) * DK); memset(Vg + (size_t) jj * VS, 0, sizeof(float) * DV); }
                        for (int64_t qi = 0; qi < qn; qi++)
                            for (int jj = 0; jj < kvn; jj += 16) {
                                const svbool_t pg = svwhilelt_b32(jj, kvn);
                                const svuint32_t h = svld1uh_gather_s32index_u32(pg, mrows[qi], svld1_s32(pg, ix + jj));
                                svst1_f32(pg, mq + qi * KVT + jj, svcvt_f32_f16_x(pg, svreinterpret_f16_u32(h)));
                            }
                        for (int j = 0; j < KVT; j++)
                            for (int r = 0; r < 16; r++)
                                MT[j * 16 + r] = j >= kvn ? -INFINITY : (r < nrow ? mq[(r / G) * KVT + j] : 0.0f);
                        for (int jb = 0; jb < KVT; jb += 16) fa_t_qk16<16>(ST + jb * 16, QT, Kg + (size_t) jb * KR, KR, DK, c.scale, MT + jb * 16);
                        v_f32 tm0 = ninf;
                        for (int j = 0; j < KVT; j++) tm0 = svmax_f32_x(p, tm0, svld1_f32(p, ST + j * 16));
                        const v_f32 n0 = svmax_f32_x(p, m0, tm0);
                        const v_f32 s0 = svsel_f32(svcmpeq_f32(p, n0, ninf), zero, n0);
                        if (svptest_any(p, svcmpne_f32(p, n0, m0))) {
                            const v_f32 a0 = ggml_v_expf(p, svsub_f32_x(p, m0, s0));
                            l0 = svmul_f32_x(p, l0, a0);
                            for (int64_t d = 0; d < DV; d++) svst1_f32(p, OT + d * 16, svmul_f32_x(p, svld1_f32(p, OT + d * 16), a0));
                        }
                        m0 = n0;
                        for (int j = 0; j < KVT; j++) {
                            const v_f32 e0 = ggml_v_expf(p, svsub_f32_x(p, svld1_f32(p, ST + j * 16), s0));
                            svst1_f32(p, ST + j * 16, e0);
                            l0 = svadd_f32_x(p, l0, e0);
                        }
                        int64_t cb = 0;
                        for (; cb + 16 <= DV; cb += 16) fa_t_pv16<16>(OT + cb * 16, ST, Vg + cb, VS, kvn);
                        for (; cb + 8 <= DV; cb += 8) fa_t_pv16<8>(OT + cb * 16, ST, Vg + cb, VS, kvn);
                    }
                    float Mx[16], Ls[16];
                    svst1_f32(p, Mx, m0); svst1_f32(p, Ls, l0);
                    for (int r = 0; r < nrow; r++) {
                        for (int64_t d = 0; d < DV; d++) orow[d] = OT[d * 16 + r];
                        const int64_t iq1 = q0 + r / G, iq2 = kvh * G + r % G;
                        float L = Ls[r];
                        if (sinks) {
                            const float sk = ((const float *) sinks->data)[iq2];
                            float ms = 1.0f, vs = 1.0f;
                            if (sk > Mx[r]) { ms = Mx[r] == -INFINITY ? 0.0f : expf(Mx[r] - sk); ggml_vec_scale_f32((int) DV, orow, ms); } else { vs = expf(sk - Mx[r]); }
                            L = L * ms + vs;
                        }
                        ggml_vec_scale_f32((int) DV, orow, L == 0.0f ? 0.0f : 1.0f / L);
                        memcpy((char *) dst->data + (iq1 * c.H + iq2) * dst->nb[1], orow, sizeof(float) * DV);
                    }
                }
            }
            if (plog && ith == 0 && uunits) {
                static int calls2 = 0;
                if (calls2++ % 10 == 0) fprintf(stderr, "FA_PSPARSE: QB2 Nkv %lld N %lld: thread 0 units %lld, mean union %.0f keys\n",
                                                 (long long) Nkv, (long long) N, (long long) uunits, (double) ulive / uunits);
            }
            return;
        }
        for (int64_t i = next.fetch_add(1, std::memory_order_relaxed); i < nqb; i = next.fetch_add(1, std::memory_order_relaxed)) {
            const int64_t qb = nqb - 1 - i, q0 = qb * QB, qn = std::min<int64_t>(QB, N - q0), nrow = qn * G;
            // union of the visible keys of the block's queries
            const uint16_t * mrows[RQ];
            for (int64_t qi = 0; qi < qn; qi++) mrows[qi] = (const uint16_t *) ((const char *) mask->data + (q0 + qi) * mask->nb[1]);
            int64_t nk = 0;
            const svuint32_t ninf16 = svdup_n_u32(0xFC00);
            for (int64_t j0 = 0; j0 < Nkv; j0 += 16) {
                const svbool_t pj = svwhilelt_b32(j0, Nkv);
                svbool_t live = svpfalse();
                for (int64_t qi = 0; qi < qn; qi++) live = svorr_z(pj, live, svcmpne(pj, svld1uh_u32(pj, mrows[qi] + j0), ninf16));
                if (!svptest_any(pj, live)) continue;
                svst1_s32(svwhilelt_b32((int64_t) 0, (int64_t) svcntp_b32(pj, live)), kidx + nk, svcompact_s32(live, svindex_s32((int32_t) j0, 1)));
                nk += (int64_t) svcntp_b32(pj, live);
            }
            ulive += nk; uunits++;
            if (plog && ith == 0 && qn == QB) {
                // diagnosis: visible keys of one query and union of a query pair, vs the QB-block union nk
                for (int64_t j = 0; j < Nkv; j++) {
                    const bool a = mrows[0][j] != 0xFC00, b = QB > 1 && mrows[1][j] != 0xFC00;
                    u1 += a; u2 += a || b;
                }
            }
            for (int64_t kvh = 0; kvh < Hkv; kvh++) {
                for (int r = 0; r < 32; r++) {
                    if (r < nrow) {
                        const float * qr = (const float *) ((const char *) q->data + (q0 + r / G) * q->nb[1] + (kvh * G + r % G) * q->nb[2]);
                        for (int64_t d = 0; d < DK; d++) QT[d * 32 + r] = qr[d];
                    } else for (int64_t d = 0; d < DK; d++) QT[d * 32 + r] = 0.0f;
                }
                memset(OT, 0, sizeof(float) * DV * 32);
                v_f32 m0 = ninf, m1 = ninf, l0 = zero, l1 = zero;
                for (int64_t t0 = 0; t0 < nk; t0 += KVT) {
                    const int kvn = (int) std::min<int64_t>(KVT, nk - t0);
                    const int32_t * ix = kidx + t0;
                    for (int jj = 0; jj < kvn; jj++) {
                        const int64_t j = ix[jj];
                        ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) ((const char *) k->data + j * k->nb[1] + kvh * k->nb[2]), Kg + (size_t) jj * KR, DK);
                        ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) ((const char *) v->data + j * v->nb[1] + kvh * v->nb[2]), Vg + (size_t) jj * VS, DV);
                    }
                    for (int jj = kvn; jj < KVT; jj++) { memset(Kg + (size_t) jj * KR, 0, sizeof(float) * DK); memset(Vg + (size_t) jj * VS, 0, sizeof(float) * DV); }
                    // mask values at the tile's keys, per query (gather), then MT[j][r] (lanes of one query share its value)
                    for (int64_t qi = 0; qi < qn; qi++)
                        for (int jj = 0; jj < kvn; jj += 16) {
                            const svbool_t pg = svwhilelt_b32(jj, kvn);
                            const svuint32_t h = svld1uh_gather_s32index_u32(pg, mrows[qi], svld1_s32(pg, ix + jj));
                            svst1_f32(pg, mq + qi * KVT + jj, svcvt_f32_f16_x(pg, svreinterpret_f16_u32(h)));
                        }
                    for (int j = 0; j < KVT; j++)
                        for (int r = 0; r < 32; r++)
                            MT[j * 32 + r] = j >= kvn ? -INFINITY : (r < nrow ? mq[(r / G) * KVT + j] : 0.0f);
                    for (int jb = 0; jb < KVT; jb += 8) fa_t_qk<8>(ST + jb * 32, QT, Kg + (size_t) jb * KR, KR, DK, c.scale, MT + jb * 32, true);
                    v_f32 tm0 = ninf, tm1 = ninf;
                    for (int j = 0; j < KVT; j++) { tm0 = svmax_f32_x(p, tm0, svld1_f32(p, ST + j * 32)); tm1 = svmax_f32_x(p, tm1, svld1_f32(p, ST + j * 32 + 16)); }
                    const v_f32 n0 = svmax_f32_x(p, m0, tm0), n1 = svmax_f32_x(p, m1, tm1);
                    const v_f32 s0 = svsel_f32(svcmpeq_f32(p, n0, ninf), zero, n0), s1 = svsel_f32(svcmpeq_f32(p, n1, ninf), zero, n1);
                    if (svptest_any(p, svcmpne_f32(p, n0, m0)) || svptest_any(p, svcmpne_f32(p, n1, m1))) {
                        const v_f32 a0 = ggml_v_expf(p, svsub_f32_x(p, m0, s0)), a1 = ggml_v_expf(p, svsub_f32_x(p, m1, s1));
                        l0 = svmul_f32_x(p, l0, a0); l1 = svmul_f32_x(p, l1, a1);
                        for (int64_t d = 0; d < DV; d++) {
                            svst1_f32(p, OT + d * 32, svmul_f32_x(p, svld1_f32(p, OT + d * 32), a0));
                            svst1_f32(p, OT + d * 32 + 16, svmul_f32_x(p, svld1_f32(p, OT + d * 32 + 16), a1));
                        }
                    }
                    m0 = n0; m1 = n1;
                    for (int j = 0; j < KVT; j++) {
                        const v_f32 e0 = ggml_v_expf(p, svsub_f32_x(p, svld1_f32(p, ST + j * 32), s0));
                        const v_f32 e1 = ggml_v_expf(p, svsub_f32_x(p, svld1_f32(p, ST + j * 32 + 16), s1));
                        svst1_f32(p, ST + j * 32, e0); svst1_f32(p, ST + j * 32 + 16, e1);
                        l0 = svadd_f32_x(p, l0, e0); l1 = svadd_f32_x(p, l1, e1);
                    }
                    int64_t cb = 0;
                    for (; cb + 8 <= DV; cb += 8) fa_t_pv<8>(OT + cb * 32, ST, Vg + cb, VS, kvn);
                    for (; cb + 4 <= DV; cb += 4) fa_t_pv<4>(OT + cb * 32, ST, Vg + cb, VS, kvn);
                }
                float Mx[32], Ls[32];
                svst1_f32(p, Mx, m0); svst1_f32(p, Mx + 16, m1); svst1_f32(p, Ls, l0); svst1_f32(p, Ls + 16, l1);
                for (int r = 0; r < nrow; r++) {
                    for (int64_t d = 0; d < DV; d++) orow[d] = OT[d * 32 + r];
                    const int64_t iq1 = q0 + r / G, iq2 = kvh * G + r % G;
                    float L = Ls[r];
                    if (sinks) {
                        const float s = ((const float *) sinks->data)[iq2];
                        float ms = 1.0f, vs = 1.0f;
                        if (s > Mx[r]) { ms = Mx[r] == -INFINITY ? 0.0f : expf(Mx[r] - s); ggml_vec_scale_f32((int) DV, orow, ms); } else { vs = expf(s - Mx[r]); }
                        L = L * ms + vs;
                    }
                    ggml_vec_scale_f32((int) DV, orow, L == 0.0f ? 0.0f : 1.0f / L);
                    memcpy((char *) dst->data + (iq1 * c.H + iq2) * dst->nb[1], orow, sizeof(float) * DV);
                }
            }
        }
        if (plog && ith == 0 && uunits) {
            static int calls = 0;
            if (calls++ % 10 == 0) fprintf(stderr, "FA_PSPARSE: Nkv %lld N %lld: thread 0 units %lld, mean union %.0f keys (%.1f%% of Nkv); "
                                             "per query %.0f, per query pair %.0f\n",
                                             (long long) Nkv, (long long) N, (long long) uunits, (double) ulive / uunits, 100.0 * ulive / uunits / Nkv,
                                             (double) u1 / uunits, (double) u2 / uunits);
        }
        return;
    }

    uint8_t * w = (uint8_t *) (((uintptr_t) params->wdata + 255) & ~(uintptr_t) 255);
    float * Kt = (float *) w;                                   // [Hkv][DK][KS] (KS >= Npad), or FA-T: [Hkv][Npad][KR]
    float * Vf = (float *) (w + k_area(c));                     // [Hkv][Npad][VS]  (VS >= DV)
    uint8_t * ts = w + k_area(c) + align256(sizeof(float) * Hkv * Npad * VS);
    const int64_t ns0 = fa_nsplit(c, nth);
    const bool use_t = fa_t_on() && ns0 == 1 && RQ == 32 && DV % 8 == 0;
    const int64_t KR = c.KR;
    const bool grp = use_t && fa_grp_on() && Hkv >= 2 && Hkv <= 8 && nth % Hkv == 0 && nth / Hkv >= 4;
    const int gs = grp ? nth / (int) Hkv : nth, gk = grp ? ith / gs : 0, gi = grp ? ith % gs : ith;
    if (grp && ith == 0) for (int h = 0; h < Hkv; h++) g_fa_next[h].store(0, std::memory_order_relaxed);

    // ---- phase 1: convert K (transposed) and V to f32, zero padded to Npad
    if (ith == 0) ggml_threadpool_chunk_set(params->threadpool, nth);
    {
        const int64_t njb = Npad / 16, items = Hkv * njb;
        for (int64_t it = grp ? gk * njb + gi : ith; it < (grp ? (gk + 1) * njb : items); it += grp ? gs : nth) {
            const int64_t kvh = it / njb, jb = it % njb;
            float * kt = Kt + (size_t) kvh * DK * KS + jb * 16;
            for (int jj = 0; jj < 16; jj++) {
                const int64_t j = jb * 16 + jj;
                float * vr = Vf + ((size_t) kvh * Npad + j) * VS;
                if (j < Nkv) {
                    const ggml_fp16_t * kr = (const ggml_fp16_t *) ((const char *) k->data + j * k->nb[1] + kvh * k->nb[2]);
                    if (use_t) ggml_cpu_fp16_to_fp32(kr, Kt + ((size_t) kvh * Npad + j) * KR, DK);
                    else for (int64_t d = 0; d < DK; d++) kt[(size_t) d * KS + jj] = GGML_CPU_FP16_TO_FP32(kr[d]);
                    ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) ((const char *) v->data + j * v->nb[1] + kvh * v->nb[2]), vr, DV);
                } else {
                    if (use_t) memset(Kt + ((size_t) kvh * Npad + j) * KR, 0, sizeof(float) * DK);
                    else for (int64_t d = 0; d < DK; d++) kt[(size_t) d * KS + jj] = 0.0f;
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
        const float * kt = Kt + (size_t) kvh * DK * KS;
        const float * vf = Vf + (size_t) kvh * Npad * VS;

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
                    gemm_blk<8, 2, false>(S + (size_t) r0 * KVT + jc, KVT, Qs + (size_t) r0 * DK, (int) DK, kt + ic + jc, (int) KS, (int) DK);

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
                    gemm_blk<4, 4, true>(O + (size_t) r0 * DV + c0, (int) DV, S + (size_t) r0 * KVT, KVT, vf + (size_t) ic * VS + c0, (int) VS, KVT);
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


    // FA-T unit (see fa_t_on): lanes r = (query - q0) * G + head-in-group; QT [DK][32], ST [KVT][32] (scores, then P),
    // MT [KVT][32] (additive mask), OT [DV][32]; running max / sum per lane in registers. Leaves Mr / Lr; output via OT.
    // FA-T over NU units (consecutive query blocks of one KV head) at once, tile by tile: each 64-row K / V tile is streamed from
    // memory once for NU units (dsVY microbench: ~450 L2 misses per tile and unit at Nkv 8k, ~115 KB of the tile's 164 KB from
    // HBM; per-thread rate nearly independent of thread count, so latency-bound streaming, not contention). Unit u uses its own
    // scratch slot (sc + u * slot floats: Qs, S, Mk, O, Mr, Lr as for one unit); per unit the same operations as before
    // (bit-identical). GGML_SDOT_FA_NU (1..4, default 1)
    const size_t slot = thread_scratch(c) / sizeof(float) / FA_NU_MAX;
    auto run_units_t = [&](const int64_t * qbs, int nu, int64_t kvh) {
        const svbool_t p = svptrue_b32();
        const v_f32 ninf = svdup_n_f32(-INFINITY), zero = svdup_n_f32(0.0f);
        v_f32 m0[FA_NU_MAX], m1[FA_NU_MAX], l0[FA_NU_MAX], l1[FA_NU_MAX];
        int64_t q0s[FA_NU_MAX], nrows[FA_NU_MAX], ntl[FA_NU_MAX];
        const float * kf = Kt + (size_t) kvh * Npad * KR;
        const float * vf = Vf + (size_t) kvh * Npad * VS;
        const bool mrow_shared = mask && mask->ne[2] == 1;   // rows of one query share a mask row
        float mrow[KVT];
        int64_t icmax = 0;
        for (int u = 0; u < nu; u++) {
            float * QT = sc + u * slot, * OT = QT + (size_t) RQ * DK + 2 * RQ * KVT;
            const int64_t q0 = qbs[u] * QB, qn = std::min<int64_t>(QB, N - q0), nrow = qn * G;
            q0s[u] = q0; nrows[u] = nrow;
            for (int r = 0; r < 32; r++) {
                if (r < nrow) {
                    const float * qr = (const float *) ((const char *) q->data + (q0 + r / G) * q->nb[1] + (kvh * G + r % G) * q->nb[2]);
                    for (int64_t d = 0; d < DK; d++) QT[d * 32 + r] = qr[d];
                } else {
                    for (int64_t d = 0; d < DK; d++) QT[d * 32 + r] = 0.0f;
                }
            }
            memset(OT, 0, sizeof(float) * DV * 32);
            m0[u] = ninf; m1[u] = ninf; l0[u] = zero; l1[u] = zero;
            ntl[u] = Nkv; icmax = Nkv;
        }
        (void) ntl;
        for (int64_t ic = 0; ic < icmax; ic += KVT) {
            const int kvn = (int) std::min<int64_t>(KVT, Nkv - ic);
            for (int u = 0; u < nu; u++) {
                float * QT = sc + u * slot, * ST = QT + (size_t) RQ * DK, * MT = ST + RQ * KVT, * OT = MT + RQ * KVT;
                const int64_t q0 = q0s[u], nrow = nrows[u];
                auto mask_row = [&](int r) {
                    const int64_t iq1 = q0 + r / G, iq2 = kvh * G + r % G;
                    const ggml_fp16_t * mp = (const ggml_fp16_t *) ((const char *) mask->data + iq1 * mask->nb[1] + (iq2 % mask->ne[2]) * mask->nb[2]) + ic;
                    ggml_cpu_fp16_to_fp32(mp, mrow, kvn);
                };
                bool mt = false;
                if (mask) {
                    bool nz = false, live = false;
                    for (int r = 0; r < nrow; r++) {
                        if (mrow_shared && r % G) continue;
                        mask_row(r);
                        for (int j = 0; j < kvn; j++) { nz |= mrow[j] != 0.0f; live |= mrow[j] != -INFINITY; }
                    }
                    if (!live) continue;
                    if (nz) {
                        for (int r = 0; r < 32; r++) {
                            if (r < nrow) { if (!mrow_shared || r % G == 0) mask_row(r); }
                            else for (int j = 0; j < kvn; j++) mrow[j] = 0.0f;
                            for (int j = 0; j < kvn; j++) MT[j * 32 + r] = mrow[j];
                            for (int j = kvn; j < KVT; j++) MT[j * 32 + r] = -INFINITY;
                        }
                        mt = true;
                    }
                }
                if (!mt && kvn < KVT) {
                    for (int j = 0; j < KVT; j++) { const v_f32 v = j < kvn ? zero : ninf; svst1_f32(p, MT + j * 32, v); svst1_f32(p, MT + j * 32 + 16, v); }
                    mt = true;
                }
                // ---- S^T = scale * (Q K^T)^T (+ MT): blocks of 8 or 12 KV rows x 2 lane vectors
                if (fa_t_dc() > 0 && fa_t_dc() < DK) {
                    const int64_t dc = fa_t_dc();
                    for (int64_t d0 = 0; d0 < DK; d0 += dc) {
                        const int64_t dn = std::min<int64_t>(dc, DK - d0);
                        for (int jb = 0; jb < KVT; jb += 8)
                            fa_t_qk_part<8>(ST + jb * 32, QT + d0 * 32, kf + (size_t) (ic + jb) * KR + d0, KR, dn, d0 == 0, d0 + dn >= DK, c.scale, MT + jb * 32, mt);
                    }
                } else if (fa_t_blk() == 12) {
                    int jb = 0;
                    for (; jb + 12 <= KVT; jb += 12) fa_t_qk<12>(ST + jb * 32, QT, kf + (size_t) (ic + jb) * KR, KR, DK, c.scale, MT + jb * 32, mt);
                    for (; jb < KVT; jb += 4) fa_t_qk<4>(ST + jb * 32, QT, kf + (size_t) (ic + jb) * KR, KR, DK, c.scale, MT + jb * 32, mt);
                } else {
                    for (int jb = 0; jb < KVT; jb += 8) fa_t_qk<8>(ST + jb * 32, QT, kf + (size_t) (ic + jb) * KR, KR, DK, c.scale, MT + jb * 32, mt);
                }
                // ---- online softmax across the tile, vectorized over the 32 lanes
                v_f32 t0 = ninf, t1 = ninf;
                for (int j = 0; j < KVT; j++) { t0 = svmax_f32_x(p, t0, svld1_f32(p, ST + j * 32)); t1 = svmax_f32_x(p, t1, svld1_f32(p, ST + j * 32 + 16)); }
                const v_f32 n0 = svmax_f32_x(p, m0[u], t0), n1 = svmax_f32_x(p, m1[u], t1);
                const v_f32 s0 = svsel_f32(svcmpeq_f32(p, n0, ninf), zero, n0), s1 = svsel_f32(svcmpeq_f32(p, n1, ninf), zero, n1);
                if (svptest_any(p, svcmpne_f32(p, n0, m0[u])) || svptest_any(p, svcmpne_f32(p, n1, m1[u]))) {
                    const v_f32 a0 = ggml_v_expf(p, svsub_f32_x(p, m0[u], s0)), a1 = ggml_v_expf(p, svsub_f32_x(p, m1[u], s1));
                    l0[u] = svmul_f32_x(p, l0[u], a0); l1[u] = svmul_f32_x(p, l1[u], a1);
                    for (int64_t d = 0; d < DV; d++) {
                        svst1_f32(p, OT + d * 32, svmul_f32_x(p, svld1_f32(p, OT + d * 32), a0));
                        svst1_f32(p, OT + d * 32 + 16, svmul_f32_x(p, svld1_f32(p, OT + d * 32 + 16), a1));
                    }
                }
                m0[u] = n0; m1[u] = n1;
                v_f32 la = l0[u], lb = l1[u];
                for (int j = 0; j < KVT; j++) {
                    const v_f32 e0 = ggml_v_expf(p, svsub_f32_x(p, svld1_f32(p, ST + j * 32), s0));
                    const v_f32 e1 = ggml_v_expf(p, svsub_f32_x(p, svld1_f32(p, ST + j * 32 + 16), s1));
                    svst1_f32(p, ST + j * 32, e0); svst1_f32(p, ST + j * 32 + 16, e1);
                    la = svadd_f32_x(p, la, e0); lb = svadd_f32_x(p, lb, e1);
                }
                l0[u] = la; l1[u] = lb;
                // ---- O^T += V^T P^T: blocks of 8 or 12 output columns x 2 lane vectors
                {
                    const float * vr = vf + (size_t) ic * VS;
                    int64_t cb = 0;
                    if (fa_t_blk() == 12) for (; cb + 12 <= DV; cb += 12) fa_t_pv<12>(OT + cb * 32, ST, vr + cb, VS, kvn);
                    for (; cb + 8 <= DV; cb += 8) fa_t_pv<8>(OT + cb * 32, ST, vr + cb, VS, kvn);
                    for (; cb + 4 <= DV; cb += 4) fa_t_pv<4>(OT + cb * 32, ST, vr + cb, VS, kvn);
                }
            }
        }
        for (int u = 0; u < nu; u++) {
            float * Mru = sc + u * slot + (size_t) RQ * DK + 2 * RQ * KVT + (size_t) RQ * DV, * Lru = Mru + RQ;
            svst1_f32(p, Mru, m0[u]); svst1_f32(p, Mru + 16, m1[u]); svst1_f32(p, Lru, l0[u]); svst1_f32(p, Lru + 16, l1[u]);
        }
    };
    // finish the rows of unit slot u
    auto finish_units_t = [&](const int64_t * qbs, int nu, int64_t kvh) {
        for (int u = 0; u < nu; u++) {
            float * QT = sc + u * slot, * ST = QT + (size_t) RQ * DK, * OT = ST + 2 * RQ * KVT, * Mru = OT + (size_t) RQ * DV, * Lru = Mru + RQ;
            const int64_t nrow = std::min<int64_t>(QB, N - qbs[u] * QB) * G;
            for (int r = 0; r < nrow; r++) {
                for (int64_t d = 0; d < DV; d++) ST[d] = OT[d * 32 + r];
                finish_row(qbs[u], kvh, r, ST, Mru[r], Lru[r]);
            }
        }
    };
    auto run_unit_t = [&](int64_t qb, int64_t kvh) -> int64_t {
        run_units_t(&qb, 1, kvh);
        return std::min<int64_t>(QB, N - qb * QB) * G;
    };
    if (ns == 1 && use_t && grp && fa_sb_on() && gs % 12 == 0) {
        float * orow = S;
        const int ncmg = gs / 12, cl = gi / 12, lane = gi % 12;
        for (int64_t k = 0;; k++) {
            const int64_t i = (k * ncmg + cl) * 12 + lane;
            if ((k * ncmg + cl) * 12 >= nqb) break;
            if (i >= nqb) continue;
            const int64_t qb = nqb - 1 - i, kvh = gk;
            const int64_t nrow = run_unit_t(qb, kvh);
            for (int r = 0; r < nrow; r++) {
                for (int64_t d = 0; d < DV; d++) orow[d] = O[d * 32 + r];
                finish_row(qb, kvh, r, orow, Mr[r], Lr[r]);
            }
        }
        return;
    }
    if (ns == 1 && use_t && grp && fa_nu(Nkv) > 1) {
        const int nu = fa_nu(Nkv);
        for (int64_t i = g_fa_next[gk].fetch_add(nu, std::memory_order_relaxed); i < nqb; i = g_fa_next[gk].fetch_add(nu, std::memory_order_relaxed)) {
            int64_t qbs[FA_NU_MAX]; int n = 0;
            for (int k = 0; k < nu && i + k < nqb; k++) qbs[n++] = nqb - 1 - (i + k);
            run_units_t(qbs, n, gk);
            finish_units_t(qbs, n, gk);
        }
        return;
    }
    if (ns == 1 && use_t && grp) {
        float * orow = S;
        for (int64_t i = g_fa_next[gk].fetch_add(1, std::memory_order_relaxed); i < nqb; i = g_fa_next[gk].fetch_add(1, std::memory_order_relaxed)) {
            const int64_t qb = nqb - 1 - i, kvh = gk;
            const int64_t nrow = run_unit_t(qb, kvh);
            for (int r = 0; r < nrow; r++) {
                for (int64_t d = 0; d < DV; d++) orow[d] = O[d * 32 + r];
                finish_row(qb, kvh, r, orow, Mr[r], Lr[r]);
            }
        }
        return;
    }
    if (ns == 1 && use_t) {
        int cur = ith;
        float * orow = S;   // [DV] (S is free after a unit: KVT * 32 >= DV)
        while (cur < nunits) {
            const int64_t qb = nqb - 1 - cur / Hkv, kvh = cur % Hkv;
            const int64_t nrow = run_unit_t(qb, kvh);
            for (int r = 0; r < nrow; r++) {
                for (int64_t d = 0; d < DV; d++) orow[d] = O[d * 32 + r];
                finish_row(qb, kvh, r, orow, Mr[r], Lr[r]);
            }
            cur = ggml_threadpool_chunk_add(params->threadpool, 1);
        }
        return;
    }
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
// LI-T (GGML_LI_T=1): one token at a time, the heads as vector lanes (NV vectors of 16), JB key rows per block with broadcast
// loads: per (token, key) one horizontal sum instead of n_head dot products each ending in its own reduction (+ call). dsVV
// (pp8192): LIGHTNING_INDEXER 1.33 s of 23.3 s. Tokens are split over threads; the pooled keys (f32) stay in L2.
typedef v_f32 li_f32;
template <int NV>
static void li_t_token(const float * QT, int64_t D, const float * kb, size_t kstride, const float * wv, const ggml_fp16_t * mrow,
                       float * drow, int64_t nkv) {
    constexpr int JB = NV == 1 ? 16 : NV == 2 ? 8 : NV == 3 ? 5 : 4;
    const svbool_t p = svptrue_b32();
    li_f32 w[NV];
    for (int v = 0; v < NV; v++) w[v] = svld1_f32(p, wv + 16 * v);
    for (int64_t i0 = 0; i0 < nkv; i0 += JB) {
        const int jn = (int) std::min<int64_t>(JB, nkv - i0);
        bool any = false;
        for (int jj = 0; jj < jn; jj++) if (GGML_CPU_FP16_TO_FP32(mrow[i0 + jj]) != -INFINITY) { any = true; break; }
        if (!any) { for (int jj = 0; jj < jn; jj++) drow[i0 + jj] = -INFINITY; continue; }
        li_f32 acc[JB][NV];
        for (int jj = 0; jj < JB; jj++) for (int v = 0; v < NV; v++) acc[jj][v] = svdup_n_f32(0.0f);
        const float * k0 = kb + (size_t) i0 * kstride;
        if (jn == JB) {
            for (int64_t d = 0; d < D; d++) {
                li_f32 q[NV];
                for (int v = 0; v < NV; v++) q[v] = svld1_f32(p, QT + d * 16 * NV + 16 * v);
                for (int jj = 0; jj < JB; jj++) {
                    const li_f32 b = svdup_n_f32(k0[(size_t) jj * kstride + d]);
                    for (int v = 0; v < NV; v++) acc[jj][v] = svmla_f32_x(p, acc[jj][v], q[v], b);
                }
            }
        } else {
            for (int64_t d = 0; d < D; d++) {
                li_f32 q[NV];
                for (int v = 0; v < NV; v++) q[v] = svld1_f32(p, QT + d * 16 * NV + 16 * v);
                for (int jj = 0; jj < jn; jj++) {
                    const li_f32 b = svdup_n_f32(k0[(size_t) jj * kstride + d]);
                    for (int v = 0; v < NV; v++) acc[jj][v] = svmla_f32_x(p, acc[jj][v], q[v], b);
                }
            }
        }
        for (int jj = 0; jj < jn; jj++) {
            const float mv = GGML_CPU_FP16_TO_FP32(mrow[i0 + jj]);
            if (mv == -INFINITY) { drow[i0 + jj] = -INFINITY; continue; }
            li_f32 sv = svmul_f32_x(p, svmax_n_f32_x(p, acc[jj][0], 0.0f), w[0]);
            for (int v = 1; v < NV; v++) sv = svmla_f32_x(p, sv, svmax_n_f32_x(p, acc[jj][v], 0.0f), w[v]);
            drow[i0 + jj] = svaddv_f32(p, sv) + mv;
        }
    }
}
// LI-TB (GGML_LI_TB=1): with few heads (H = 4 here) LI-T fills only H of the 16 lanes. Put TB = 16/H tokens side by side in the
// lanes (lane = token * H + head): each broadcast key element feeds all 16 lanes, 16/H times the useful MACs per FMA. dsZh
// (pp4096 at d131072): LIGHTNING_INDEXER 1072 ms of a 3050 ms ubatch, 112 ms per layer for 1024 x 33344 pooled keys.
template <int TB, int HH>
static void li_tb_tokens(const float * QT, int64_t D, const float * kb, size_t kstride, const float * wv,
                         const ggml_fp16_t * const * mrow, float * const * drow, int64_t nkv) {
    static_assert(TB * HH == 16, "one vector");
    constexpr int JB = 16;
    const svbool_t p = svptrue_b32();
    const li_f32 w = svld1_f32(p, wv);
    const svuint32_t ix = svindex_u32(0, 1);
    for (int64_t i0 = 0; i0 < nkv; i0 += JB) {
        const int jn = (int) std::min<int64_t>(JB, nkv - i0);
        bool any = false;
        for (int tb = 0; tb < TB && !any; tb++)
            for (int jj = 0; jj < jn; jj++) if (GGML_CPU_FP16_TO_FP32(mrow[tb][i0 + jj]) != -INFINITY) { any = true; break; }
        if (!any) { for (int tb = 0; tb < TB; tb++) for (int jj = 0; jj < jn; jj++) drow[tb][i0 + jj] = -INFINITY; continue; }
        li_f32 acc[JB];
        for (int jj = 0; jj < JB; jj++) acc[jj] = svdup_n_f32(0.0f);
        const float * k0 = kb + (size_t) i0 * kstride;
        if (jn == JB) {
            for (int64_t d = 0; d < D; d++) {
                const li_f32 q = svld1_f32(p, QT + d * 16);
                for (int jj = 0; jj < JB; jj++) acc[jj] = svmla_f32_x(p, acc[jj], q, svdup_n_f32(k0[(size_t) jj * kstride + d]));
            }
        } else {
            for (int64_t d = 0; d < D; d++) {
                const li_f32 q = svld1_f32(p, QT + d * 16);
                for (int jj = 0; jj < jn; jj++) acc[jj] = svmla_f32_x(p, acc[jj], q, svdup_n_f32(k0[(size_t) jj * kstride + d]));
            }
        }
        for (int jj = 0; jj < jn; jj++) {
            const li_f32 sv = svmul_f32_x(p, svmax_n_f32_x(p, acc[jj], 0.0f), w);
            for (int tb = 0; tb < TB; tb++) {
                const float mv = GGML_CPU_FP16_TO_FP32(mrow[tb][i0 + jj]);
                const svbool_t pt = svand_b_z(p, svcmpge_n_u32(p, ix, (uint32_t) (tb * HH)), svcmplt_n_u32(p, ix, (uint32_t) ((tb + 1) * HH)));
                drow[tb][i0 + jj] = mv == -INFINITY ? -INFINITY : svaddv_f32(pt, sv) + mv;
            }
        }
    }
}
// LI-TB8 (GGML_LI_I8=1): LI-TB with int8 SDOT. Keys quantized once per node (per key row, symmetric, scale amax/127) into a shared
// scratch; per token group the 16 (token, head) query rows are quantized the same way and laid out [D/4][16 lanes][4 bytes], so one
// SDOT does 4 MACs per lane (4x the f32 FMLA rate). score = sum_h w_h relu(qs_h ks_j <q8_h, k8_j>)
template <int TB, int HH>
static void li_tb8_tokens(const int8_t * Q8, const float * qsv, int64_t D, const int8_t * k8, const float * ks, const float * wv,
                          const ggml_fp16_t * const * mrow, float * const * drow, int64_t nkv) {
    static_assert(TB * HH == 16, "one vector");
    constexpr int JB = 16;
    const svbool_t p = svptrue_b32(), p8 = svptrue_b8();
    const svfloat32_t w = svld1_f32(p, wv), qs = svld1_f32(p, qsv);
    const svuint32_t ix = svindex_u32(0, 1);
    const int64_t D4 = D / 4;
    for (int64_t i0 = 0; i0 < nkv; i0 += JB) {
        const int jn = (int) std::min<int64_t>(JB, nkv - i0);
        bool any = false;
        for (int tb = 0; tb < TB && !any; tb++)
            for (int jj = 0; jj < jn; jj++) if (GGML_CPU_FP16_TO_FP32(mrow[tb][i0 + jj]) != -INFINITY) { any = true; break; }
        if (!any) { for (int tb = 0; tb < TB; tb++) for (int jj = 0; jj < jn; jj++) drow[tb][i0 + jj] = -INFINITY; continue; }
        v_s32 acc[JB];
        for (int jj = 0; jj < JB; jj++) acc[jj] = svdup_n_s32(0);
        const int8_t * k0 = k8 + (size_t) i0 * D;
        for (int64_t d4 = 0; d4 < D4; d4++) {
            const svint8_t qv = svld1_s8(p8, Q8 + d4 * 64);
            for (int jj = 0; jj < jn; jj++) {
                int32_t kk; memcpy(&kk, k0 + (size_t) jj * D + d4 * 4, 4);
                acc[jj] = svdot_s32(acc[jj], qv, svreinterpret_s8_s32(svdup_n_s32(kk)));
            }
        }
        for (int jj = 0; jj < jn; jj++) {
            const svfloat32_t f = svmul_f32_x(p, svcvt_f32_s32_x(p, acc[jj]), svmul_n_f32_x(p, qs, ks[i0 + jj]));
            const svfloat32_t sv = svmul_f32_x(p, svmax_n_f32_x(p, f, 0.0f), w);
            for (int tb = 0; tb < TB; tb++) {
                const float mv = GGML_CPU_FP16_TO_FP32(mrow[tb][i0 + jj]);
                const svbool_t pt = svand_b_z(p, svcmpge_n_u32(p, ix, (uint32_t) (tb * HH)), svcmplt_n_u32(p, ix, (uint32_t) ((tb + 1) * HH)));
                drow[tb][i0 + jj] = mv == -INFINITY ? -INFINITY : svaddv_f32(pt, sv) + mv;
            }
        }
    }
}
// LI-TB8G (GGML_LI_I8=2): LI-TB8 with one scale per 32-element group of every query and key row (D/32 groups): q127's per-row int8
// indexer changed the top-k enough for KLD 0.0245 at 16k. Per group the int32 SDOT sums are scaled into an f32 accumulator.
template <int TB, int HH>
static void li_tb8g_tokens(const int8_t * Q8, const float * qsg, int64_t D, const int8_t * k8, const float * ksg, const float * wv,
                           const ggml_fp16_t * const * mrow, float * const * drow, int64_t nkv) {
    static_assert(TB * HH == 16, "one vector");
    constexpr int JB = 8;
    const svbool_t p = svptrue_b32(), p8 = svptrue_b8();
    const svfloat32_t w = svld1_f32(p, wv);
    const svuint32_t ix = svindex_u32(0, 1);
    const int64_t NGR = D / 32;
    for (int64_t i0 = 0; i0 < nkv; i0 += JB) {
        const int jn = (int) std::min<int64_t>(JB, nkv - i0);
        bool any = false;
        for (int tb = 0; tb < TB && !any; tb++)
            for (int jj = 0; jj < jn; jj++) if (GGML_CPU_FP16_TO_FP32(mrow[tb][i0 + jj]) != -INFINITY) { any = true; break; }
        if (!any) { for (int tb = 0; tb < TB; tb++) for (int jj = 0; jj < jn; jj++) drow[tb][i0 + jj] = -INFINITY; continue; }
        v_f32 accf[JB];
        for (int jj = 0; jj < JB; jj++) accf[jj] = svdup_n_f32(0.0f);
        const int8_t * k0 = k8 + (size_t) i0 * D;
        for (int64_t g = 0; g < NGR; g++) {
            v_s32 acc[JB];
            for (int jj = 0; jj < JB; jj++) acc[jj] = svdup_n_s32(0);
            for (int64_t d4 = g * 8; d4 < g * 8 + 8; d4++) {
                const svint8_t qv = svld1_s8(p8, Q8 + d4 * 64);
                for (int jj = 0; jj < jn; jj++) {
                    int32_t kk; memcpy(&kk, k0 + (size_t) jj * D + d4 * 4, 4);
                    acc[jj] = svdot_s32(acc[jj], qv, svreinterpret_s8_s32(svdup_n_s32(kk)));
                }
            }
            const svfloat32_t qs = svld1_f32(p, qsg + g * 16);
            for (int jj = 0; jj < jn; jj++)
                accf[jj] = svmla_f32_x(p, accf[jj], svcvt_f32_s32_x(p, acc[jj]), svmul_n_f32_x(p, qs, ksg[(size_t) (i0 + jj) * NGR + g]));
        }
        for (int jj = 0; jj < jn; jj++) {
            const svfloat32_t sv = svmul_f32_x(p, svmax_n_f32_x(p, accf[jj], 0.0f), w);
            for (int tb = 0; tb < TB; tb++) {
                const float mv = GGML_CPU_FP16_TO_FP32(mrow[tb][i0 + jj]);
                const svbool_t pt = svand_b_z(p, svcmpge_n_u32(p, ix, (uint32_t) (tb * HH)), svcmplt_n_u32(p, ix, (uint32_t) ((tb + 1) * HH)));
                drow[tb][i0 + jj] = mv == -INFINITY ? -INFINITY : svaddv_f32(pt, sv) + mv;
            }
        }
    }
}
// LI-D4 (GGML_LI_DEC4=1, default off: slower, q132): decode-path indexer for H = 4 heads. LI-T puts the heads in the lanes, so a decode row
// uses 4 of 16 lanes. Here the head dimension is in the lanes: per key and head 8 FMAs over D = 128, then one lane sum; 4 keys
// x 4 heads = 16 accumulators per step. dsZX/dsZb: decode at d131k 15.3 ms per token vs 11.2 at d4k, the indexer ~2.1 ms of it
template <int HH>
static void li_dec_keys(const float * Q, int64_t D, const float * kb, size_t kstride, const float * wv,
                        const ggml_fp16_t * mrow, float * drow, int64_t nkv) {
    constexpr int JB = 4;
    const svbool_t p = svptrue_b32();
    for (int64_t j0 = 0; j0 < nkv; j0 += JB) {
        const int jn = (int) std::min<int64_t>(JB, nkv - j0);
        float mv[JB]; bool any = false;
        for (int jj = 0; jj < jn; jj++) { mv[jj] = GGML_CPU_FP16_TO_FP32(mrow[j0 + jj]); any |= mv[jj] != -INFINITY; }
        if (!any) { for (int jj = 0; jj < jn; jj++) drow[j0 + jj] = -INFINITY; continue; }
        v_f32 acc[JB][HH];
        for (int jj = 0; jj < JB; jj++) for (int h = 0; h < HH; h++) acc[jj][h] = svdup_n_f32(0.0f);
        for (int64_t d = 0; d < D; d += 16) {
            v_f32 qv[HH];
            for (int h = 0; h < HH; h++) qv[h] = svld1_f32(p, Q + h * D + d);
            for (int jj = 0; jj < jn; jj++) {
                const v_f32 kv = svld1_f32(p, kb + (size_t) (j0 + jj) * kstride + d);
                for (int h = 0; h < HH; h++) acc[jj][h] = svmla_f32_x(p, acc[jj][h], kv, qv[h]);
            }
        }
        for (int jj = 0; jj < jn; jj++) {
            if (mv[jj] == -INFINITY) { drow[j0 + jj] = -INFINITY; continue; }
            float sc = 0.0f;
            for (int h = 0; h < HH; h++) sc += wv[h] * std::max(0.0f, svaddv_f32(p, acc[jj][h]));
            drow[j0 + jj] = sc + mv[jj];
        }
    }
}
static inline float li_q8_row(const float * x, int64_t n, int8_t * out, int64_t stride) {
    float amax = 0.0f;
    for (int64_t i = 0; i < n; i++) amax = std::max(amax, fabsf(x[i]));
    const float sc = amax / 127.0f, inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    for (int64_t i = 0; i < n; i++) out[i * stride] = (int8_t) lrintf(x[i] * inv);
    return sc;
}
// LI-GEMM: 32 heads (2 vectors, panel Q[d][32]) x 12 keys (K[d][16], 12 used) at a time: 24 accumulators, 14 loads for 24 FMLAs per d.
// The per-token kernel above keeps 4 x 4 or 8 x 2 in arrays and ran at a quarter of the peak at H = 64 (NemoChonk, p053: 1.6 TFLOPS).
// out[j] += sum_h w_h relu(acc)
static __attribute__((noinline)) void li_gemm_2x12(const float * Q, const float * K, int64_t D, const float * wv, float * out) {
    const svbool_t p = svptrue_b32();
    const v_f32 z = svdup_n_f32(0.0f);
    v_f32 a0 = z, a1 = z, a2 = z, a3 = z, a4 = z, a5 = z, a6 = z, a7 = z, a8 = z, a9 = z, a10 = z, a11 = z;
    v_f32 b0 = z, b1 = z, b2 = z, b3 = z, b4 = z, b5 = z, b6 = z, b7 = z, b8 = z, b9 = z, b10 = z, b11 = z;
#define LI_ALL(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11)
    for (int64_t d = 0; d < D; d++, Q += 32, K += 16) {
        const v_f32 q0 = svld1_f32(p, Q), q1 = svld1_f32(p, Q + 16);
#define LI_S(j) { const v_f32 k = svdup_n_f32(K[j]); a##j = svmla_f32_x(p, a##j, q0, k); b##j = svmla_f32_x(p, b##j, q1, k); }
        LI_ALL(LI_S)
#undef LI_S
    }
    const v_f32 w0 = svld1_f32(p, wv), w1 = svld1_f32(p, wv + 16);
#define LI_E(j) out[j] += svaddv_f32(p, svmla_f32_x(p, svmul_f32_x(p, svmax_n_f32_x(p, a##j, 0.0f), w0), svmax_n_f32_x(p, b##j, 0.0f), w1));
    LI_ALL(LI_E)
#undef LI_E
#undef LI_ALL
}
static inline void li_transpose16(const float * in, size_t is, float * out) {   // 16 rows, stride is -> out[16][16]
    const svbool_t pg = svptrue_b32();
    v_f32 r0 = svld1_f32(pg, in), r1 = svld1_f32(pg, in + is), r2 = svld1_f32(pg, in + 2 * is), r3 = svld1_f32(pg, in + 3 * is);
    v_f32 r4 = svld1_f32(pg, in + 4 * is), r5 = svld1_f32(pg, in + 5 * is), r6 = svld1_f32(pg, in + 6 * is), r7 = svld1_f32(pg, in + 7 * is);
    v_f32 r8 = svld1_f32(pg, in + 8 * is), r9 = svld1_f32(pg, in + 9 * is), ra = svld1_f32(pg, in + 10 * is), rb = svld1_f32(pg, in + 11 * is);
    v_f32 rc = svld1_f32(pg, in + 12 * is), rd = svld1_f32(pg, in + 13 * is), re = svld1_f32(pg, in + 14 * is), rf = svld1_f32(pg, in + 15 * is);
    for (int i = 0; i < 4; i++) {   // perfect shuffle of row i with row i + 8, four times
        const v_f32 t0 = svzip1_f32(r0, r8), t1 = svzip2_f32(r0, r8), t2 = svzip1_f32(r1, r9), t3 = svzip2_f32(r1, r9);
        const v_f32 t4 = svzip1_f32(r2, ra), t5 = svzip2_f32(r2, ra), t6 = svzip1_f32(r3, rb), t7 = svzip2_f32(r3, rb);
        const v_f32 t8 = svzip1_f32(r4, rc), t9 = svzip2_f32(r4, rc), ta = svzip1_f32(r5, rd), tb = svzip2_f32(r5, rd);
        const v_f32 tc = svzip1_f32(r6, re), td = svzip2_f32(r6, re), te = svzip1_f32(r7, rf), tf = svzip2_f32(r7, rf);
        r0 = t0; r1 = t1; r2 = t2; r3 = t3; r4 = t4; r5 = t5; r6 = t6; r7 = t7; r8 = t8; r9 = t9; ra = ta; rb = tb; rc = tc; rd = td; re = te; rf = tf;
    }
    svst1_f32(pg, out, r0); svst1_f32(pg, out + 16, r1); svst1_f32(pg, out + 32, r2); svst1_f32(pg, out + 48, r3);
    svst1_f32(pg, out + 64, r4); svst1_f32(pg, out + 80, r5); svst1_f32(pg, out + 96, r6); svst1_f32(pg, out + 112, r7);
    svst1_f32(pg, out + 128, r8); svst1_f32(pg, out + 144, r9); svst1_f32(pg, out + 160, ra); svst1_f32(pg, out + 176, rb);
    svst1_f32(pg, out + 192, rc); svst1_f32(pg, out + 208, rd); svst1_f32(pg, out + 224, re); svst1_f32(pg, out + 240, rf);
}
// LI-16 (GGML_LI_H16, default on): prompts, 4 heads: fp16, 8 tokens x 4 heads in a vector, 16 keys at once. s056: 7.7 ms per call for 512 tokens and 16k pooled keys, 18% of the f32 peak: a predicated
// horizontal sum and a scalar conversion of the mask for every token and key took longer than the products. Here the 128 scores of 8 tokens x 16 keys are summed up and sorted by pairs of vectors
static bool li_h16_on() { static const bool v = fa_f16() && fa_env("GGML_LI_H16", 1) != 0; return v; }
static inline v_f32 li_pr(v_f32 a, v_f32 b) { return svadd_f32_x(svptrue_b32(), svuzp1_f32(a, b), svuzp2_f32(a, b)); }
static void li_h16(const float16_t * Q, int64_t D, const float16_t * K, const float * wv, const uint16_t * const * mrow, float * const * drow, int64_t i0, int jn, int tn) {
    const svbool_t p = svptrue_b16(), p32 = svptrue_b32(), pj = svwhilelt_b32(0, jn); const v_f32 w0 = svld1_f32(p32, wv), w1 = svld1_f32(p32, wv + 16);
    svbool_t any = svpfalse_b();
    for (int t = 0; t < tn; t++) any = svorr_b_z(p32, any, svcmpne_n_u32(pj, svld1uh_u32(pj, mrow[t] + i0), 0xFC00));
    if (!svptest_any(p32, any)) { for (int t = 0; t < tn; t++) svst1_f32(pj, drow[t] + i0, svdup_n_f32(-INFINITY)); return; }
    alignas(256) float A[16][32]; memset(A, 0, sizeof(A));
    for (int64_t d0 = 0; d0 < D; d0 += 64) {
        v_f16 a[16]; _Pragma("GCC unroll 16") for (int j = 0; j < 16; j++) a[j] = svdup_n_f16(0.0f);
        for (int64_t d = d0; d < d0 + 64; d++) { const v_f16 q = svld1_f16(p, Q + d * 32); _Pragma("GCC unroll 16") for (int j = 0; j < 16; j++) a[j] = svmla_f16_x(p, a[j], q, svdup_n_f16(K[j * D + d])); }
        _Pragma("GCC unroll 16") for (int j = 0; j < 16; j++) { svst1_f32(p32, A[j], svadd_f32_x(p32, svld1_f32(p32, A[j]), svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svunpklo_u32(svreinterpret_u16_f16(a[j]))))));
            svst1_f32(p32, A[j] + 16, svadd_f32_x(p32, svld1_f32(p32, A[j] + 16), svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svunpkhi_u32(svreinterpret_u16_f16(a[j])))))); }
    }
    for (int x = 0; x < 2; x++) {   // tokens 4 x .. 4 x + 3
        if (4 * x >= tn) break;
        const v_f32 w = x ? w1 : w0; v_f32 r[4];
        _Pragma("GCC unroll 4") for (int i = 0; i < 4; i++) { v_f32 b[4]; _Pragma("GCC unroll 4") for (int j = 0; j < 4; j++) b[j] = svmul_f32_x(p32, svmax_n_f32_x(p32, svld1_f32(p32, A[4 * i + j] + 16 * x), 0.0f), w); r[i] = li_pr(li_pr(b[0], b[1]), li_pr(b[2], b[3])); }   // [key][token]
        const v_f32 e0 = svuzp1_f32(r[0], r[1]), e1 = svuzp1_f32(r[2], r[3]), o0 = svuzp2_f32(r[0], r[1]), o1 = svuzp2_f32(r[2], r[3]);
        const v_f32 t[4] = { svuzp1_f32(e0, e1), svuzp1_f32(o0, o1), svuzp2_f32(e0, e1), svuzp2_f32(o0, o1) };
        for (int i = 0; i < 4 && 4 * x + i < tn; i++) { const int n = 4 * x + i; svst1_f32(pj, drow[n] + i0, svadd_f32_x(p32, t[i], svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(pj, mrow[n] + i0))))); }
    }
}
constexpr int64_t LI_TG = 8;   // ggml-cpu.c reserves LI_TG more per-thread areas when the keys are f16
static bool li_f16_on() { static const bool v = !(getenv("GGML_LI_F16") && atoi(getenv("GGML_LI_F16")) == 0); return v; }
static inline void li_f16_row(const ggml_fp16_t * x, int64_t D, float * out) {
    const svbool_t p = svptrue_b32();
    for (int64_t d = 0; d < D; d += 16) {
        const svbool_t pd = svwhilelt_b32(d, D);
        svst1_f32(pd, out + d, svcvt_f32_f16_x(p, svreinterpret_f16_u32(svld1uh_u32(pd, (const uint16_t *) (x + d)))));
    }
}
extern "C" bool ggml_li_sve_try(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    // dsVX: indexer op 16x faster (test-li 26.3 -> 1.65 ms), pp8192 685.3 vs 660.7, pp4096 796.0 vs 779.1, pp2048 868.5 vs 859.9,
    // KLD 0.000000 (8 x 512): default on; GGML_LI_T=0: stock loop
    static const bool on = !(getenv("GGML_LI_T") && atoi(getenv("GGML_LI_T")) == 0);
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * w = dst->src[2], * m = dst->src[3];
    const ggml_tensor * kidx = dst->src[4];   // ggml_lightning_indexer_ind: key j is row kidx[j] of k ([D, rows], F32 or F16)
    const int64_t D = q->ne[0], H = q->ne[1], T = q->ne[2], S = q->ne[3], NKV = kidx ? kidx->ne[0] : k->ne[2];
    if (kidx) {
        // keys read in place: the decode path below (few tokens); a prompt keeps the gathered form (the graph's choice)
        if (!on || (k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_F16) || T >= 16 || S != 1 || H > 64 || H < 1 || D > 256) return false;
    } else if (!on || H > 64 || H < 1) return false;
    else if (k->type == GGML_TYPE_F16) {   // NemoChonk's key cache follows the type of the KV cache (p052: the generic loop, 57 ms per call at 5k keys)
        if (!li_f16_on() || k->nb[0] != sizeof(ggml_fp16_t) || D > 256) return false;
    } else if (k->type != GGML_TYPE_F32 || k->nb[0] != sizeof(float)) return false;
    const bool kf16 = !kidx && k->type == GGML_TYPE_F16;
    const int NV = (int) ((H + 15) / 16);
    const int ith = params->ith, nth = params->nth;
    float * QT = (float *) params->wdata + (size_t) ith * (D * 16 * NV + 16 * NV + 64);
    float * wv = QT + D * 16 * NV;
    const int64_t NT = S * T;
    if (li_h16_on() && !kidx && H == 4 && T >= 16 && D % 64 == 0 && D <= 256 && svcnth() == 32) {
        constexpr int64_t TG = 16;   // tokens of a unit: two vectors of 8 share the converted keys
        const int64_t NGs = (T + TG - 1) / TG, NG = S * NGs, C = std::max<int64_t>(1, std::min<int64_t>((8 * nth + NG - 1) / NG, (NKV + 255) / 256)), NU = NG * C;
        const fz16 fz; alignas(256) float16_t Q[2][256 * 32], K[16 * 256]; alignas(256) float wt[2][32]; int64_t have = -1; const svbool_t p32 = svptrue_b32();
        for (int64_t u = (NU * ith) / nth; u < (NU * (ith + 1)) / nth; u++) {
            const int64_t g = u / C, cc = u % C, s = g / NGs, t0 = (g % NGs) * TG, tn = std::min<int64_t>(TG, T - t0);
            const int64_t k0 = (NKV * cc / C) & ~(int64_t) 15, k1 = cc == C - 1 ? NKV : ((NKV * (cc + 1) / C) & ~(int64_t) 15);
            const uint16_t * mr[TG]; float * dr[TG];
            for (int64_t t = 0; t < tn; t++) { mr[t] = (const uint16_t *) ((const char *) m->data + (t0 + t) * m->nb[1] + (s % m->ne[3]) * m->nb[3]); dr[t] = (float *) ((char *) dst->data + (t0 + t) * dst->nb[1] + s * dst->nb[3]); }
            if (have != g) { have = g; memset(Q, 0, sizeof(Q)); memset(wt, 0, sizeof(wt));
                for (int64_t t = 0; t < tn; t++) for (int64_t h = 0; h < 4; h++) { const float * qr = (const float *) ((const char *) q->data + h * q->nb[1] + (t0 + t) * q->nb[2] + s * q->nb[3]); const int64_t l = (t % 8) * 4 + h;
                    for (int64_t d = 0; d < D; d++) Q[t / 8][d * 32 + l] = (float16_t) qr[d]; wt[t / 8][l] = ((const float *) ((const char *) w->data + (t0 + t) * w->nb[1] + s * w->nb[3]))[h]; } }
            for (int64_t i0 = k0; i0 < k1; i0 += 16) {
                const int jn = (int) std::min<int64_t>(16, k1 - i0);
                for (int j = 0; j < 16; j++) { const char * kr = (const char *) k->data + (i0 + std::min(j, jn - 1)) * k->nb[2] + s * k->nb[3];
                    if (kf16) memcpy(K + j * D, kr, (size_t) D * 2); else for (int64_t d = 0; d < D; d += 16) svst1h_u32(p32, (uint16_t *) (K + j * D + d), svreinterpret_u32_f16(svcvt_f16_f32_x(p32, svld1_f32(p32, (const float *) kr + d)))); }
                for (int64_t b = 0; b * 8 < tn; b++) li_h16(Q[b], D, K, wt[b], mr + b * 8, dr + b * 8, i0, jn, (int) std::min<int64_t>(8, tn - b * 8));
            }
        }
        return true;
    }
    static const bool tb_on = !(getenv("GGML_LI_TB") && atoi(getenv("GGML_LI_TB")) == 0);
    if (tb_on && !kf16 && (H == 4 || H == 8 || H == 2) && T >= 16) {
        // token groups of TB = 16/H (per stream), each group's keys in C chunks of whole 16-key groups for balance
        const int TBn = (int) (16 / H);
        const int64_t NGs = T / TBn, NG = S * NGs;            // full groups; the tail tokens go through LI-T below
        const int64_t C = std::max<int64_t>(1, std::min<int64_t>((8 * nth + NG - 1) / NG, (NKV + 255) / 256));
        const int64_t NU = NG * C;
        static const int i8 = getenv("GGML_LI_I8") ? atoi(getenv("GGML_LI_I8")) : 0;
        if (i8 && D % 32 == 0 && D <= 256) {
            const bool grp = i8 == 2;
            const int64_t NGR = grp ? D / 32 : 1;
            // keys -> int8 once per node, all threads; scratch after the per-thread areas (ggml-cpu.c plan)
            int8_t * k8all = (int8_t *) (((uintptr_t) ((float *) params->wdata + (size_t) nth * (D * 64 + 128 + D)) + 255) & ~(uintptr_t) 255);
            float * ksall = (float *) (k8all + (size_t) D * NKV * S);
            for (int64_t r = ith; r < NKV * S; r += nth) {
                const int64_t s = r / NKV, j = r % NKV;
                const float * kr = (const float *) ((const char *) k->data + j * k->nb[2] + s * k->nb[3]);
                if (grp) for (int64_t g = 0; g < NGR; g++) ksall[r * NGR + g] = li_q8_row(kr + g * 32, 32, k8all + (size_t) r * D + g * 32, 1);
                else ksall[r] = li_q8_row(kr, D, k8all + (size_t) r * D, 1);
            }
            ggml_barrier(params->threadpool);
            int8_t * Q8 = (int8_t *) QT;                       // [D/4][16][4] bytes = D*16 <= D*16*NV floats
            float * qsv = wv + 16;                             // 16 scales, or 16 x NGR group scales (inside the thread's area)
            for (int64_t u = (NU * ith) / nth; u < (NU * (ith + 1)) / nth; u++) {
                const int64_t g = u / C, cc = u % C, s = g / NGs, t0 = (g % NGs) * TBn;
                const int64_t k0 = C == 1 ? 0 : ((NKV * cc / C) & ~(int64_t) 15), k1 = (C == 1 || cc == C - 1) ? NKV : ((NKV * (cc + 1) / C) & ~(int64_t) 15);
                if (k1 <= k0) continue;
                const ggml_fp16_t * mr[16]; float * dr[16];
                for (int tb = 0; tb < TBn; tb++) {
                    const int64_t t = t0 + tb;
                    for (int64_t h = 0; h < H; h++) {
                        const int lane = (int) (tb * H + h);
                        const float * qr = (const float *) ((const char *) q->data + h * q->nb[1] + t * q->nb[2] + s * q->nb[3]);
                        // lane's bytes: Q8[d4*64 + lane*4 + (d % 4)]
                        const int64_t gl = grp ? 32 : D;
                        for (int64_t g = 0; g < NGR; g++) {
                            float amax = 0.0f; for (int64_t d = g * gl; d < (g + 1) * gl; d++) amax = std::max(amax, fabsf(qr[d]));
                            const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
                            qsv[g * 16 + lane] = amax / 127.0f;
                            for (int64_t d = g * gl; d < (g + 1) * gl; d++) Q8[(d / 4) * 64 + lane * 4 + (d % 4)] = (int8_t) lrintf(qr[d] * inv);
                        }
                        wv[lane] = ((const float *) ((const char *) w->data + t * w->nb[1] + s * w->nb[3]))[h];
                    }
                    mr[tb] = (const ggml_fp16_t *) ((const char *) m->data + t * m->nb[1] + (s % m->ne[3]) * m->nb[3]) + k0;
                    dr[tb] = (float *) ((char *) dst->data + t * dst->nb[1] + s * dst->nb[3]) + k0;
                }
                const int8_t * k8 = k8all + ((size_t) s * NKV + k0) * D;
                const float * ks = ksall + ((size_t) s * NKV + k0) * NGR;
                if (grp) {
                    switch (TBn) {
                        case 4: li_tb8g_tokens<4, 4>(Q8, qsv, D, k8, ks, wv, mr, dr, k1 - k0); break;
                        case 2: li_tb8g_tokens<2, 8>(Q8, qsv, D, k8, ks, wv, mr, dr, k1 - k0); break;
                        default: li_tb8g_tokens<8, 2>(Q8, qsv, D, k8, ks, wv, mr, dr, k1 - k0); break;
                    }
                    continue;
                }
                switch (TBn) {
                    case 4: li_tb8_tokens<4, 4>(Q8, qsv, D, k8, ks, wv, mr, dr, k1 - k0); break;
                    case 2: li_tb8_tokens<2, 8>(Q8, qsv, D, k8, ks, wv, mr, dr, k1 - k0); break;
                    default: li_tb8_tokens<8, 2>(Q8, qsv, D, k8, ks, wv, mr, dr, k1 - k0); break;
                }
            }
            if (NGs * TBn == T) return true;
            // tail tokens: f32 LI-T below (QT is reused)
            for (int64_t u = ith; u < S * (T - NGs * TBn); u += nth) {
                const int64_t s = u / (T - NGs * TBn), t = NGs * TBn + u % (T - NGs * TBn);
                for (int64_t h = 0; h < 16 * NV; h++) {
                    if (h < H) {
                        const float * qr = (const float *) ((const char *) q->data + h * q->nb[1] + t * q->nb[2] + s * q->nb[3]);
                        for (int64_t d = 0; d < D; d++) QT[d * 16 * NV + h] = qr[d];
                        wv[h] = ((const float *) ((const char *) w->data + t * w->nb[1] + s * w->nb[3]))[h];
                    } else { for (int64_t d = 0; d < D; d++) QT[d * 16 * NV + h] = 0.0f; wv[h] = 0.0f; }
                }
                const float * kb = (const float *) ((const char *) k->data + s * k->nb[3]);
                const ggml_fp16_t * mrow = (const ggml_fp16_t *) ((const char *) m->data + t * m->nb[1] + (s % m->ne[3]) * m->nb[3]);
                float * drow = (float *) ((char *) dst->data + t * dst->nb[1] + s * dst->nb[3]);
                li_t_token<1>(QT, D, kb, k->nb[2] / sizeof(float), wv, mrow, drow, NKV);
            }
            return true;
        }
        // dynamic unit queue (GGML_LI_TB_DYN=1; default off, q124): dsZl had one thread 10% behind the mean on every indexer node (34.1 vs
        // 30.8 ms) with the static split
        static const bool dyn = getenv("GGML_LI_TB_DYN") && atoi(getenv("GGML_LI_TB_DYN")) != 0;   // q124: indexer 319 -> 349 ms with it: off
        static std::atomic<int64_t> li_next{0};
        if (dyn) {
            if (ith == 0) li_next.store(0, std::memory_order_relaxed);
            ggml_barrier(params->threadpool);
        }
        for (int64_t u = dyn ? li_next.fetch_add(1, std::memory_order_relaxed) : (NU * ith) / nth;
             dyn ? u < NU : u < (NU * (ith + 1)) / nth;
             u = dyn ? li_next.fetch_add(1, std::memory_order_relaxed) : u + 1) {
            const int64_t g = u / C, cc = u % C, s = g / NGs, t0 = (g % NGs) * TBn;
            const int64_t k0 = C == 1 ? 0 : ((NKV * cc / C) & ~(int64_t) 15), k1 = (C == 1 || cc == C - 1) ? NKV : ((NKV * (cc + 1) / C) & ~(int64_t) 15);
            if (k1 <= k0) continue;
            const ggml_fp16_t * mr[16]; float * dr[16];
            for (int tb = 0; tb < TBn; tb++) {
                const int64_t t = t0 + tb;
                for (int64_t h = 0; h < H; h++) {
                    const float * qr = (const float *) ((const char *) q->data + h * q->nb[1] + t * q->nb[2] + s * q->nb[3]);
                    for (int64_t d = 0; d < D; d++) QT[d * 16 + tb * H + h] = qr[d];
                    wv[tb * H + h] = ((const float *) ((const char *) w->data + t * w->nb[1] + s * w->nb[3]))[h];
                }
                mr[tb] = (const ggml_fp16_t *) ((const char *) m->data + t * m->nb[1] + (s % m->ne[3]) * m->nb[3]) + k0;
                dr[tb] = (float *) ((char *) dst->data + t * dst->nb[1] + s * dst->nb[3]) + k0;
            }
            const float * kb = (const float *) ((const char *) k->data + s * k->nb[3]) + (size_t) k0 * (k->nb[2] / sizeof(float));
            const size_t kstride = k->nb[2] / sizeof(float);
            switch (TBn) {
                case 4: li_tb_tokens<4, 4>(QT, D, kb, kstride, wv, mr, dr, k1 - k0); break;
                case 2: li_tb_tokens<2, 8>(QT, D, kb, kstride, wv, mr, dr, k1 - k0); break;
                default: li_tb_tokens<8, 2>(QT, D, kb, kstride, wv, mr, dr, k1 - k0); break;
            }
        }
        if (NGs * TBn == T) return true;
        // tail tokens: LI-T, one token per unit
        for (int64_t u = ith; u < S * (T - NGs * TBn); u += nth) {
            const int64_t s = u / (T - NGs * TBn), t = NGs * TBn + u % (T - NGs * TBn);
            for (int64_t h = 0; h < 16 * NV; h++) {
                if (h < H) {
                    const float * qr = (const float *) ((const char *) q->data + h * q->nb[1] + t * q->nb[2] + s * q->nb[3]);
                    for (int64_t d = 0; d < D; d++) QT[d * 16 * NV + h] = qr[d];
                    wv[h] = ((const float *) ((const char *) w->data + t * w->nb[1] + s * w->nb[3]))[h];
                } else { for (int64_t d = 0; d < D; d++) QT[d * 16 * NV + h] = 0.0f; wv[h] = 0.0f; }
            }
            const float * kb = (const float *) ((const char *) k->data + s * k->nb[3]);
            const ggml_fp16_t * mrow = (const ggml_fp16_t *) ((const char *) m->data + t * m->nb[1] + (s % m->ne[3]) * m->nb[3]);
            float * drow = (float *) ((char *) dst->data + t * dst->nb[1] + s * dst->nb[3]);
            li_t_token<1>(QT, D, kb, k->nb[2] / sizeof(float), wv, mrow, drow, NKV);
        }
        return true;
    }
    // GGML_LI_GEMM (default 1): f16 keys, prompts, 32 or 64 heads
    static const bool gemm_on = !(getenv("GGML_LI_GEMM") && atoi(getenv("GGML_LI_GEMM")) == 0);
    if (kf16 && gemm_on && T >= 16 && (H == 32 || H == 64) && D % 16 == 0) {
        float * QG = (float *) (((uintptr_t) ((float *) params->wdata + (size_t) nth * (D * 64 + 128) + (size_t) ith * LI_TG * (D * 64 + 128)) + 255) & ~(uintptr_t) 255);
        const int64_t NP = H / 32, NGs = (T + LI_TG - 1) / LI_TG, NG = S * NGs, NKT = (NKV + 11) / 12;   // panels per token, token groups, key tiles
        const int64_t C = std::max<int64_t>(1, std::min<int64_t>((8 * nth + NG - 1) / NG, NKT)), NU = NG * C;
        const size_t ps = (size_t) D * 32;
        int64_t have = -1;
        alignas(256) float rows[16 * 256], tile[16 * 256];
        memset(rows, 0, sizeof(rows));
        for (int64_t u = (NU * ith) / nth; u < (NU * (ith + 1)) / nth; u++) {
            const int64_t g = u / C, cc = u % C, s = g / NGs, t0 = (g % NGs) * LI_TG, tn = std::min<int64_t>(LI_TG, T - t0);
            if (have != g) {
                have = g;
                for (int64_t tb = 0; tb < tn; tb++) for (int64_t pn = 0; pn < NP; pn++) for (int64_t hb = 0; hb < 32; hb += 16)
                    for (int64_t d = 0; d < D; d += 16) {
                        li_transpose16((const float *) ((const char *) q->data + (pn * 32 + hb) * q->nb[1] + (t0 + tb) * q->nb[2] + s * q->nb[3]) + d, q->nb[1] / sizeof(float), rows);
                        for (int64_t i = 0; i < 16; i++) memcpy(QG + (tb * NP + pn) * ps + (d + i) * 32 + hb, rows + i * 16, 64);
                    }
                memset(rows, 0, sizeof(rows));
            }
            for (int64_t kt = NKT * cc / C; kt < NKT * (cc + 1) / C; kt++) {
                const int64_t j0 = kt * 12, jn = std::min<int64_t>(12, NKV - j0);
                for (int64_t jj = 0; jj < 12; jj++) {
                    if (jj < jn) li_f16_row((const ggml_fp16_t *) ((const char *) k->data + (j0 + jj) * k->nb[2] + s * k->nb[3]), D, rows + jj * D);
                    else memset(rows + jj * D, 0, sizeof(float) * D);
                }
                for (int64_t d = 0; d < D; d += 16) li_transpose16(rows + d, D, tile + d * 16);   // rows 12 .. 15 are zero
                for (int64_t tb = 0; tb < tn; tb++) {
                    const ggml_fp16_t * mr = (const ggml_fp16_t *) ((const char *) m->data + (t0 + tb) * m->nb[1] + (s % m->ne[3]) * m->nb[3]) + j0;
                    float * dr = (float *) ((char *) dst->data + (t0 + tb) * dst->nb[1] + s * dst->nb[3]) + j0;
                    float mv[12]; bool any = false;
                    for (int64_t jj = 0; jj < jn; jj++) { mv[jj] = GGML_CPU_FP16_TO_FP32(mr[jj]); any |= mv[jj] != -INFINITY; }
                    if (!any) { for (int64_t jj = 0; jj < jn; jj++) dr[jj] = -INFINITY; continue; }
                    const float * wt = (const float *) ((const char *) w->data + (t0 + tb) * w->nb[1] + s * w->nb[3]);
                    float o[12] = {};
                    for (int64_t pn = 0; pn < NP; pn++) li_gemm_2x12(QG + (tb * NP + pn) * ps, tile, D, wt + pn * 32, o);
                    for (int64_t jj = 0; jj < jn; jj++) dr[jj] = mv[jj] == -INFINITY ? -INFINITY : o[jj] + mv[jj];
                }
            }
        }
        return true;
    }
    if (kf16 && T >= 16) {
        // prompts, f16 keys: a group of tokens shares 32 keys at a time, converted into an f32 tile in L1; units of (token group, key
        // chunk of whole tiles). H = 2 / 4 / 8: 16 / H tokens side by side in one vector (li_tb_tokens), LI_TG such vectors per group;
        // otherwise LI_TG tokens of NV vectors. The heads take the area behind the per-thread one (ggml-cpu.c plan)
        float * QG = (float *) (((uintptr_t) ((float *) params->wdata + (size_t) nth * (D * 64 + 128) + (size_t) ith * LI_TG * (D * 64 + 128)) + 255) & ~(uintptr_t) 255);
        const int64_t L = (H == 2 || H == 4 || H == 8) ? 16 / H : 1;   // tokens per vector
        const size_t qs = (size_t) D * 16 * NV, ws = 16 * NV;
        const int64_t TG = LI_TG * L, NGs = (T + TG - 1) / TG, NG = S * NGs, C = std::max<int64_t>(1, std::min<int64_t>((8 * nth + NG - 1) / NG, (NKV + 255) / 256)), NU = NG * C;
        int64_t have = -1;
        for (int64_t u = (NU * ith) / nth; u < (NU * (ith + 1)) / nth; u++) {
            const int64_t g = u / C, cc = u % C, s = g / NGs, t0 = (g % NGs) * TG, tn = std::min<int64_t>(TG, T - t0), nq = (tn + L - 1) / L;
            const int64_t k0 = (NKV * cc / C) & ~(int64_t) 31, k1 = cc == C - 1 ? NKV : ((NKV * (cc + 1) / C) & ~(int64_t) 31);
            if (k1 <= k0) continue;
            if (have != g) {
                have = g;
                for (int64_t b = 0; b < nq; b++) for (int64_t l = 0; l < 16 * NV; l++) {   // lane l of vector set b: token b L + l / H, head l % H
                    float * qd = QG + b * qs, * wd = QG + LI_TG * qs + b * ws;
                    const int64_t tb = b * L + (L > 1 ? l / H : 0), h = L > 1 ? l % H : l;
                    if (h < H && tb < tn) {
                        const float * qr = (const float *) ((const char *) q->data + h * q->nb[1] + (t0 + tb) * q->nb[2] + s * q->nb[3]);
                        for (int64_t d = 0; d < D; d++) qd[d * 16 * NV + l] = qr[d];
                        wd[l] = ((const float *) ((const char *) w->data + (t0 + tb) * w->nb[1] + s * w->nb[3]))[h];
                    } else { for (int64_t d = 0; d < D; d++) qd[d * 16 * NV + l] = 0.0f; wd[l] = 0.0f; }
                }
            }
            alignas(256) float tile[32 * 256];
            float none[32];   // output of the lanes without a token in the last vector
            for (int64_t j0 = k0; j0 < k1; j0 += 32) {
                const int64_t jn = std::min<int64_t>(32, k1 - j0);
                for (int64_t jj = 0; jj < jn; jj++) li_f16_row((const ggml_fp16_t *) ((const char *) k->data + (j0 + jj) * k->nb[2] + s * k->nb[3]), D, tile + jj * D);
                auto mrow = [&](int64_t tb) { return (const ggml_fp16_t *) ((const char *) m->data + (t0 + tb) * m->nb[1] + (s % m->ne[3]) * m->nb[3]) + j0; };
                auto drow = [&](int64_t tb) { return (float *) ((char *) dst->data + (t0 + tb) * dst->nb[1] + s * dst->nb[3]) + j0; };
                for (int64_t b = 0; b < nq; b++) {
                    const float * qd = QG + b * qs, * wd = QG + LI_TG * qs + b * ws;
                    if (L > 1) {
                        const ggml_fp16_t * mr[16]; float * dr[16];
                        for (int64_t l = 0; l < L; l++) { const bool in = b * L + l < tn; mr[l] = mrow(in ? b * L + l : tn - 1); dr[l] = in ? drow(b * L + l) : none; }
                        switch (L) {
                            case 4: li_tb_tokens<4, 4>(qd, D, tile, D, wd, mr, dr, jn); break;
                            case 2: li_tb_tokens<2, 8>(qd, D, tile, D, wd, mr, dr, jn); break;
                            default: li_tb_tokens<8, 2>(qd, D, tile, D, wd, mr, dr, jn); break;
                        }
                        continue;
                    }
                    switch (NV) {
                        case 1: li_t_token<1>(qd, D, tile, D, wd, mrow(b), drow(b), jn); break;
                        case 2: li_t_token<2>(qd, D, tile, D, wd, mrow(b), drow(b), jn); break;
                        case 3: li_t_token<3>(qd, D, tile, D, wd, mrow(b), drow(b), jn); break;
                        default: li_t_token<4>(qd, D, tile, D, wd, mrow(b), drow(b), jn); break;
                    }
                }
            }
        }
        return true;
    }
    // decode (fewer token rows than threads): split each row's keys too, C chunks of whole 16-key groups per row
    // (GGML_LI_KSPLIT=0: one thread per row, as before; each key's sum is the same either way: bit-identical)
    static const bool ksplit = !(getenv("GGML_LI_KSPLIT") && atoi(getenv("GGML_LI_KSPLIT")) == 0);
    const int64_t C = (ksplit && NT < nth) ? std::max<int64_t>(1, std::min<int64_t>(nth / NT, (NKV + 63) / 64)) : 1;
    const int64_t NU = NT * C;
    // GGML_LI_VIS (default 1): with keys in place and several tokens, the pool list is the union of the batch's sequences and a token sees
    // its own sequence's part only. Equal key ranges then left the threads of a masked part idle (p033, 2 sequences at 64k: 0.94 ms of
    // span for 0.51 of work). Each token's visible range is split into the C chunks, the rest is set to -inf in equal shares
    static const bool vis_on = !(getenv("GGML_LI_VIS") && atoi(getenv("GGML_LI_VIS")) == 0);
    const bool vis = vis_on && kidx && C > 1 && NT > 1 && NT < 16;
    int64_t va[16], vb[16];
    if (vis) {
        const svbool_t p16 = svptrue_b16();
        const int64_t vl = (int64_t) svcnth();
        for (int64_t it = 0; it < NT; it++) {
            const uint16_t * mr = (const uint16_t *) ((const char *) m->data + (it % T) * m->nb[1] + ((it / T) % m->ne[3]) * m->nb[3]);
            int64_t a = 0, b = NKV;
            while (a + vl <= b && !svptest_any(p16, svcmpne_n_u16(p16, svld1_u16(p16, mr + a), 0xFC00))) a += vl;
            while (b - vl >= a && !svptest_any(p16, svcmpne_n_u16(p16, svld1_u16(p16, mr + b - vl), 0xFC00))) b -= vl;
            va[it] = a & ~(int64_t) 15; vb[it] = b;
            float * drow = (float *) ((char *) dst->data + (it % T) * dst->nb[1] + (it / T) * dst->nb[3]);
            const int64_t out = va[it] + (NKV - vb[it]), o0 = out * ith / nth, o1 = out * (ith + 1) / nth;
            for (int64_t o = o0; o < o1; o++) drow[o < va[it] ? o : vb[it] + (o - va[it])] = -INFINITY;
        }
    }
    for (int64_t u = (NU * ith) / nth; u < (NU * (ith + 1)) / nth; u++) {
        const int64_t it = u / C, cc = u % C;
        const int64_t kb0 = vis ? va[it] : 0, KN = vis ? vb[it] - va[it] : NKV;
        const int64_t k0 = kb0 + (C == 1 ? 0 : ((KN * cc / C) & ~(int64_t) 15)), k1 = kb0 + ((C == 1 || cc == C - 1) ? KN : ((KN * (cc + 1) / C) & ~(int64_t) 15));
        if (k1 <= k0) continue;
        const int64_t s = it / T, t = it % T;
        static const bool dec4 = getenv("GGML_LI_DEC4") && atoi(getenv("GGML_LI_DEC4")) != 0;   // off: q132, indexer 0.87 -> 1.41 ms at d131k (16 lane sums per 4 keys)
        if (dec4 && !kidx && !kf16 && H == 4 && D % 16 == 0 && D <= 256) {
            for (int64_t h = 0; h < H; h++) {
                const float * qr = (const float *) ((const char *) q->data + h * q->nb[1] + t * q->nb[2] + s * q->nb[3]);
                memcpy(QT + h * D, qr, sizeof(float) * D);
                wv[h] = ((const float *) ((const char *) w->data + t * w->nb[1] + s * w->nb[3]))[h];
            }
            const float * kb = (const float *) ((const char *) k->data + s * k->nb[3]);
            const size_t kstride = k->nb[2] / sizeof(float);
            const ggml_fp16_t * mrow = (const ggml_fp16_t *) ((const char *) m->data + t * m->nb[1] + (s % m->ne[3]) * m->nb[3]);
            float * drow = (float *) ((char *) dst->data + t * dst->nb[1] + s * dst->nb[3]);
            li_dec_keys<4>(QT, D, kb + (size_t) k0 * kstride, kstride, wv, mrow + k0, drow + k0, k1 - k0);
            continue;
        }
        for (int64_t h = 0; h < 16 * NV; h++) {
            if (h < H) {
                const float * qr = (const float *) ((const char *) q->data + h * q->nb[1] + t * q->nb[2] + s * q->nb[3]);
                for (int64_t d = 0; d < D; d++) QT[d * 16 * NV + h] = qr[d];
                wv[h] = ((const float *) ((const char *) w->data + t * w->nb[1] + s * w->nb[3]))[h];
            } else {
                for (int64_t d = 0; d < D; d++) QT[d * 16 * NV + h] = 0.0f;
                wv[h] = 0.0f;
            }
        }
        const ggml_fp16_t * mrow = (const ggml_fp16_t *) ((const char *) m->data + t * m->nb[1] + (s % m->ne[3]) * m->nb[3]);
        float * drow = (float *) ((char *) dst->data + t * dst->nb[1] + s * dst->nb[3]);
        if (kidx || kf16) {
            // LI-IND: the keys of this chunk come in place from the cache rows kidx[j], 32 at a time into an f32 tile (masked
            // keys are not converted), the same kernel on the tile: the scores equal the gathered form's bit for bit
            constexpr int KB = 32;
            float tile[KB * 256];
            const int32_t * ix = kidx ? (const int32_t *) kidx->data : nullptr;   // f16 keys without a list: in order
            for (int64_t j0 = k0; j0 < k1; j0 += KB) {
                const int64_t jn = std::min<int64_t>(KB, k1 - j0);
                for (int64_t jj = 0; jj < jn; jj++) {
                    float * tr = tile + jj * D;
                    if (GGML_CPU_FP16_TO_FP32(mrow[j0 + jj]) == -INFINITY) { memset(tr, 0, sizeof(float) * D); continue; }
                    const char * kr = ix ? (const char *) k->data + (size_t) ix[j0 + jj] * k->nb[1] : (const char *) k->data + (j0 + jj) * k->nb[2] + s * k->nb[3];
                    if (k->type == GGML_TYPE_F16) {
                        const svbool_t p = svptrue_b32();
                        const ggml_fp16_t * hr = (const ggml_fp16_t *) kr;
                        for (int64_t d = 0; d < D; d += 16) {
                            const svbool_t pd = svwhilelt_b32(d, D);
                            svuint32_t u = svld1uh_u32(pd, (const uint16_t *) (hr + d));
                            svst1_f32(pd, tr + d, svcvt_f32_f16_x(p, svreinterpret_f16_u32(u)));
                        }
                    } else {
                        memcpy(tr, kr, sizeof(float) * D);
                    }
                }
                switch (NV) {
                    case 1: li_t_token<1>(QT, D, tile, D, wv, mrow + j0, drow + j0, jn); break;
                    case 2: li_t_token<2>(QT, D, tile, D, wv, mrow + j0, drow + j0, jn); break;
                    case 3: li_t_token<3>(QT, D, tile, D, wv, mrow + j0, drow + j0, jn); break;
                    default: li_t_token<4>(QT, D, tile, D, wv, mrow + j0, drow + j0, jn); break;
                }
            }
            continue;
        }
        const float * kb = (const float *) ((const char *) k->data + s * k->nb[3]);
        const size_t kstride = k->nb[2] / sizeof(float);
        const float * kbc = kb + (size_t) k0 * kstride;
        switch (NV) {
            case 1: li_t_token<1>(QT, D, kbc, kstride, wv, mrow + k0, drow + k0, k1 - k0); break;
            case 2: li_t_token<2>(QT, D, kbc, kstride, wv, mrow + k0, drow + k0, k1 - k0); break;
            case 3: li_t_token<3>(QT, D, kbc, kstride, wv, mrow + k0, drow + k0, k1 - k0); break;
            default: li_t_token<4>(QT, D, kbc, kstride, wv, mrow + k0, drow + k0, k1 - k0); break;
        }
    }
    return true;
}

#endif  // FA_AVAILABLE
