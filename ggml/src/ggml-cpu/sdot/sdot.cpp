#include "ggml-xgroup.h"
#include "sdot.h"

#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE) && defined(__ARM_FEATURE_SVE_BITS) && __ARM_FEATURE_SVE_BITS == 512
#define SDOT_AVAILABLE 1
#endif

#ifndef SDOT_AVAILABLE
ggml_backend_buffer_type_t ggml_backend_cpu_sdot_buffer_type(void) { return nullptr; }
long ggml_sdot_prefetch(const struct ggml_tensor *, int, int) { return 0; }
void ggml_sdot_prefetch_start(const struct ggml_tensor *, int, int, int) {}
bool ggml_sdot_ra_on(void) { return false; }
bool ggml_sdot_ra_begin(uint64_t, int) { return false; }
void ggml_sdot_ra_add(const struct ggml_tensor *, const struct ggml_tensor *, int, int) {}
bool ggml_sdot_glu_eligible(const struct ggml_tensor *, const struct ggml_tensor *, const struct ggml_tensor *, int) { return false; }
bool ggml_sdot_batchable(const struct ggml_tensor *, int) { return false; }
void ggml_sdot_glu_compute(const struct ggml_compute_params *, struct ggml_tensor *, struct ggml_tensor *, struct ggml_tensor *) {}
bool ggml_sdot_xsilu_eligible(const struct ggml_tensor *, const struct ggml_tensor *, int) { return false; }
void ggml_sdot_xsilu_compute(const struct ggml_compute_params *, struct ggml_tensor *, const struct ggml_tensor *, float) {}
struct ggml_sdot_moe_ctx * ggml_sdot_moe_ctx_new(int) { return nullptr; }
void ggml_sdot_moe_ctx_free(struct ggml_sdot_moe_ctx *) {}
void ggml_sdot_moe_decode(struct ggml_sdot_moe_ctx *, const struct ggml_sdot_moe_layer *, const float *, float *, int) {}
void ggml_sdot_moe_barrier(struct ggml_sdot_moe_ctx *, int) {}
void ggml_sdot_moe_prof_print(struct ggml_sdot_moe_ctx *) {}
bool ggml_sdot_moe_op_supported(const struct ggml_tensor *) { return false; }
void ggml_sdot_moe_op_compute(struct ggml_tensor *, int, int) {}
bool ggml_sdot_hc_mix_op_supported(const struct ggml_tensor *) { return false; }
double ggml_sdot_kern_bench(int, int, int, int) { return 0.0; }
void ggml_sdot_pair_bench(int, const uint8_t * const *, const uint16_t * const *, int, const uint8_t *, int, float *) {}
int ggml_sdot_kern_bench_tokens(int) { return 8; }
void ggml_sdot_hc_mix_op_compute(struct ggml_tensor *, int, int) {}
bool ggml_sdot_ffn_half_op_supported(const struct ggml_tensor *) { return false; }
void ggml_sdot_ffn_half_op_compute(struct ggml_tensor *, int, int) {}
void ggml_sdot_engine_prof(int, int) {}
bool ggml_sdot_mixer_op_supported(const struct ggml_tensor *) { return false; }
void ggml_sdot_mixer_op_compute(struct ggml_tensor *, int, int) {}
bool ggml_sdot_mixer_rp_op_supported(const struct ggml_tensor *) { return false; }
void ggml_sdot_mixer_rp_op_compute(struct ggml_tensor *, int, int) {}
#else

#include "ggml-backend-impl.h"
#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include "ggml.h"
#include "traits.h"
#include "ggml-quants.h"
#include "vec.h"

#include <arm_neon.h>
#include <arm_sve.h>
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>

// GGML_SDOT_MOE_STAT=1: MoE prefill (MUL_MAT_ID, more than one token) phase times per thread and the tokens-per-expert histogram,
// printed at exit, separately for calls with one activation row per token (gate / up) and one per slot (down). Phases: route,
// wait, quantize activations, wait, matmul. The kern_p matmul is also timed per (expert, tile pair) item and binned by the expert's
// token count: thread-us, per-core weight GB/s and per-core GOPS of each bin. Weight passes = token groups actually run.
namespace moestat {
static inline uint64_t now() { uint64_t v; __asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(v)); return v; }
static inline double tick_us() { uint64_t f; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f)); return 1e6 / (double) f; }
static bool on() { static const bool v = getenv("GGML_SDOT_MOE_STAT") && atoi(getenv("GGML_SDOT_MOE_STAT")); return v; }
enum { NCLS = 5 };
static const char * cls_nm[NCLS] = {"1 token", "2-7", "8-12", "13-24", "25+"};
static inline int cls_of(int64_t c) { return c <= 1 ? 0 : c <= 7 ? 1 : c <= 12 ? 2 : c <= 24 ? 3 : 4; }
struct alignas(256) acc { double t[5]; uint64_t calls; double ct[NCLS], cb[NCLS], co[NCLS]; uint64_t ci[NCLS]; };
static acc g_acc[2][64];
static uint64_t g_hist[2][10], g_tok[2], g_pkg[2], g_old[2], g_calls[2], g_act[2], g_K[2];
static std::atomic<int> g_nth{0};
static void dump() {
    const int nth = g_nth.load(); if (!nth) return;
    const double tu = tick_us();
    const char * nm[5] = {"route: count", "wait + totals", "quantize", "wait 2", "matmul"};
    for (int kd = 0; kd < 2; kd++) {
        const uint64_t C = g_calls[kd]; if (!C) continue;
        fprintf(stderr, "== GGML_SDOT_MOE_STAT %s: %llu prefill MoE calls, K=%llu, %d threads; us per call\n",
                kd ? "per-slot activation (down)" : "shared activation (gate/up)", (unsigned long long) C, (unsigned long long) (g_K[kd] / C), nth);
        for (int ph = 0; ph < 5; ph++) {
            double mn = 1e30, mx = 0, sm = 0;
            for (int t = 0; t < nth; t++) { const acc & a = g_acc[kd][t]; const double v = a.calls ? a.t[ph] * tu / a.calls : 0; mn = std::min(mn, v); mx = std::max(mx, v); sm += v; }
            fprintf(stderr, "   %-18s mean %9.1f  min %9.1f  max %9.1f\n", nm[ph], sm / nth, mn, mx);
        }
        const char * hb[10] = {"1", "2-3", "4-7", "8", "9-15", "16", "17-31", "32-63", "64-127", "128+"};
        fprintf(stderr, "   active experts per call %.1f, tokens per active expert %.1f; experts by token count:", (double) g_act[kd] / C, (double) g_tok[kd] / std::max<uint64_t>(g_act[kd], 1));
        for (int i = 0; i < 10; i++) fprintf(stderr, " %s:%.1f", hb[i], (double) g_hist[kd][i] / C);
        fprintf(stderr, "\n   weight passes per call (token groups run): %.0f; old 8-token path would run %.0f\n", (double) g_pkg[kd] / C, (double) g_old[kd] / C);
        double tt = 0; for (int t = 0; t < nth; t++) for (int c = 0; c < NCLS; c++) tt += g_acc[kd][t].ct[c];
        if (tt > 0) {
            fprintf(stderr, "   matmul by expert size: items/call  thread-us/call  share   GB/s/core  GOPS/core  %%peak(460.8)\n");
            for (int c = 0; c < NCLS; c++) {
                double t = 0, b = 0, o = 0; uint64_t it = 0;
                for (int th = 0; th < nth; th++) { const acc & a = g_acc[kd][th]; t += a.ct[c]; b += a.cb[c]; o += a.co[c]; it += a.ci[c]; }
                const double us = t * tu;
                fprintf(stderr, "   %-9s %18.1f %15.1f  %5.1f%%  %9.2f  %9.1f  %6.1f%%\n", cls_nm[c], (double) it / C, us / C, 100.0 * t / tt,
                        us > 0 ? b / us * 1e-3 : 0.0, us > 0 ? o / us * 1e-3 : 0.0, us > 0 ? o / us * 1e-3 / 460.8 * 100.0 : 0.0);
            }
        }
    }
}
static void count(const int32_t * cnt, const int32_t * act, int na, int tgp, int kd, int64_t K) {
    g_calls[kd]++; g_act[kd] += na; g_K[kd] += (uint64_t) K;
    for (int k = 0; k < na; k++) {
        const int c = cnt[act[k]];
        const int b = c <= 1 ? 0 : c <= 3 ? 1 : c <= 7 ? 2 : c == 8 ? 3 : c <= 15 ? 4 : c == 16 ? 5 : c <= 31 ? 6 : c <= 63 ? 7 : c <= 127 ? 8 : 9;
        g_hist[kd][b]++; g_tok[kd] += c; g_old[kd] += c / 8 + c % 8;
        g_pkg[kd] += tgp ? (c + tgp - 1) / tgp : c / 8 + c % 8;
    }
}
static void add(int ith, int nth, const uint64_t * ts, int kd) {
    static std::atomic<bool> reg{false};
    if (!reg.exchange(true)) atexit(dump);
    if (nth > g_nth.load()) g_nth.store(nth);
    if (ith >= 64) return;
    for (int i = 0; i < 5; i++) g_acc[kd][ith].t[i] += (double) (ts[i + 1] - ts[i]);
    g_acc[kd][ith].calls++;
}
static void item(int ith, int kd, int64_t c, double ticks, double bytes, double ops) {
    if (ith >= 64) return;
    acc & a = g_acc[kd][ith]; const int k = cls_of(c);
    a.ct[k] += ticks; a.cb[k] += bytes; a.co[k] += ops; a.ci[k]++;
}
}  // namespace moestat
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <array>
#include <map>
#include <mutex>
#include <unordered_map>
#include <chrono>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__clang__)
#define UNR _Pragma("clang loop unroll(full)")
#else
#define UNR _Pragma("GCC unroll 16")
#endif

typedef svuint8_t   v_u8  __attribute__((arm_sve_vector_bits(512)));
typedef svint32_t   v_s32 __attribute__((arm_sve_vector_bits(512)));
typedef svfloat32_t v_f32 __attribute__((arm_sve_vector_bits(512)));
typedef svint8_t    v_s8  __attribute__((arm_sve_vector_bits(512)));

#define SDOT_PFD 32  // decode prefetch distance in 256 B tiles (large single-token ops only)
#define PF2(p) __asm__ volatile("prfm pldl2strm, [%0]" ::"r"(p))

struct sdot_blk_q4_0 { uint16_t d; uint8_t qs[16]; } __attribute__((packed));
struct sdot_blk_g64 { uint16_t d, m; uint8_t qs[32]; } __attribute__((packed));   // value i: qs[i % 32], low nibble for i < 32

// MD 4 = mxfp4 (Mistral 5 Nano / Flash experts), without loss: the q4_0 tile with FP4 codes in the nibbles. A code c stands for
// v(c) / 2 with v in {0, +-1, +-2, +-3, +-4, +-6, +-8, +-12}; the table turns it into v(c) + 8 (-4 .. 20), so that the q4_0 kernels and
// records (-8 * sum q) hold as they are. Scales: one byte per row and 32-block (17 bytes per 32 values, as in the file), the exponent
// field of the float 2^(e - 128) that multiplies v.
alignas(64) static const uint8_t fp4_tab[64] = { 8, 9, 10, 11, 12, 14, 16, 20, 8, 7, 6, 5, 4, 2, 0, (uint8_t) -4 };
// MD 5 = iq4_nl (Inkling 2 Mini experts), without loss: the q4_0 tile and fp16 scales; the table holds kvalues_iq4nl + 8 (-119 .. 121)
alignas(64) static const uint8_t nl_tab[64] = { (uint8_t) -119, (uint8_t) -96, (uint8_t) -75, (uint8_t) -57, (uint8_t) -41, (uint8_t) -27, (uint8_t) -14, (uint8_t) -2, 9, 21, 33, 46, 61, 77, 97, 121 };
// MD 7 = nvfp4 (Inkling 2 Mini experts), without loss: FP4 codes with a scale per 16 values. Of a 32-block of the q4_0 tile the low nibbles are values 0 .. 15, the high ones
// 16 .. 31, so each nibble has its own scale and its own sum. The table holds the signed values (no offset of 8). Scales: 16 bytes for the low nibbles, 16 for the high ones, E4M3 as
// in the file: its 7 bits, moved up by 7, are the fp16 number scale / 256 (subnormal ones included); with the 0.5 of the FP4 values: 128
alignas(64) static const uint8_t nv_tab[64] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, (uint8_t) -1, (uint8_t) -2, (uint8_t) -3, (uint8_t) -4, (uint8_t) -6, (uint8_t) -8, (uint8_t) -12 };
static inline __attribute__((always_inline)) v_f32 nv_scale(svbool_t p32, const uint16_t * s, int half) {
    return svmul_n_f32_x(p32, svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svlsl_n_u32_x(p32, svld1ub_u32(p32, (const uint8_t *) s + 16 * half), 7))), 128.0f);
}
template <int MD> static inline __attribute__((always_inline)) v_u8 nib_lut(svbool_t p8) { if constexpr (MD == 7) return svld1_u8(p8, nv_tab); else if constexpr (MD == 4) return svld1_u8(p8, fp4_tab); else if constexpr (MD == 5) return svld1_u8(p8, nl_tab); else return svdup_n_u8(0); }
template <int MD> static inline __attribute__((always_inline)) v_u8 nib_lo(svbool_t p8, v_u8 v, v_u8 lut) {
    if constexpr (MD == 4 || MD == 5 || MD == 7) return svtbl_u8(lut, svand_n_u8_x(p8, v, 0x0F)); else return svand_n_u8_x(p8, v, 0x0F);
}
template <int MD> static inline __attribute__((always_inline)) v_u8 nib_hi(svbool_t p8, v_u8 v, v_u8 lut) {
    if constexpr (MD == 4 || MD == 5 || MD == 7) return svtbl_u8(lut, svlsr_n_u8_x(p8, v, 4)); else return svlsr_n_u8_x(p8, v, 4);
}
template <int MD> static inline __attribute__((always_inline)) const uint16_t * sc_at(const uint16_t * s, size_t n) {
    if constexpr (MD == 4) return (const uint16_t *) ((const uint8_t *) s + n); else return s + n;
}
template <int MD> static inline __attribute__((always_inline)) v_f32 sc_load(svbool_t p32, const uint16_t * s) {
    if constexpr (MD == 4) return svreinterpret_f32_u32(svlsl_n_u32_x(p32, svld1ub_u32(p32, (const uint8_t *) s), 23));
    else return svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, s)));
}

// ---------------------------------------------------------------- kernels
// RT row-tiles x 1 token (decode / token remainder). x record: q[32] int8, int32 off(-8*sum q) @32, float d @36.
// MD: 0 = q4_0, 1 = int8 (bf16 / q6_K), 2 = q4_g64 (pairs of 32-blocks share one scale (slot of the even block) and one min (slot
// of the odd block); records quantized per 64: d @36 and d*sum(q of all 64) @40 of the even record; one epilogue per pair).
template <int RT, int NACC, int PFD, bool GATHER, int MD = 0>
static __attribute__((noinline)) void kern_rt(const uint8_t * wq, const uint16_t * ws, int rt0, const uint8_t * xr,
        float * y, float * const * yp, int ldy, int nb, int t0) {
    constexpr bool Q8 = MD == 1, G = MD == 2, NV = MD == 7;
    static_assert(!NV || NACC % 2 == 0, "kern_rt: one half of the accumulators per nibble");
    constexpr int WB = Q8 ? 512 : 256, BS = G ? 2 : 1;
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const v_u8 lut = nib_lut<MD>(p8); (void) lut;
    const uint8_t * wp[RT]; const uint16_t * sp[RT];
    const uint8_t * xp = xr + (size_t) t0 * nb * 64;
    v_f32 res[RT];
    UNR for (int r = 0; r < RT; r++) {
        wp[r] = wq + (size_t) (rt0 + r) * nb * WB; sp[r] = sc_at<MD>(ws, (size_t) (rt0 + r) * nb * 16);
        res[r] = svdup_n_f32(0.0f);
    }
    for (int b = 0; b < nb; b += BS) {
        v_f32 dw[RT], mw[RT];
        v_s32 acc[RT][NACC];
        UNR for (int r = 0; r < RT; r++) {
            acc[r][0] = (Q8 || G || NV) ? svdup_n_s32(0) : svdup_n_s32(*(const int32_t *) (xp + 32));
            UNR for (int a = 1; a < NACC; a++) acc[r][a] = svdup_n_s32(0);
        }
        UNR for (int h = 0; h < BS; h++) {
            v_u8 lo[RT][Q8 ? 8 : 4], hi[RT][4];
            UNR for (int r = 0; r < RT; r++) {
                if (PFD) { PF2(wp[r] + WB * PFD); if (!((b + h) & 7)) PF2(sp[r] + 16 * 8 * PFD); }
                if constexpr (Q8) {
                    UNR for (int j = 0; j < 8; j++) lo[r][j] = svld1_u8(p8, wp[r] + 64 * j);
                } else {
                    UNR for (int j = 0; j < 4; j++) {
                        v_u8 v = svld1_u8(p8, wp[r] + 64 * j);
                        lo[r][j] = nib_lo<MD>(p8, v, lut);
                        hi[r][j] = nib_hi<MD>(p8, v, lut);
                    }
                }
                if constexpr (NV) { dw[r] = nv_scale(p32, sp[r], 0); mw[r] = nv_scale(p32, sp[r], 1); } else
                if (h == 0) dw[r] = sc_load<MD>(p32, sp[r]);
                if (G && h == 1) mw[r] = sc_load<MD>(p32, sp[r]);
                wp[r] += WB; sp[r] = sc_at<MD>(sp[r], 16);
            }
            const uint8_t * xh = xp + 64 * h;
            UNR for (int g = 0; g < 8; g++) {
                const v_s8 xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xh + 4 * g)));
                UNR for (int r = 0; r < RT; r++) {
                    const v_s8 w = svreinterpret_s8_u8(Q8 ? lo[r][g] : (g < 4 ? lo[r][g & 3] : hi[r][g & 3]));
                    constexpr int NH = NACC / 2; const int ai = NV ? (g >> 2) * NH + g % (NH ? NH : 1) : g % NACC;
                    acc[r][ai] = svdot_s32(acc[r][ai], w, xv);
                }
            }
        }
        const v_f32 dxv = svdup_n_f32(*(const float *) (xp + 36));
        UNR for (int r = 0; r < RT; r++) {
            if constexpr (NV) {
                v_s32 s0 = acc[r][0], s1 = acc[r][NACC / 2];
                UNR for (int a = 1; a < NACC / 2; a++) { s0 = svadd_s32_x(p32, s0, acc[r][a]); s1 = svadd_s32_x(p32, s1, acc[r][NACC / 2 + a]); }
                res[r] = svmla_f32_x(p32, res[r], svmla_f32_x(p32, svmul_f32_x(p32, svcvt_f32_s32_x(p32, s0), dw[r]), svcvt_f32_s32_x(p32, s1), mw[r]), dxv);
                continue;
            }
            v_s32 s = acc[r][0];
            UNR for (int a = 1; a < NACC; a++) s = svadd_s32_x(p32, s, acc[r][a]);
            res[r] = svmla_f32_x(p32, res[r], svcvt_f32_s32_x(p32, s), svmul_f32_x(p32, dw[r], dxv));
            if constexpr (G) res[r] = svmla_f32_x(p32, res[r], mw[r], svdup_n_f32(*(const float *) (xp + 40)));
        }
        xp += 64 * BS;
    }
    UNR for (int r = 0; r < RT; r++) {
        float * o = GATHER ? yp[t0] + (size_t) (rt0 + r) * 16 : y + (size_t) t0 * ldy + (size_t) (rt0 + r) * 16;
        svst1_f32(p32, o, res[r]);
    }
}


// GGML_ORACLE bit 16 (experiment, see oracle_find()): one-token kernels read 8 of every 32 row tiles, so that a layer's weights
// (~40 MB) take ~1/4 of it and fit L2 when all layers share them; 8 tiles in turn, so they still do not stay in L1
static const bool g_oracle_fold = getenv("GGML_ORACLE") && (atoi(getenv("GGML_ORACLE")) & 16);
static inline int oracle_rt(int rt) { return __builtin_expect(g_oracle_fold, 0) ? (rt & ~31) | (rt & 7) : rt; }

// What a one-token kernel may prefetch beyond its own tile (GGML_SDOT_PFX): ext = end, in blocks from the tile's start, of the memory this thread reads next
// without a jump (the tiles after this one), then nn blocks at q / s (another expert's tile). cold: nobody has requested the start of this tile yet.
// bench-tok1 (q157), 48 threads from HBM: 762 GB/s with 16 lines ahead inside a tile, 827 with 32 lines into the next tile and 4 lines into L1
struct ra_stream {
    struct seg { const void * q0; const uint8_t * q[2]; const uint16_t * s[2]; int64_t n, pos; int np; };   // n blocks from this thread's first one, of np matrices side by side; pos: lines before it
    std::vector<seg> v; int64_t total = 0; uint64_t uid = 0; int nth = 0; int cur = 0;   // cur: the matrix being computed
    // q171: a cursor with its own bookkeeping per line cost more than it brought (30.4 tok/s against 36, whatever the distance). Now the kernel's own pointer plus a
    // fixed distance, and the start of the thread's next matrix once that runs past the end of this one
    const seg * enter(const void * data) {
        const int n = (int) v.size();
        for (int k = 0; k < n; k++) {
            const int i = (cur + k) % n;
            if (v[i].q0 == data) { cur = (i + 1) % n; return &v[i]; }
        }
        return nullptr;
    }
    const seg * next() const { return &v[cur]; }
};
static int64_t ra_kb() { static const int64_t v = getenv("GGML_RA") ? atoll(getenv("GGML_RA")) : 0; return v; }
static thread_local ra_stream tl_ra;
static inline const ra_stream::seg * ra_enter(const void * data) { return ra_kb() > 0 && !tl_ra.v.empty() ? tl_ra.enter(data) : nullptr; }
struct pf_next { const ra_stream::seg * ra = nullptr; int dist = 0; int ext = 0; bool cold = true; int nn = 0; const uint8_t * q[2] = { nullptr, nullptr }; const uint16_t * s[2] = { nullptr, nullptr }; };
// the run-ahead distance for np matrices read side by side, and what comes after this one
static inline void ra_next(pf_next & nx, const ra_stream::seg * ra, int np) {
    const ra_stream::seg * n = tl_ra.next();
    nx.ra = ra; nx.dist = (int) (ra_kb() * 4 / np); nx.nn = (int) n->n; for (int k = 0; k < 2; k++) { nx.q[k] = n->q[k]; nx.s[k] = n->s[k]; }
    const int i = (int) (ra - tl_ra.v.data()), m = (int) tl_ra.v.size(); const ra_stream::seg & p = tl_ra.v[(i + m - 1) % m];
    nx.cold = nx.cold && p.n * p.np < ra_kb() * 4;
}
static int pfx_mode() { static const int v = getenv("GGML_SDOT_PFX") ? atoi(getenv("GGML_SDOT_PFX")) : 0; return v; }   // 0: inside the tile, 1: into the next one, 2: and 4 lines into L1
#define PF1K(p) __asm__ volatile("prfm pldl1keep, [%0]" :: "r"(p))
template <int WB> static inline __attribute__((always_inline)) void pf2_block(const uint8_t * p) { PF2(p); if constexpr (WB > 256) PF2(p + 256); }
template <int WB> static inline __attribute__((always_inline)) void pf1_block(const uint8_t * p) { PF1K(p); if constexpr (WB > 256) PF1K(p + 256); }
template <int PFD, int MD, int WB>
static inline __attribute__((always_inline)) void pfx_start(const uint8_t * w, const uint16_t * s, int b0, int X, const pf_next & nx) {
    if (X == 3) {   // the previous matrix has requested the start of this one, unless it was shorter than the distance
        if (nx.cold) for (int j = 0; j < nx.dist && j < 64 && b0 + j < nx.ext; j++) { PF2(w + (size_t) 256 * j); if (!(j & 7)) PF2(sc_at<MD>(s, 16 * j)); }
        return;
    }
    if (!nx.cold) return;
    for (int j = 0; j < PFD && b0 + j < nx.ext; j++) { pf2_block<WB>(w + (size_t) WB * j); if (!(j & 7)) PF2(sc_at<MD>(s, 16 * j)); }
    if (X == 2) for (int j = 0; j < 4 && b0 + j < nx.ext; j++) pf1_block<WB>(w + (size_t) WB * j);
}
template <int PFD, int MD, int WB>
static inline __attribute__((always_inline)) void pfx_step(const uint8_t * w, const uint16_t * s, int c, int X, const pf_next & nx, int r) {
    if (X == 3) {
        const int D = nx.dist;
        if (__builtin_expect(c + D < nx.ext, 1)) { PF2(w + (size_t) 256 * D); if (!(c & 7)) PF2(sc_at<MD>(s, 16 * D)); }
        else if (r == 0) {
            const int q = c + D - nx.ext;
            if (q < nx.nn) for (int k = 0; k < 2 && nx.q[k]; k++) { PF2(nx.q[k] + (size_t) 256 * q); if (!(q & 7)) PF2(sc_at<MD>(nx.s[k], 16 * q)); }
        }
        return;
    }
    if (c + PFD < nx.ext) { pf2_block<WB>(w + (size_t) WB * PFD); if (!(c & 7)) PF2(sc_at<MD>(s, 16 * PFD)); }
    else if (nx.nn) { const int q = c + PFD - nx.ext; if (q < nx.nn) { pf2_block<WB>(nx.q[r] + (size_t) WB * q); if (!(q & 7)) PF2(sc_at<MD>(nx.s[r], 16 * q)); } }
    if (X == 2) {
        if (c + 4 < nx.ext) { pf1_block<WB>(w + (size_t) WB * 4); if (!(c & 7)) PF1K(sc_at<MD>(s, 16 * 8)); }
        else if (nx.nn) { const int q = c + 4 - nx.ext; if (q < nx.nn) { pf1_block<WB>(nx.q[r] + (size_t) WB * q); if (!q) PF1K(nx.s[r]); } }
    }
}

// one row-tile x one token over the blocks [b0, b1) of the K dimension (stream-K segments); returns the partial result
// (MD = 2: b0, b1 even)
template <int PFD, int MD, int X = 0>
static inline __attribute__((always_inline)) v_f32 kern_k(const uint8_t * wq, const uint16_t * ws, int rt, const uint8_t * xr, int nb, int b0, int b1, const pf_next & nx = pf_next()) {
    constexpr bool Q8 = MD == 1, G = MD == 2, NV = MD == 7;
    constexpr int WB = Q8 ? 512 : 256, NACC = 4, BS = G ? 2 : 1;
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const v_u8 lut = nib_lut<MD>(p8); (void) lut;
    rt = oracle_rt(rt);
    const uint8_t * wp = wq + ((size_t) rt * nb + b0) * WB; const uint16_t * sp = sc_at<MD>(ws, ((size_t) rt * nb + b0) * 16);
    const uint8_t * xp = xr + (size_t) b0 * 64;
    v_f32 res = svdup_n_f32(0.0f);
    if constexpr (X != 0) pfx_start<PFD, MD, WB>(wp, sp, b0, X, nx);
    else if (PFD) {   // the segment is short and cold: start its stream at once, then keep PFD blocks ahead
        for (int j = 0; j < PFD && b0 + j < b1; j++) { PF2(wp + (size_t) WB * j); if (!(j & 7)) PF2(sp + 16 * j); }
    }
    for (int b = b0; b < b1; b += BS) {
        v_f32 dw, mw;
        v_s32 acc[NACC];
        acc[0] = (Q8 || G || NV) ? svdup_n_s32(0) : svdup_n_s32(*(const int32_t *) (xp + 32));
        UNR for (int a = 1; a < NACC; a++) acc[a] = svdup_n_s32(0);
        UNR for (int h = 0; h < BS; h++) {
            v_u8 lo[Q8 ? 8 : 4], hi[4];
            if constexpr (X != 0) pfx_step<PFD, MD, WB>(wp, sp, b + h, X, nx, 0);
            else if (PFD && b + h + PFD < b1) { PF2(wp + (size_t) WB * PFD); if (!((b + h) & 7)) PF2(sp + 16 * PFD); }
            if constexpr (Q8) {
                UNR for (int j = 0; j < 8; j++) lo[j] = svld1_u8(p8, wp + 64 * j);
            } else {
                UNR for (int j = 0; j < 4; j++) {
                    v_u8 v = svld1_u8(p8, wp + 64 * j);
                    lo[j] = nib_lo<MD>(p8, v, lut);
                    hi[j] = nib_hi<MD>(p8, v, lut);
                }
            }
            if constexpr (NV) { dw = nv_scale(p32, sp, 0); mw = nv_scale(p32, sp, 1); } else
            if (h == 0) dw = sc_load<MD>(p32, sp);
            else        mw = sc_load<MD>(p32, sp);
            wp += WB; sp = sc_at<MD>(sp, 16);
            const uint8_t * xh = xp + 64 * h;
            UNR for (int g = 0; g < 8; g++) {
                const v_s8 xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xh + 4 * g)));
                const v_s8 w = svreinterpret_s8_u8(Q8 ? lo[g] : (g < 4 ? lo[g & 3] : hi[g & 3]));
                constexpr int NH = NACC / 2; const int ai = NV ? (g >> 2) * NH + g % NH : g % NACC;
                acc[ai] = svdot_s32(acc[ai], w, xv);
            }
        }
        const v_f32 dxv = svdup_n_f32(*(const float *) (xp + 36));
        if constexpr (NV) {
            res = svmla_f32_x(p32, res, svmla_f32_x(p32, svmul_f32_x(p32, svcvt_f32_s32_x(p32, svadd_s32_x(p32, acc[0], acc[1])), dw), svcvt_f32_s32_x(p32, svadd_s32_x(p32, acc[2], acc[3])), mw), dxv);
            xp += 64;
            continue;
        }
        v_s32 sm = acc[0];
        UNR for (int a = 1; a < NACC; a++) sm = svadd_s32_x(p32, sm, acc[a]);
        res = svmla_f32_x(p32, res, svcvt_f32_s32_x(p32, sm), svmul_f32_x(p32, dw, dxv));
        if constexpr (G) res = svmla_f32_x(p32, res, mw, svdup_n_f32(*(const float *) (xp + 40)));
        xp += 64 * BS;
    }
    return res;
}
// kern_k with the prefetch that GGML_SDOT_PFX selects
template <int PFD, int MD>
static inline __attribute__((always_inline)) v_f32 kern_kx(int X, const uint8_t * wq, const uint16_t * ws, int rt, const uint8_t * xr, int nb, int b0, int b1, const pf_next & nx) {
    if constexpr (PFD != 0) {
        if (nx.ra) return kern_k<PFD, MD, 3>(wq, ws, rt, xr, nb, b0, b1, nx);
        if (X == 1) return kern_k<PFD, MD, 1>(wq, ws, rt, xr, nb, b0, b1, nx);
        if (X >= 2) return kern_k<PFD, MD, 2>(wq, ws, rt, xr, nb, b0, b1, nx);
    }
    return kern_k<PFD, MD>(wq, ws, rt, xr, nb, b0, b1);
}

// kern_k for NT = 2..4 tokens (speculative verification): one pass over the weight segment, NT token records (nb * 64 B apart)
// NA: accumulators per token. SDOT takes 9 cycles and two start per cycle, so 2 tokens with 2 each run at a quarter of the pipes
template <int PFD, int MD, int NT, int NA = 2>
static inline __attribute__((always_inline)) void kern_kt(const uint8_t * wq, const uint16_t * ws, int rt, const uint8_t * xr, int nb, int b0, int b1, v_f32 * out) {
    constexpr bool Q8 = MD == 1, G = MD == 2, NV = MD == 7;
    constexpr int WB = Q8 ? 512 : 256, NACC = NA, BS = G ? 2 : 1;
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const v_u8 lut = nib_lut<MD>(p8); (void) lut;
    const uint8_t * wp = wq + ((size_t) rt * nb + b0) * WB; const uint16_t * sp = sc_at<MD>(ws, ((size_t) rt * nb + b0) * 16);
    const uint8_t * xp = xr + (size_t) b0 * 64;
    const size_t xs = (size_t) nb * 64;
    v_f32 res[NT];
    UNR for (int t = 0; t < NT; t++) res[t] = svdup_n_f32(0.0f);
    if (PFD) {
        for (int j = 0; j < PFD && b0 + j < b1; j++) { PF2(wp + (size_t) WB * j); if (!(j & 7)) PF2(sp + 16 * j); }
    }
    for (int b = b0; b < b1; b += BS) {
        v_f32 dw, mw;
        v_s32 acc[NT][NACC];
        UNR for (int t = 0; t < NT; t++) {
            acc[t][0] = (Q8 || G || NV) ? svdup_n_s32(0) : svdup_n_s32(*(const int32_t *) (xp + t * xs + 32));
            UNR for (int a = 1; a < NACC; a++) acc[t][a] = svdup_n_s32(0);
        }
        UNR for (int h = 0; h < BS; h++) {
            v_u8 lo[Q8 ? 8 : 4], hi[4];
            if (PFD && b + h + PFD < b1) { PF2(wp + (size_t) WB * PFD); if (!((b + h) & 7)) PF2(sp + 16 * PFD); }
            if constexpr (Q8) {
                UNR for (int j = 0; j < 8; j++) lo[j] = svld1_u8(p8, wp + 64 * j);
            } else {
                UNR for (int j = 0; j < 4; j++) {
                    v_u8 v = svld1_u8(p8, wp + 64 * j);
                    lo[j] = nib_lo<MD>(p8, v, lut);
                    hi[j] = nib_hi<MD>(p8, v, lut);
                }
            }
            if constexpr (NV) { dw = nv_scale(p32, sp, 0); mw = nv_scale(p32, sp, 1); } else
            if (h == 0) dw = sc_load<MD>(p32, sp);
            else        mw = sc_load<MD>(p32, sp);
            wp += WB; sp = sc_at<MD>(sp, 16);
            UNR for (int g = 0; g < 8; g++) {
                const v_s8 w = svreinterpret_s8_u8(Q8 ? lo[g] : (g < 4 ? lo[g & 3] : hi[g & 3]));
                UNR for (int t = 0; t < NT; t++) {
                    const v_s8 xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xp + t * xs + 64 * h + 4 * g)));
                    constexpr int NH = NACC / 2; const int ai = NV ? (g >> 2) * NH + g % NH : g % NACC;
                    acc[t][ai] = svdot_s32(acc[t][ai], w, xv);
                }
            }
        }
        UNR for (int t = 0; t < NT; t++) {
            if constexpr (NV) {
                v_s32 s0 = acc[t][0], s1 = acc[t][NACC / 2];
                if constexpr (NACC == 4) { s0 = svadd_s32_x(p32, s0, acc[t][1]); s1 = svadd_s32_x(p32, s1, acc[t][3]); }
                res[t] = svmla_n_f32_x(p32, res[t], svmla_f32_x(p32, svmul_f32_x(p32, svcvt_f32_s32_x(p32, s0), dw), svcvt_f32_s32_x(p32, s1), mw), *(const float *) (xp + t * xs + 36));
                continue;
            }
            v_s32 sm = svadd_s32_x(p32, acc[t][0], acc[t][1]);
            if constexpr (NACC == 4) sm = svadd_s32_x(p32, sm, svadd_s32_x(p32, acc[t][2], acc[t][3]));
            res[t] = svmla_f32_x(p32, res[t], svcvt_f32_s32_x(p32, sm), svmul_n_f32_x(p32, dw, *(const float *) (xp + t * xs + 36)));
            if constexpr (G) res[t] = svmla_n_f32_x(p32, res[t], mw, *(const float *) (xp + t * xs + 40));
        }
        xp += 64 * BS;
    }
    UNR for (int t = 0; t < NT; t++) out[t] = res[t];
}

// stream-K hand-over slots: a thread that computes the head of a tile another thread owns leaves its partial result here
struct alignas(256) sk_slot { uint32_t flag; uint32_t pad[15]; float v[80]; };   // v: up to five 16-float partial results (stream-K over 1..5 tokens)
static sk_slot * sk_get(const void * pool) {
    static thread_local const void * tl_pool = nullptr; static thread_local sk_slot * tl_slots = nullptr;
    if (tl_pool != pool) {
        static std::mutex mu; static std::map<const void *, sk_slot *> m;
        std::lock_guard<std::mutex> lk(mu);
        auto it = m.find(pool);
        if (it == m.end()) { sk_slot * a = (sk_slot *) aligned_alloc(256, 64 * sizeof(sk_slot)); memset((void *) a, 0, 64 * sizeof(sk_slot)); it = m.emplace(pool, a).first; }
        tl_pool = pool; tl_slots = it->second;
    }
    return tl_slots;
}
// Waits between threads of a CMG: a few microseconds when every thread has its own core. sched_yield there hands the core to whatever else can
// run on it (the sender of a pipeline stage, a kernel thread) for up to a time slice: 100-300 us in the first matrix of a step
// (s005, p057, s007). So only after a long wait, unless there are more threads than cores. GGML_SDOT_YIELD=N: every N spins
static bool sdot_nopriv() { static const bool v = getenv("GGML_SDOT_NOPRIV") && atoi(getenv("GGML_SDOT_NOPRIV")); return v; }   // asked per matrix by every thread
static inline void sk_yield(int spin) {
    static const int mask = [] { const char * e = getenv("GGML_SDOT_YIELD"); int v = e ? atoi(e) : sysconf(_SC_NPROCESSORS_ONLN) >= 48 ? 1 << 20 : 1024; int p = 1; while (p < v) p <<= 1; return p - 1; }();
    if ((spin & mask) == 0) sched_yield();
}

// One quantized input row per CMG, written by its threads together (decode matvecs with a long input: every thread quantized all
// of 5120 values, 14 us of a 31 us matrix). Each thread writes its share, counts itself in and waits for the others of its CMG.
// Two buffers in turn: a thread that starts the next node waits there until all of its CMG have left this one, so nodes without a barrier
// between them are safe. GGML_SDOT_CMGQ=0: off
static const int64_t CMGQ_MAX = 1024;   // blocks of 32
static const int64_t CMGQ_REC = 4096;   // room for them: several tokens (streamk_t)
struct alignas(256) cmgq { uint32_t cnt; uint32_t pad[63]; struct alignas(256) { uint32_t n; } mine[16]; alignas(256) uint8_t rec[2][CMGQ_REC * 64]; };
static cmgq * cmgq_get(const void * pool, int nth, int g) {
    static thread_local const void * tl_pool = nullptr; static thread_local int tl_nth = 0; static thread_local cmgq * tl_q[4];
    if (tl_pool != pool || tl_nth != nth) {
        static std::mutex mu; static std::map<std::pair<const void *, int>, std::array<cmgq *, 4>> m;
        std::lock_guard<std::mutex> lk(mu);
        auto it = m.find({ pool, nth });
        if (it == m.end()) {
            std::array<cmgq *, 4> a;
            for (auto & q : a) { q = (cmgq *) aligned_alloc(65536, (sizeof(cmgq) + 65535) & ~(size_t) 65535); q->cnt = 0; for (auto & e : q->mine) e.n = 0; }   // the records: touched first by their CMG
            it = m.emplace(std::make_pair(pool, nth), a).first;
        }
        for (int i = 0; i < 4; i++) tl_q[i] = it->second[i];
        tl_pool = pool; tl_nth = nth;
    }
    return tl_q[g];
}
static bool cmgq_on() { static const bool v = !(getenv("GGML_SDOT_CMGQ") && atoi(getenv("GGML_SDOT_CMGQ")) == 0); return v; }

// Per-thread activation records of the barrier-free decode paths. Thread-private (not the plan's shared work buffer), so that
// batched nodes can run back to back without a barrier: a fast thread may start the next node while a slow one still reads its
// records of the previous node.
static uint8_t * rec_scratch(size_t bytes) {   
    static thread_local uint8_t * p = nullptr; static thread_local size_t cap = 0;
    if (bytes > cap) { free(p); cap = (bytes + 4095) & ~(size_t) 4095; p = (uint8_t *) aligned_alloc(256, cap); }
    return p;
}
// slot tag = address of the output tile (unique among the nodes of a batch, whose outputs never overlap); never 0
static inline uint32_t sk_tag(const float * tile) { return (uint32_t) ((((uintptr_t) tile) >> 6) << 1) | 1u; }
static bool splitk_on() {
    static const bool v = !(getenv("GGML_SPLITK") && atoi(getenv("GGML_SPLITK")) == 0);   // default on (FX700 combo A/B)
    return v;
}

// 1 row-tile x TK tokens, weights unpacked just in time (g-outer). Activation records interleaved [token-block][block][TK].
template <int TK, int NACC, bool GATHER, int MD = 0>
static __attribute__((noinline)) void kern_g(const uint8_t * wq, const uint16_t * ws, int rt0, const uint8_t * xr,
        float * y, float * const * yp, int ldy, int nb, int t0) {
    constexpr bool Q8 = MD == 1, G = MD == 2, NV = MD == 7;
    static_assert(!NV || NACC == 2, "kern_g: an accumulator per nibble");
    constexpr int WB = Q8 ? 512 : 256, BS = G ? 2 : 1;
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const v_u8 lut = nib_lut<MD>(p8); (void) lut;
    const uint8_t * wp = wq + (size_t) rt0 * nb * WB; const uint16_t * sp = sc_at<MD>(ws, (size_t) rt0 * nb * 16);
    const uint8_t * xp = xr + ((size_t) (t0 / TK) * nb) * TK * 64;
    v_f32 res[TK];
    UNR for (int t = 0; t < TK; t++) res[t] = svdup_n_f32(0.0f);
    for (int b = 0; b < nb; b += BS) {
        v_f32 dw, mw;
        if constexpr (NV) { dw = nv_scale(p32, sp, 0); mw = nv_scale(p32, sp, 1); } else dw = sc_load<MD>(p32, sp);
        if constexpr (G) mw = sc_load<MD>(p32, sp + 16);
        v_s32 acc[TK][NACC];
        UNR for (int t = 0; t < TK; t++) {
            acc[t][0] = (Q8 || G || NV) ? svdup_n_s32(0) : svdup_n_s32(*(const int32_t *) (xp + t * 64 + 32));
            UNR for (int a = 1; a < NACC; a++) acc[t][a] = svdup_n_s32(0);
        }
        const uint8_t * const xe = xp;   // even record (d @36, d * sum @40)
        if constexpr (G && !GATHER) {   // activation records one pair (1 KB) ahead into L1: with the pinned base registers below, clang's
                             // own loop prefetch no longer targets the next pair, and dense passes stream their records from L2
                             // (+62..132% without it). MoE (GATHER) runs over hot experts lose ~30% with it (FX700, g64R 56ae5aa)
            UNR for (int k = 0; k < 4; k++) __builtin_prefetch(xp + TK * 64 * BS + 256 * k, 0, 3);
        }
        UNR for (int h = 0; h < BS; h++) {
            // halves advance wp / xp in place: every load keeps a small immediate offset from one base (as for q4_0); an
            // offset of + 512 on the second half made the compiler compute an address for almost every broadcast load
            v_u8 v[Q8 ? 8 : 4]; UNR for (int j = 0; j < (Q8 ? 8 : 4); j++) v[j] = svld1_u8(p8, wp + 64 * j);
            const uint8_t * xh = xp, * xh4 = xp + 256;
            __asm__("" : "+r"(xh), "+r"(xh4));   // keep two separate base registers (clang otherwise re-derives every load from xh + imm)
            UNR for (int g = 0; g < 8; g++) {
                v_s8 w;
                if constexpr (Q8) w = svreinterpret_s8_u8(v[g]);
                else w = svreinterpret_s8_u8(g < 4 ? nib_lo<MD>(p8, v[g & 3], lut) : nib_hi<MD>(p8, v[g & 3], lut));
                UNR for (int t = 0; t < TK; t++) {
                    // tokens 4.. from a second base 256 B ahead: ld1rw's immediate offset reaches only 252 B
                    const uint8_t * xb = t < 4 ? xh : xh4;
                    const v_s8 xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xb + (t & 3) * 64 + 4 * g)));
                    acc[t][NV ? g >> 2 : g % NACC] = svdot_s32(acc[t][NV ? g >> 2 : g % NACC], w, xv);
                }
            }
            wp += WB; xp += TK * 64;
        }
        UNR for (int t = 0; t < TK; t++) {
            if constexpr (NV) {
                res[t] = svmla_n_f32_x(p32, res[t], svmla_f32_x(p32, svmul_f32_x(p32, svcvt_f32_s32_x(p32, acc[t][0]), dw), svcvt_f32_s32_x(p32, acc[t][1]), mw), *(const float *) (xe + t * 64 + 36));
                continue;
            }
            v_s32 s = acc[t][0];
            UNR for (int a = 1; a < NACC; a++) s = svadd_s32_x(p32, s, acc[t][a]);
            const v_f32 dxv = svdup_n_f32(*(const float *) (xe + t * 64 + 36));
            res[t] = svmla_f32_x(p32, res[t], svcvt_f32_s32_x(p32, s), svmul_f32_x(p32, dw, dxv));
            if constexpr (G) res[t] = svmla_f32_x(p32, res[t], mw, svdup_n_f32(*(const float *) (xe + t * 64 + 40)));
        }
        sp = sc_at<MD>(sp, 16 * BS);
    }
    UNR for (int t = 0; t < TK; t++) {
        float * o = GATHER ? yp[t0 + t] + (size_t) rt0 * 16 : y + (size_t) (t0 + t) * ldy + (size_t) rt0 * 16;
        svst1_f32(p32, o, res[t]);
    }
}


// 1 row-tile x 12 tokens, 2 accumulators each: 24 independent SDOT chains (kern_g<8,2> has 16; dsPE/dsPF: the loop is latency-bound,
// 77% of peak for SDOT + loads at 24 chains vs 60% at 16; with the full work 57% vs 43% on q4_g64). The 12 tokens are three quads of
// 4 consecutive records from the [8-token group][block][8] layout (q[i] = quad base at block 0; blocks 512 B apart), so the
// layout of kern_g is kept: three groups make two 12-token passes. Float results in an L1 scratch, so all registers go to the
// chains. outs[t]: token t's output row. q4_0 / q4_g64 only.
template <bool GATHER, int MD>
static __attribute__((noinline)) void kern_12(const uint8_t * wq, const uint16_t * ws, int rt0, const uint8_t * const * q,
        float * const * outs, int nb, int b_lo, int b_hi, bool accum) {
    static_assert(MD == 0 || MD == 2, "kern_12: q4_0 / q4_g64");
    constexpr int TK = 12, NACC = 2;
    constexpr bool G = MD == 2;
    constexpr int WB = 256, BS = G ? 2 : 1;
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const uint8_t * wp = wq + ((size_t) rt0 * nb + b_lo) * WB; const uint16_t * sp = ws + ((size_t) rt0 * nb + b_lo) * 16;
    const uint8_t * x0 = q[0] + (size_t) b_lo * 512, * x1 = q[1] + (size_t) b_lo * 512, * x2 = q[2] + (size_t) b_lo * 512;
    alignas(256) float res[TK * 16];
    UNR for (int t = 0; t < TK; t++) svst1_f32(p32, res + 16 * t, accum ? svld1_f32(p32, outs[t] + (size_t) rt0 * 16) : svdup_n_f32(0.0f));
    for (int b = b_lo; b < b_hi; b += BS) {
        const v_f32 dw = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, sp)));
        v_f32 mw = svdup_n_f32(0.0f);
        if constexpr (G) mw = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, sp + 16)));
        const uint8_t * const e0 = x0, * const e1 = x1, * const e2 = x2;   // even records (d @36, d * sum @40)
        v_s32 acc[TK][NACC];
        UNR for (int t = 0; t < TK; t++) {
            const uint8_t * eb = t < 4 ? e0 : (t < 8 ? e1 : e2);
            acc[t][0] = G ? svdup_n_s32(0) : svdup_n_s32(*(const int32_t *) (eb + (t & 3) * 64 + 32));
            UNR for (int a = 1; a < NACC; a++) acc[t][a] = svdup_n_s32(0);
        }
        if constexpr (G && !GATHER) {   // next pair of each quad into L1 (as kern_g)
            __builtin_prefetch(x0 + 1024, 0, 3); __builtin_prefetch(x0 + 1536, 0, 3);
            __builtin_prefetch(x1 + 1024, 0, 3); __builtin_prefetch(x1 + 1536, 0, 3);
            __builtin_prefetch(x2 + 1024, 0, 3); __builtin_prefetch(x2 + 1536, 0, 3);
        }
        UNR for (int h = 0; h < BS; h++) {
            v_u8 v[4]; UNR for (int j = 0; j < 4; j++) v[j] = svld1_u8(p8, wp + 64 * j);
            const uint8_t * xa = x0, * xb = x1, * xc = x2;
            __asm__("" : "+r"(xa), "+r"(xb), "+r"(xc));
            UNR for (int g = 0; g < 8; g++) {
                const v_s8 w = svreinterpret_s8_u8(g < 4 ? svand_n_u8_x(p8, v[g & 3], 0x0F) : svlsr_n_u8_x(p8, v[g & 3], 4));
                UNR for (int t = 0; t < TK; t++) {
                    const uint8_t * xq = t < 4 ? xa : (t < 8 ? xb : xc);
                    const v_s8 xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xq + (t & 3) * 64 + 4 * g)));
                    acc[t][g % NACC] = svdot_s32(acc[t][g % NACC], w, xv);
                }
            }
            wp += WB; x0 += 512; x1 += 512; x2 += 512;
        }
        UNR for (int t = 0; t < TK; t++) {
            const uint8_t * eb = t < 4 ? e0 : (t < 8 ? e1 : e2);
            const v_s32 sm = svadd_s32_x(p32, acc[t][0], acc[t][1]);
            v_f32 r = svmla_f32_x(p32, svld1_f32(p32, res + 16 * t), svcvt_f32_s32_x(p32, sm), svmul_n_f32_x(p32, dw, *(const float *) (eb + (t & 3) * 64 + 36)));
            if constexpr (G) r = svmla_n_f32_x(p32, r, mw, *(const float *) (eb + (t & 3) * 64 + 40));
            svst1_f32(p32, res + 16 * t, r);
        }
        sp += 16 * BS;
    }
    UNR for (int t = 0; t < TK; t++) svst1_f32(p32, outs[t] + (size_t) rt0 * 16, svld1_f32(p32, res + 16 * t));
}
// K chunk (32-blocks) of the 12-token passes: one pass streams 12 x 64 B of activation records per block past the weight tile, so
// at K=2048 (48 KB of records + 18 KB of tile) the tile no longer stays in the 64 KB L1 between the passes of a tile (dsPG: pp512
// 579 vs 610 tok/s unchunked). Chunks of KC blocks: all passes of a tile over one chunk, results accumulated in y. 0 = whole K
static int k12_kc() {
    static const int v = getenv("GGML_SDOT_K12_KC") ? atoi(getenv("GGML_SDOT_K12_KC")) : 32;
    return v;
}
static bool k12_on() {   // GGML_SDOT_K12=1: on. Off by default: dsPG/dsPH pp512 566 (KC 32) / 580 (whole K) vs 616 tok/s off. Suspected:
                         // the three record streams are nb * 512 B apart (32 KB at K=2048), a multiple of the 16 KB L1 way, so
                         // they and their prefetches share L1 sets (4-way); the fix would be the 12-token record layout of dsPF
    static const bool v = getenv("GGML_SDOT_K12") && atoi(getenv("GGML_SDOT_K12")) != 0;
    return v;
}

// ---------------------------------------------------------------- prefill kernel issue-mix microbenchmark
// kern_g's loop with parts switched off, on L1-resident data: what the SDOTs alone, + the nibble unpack, + the per-block float
// epilogue cost (ggml_sdot_kern_bench, a64fx/tools/bench-kern). Same register use and loads as kern_g<8, 2, false, MD>.
template <int TK, bool UNPACK, bool EPI, int MD>
static __attribute__((noinline)) void kern_x(const uint8_t * wq, const uint16_t * ws, const uint8_t * xr, float * y, int nb) {
    constexpr int NACC = 2;
    constexpr bool G = MD == 2;
    constexpr int WB = 256, BS = G ? 2 : 1;
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const uint8_t * wp = wq; const uint16_t * sp = ws; const uint8_t * xp = xr;
    v_f32 res[TK]; v_s32 tot[TK];
    UNR for (int t = 0; t < TK; t++) { res[t] = svdup_n_f32(0.0f); tot[t] = svdup_n_s32(0); }
    for (int b = 0; b < nb; b += BS) {
        v_f32 dw = svdup_n_f32(0.0f), mw = dw;
        if constexpr (EPI) {
            dw = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, sp)));
            if constexpr (G) mw = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, sp + 16)));
        }
        v_s32 acc[TK][NACC];
        UNR for (int t = 0; t < TK; t++) UNR for (int a = 0; a < NACC; a++) { if constexpr (EPI) acc[t][a] = svdup_n_s32(0); else { if (a) acc[t][a] = svdup_n_s32(0); else acc[t][a] = tot[t]; } }
        const uint8_t * const xe = xp;
        UNR for (int h = 0; h < BS; h++) {
            v_u8 v[4]; UNR for (int j = 0; j < 4; j++) v[j] = svld1_u8(p8, wp + 64 * j);
            const uint8_t * xh = xp, * xh4 = xp + 256;
            __asm__("" : "+r"(xh), "+r"(xh4));
            UNR for (int g = 0; g < 8; g++) {
                v_s8 w;
                if constexpr (UNPACK) w = svreinterpret_s8_u8(g < 4 ? svand_n_u8_x(p8, v[g & 3], 0x0F) : svlsr_n_u8_x(p8, v[g & 3], 4));
                else w = svreinterpret_s8_u8(v[g & 3]);
                UNR for (int t = 0; t < TK; t++) {
                    const uint8_t * xb = t < 4 ? xh : xh4;
                    const v_s8 xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xb + (t & 3) * 64 + 4 * g)));
                    acc[t][g % NACC] = svdot_s32(acc[t][g % NACC], w, xv);
                }
            }
            wp += WB; xp += TK * 64;
        }
        UNR for (int t = 0; t < TK; t++) {
            if constexpr (EPI) {
                v_s32 sum = svadd_s32_x(p32, acc[t][0], acc[t][1]);
                const v_f32 dxv = svdup_n_f32(*(const float *) (xe + t * 64 + 36));
                res[t] = svmla_f32_x(p32, res[t], svcvt_f32_s32_x(p32, sum), svmul_f32_x(p32, dw, dxv));
                if constexpr (G) res[t] = svmla_f32_x(p32, res[t], mw, svdup_n_f32(*(const float *) (xe + t * 64 + 40)));
            } else {
                tot[t] = svadd_s32_x(p32, acc[t][0], acc[t][1]);
            }
        }
        sp += 16 * BS;
    }
    UNR for (int t = 0; t < TK; t++) { if constexpr (EPI) svst1_f32(p32, y + 16 * t, res[t]); else svst1_f32(p32, y + 16 * t, svcvt_f32_s32_x(p32, tot[t])); }
}

// kern_g's loop with each token's 32 activation bytes loaded as two replicated quads (LD1RQ) and the group picked by lane-indexed
// SDOT: 2 loads per token per 32-block instead of 8 broadcasts (dsPB: SDOT + broadcasts alone reach only 58-60% of peak)
template <int TK, int NACC, bool UNPACK, bool EPI, int MD>
static __attribute__((noinline)) void kern_l(const uint8_t * wq, const uint16_t * ws, const uint8_t * xr, float * y, int nb) {
    constexpr bool G = MD == 2;
    constexpr int WB = 256, BS = G ? 2 : 1;
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const uint8_t * wp = wq; const uint16_t * sp = ws; const uint8_t * xp = xr;
    v_f32 res[TK]; v_s32 tot[TK];
    UNR for (int t = 0; t < TK; t++) { res[t] = svdup_n_f32(0.0f); tot[t] = svdup_n_s32(0); }
    for (int b = 0; b < nb; b += BS) {
        v_s32 acc[TK][NACC];
        UNR for (int t = 0; t < TK; t++) UNR for (int a = 0; a < NACC; a++) { if constexpr (EPI) acc[t][a] = svdup_n_s32(0); else { if (a) acc[t][a] = svdup_n_s32(0); else acc[t][a] = tot[t]; } }
        const uint8_t * const xe = xp;
        UNR for (int h = 0; h < BS; h++) {
            v_s8 w[8];
            UNR for (int j = 0; j < 4; j++) {
                const v_u8 v = svld1_u8(p8, wp + 64 * j);
                if constexpr (UNPACK) { w[j] = svreinterpret_s8_u8(svand_n_u8_x(p8, v, 0x0F)); w[j + 4] = svreinterpret_s8_u8(svlsr_n_u8_x(p8, v, 4)); }
                else { w[j] = svreinterpret_s8_u8(v); w[j + 4] = svreinterpret_s8_u8(v); }
            }
            UNR for (int t = 0; t < TK; t++) {
                const v_s8 q0 = svld1rq_s8(p8, (const int8_t *) (xp + t * 64)), q1 = svld1rq_s8(p8, (const int8_t *) (xp + t * 64 + 16));
                acc[t][0 % NACC] = svdot_lane_s32(acc[t][0 % NACC], w[0], q0, 0);
                acc[t][1 % NACC] = svdot_lane_s32(acc[t][1 % NACC], w[1], q0, 1);
                acc[t][2 % NACC] = svdot_lane_s32(acc[t][2 % NACC], w[2], q0, 2);
                acc[t][3 % NACC] = svdot_lane_s32(acc[t][3 % NACC], w[3], q0, 3);
                acc[t][4 % NACC] = svdot_lane_s32(acc[t][4 % NACC], w[4], q1, 0);
                acc[t][5 % NACC] = svdot_lane_s32(acc[t][5 % NACC], w[5], q1, 1);
                acc[t][6 % NACC] = svdot_lane_s32(acc[t][6 % NACC], w[6], q1, 2);
                acc[t][7 % NACC] = svdot_lane_s32(acc[t][7 % NACC], w[7], q1, 3);
            }
            wp += WB; xp += TK * 64;
        }
        UNR for (int t = 0; t < TK; t++) {
            v_s32 sum = acc[t][0];
            UNR for (int a = 1; a < NACC; a++) sum = svadd_s32_x(p32, sum, acc[t][a]);
            if constexpr (EPI) {
                const v_f32 dw = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, sp)));
                res[t] = svmla_f32_x(p32, res[t], svcvt_f32_s32_x(p32, sum), svmul_f32_x(p32, dw, svdup_n_f32(*(const float *) (xe + t * 64 + 36))));
                if constexpr (G) res[t] = svmla_f32_x(p32, res[t], svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, sp + 16))), svdup_n_f32(*(const float *) (xe + t * 64 + 40)));
            } else tot[t] = sum;
        }
        sp += 16 * BS;
    }
    UNR for (int t = 0; t < TK; t++) { if constexpr (EPI) svst1_f32(p32, y + 16 * t, res[t]); else svst1_f32(p32, y + 16 * t, svcvt_f32_s32_x(p32, tot[t])); }
}

// RT row tiles x TK tokens per register block with broadcast activation loads (as kern_g): each broadcast feeds RT SDOTs, so loads
// per SDOT drop from (TK*8 + 4) / (TK*8) to (TK*8 + RT*4) / (RT*TK*8). dsPC: lane-indexed SDOT (LD1RQ) was slower than broadcasts
template <int RT, int TK, int NACC, bool UNPACK, bool EPI, int MD>
static __attribute__((noinline)) void kern_r(const uint8_t * wq, const uint16_t * ws, const uint8_t * xr, float * y, int nb) {
    constexpr bool G = MD == 2;
    constexpr int WB = 256, BS = G ? 2 : 1;
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const uint8_t * wp[RT]; const uint16_t * sp[RT];
    UNR for (int r = 0; r < RT; r++) { wp[r] = wq + (size_t) r * nb * WB; sp[r] = ws + (size_t) r * nb * 16; }
    const uint8_t * xp = xr;
    v_f32 res[RT][TK]; v_s32 tot[RT][TK];
    UNR for (int r = 0; r < RT; r++) UNR for (int t = 0; t < TK; t++) { res[r][t] = svdup_n_f32(0.0f); tot[r][t] = svdup_n_s32(0); }
    for (int b = 0; b < nb; b += BS) {
        v_s32 acc[RT][TK][NACC];
        UNR for (int r = 0; r < RT; r++) UNR for (int t = 0; t < TK; t++) UNR for (int a = 0; a < NACC; a++) {
            if constexpr (EPI) acc[r][t][a] = svdup_n_s32(0); else { if (a) acc[r][t][a] = svdup_n_s32(0); else acc[r][t][a] = tot[r][t]; } }
        const uint8_t * const xe = xp;
        UNR for (int h = 0; h < BS; h++) {
            v_u8 v[RT][4];
            UNR for (int r = 0; r < RT; r++) UNR for (int j = 0; j < 4; j++) v[r][j] = svld1_u8(p8, wp[r] + 64 * j);
            const uint8_t * xh = xp;
            __asm__("" : "+r"(xh));
            UNR for (int g = 0; g < 8; g++) {
                v_s8 w[RT];
                UNR for (int r = 0; r < RT; r++) {
                    if constexpr (UNPACK) w[r] = svreinterpret_s8_u8(g < 4 ? svand_n_u8_x(p8, v[r][g & 3], 0x0F) : svlsr_n_u8_x(p8, v[r][g & 3], 4));
                    else w[r] = svreinterpret_s8_u8(v[r][g & 3]);
                }
                UNR for (int t = 0; t < TK; t++) {
                    const v_s8 xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xh + t * 64 + 4 * g)));
                    UNR for (int r = 0; r < RT; r++) acc[r][t][g % NACC] = svdot_s32(acc[r][t][g % NACC], w[r], xv);
                }
            }
            UNR for (int r = 0; r < RT; r++) wp[r] += WB;
            xp += TK * 64;
        }
        UNR for (int r = 0; r < RT; r++) {
            v_f32 dw = svdup_n_f32(0.0f), mw = dw;
            if constexpr (EPI) {
                dw = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, sp[r])));
                if constexpr (G) mw = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, sp[r] + 16)));
            }
            UNR for (int t = 0; t < TK; t++) {
                v_s32 sum = acc[r][t][0];
                UNR for (int a = 1; a < NACC; a++) sum = svadd_s32_x(p32, sum, acc[r][t][a]);
                if constexpr (EPI) {
                    res[r][t] = svmla_f32_x(p32, res[r][t], svcvt_f32_s32_x(p32, sum), svmul_f32_x(p32, dw, svdup_n_f32(*(const float *) (xe + t * 64 + 36))));
                    if constexpr (G) res[r][t] = svmla_f32_x(p32, res[r][t], mw, svdup_n_f32(*(const float *) (xe + t * 64 + 40)));
                } else tot[r][t] = sum;
            }
            sp[r] += 16 * BS;
        }
    }
    UNR for (int r = 0; r < RT; r++) UNR for (int t = 0; t < TK; t++) {
        if constexpr (EPI) svst1_f32(p32, y + 16 * (r * TK + t), res[r][t]); else svst1_f32(p32, y + 16 * (r * TK + t), svcvt_f32_s32_x(p32, tot[r][t]));
    }
}

// TK tokens x NACC accumulators, SDOT + broadcast loads only: does the SDOT+loads ceiling (57-60% at NACC=2) rise with more
// independent accumulator chains (latency-bound) or not (issue-bound)?
// dsTM correction: kern_c and kern_m read token t % 8 (8 records per block), so for TK = 12 tokens 8-11 repeated tokens 0-3:
// clang shared their loads (kern_c: 64 ld1rw per 96 SDOT) or merged the identical chains outright (kern_m<12,2,2>: 128 SDOT per
// 64-block instead of 192), so dsPE's "77% at 24 chains" and the bench's 54-59% for TK12 counted work not done (kern_m TK12 really
// ~39%; kern_12 never won in the model for that reason). Both now read TK distinct token records per block.
template <int TK, int NACC>
static __attribute__((noinline)) void kern_c(const uint8_t * wq, const uint8_t * xr, float * y, int nb) {
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const uint8_t * wp = wq; const uint8_t * xp = xr;
    v_s32 acc[TK][NACC];
    UNR for (int t = 0; t < TK; t++) UNR for (int a = 0; a < NACC; a++) acc[t][a] = svdup_n_s32(0);
    for (int b = 0; b < nb; b++) {
        v_u8 v[4]; UNR for (int j = 0; j < 4; j++) v[j] = svld1_u8(p8, wp + 64 * j);
        const uint8_t * xh = xp; __asm__("" : "+r"(xh));
        UNR for (int g = 0; g < 8; g++) {
            const v_s8 w = svreinterpret_s8_u8(v[g & 3]);
            UNR for (int t = 0; t < TK; t++)
                acc[t][g % NACC] = svdot_s32(acc[t][g % NACC], w, svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xh + t * 64 + 4 * g))));
        }
        wp += 256; xp += TK * 64;
    }
    UNR for (int t = 0; t < TK; t++) { v_s32 sum = acc[t][0]; UNR for (int a = 1; a < NACC; a++) sum = svadd_s32_x(p32, sum, acc[t][a]); svst1_f32(p32, y + 16 * t, svcvt_f32_s32_x(p32, sum)); }
}

// integer sub-scales (q4_0-like, symmetric): per 32-block a 16-lane int8 sub-scale vector and one integer MLA per token; the float
// epilogue every 8 blocks (activations with one scale per 256), float results kept in memory (frees 8 registers)
template <int TK, int NACC>
static __attribute__((noinline)) void kern_s(const uint8_t * wq, const uint16_t * ws, const uint8_t * xr, float * y, int nb) {
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const uint8_t * wp = wq; const uint8_t * xp = xr; const int8_t * sub = (const int8_t *) ws;
    UNR for (int t = 0; t < TK; t++) svst1_f32(p32, y + 16 * t, svdup_n_f32(0.0f));
    for (int b0 = 0; b0 < nb; b0 += 8) {
        v_s32 tot[TK];
        UNR for (int t = 0; t < TK; t++) tot[t] = svdup_n_s32(0);
        const uint8_t * const xe = xp;
        for (int b = b0; b < b0 + 8 && b < nb; b++) {
            v_s32 acc[TK][NACC];
            UNR for (int t = 0; t < TK; t++) UNR for (int a = 0; a < NACC; a++) acc[t][a] = svdup_n_s32(0);
            v_u8 v[4]; UNR for (int j = 0; j < 4; j++) v[j] = svld1_u8(p8, wp + 64 * j);
            const uint8_t * xh = xp; __asm__("" : "+r"(xh));
            UNR for (int g = 0; g < 8; g++) {
                const v_s8 w = svreinterpret_s8_u8(g < 4 ? svand_n_u8_x(p8, v[g & 3], 0x0F) : svlsr_n_u8_x(p8, v[g & 3], 4));
                UNR for (int t = 0; t < TK; t++)
                    acc[t][g % NACC] = svdot_s32(acc[t][g % NACC], w, svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xh + t * 64 + 4 * g))));
            }
            const v_s32 sv = svld1sb_s32(p32, sub + (size_t) b * 16);
            UNR for (int t = 0; t < TK; t++) {
                v_s32 sum = acc[t][0]; UNR for (int a = 1; a < NACC; a++) sum = svadd_s32_x(p32, sum, acc[t][a]);
                tot[t] = svmla_s32_x(p32, tot[t], sum, sv);
            }
            wp += 256; xp += TK * 64;
        }
        const v_f32 dw = svdup_n_f32(0.001f);
        UNR for (int t = 0; t < TK; t++)
            svst1_f32(p32, y + 16 * t, svmla_f32_x(p32, svld1_f32(p32, y + 16 * t), svcvt_f32_s32_x(p32, tot[t]), svmul_n_f32_x(p32, dw, *(const float *) (xe + t * 64 + 36))));
    }
}

// dsPE: SDOT + loads reach 77% of peak with 24 accumulator chains (TK12 NACC2) vs 60% with 16 (kern_g's TK8 NACC2): latency-bound.
// TK tokens x NACC accumulators with the full kern_g work (unpack, per-block float epilogue), the float results in an L1 scratch
// (load, fmla, store per token per block) so all registers go to the integer chains.
template <int TK, int NACC, int MD>
static __attribute__((noinline)) void kern_m(const uint8_t * wq, const uint16_t * ws, const uint8_t * xr, float * y, int nb) {
    constexpr bool G = MD == 2;
    constexpr int WB = 256, BS = G ? 2 : 1;
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const uint8_t * wp = wq; const uint16_t * sp = ws; const uint8_t * xp = xr;
    alignas(256) float res[TK * 16];
    UNR for (int t = 0; t < TK; t++) svst1_f32(p32, res + 16 * t, svdup_n_f32(0.0f));
    for (int b = 0; b < nb; b += BS) {
        v_s32 acc[TK][NACC];
        UNR for (int t = 0; t < TK; t++) UNR for (int a = 0; a < NACC; a++) acc[t][a] = svdup_n_s32(0);
        const uint8_t * const xe = xp;
        UNR for (int h = 0; h < BS; h++) {
            v_u8 v[4]; UNR for (int j = 0; j < 4; j++) v[j] = svld1_u8(p8, wp + 64 * j);
            const uint8_t * xh = xp; __asm__("" : "+r"(xh));
            UNR for (int g = 0; g < 8; g++) {
                const v_s8 w = svreinterpret_s8_u8(g < 4 ? svand_n_u8_x(p8, v[g & 3], 0x0F) : svlsr_n_u8_x(p8, v[g & 3], 4));
                UNR for (int t = 0; t < TK; t++)
                    acc[t][g % NACC] = svdot_s32(acc[t][g % NACC], w, svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xh + t * 64 + 4 * g))));
            }
            wp += WB; xp += TK * 64;
        }
        const v_f32 dw = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, sp)));
        v_f32 mw = svdup_n_f32(0.0f);
        if constexpr (G) mw = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, sp + 16)));
        UNR for (int t = 0; t < TK; t++) {
            v_s32 sum = acc[t][0]; UNR for (int a = 1; a < NACC; a++) sum = svadd_s32_x(p32, sum, acc[t][a]);
            v_f32 r = svmla_f32_x(p32, svld1_f32(p32, res + 16 * t), svcvt_f32_s32_x(p32, sum), svmul_n_f32_x(p32, dw, *(const float *) (xe + t * 64 + 36)));
            if constexpr (G) r = svmla_n_f32_x(p32, r, mw, *(const float *) (xe + t * 64 + 40));
            svst1_f32(p32, res + 16 * t, r);
        }
        sp += 16 * BS;
    }
    UNR for (int t = 0; t < TK; t++) svst1_f32(p32, y + 16 * t, svld1_f32(p32, res + 16 * t));
}

// rows x tokens per call for the variant (kern_bench computes TOPS from it)
extern "C" int ggml_sdot_kern_bench_tokens(int variant) {
    switch (variant) { case 8: return 6; case 9: case 10: case 11: return 2 * 4; case 12: return 2 * 3; case 15: case 17: return 12;
                       case 19: case 28: case 29: case 30: case 31: case 32: case 33: case 35: case 36: case 37: case 40: case 42: case 43: case 46: case 47: case 50: case 51: case 56: case 57: return 2 * 12;
                       case 44: case 45: case 48: case 49: case 54: case 55: return 2 * 10;
                       case 52: case 53: return 2 * 8;
                       case 38: case 39: case 41: return 2 * 8;
                       case 34: return 2 * 11; case 20: return 2 * 8; case 21: return 12; case 22: return 8; case 23: return 6;
                       case 24: return 3 * 8; case 25: return 4 * 6; case 26: return 3 * 6; case 27: return 4 * 4; default: return 8; }
}
static double kp_bench(int variant, int md, int nb, int reps);   // kern_p variants 19-23 (defined after kern_p)

// variant 0: kern_g<8, 2, false, MD> itself; 1: SDOT + loads only; 2: + unpack; 3: + epilogue (no unpack); 4: unpack + epilogue (= 0's work)
// md 0 = q4_0 layout, 2 = q4_g64. One 16-row tile x 8 tokens x nb 32-blocks per call, data in L1 (nb <= 64). Returns ns per call.
extern "C" double ggml_sdot_kern_bench(int variant, int md, int nb, int reps) {
    if (variant >= 19) return kp_bench(variant, md, nb, reps);
    nb &= ~1; if (nb < 2) nb = 2; if (nb > 64) nb = 64;
    std::vector<uint8_t> wq(2 * (size_t) nb * 256 + 256), xr((size_t) nb * 12 * 64 + 1024);
    std::vector<uint16_t> ws(2 * (size_t) nb * 16 + 64);
    for (size_t i = 0; i < wq.size(); i++) wq[i] = (uint8_t) (i * 37 + 11);
    for (size_t i = 0; i < xr.size(); i++) xr[i] = (uint8_t) (i * 13 + 5);
    // record floats (d @36, d*sum @40) must be normal: the byte pattern alone made subnormal / NaN scales, which A64FX handles
    // in microcode (dsPA's first run: the epilogue variants at 8-13% were that)
    for (size_t r = 0; r + 64 <= xr.size(); r += 64) { const float d = 0.0123f, ds = 0.5f; memcpy(&xr[r + 36], &d, 4); memcpy(&xr[r + 40], &ds, 4); }
    for (size_t i = 0; i < ws.size(); i++) ws[i] = 0x3c00;   // fp16 1.0
    alignas(256) float y[16 * 16];
    auto run = [&](auto fn) {
        for (int r = 0; r < 16; r++) fn();
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; r++) fn();
        return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / reps;
    };
    const uint8_t * W = wq.data(); const uint16_t * S = ws.data(); const uint8_t * X = xr.data();
    if (md == 2) {
        switch (variant) {
            case 0: return run([&] { kern_g<8, 2, false, 2>(W, S, 0, X, y, nullptr, 16, nb, 0); });
            case 1: return run([&] { kern_x<8, false, false, 2>(W, S, X, y, nb); });
            case 2: return run([&] { kern_x<8, true, false, 2>(W, S, X, y, nb); });
            case 3: return run([&] { kern_x<8, false, true, 2>(W, S, X, y, nb); });
            case 4: return run([&] { kern_x<8, true, true, 2>(W, S, X, y, nb); });
            case 5: return run([&] { kern_l<8, 2, false, false, 2>(W, S, X, y, nb); });
            case 6: return run([&] { kern_l<8, 2, true, true, 2>(W, S, X, y, nb); });
            case 7: return run([&] { kern_l<8, 1, true, true, 2>(W, S, X, y, nb); });
            case 8: return run([&] { kern_l<6, 2, true, true, 2>(W, S, X, y, nb); });
            case 9: return run([&] { kern_r<2, 4, 1, false, false, 2>(W, S, X, y, nb); });
            case 10: return run([&] { kern_r<2, 4, 1, true, true, 2>(W, S, X, y, nb); });
            case 11: return run([&] { kern_r<2, 4, 2, true, true, 2>(W, S, X, y, nb); });
            case 12: return run([&] { kern_r<2, 3, 2, true, true, 2>(W, S, X, y, nb); });
            case 13: return run([&] { kern_c<8, 3>(W, X, y, nb); });
            case 14: return run([&] { kern_c<8, 4>(W, X, y, nb); });
            case 15: return run([&] { kern_c<12, 2>(W, X, y, nb); });
            case 16: return run([&] { kern_s<8, 2>(W, S, X, y, nb); });
            case 17: return run([&] { kern_m<12, 2, 2>(W, S, X, y, nb); });
            default: return run([&] { kern_m<8, 3, 2>(W, S, X, y, nb); });
        }
    }
    switch (variant) {
        case 0: return run([&] { kern_g<8, 2, false, 0>(W, S, 0, X, y, nullptr, 16, nb, 0); });
        case 1: return run([&] { kern_x<8, false, false, 0>(W, S, X, y, nb); });
        case 2: return run([&] { kern_x<8, true, false, 0>(W, S, X, y, nb); });
        case 3: return run([&] { kern_x<8, false, true, 0>(W, S, X, y, nb); });
        case 4: return run([&] { kern_x<8, true, true, 0>(W, S, X, y, nb); });
        case 5: return run([&] { kern_l<8, 2, false, false, 0>(W, S, X, y, nb); });
        case 6: return run([&] { kern_l<8, 2, true, true, 0>(W, S, X, y, nb); });
        case 7: return run([&] { kern_l<8, 1, true, true, 0>(W, S, X, y, nb); });
        case 8: return run([&] { kern_l<6, 2, true, true, 0>(W, S, X, y, nb); });
        case 9: return run([&] { kern_r<2, 4, 1, false, false, 0>(W, S, X, y, nb); });
        case 10: return run([&] { kern_r<2, 4, 1, true, true, 0>(W, S, X, y, nb); });
        case 11: return run([&] { kern_r<2, 4, 2, true, true, 0>(W, S, X, y, nb); });
        case 12: return run([&] { kern_r<2, 3, 2, true, true, 0>(W, S, X, y, nb); });
        case 13: return run([&] { kern_c<8, 3>(W, X, y, nb); });
        case 14: return run([&] { kern_c<8, 4>(W, X, y, nb); });
        case 15: return run([&] { kern_c<12, 2>(W, X, y, nb); });
        case 16: return run([&] { kern_s<8, 2>(W, S, X, y, nb); });
        case 17: return run([&] { kern_m<12, 2, 0>(W, S, X, y, nb); });
        default: return run([&] { kern_m<8, 3, 0>(W, S, X, y, nb); });
    }
}

// ---------------------------------------------------------------- blocked multi-token kernel (2..T tokens)
// Register block: RT row tiles (16 rows each) x TK tokens. Per 32-wide K block the weights of the RT tiles are loaded ONCE and
// applied to all TK tokens; each token's 32 activation bytes come in as two 16-byte quads replicated over the vector (LD1RQ) and
// the 4-byte group is picked by lane-indexed SDOT, so a token costs 2 + 2 scalar loads per block instead of 8 + 2 broadcasts.
// RT=2, TK=4 (q4_0): 8 accumulators + 8 results + 8 weight vectors + 4 quads = 28 live vectors of 32.
// Token t, block b record at xb[t] + b * xbs. Output tile r of token t at yo[t] + (rt0 + r) * 16; the last tile stores only vlast columns.
template <int RT, int TK, int PFD, int MD, bool DUP>
static __attribute__((noinline)) void kern_blk(const uint8_t * wq, const uint16_t * ws, int rt0, const uint8_t * const * xb, size_t xbs,
        float * const * yo, int nb, int vlast) {
    constexpr bool Q8 = MD == 1, G = MD == 2, NS = MD == 7;   // NS: a scale and a sum per nibble
    constexpr int WB = Q8 ? 512 : 256, NV = Q8 ? 8 : 4, BS = G ? 2 : 1;
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const v_u8 lut = nib_lut<MD>(p8); (void) lut;
    const uint8_t * wp[RT]; const uint16_t * sp[RT]; const uint8_t * xp[TK];
    v_f32 res[RT][TK];
    UNR for (int r = 0; r < RT; r++) {
        wp[r] = wq + (size_t) (rt0 + r) * nb * WB; sp[r] = sc_at<MD>(ws, (size_t) (rt0 + r) * nb * 16);
        UNR for (int t = 0; t < TK; t++) res[r][t] = svdup_n_f32(0.0f);
        if (PFD) for (int j = 0; j < PFD && j < nb; j++) { PF2(wp[r] + (size_t) WB * j); if (!(j & 7)) PF2(sp[r] + 16 * j); }
    }
    UNR for (int t = 0; t < TK; t++) xp[t] = xb[t];
    for (int b = 0; b < nb; b += BS) {
        v_f32 dw[RT], mw[RT];
        v_s32 acc[RT][TK];
        UNR for (int t = 0; t < TK; t++) {
            const v_s32 a0 = (Q8 || G || NS) ? svdup_n_s32(0) : svdup_n_s32(*(const int32_t *) (xp[t] + 32));
            UNR for (int r = 0; r < RT; r++) acc[r][t] = a0;
        }
        UNR for (int hb = 0; hb < BS; hb++) {
        v_u8 v[RT][NV];
        UNR for (int r = 0; r < RT; r++) {
            if (PFD && b + hb + PFD < nb) { PF2(wp[r] + (size_t) WB * PFD); if (!((b + hb) & 7)) PF2(sp[r] + 16 * PFD); }
            UNR for (int j = 0; j < NV; j++) v[r][j] = svld1_u8(p8, wp[r] + 64 * j);
            if constexpr (NS) { dw[r] = nv_scale(p32, sp[r], 0); mw[r] = nv_scale(p32, sp[r], 1); } else
            if (hb == 0) dw[r] = sc_load<MD>(p32, sp[r]);
            else         mw[r] = sc_load<MD>(p32, sp[r]);
            wp[r] += WB; sp[r] = sc_at<MD>(sp[r], 16);
        }
        constexpr size_t xo = 0;   // halves advance xp[] in place (see kern_g)
        UNR for (int h = 0; h < 2; h++) {
            v_s8 xq[TK];
            if constexpr (!DUP) { UNR for (int t = 0; t < TK; t++) xq[t] = svld1rq_s8(p8, (const int8_t *) (xp[t] + xo + 16 * h)); }
#define KB_G(gg)                                                                                                                  \
            UNR for (int r = 0; r < RT; r++) {                                                                                     \
                v_u8 wu;                                                                                                           \
                if constexpr (Q8) wu = v[r][4 * h + gg];                                                                           \
                else if (h == 0)  wu = nib_lo<MD>(p8, v[r][gg], lut);                                                           \
                else              wu = nib_hi<MD>(p8, v[r][gg], lut);                                                              \
                const v_s8 w = svreinterpret_s8_u8(wu);                                                                            \
                UNR for (int t = 0; t < TK; t++) {                                                                                \
                    if constexpr (DUP) acc[r][t] = svdot_s32(acc[r][t], w, svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xp[t] + xo + 4 * (4 * h + gg))))); \
                    else               acc[r][t] = svdot_lane_s32(acc[r][t], w, xq[t], gg);                                          \
                }                                                                                                                  \
            }
            KB_G(0) KB_G(1) KB_G(2) KB_G(3)
            if constexpr (NS) if (h == 0) { UNR for (int t = 0; t < TK; t++) { const float dx = *(const float *) (xp[t] + 36); UNR for (int r = 0; r < RT; r++) {
                res[r][t] = svmla_f32_x(p32, res[r][t], svcvt_f32_s32_x(p32, acc[r][t]), svmul_n_f32_x(p32, dw[r], dx)); acc[r][t] = svdup_n_s32(0); } } }
#undef KB_G
        }
        if (G && hb == 0) { UNR for (int t = 0; t < TK; t++) xp[t] += xbs; }
        }
        UNR for (int t = 0; t < TK; t++) {
            const uint8_t * xe = G ? xp[t] - xbs : xp[t];   // even record (d @36, d * sum @40)
            const v_f32 dxv = svdup_n_f32(*(const float *) (xe + 36));
            UNR for (int r = 0; r < RT; r++) {
                res[r][t] = svmla_f32_x(p32, res[r][t], svcvt_f32_s32_x(p32, acc[r][t]), svmul_f32_x(p32, NS ? mw[r] : dw[r], dxv));
                if constexpr (G) res[r][t] = svmla_f32_x(p32, res[r][t], mw[r], svdup_n_f32(*(const float *) (xe + 40)));
            }
            xp[t] += xbs;
        }
    }
    UNR for (int r = 0; r < RT; r++) {
        const svbool_t ps = (r == RT - 1 && vlast < 16) ? svwhilelt_b32_s32(0, vlast) : p32;
        UNR for (int t = 0; t < TK; t++) svst1_f32(ps, yo[t] + (size_t) (rt0 + r) * 16, res[r][t]);
    }
}

// up to 4 tokens that share a record stride
struct tok_quad { int n; size_t xbs; const uint8_t * xb[4]; float * yo[4]; };

template <int PFD, int MD, bool DUP>
static void kb_call(int rc, const tok_quad & q, const uint8_t * wq, const uint16_t * ws, int rt, int nb, int vlast) {
#define KB(R, TK) kern_blk<R, TK, PFD, MD, DUP>(wq, ws, rt, q.xb, q.xbs, q.yo, nb, vlast)
    if (MD != 1 && rc == 2) { switch (q.n) { case 1: KB(2, 1); break; case 2: KB(2, 2); break; case 3: KB(2, 3); break; default: KB(2, 4); } }
    else                { switch (q.n) { case 1: KB(1, 1); break; case 2: KB(1, 2); break; case 3: KB(1, 3); break; default: KB(1, 4); } }
#undef KB
}

// Cache blocking over tiles [tlo, thi) x token quads Q[0..nq):
//   L2: tiles in chunks of <= 512 KB of weights (the thread's share of a CMG's 8 MB L2), so every token block re-reads them from L2;
//   L1: token quads in blocks of <= 32 KB of activation records, reused from L1 by every tile pair of the chunk;
//   registers: 2 tiles x 4 tokens (1 tile for the 512 B/block int8 weights).
// tail: valid columns of tile ntiles-1 (0 = full).
template <int PFD, int MD>
static void blk_run(const uint8_t * wq, const uint16_t * ws, int tlo, int thi, const tok_quad * Q, int nq, int nb, int tail, int ntiles) {
    static const size_t l2b = (getenv("GGML_SDOT_L2KB") ? atoll(getenv("GGML_SDOT_L2KB")) : 512) * 1024;
    static const size_t l1b = (getenv("GGML_SDOT_L1KB") ? atoll(getenv("GGML_SDOT_L1KB")) : 32) * 1024;
    // GGML_SDOT_KBDUP=1: activation words broadcast from memory (LD1RW) with plain SDOT, in place of LD1RQ + lane-indexed SDOT
    static const bool kb_dup = getenv("GGML_SDOT_KBDUP") && atoi(getenv("GGML_SDOT_KBDUP"));
    const size_t tile_b = (size_t) nb * ((MD == 1 ? 512 : 256) + 32);
    const int ct = std::max<int>(2, (int) (l2b / tile_b)) & ~1;
    const int qb = std::max<int>(1, (int) (l1b / ((size_t) nb * 64 * 4)));
    const int step = MD == 1 ? 1 : 2;
    for (int tc = tlo; tc < thi; tc += ct) {
        const int tce = std::min(thi, tc + ct);
        for (int q0 = 0; q0 < nq; q0 += qb) {
            const int q1 = std::min(nq, q0 + qb);
            for (int rt = tc; rt < tce; rt += step) {
                const int rc = std::min(step, tce - rt);
                const int vlast = (tail && rt + rc - 1 == ntiles - 1) ? tail : 16;
                if (kb_dup) for (int q = q0; q < q1; q++) kb_call<PFD, MD, true>(rc, Q[q], wq, ws, rt, nb, vlast);
                else        for (int q = q0; q < q1; q++) kb_call<PFD, MD, false>(rc, Q[q], wq, ws, rt, nb, vlast);
            }
        }
    }
}
static bool km_on() {   // GGML_SDOT_KM=0: previous kernels (kern_g / per-token kern_rt) for 2+ token passes
    static const bool v = !(getenv("GGML_SDOT_KM") && atoi(getenv("GGML_SDOT_KM")) == 0);
    return v;
}
// largest dense pass (tokens) that takes the blocked kernel; above it kern_g<8>. FX700: blocked wins at 2-3 tokens and in MoE
// verification, loses at 8+ (pp512 254 vs 303 tok/s), so 7 until a variant (GGML_SDOT_KBDUP, L1/L2 sizes) wins there
static int km_maxt() {
    static const int v = getenv("GGML_SDOT_KM_MAXT") ? atoi(getenv("GGML_SDOT_KM_MAXT")) : 7;
    return v;
}
static std::vector<tok_quad> & quad_buf() { static thread_local std::vector<tok_quad> v; return v; }

// activation record offset (bytes) of token t, block b among T tokens: full groups of 8 interleaved, remainder per token
static inline size_t rec_off(int64_t t, int64_t b, int64_t T, int64_t nb) {
    const int64_t T8 = T / 8;
    if (t < T8 * 8) return (size_t) (((t / 8) * nb + b) * 8 + (t % 8)) * 64;
    return (size_t) T8 * 8 * nb * 64 + (size_t) ((t - T8 * 8) * nb + b) * 64;
}

// ---------------------------------------------------------------- prefill GEMM v2 (GGML_SDOT_PK, default on)
// What the earlier prefill kernels left on the table (kernel bench on L1 data, FX700):
//   kern_g (1 tile x 8 tokens, 16 chains) 42-43% of SDOT peak: one broadcast load per SDOT and too few chains for the SDOT
//   latency (dsPE: SDOT + loads alone 60% at 16 chains, 77% at 24); kern_12 (24 chains) won in the bench and lost in the model
//   (its three record streams 32 KB apart share L1 sets); the T % 8 remainder of every MoE expert ran one token per weight pass.
// kern_p: RT (1-2) row tiles x TK (1-12) tokens per register block, NACC accumulators per (tile, token), RT*TK*NACC <= 24 chains.
//   - each broadcast activation word feeds RT SDOTs (2 tiles: half the activation loads per SDOT)
//   - each raw weight vector is unpacked (low nibbles, then high) right before its two groups: RT raw + RT unpacked vectors live,
//     so 24 chains + 2 RT + 1 <= 29 of 32 registers
//   - the activation records of a token group are one contiguous stream [block][TK][64 B] (no aliasing record streams)
//   - float results in an L1 scratch (load, 2 FMLA, store per tile x token x scale block)
// Token groups are balanced: c tokens -> ng = ceil(c / tg) groups of floor/ceil(c / ng) tokens, so there is no slow remainder
// (MoE: an expert with 13 tokens runs 7 + 6, not 8 + 5 single-token passes; pp512 dense: 43 groups of 11-12).
static inline int64_t pk_ng(int64_t c, int tg) { return (c + tg - 1) / tg; }
static inline int64_t pk_s(int64_t c, int64_t ng, int64_t k) { return c * k / ng; }   // first token of group k
// record offset (bytes) of token j (of c), block b, in balanced groups of <= tg tokens: group k at s_k * nb * 64, [block][w_k][64 B]
static inline size_t pk_off(int64_t j, int64_t b, int64_t c, int64_t nb, int tg) {
    const int64_t ng = pk_ng(c, tg), k = ((j + 1) * ng + c - 1) / c - 1;
    const int64_t s = pk_s(c, ng, k), w = pk_s(c, ng, k + 1) - s;
    return (size_t) (s * nb + b * w + (j - s)) * 64;
}
// base (bytes) and per-block stride of token j's records among c tokens: tg = 0: the 8-token groups of rec_off, else pk_off's
static inline size_t rec_base(int64_t j, int64_t c, int64_t nb, int tg, size_t & stride) {
    if (!tg) { const int64_t T8 = c / 8; stride = j < T8 * 8 ? 8 * 64 : 64; return rec_off(j, 0, c, nb); }
    const int64_t ng = pk_ng(c, tg), k = ((j + 1) * ng + c - 1) / c - 1;
    const int64_t s = pk_s(c, ng, k), w = pk_s(c, ng, k + 1) - s;
    stride = (size_t) w * 64;
    return (size_t) (s * nb + (j - s)) * 64;
}
// GGML_MOE_PP_DYN: prefill MoE (kern_p) items from a per-CMG work counter instead of the static cost-model split. Bit 1: the
// fused gate/up pass, bit 2: single passes (down). dsUW (chunks of W2 / (24 gsz) items): pp2048 745.4 vs 741.3 tok/s (both bits),
// timeline gate/up imbalance 25.9 -> 18.6 ms but down 7.1 -> 15.9 ms per 1024-token graph. Default 3 with chunks of
// GGML_MOE_PP_CH items (default 2: a chunk is ~2 x 8 us of thread time, so the tail is short; 0 = the dsUW size)
static int moe_dyn_mask() { static const int v = getenv("GGML_MOE_PP_DYN") ? atoi(getenv("GGML_MOE_PP_DYN")) : 3; return v; }
static int moe_dyn_ch() { static const int v = getenv("GGML_MOE_PP_CH") ? atoi(getenv("GGML_MOE_PP_CH")) : 2; return v; }
// dsUY (timeline): chunks of 2 fixed down (imbalance 7.1 static -> 2.3 ms) but hurt the fused gate/up (25.9 -> 30.7: its items
// carry two experts' weights and the expert's records, so interleaving experts across a CMG's threads loses L2 reuse); dsUW's
// large chunks gave gate/up 18.6. GGML_MOE_PP_CH_GU: chunk for gate/up, default 0 = W2 / (24 gsz) items
static int moe_dyn_ch_gu() { static const int v = getenv("GGML_MOE_PP_CH_GU") ? atoi(getenv("GGML_MOE_PP_CH_GU")) : 0; return v; }
struct alignas(256) moe_ctr { std::atomic<int64_t> v{0}; char pad[248]; };
static moe_ctr g_moe_next[8];
namespace pkprof {
struct slot { int64_t K, M; int kind; std::atomic<uint64_t> calls{0}, q{0}, b{0}, csum{0}, cmax{0}; std::atomic<uint64_t> tq[64], tt[64]; };   // kind 0 kern_p, 1 kern_p gate+up, 2 one-token stream-K
static bool on() { static const bool v = getenv("GGML_PK_PROF") && atoi(getenv("GGML_PK_PROF")) != 0; return v; }
static inline uint64_t tick() { uint64_t t; __asm__ volatile("mrs %0, cntvct_el0" : "=r"(t)); return t; }
static std::mutex mu; static slot tab[64]; static int n = 0;
static void dump() {
    uint64_t f; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f)); const double us = 1e6 / (double) f;
    fprintf(stderr, "GGML_PK_PROF (kern_p dense prefill), per call: thread 0 quantize / barrier wait, mean thread / thread 0 compute (us)\n");
    for (int i = 0; i < n; i++) { slot & s = tab[i]; const double c = (double) s.calls.load(); if (c == 0) continue;
        if (s.kind == 2) {
            fprintf(stderr, "   K=%-5lld M=%-6lld stream-K T=1 calls %6.0f  thread 0: quant %7.1f  head wait %7.1f  kernel %8.1f | mean thread total %8.1f\n",
                    (long long) s.K, (long long) s.M, c, s.q.load() * us / c, s.b.load() * us / c, s.cmax.load() * us / c, s.csum.load() * us / c);
            // per thread: quantize and total (us per call), the 8 slowest by quantize
            int idx[64]; for (int t = 0; t < 64; t++) idx[t] = t;
            std::sort(idx, idx + 64, [&](int a, int b) { return s.tq[a].load() > s.tq[b].load(); });
            fprintf(stderr, "      slowest quantize (thread: quant/total us):");
            for (int k = 0; k < 8; k++) fprintf(stderr, " %d:%.1f/%.1f", idx[k], s.tq[idx[k]].load() * us / c, s.tt[idx[k]].load() * us / c);
            fprintf(stderr, "\n");
        }
        else
            fprintf(stderr, "   K=%-5lld M=%-6lld%s calls %6.0f  quant %7.1f  barrier %7.1f  compute mean %8.1f  thread0 %8.1f\n", (long long) s.K, (long long) s.M,
                s.kind == 1 ? " gate+up" : "        ", c, s.q.load() * us / c, s.b.load() * us / c, s.csum.load() * us / c, s.cmax.load() * us / c); }
}
static slot * get(int64_t K, int64_t M, int kind) {
    std::lock_guard<std::mutex> lk(mu);
    for (int i = 0; i < n; i++) if (tab[i].K == K && tab[i].M == M && tab[i].kind == kind) return &tab[i];
    if (n == 64) return nullptr;
    if (n == 0) atexit(dump);
    tab[n].K = K; tab[n].M = M; tab[n].kind = kind; return &tab[n++];
}
// thread 0 counts the call and its quantize / barrier / compute time; every thread adds compute / nth (mean over threads)
static void add(slot * s, int ith, int nth, uint64_t q, uint64_t b, uint64_t c) {
    if (ith == 0) { s->calls++; s->q += q; s->b += b; s->cmax += c; }
    s->csum += c / (uint64_t) nth;
}
}  // namespace pkprof
static bool pk_on() { static const bool v = !(getenv("GGML_SDOT_PK") && atoi(getenv("GGML_SDOT_PK")) == 0); return v; }
static int nl_tg() { static const int v = getenv("GGML_SDOT_NL_TG") ? std::max(4, std::min(12, atoi(getenv("GGML_SDOT_NL_TG")))) : 10; return v; }   // iq4_nl experts: q202, TOPS on 48 cores with 12 / 11 / 10 tokens: 8.1 / 5.9 / 8.8
static bool pk_moe_on() { static const bool v = pk_on() && !(getenv("GGML_SDOT_PK_MOE") && atoi(getenv("GGML_SDOT_PK_MOE")) == 0); return v; }
static int pk_tg() {   // largest token group (tokens per register block), 4..12
    static const int v = getenv("GGML_SDOT_PK_TG") ? std::max(4, std::min(12, atoi(getenv("GGML_SDOT_PK_TG")))) : 12;
    return v;
}
static int pk_mint() {  // smallest dense pass (tokens) that takes kern_p (below: stream-K / blocked / token-split paths)
    static const int v = getenv("GGML_SDOT_PK_MINT") ? std::max(2, atoi(getenv("GGML_SDOT_PK_MINT"))) : 4;   // q167 (30B dense): 4 tokens 63 -> 56 ms, 5: 72 -> 54; 2 and 3 are better off below
    return v;
}
static int pk_kc() {    // K chunk (32-blocks) of the dense passes, so a tile pair's weights stay in L1 across token groups; 0 = whole K
    static const int v = getenv("GGML_SDOT_PK_KC") ? std::max(0, atoi(getenv("GGML_SDOT_PK_KC"))) : 0;
    return v;
}
// software prefetch into L1, bit 1: next scale block's activation records, bit 2: next scale block's weights. kern_g's record
// prefetch was worth +62..132% on dense passes and cost ~30% on MoE experts (hot in L2): dense default 1, MoE 0
// bit 4: L2 weight prefetch GGML_SDOT_PK_L2D 32-blocks ahead (default 16 = 4 KB per tile). dsTN pp512: PF=3 726 vs 717 (noise
// +-3%), MPF=1 712. MoE default 4 (cold expert weights), dense 1
static int pk_pf(bool moe) {
    static const int d = getenv("GGML_SDOT_PK_PF") ? atoi(getenv("GGML_SDOT_PK_PF")) : 1;
    static const int m = getenv("GGML_SDOT_PK_MPF") ? atoi(getenv("GGML_SDOT_PK_MPF")) : 4;
    return moe ? m : d;
}
// tiles per register block: dsTM kernel bench (q4_g64, L1): 2x12 51%, 2x8 47%, 2x10 34% (spills), 1x12 37% (consecutive nibble
// groups hit the same accumulator: fixed, now kern_m's order). The bench's kern_m TK12 "59%" was ~39% (aliased tokens, see kern_c).
// Default 2 tiles; GGML_SDOT_PK_RT=1 for 1 x TK.
static int pk_rt() { static const int v = getenv("GGML_SDOT_PK_RT") && atoi(getenv("GGML_SDOT_PK_RT")) == 1 ? 1 : 2; return v; }
// dense loop order: 1 = tile blocks outer (weights reused across token groups), 2 = token groups outer (each thread writes whole
// output row segments, records reused across tile blocks: small K, e.g. hc_*_up K=256 M=8192 at 3.6 TOPS writes 16 MB per call
// 64-128 B at a time). 0 = auto: 2 when K <= 1024
// GGML_SDOT_PK_OPF (default 1): before each kern_p call, prefetch-for-store the output lines the next tile block of the same
// tokens will write (fresh rows of a large output: every first write to a 256 B line misses; short-K calls such as hc_*_up,
// K=256, write 12 new lines per ~1 us of compute and ran at 4.0 TOPS against 8.9 for K=2048)
static bool pk_opf() { static const bool v = !(getenv("GGML_SDOT_PK_OPF") && atoi(getenv("GGML_SDOT_PK_OPF")) == 0); return v; }
static inline void pk_prefetch_out(float * const * outs, int n, size_t off) {
    for (int i = 0; i < n; i++) __asm__ volatile("prfm pstl2keep, [%0]" :: "r"(outs[i] + off));
}
static int pk_ord(int64_t nb) {
    static const int v = getenv("GGML_SDOT_PK_ORD") ? atoi(getenv("GGML_SDOT_PK_ORD")) : 0;
    return v ? v : (nb <= 32 ? 2 : 1);
}

#ifndef KP_HB
#define KP_HB 1
#endif
// pf bit 4: L2 prefetch (pldl2strm) of the weights g_pk_l2d bytes ahead, one line per tile per 32-block: MoE expert weights come
// cold from HBM once per pass (dsTN: MUL_MAT_ID at ~100 GB/s), and the L1 prefetch one block ahead is too short for HBM latency
static const int g_pk_l2d = [] { const char * e = getenv("GGML_SDOT_PK_L2D"); return 256 * (e ? std::max(1, atoi(e)) : 16); }();
// outs[t]: output row of token t; tile r of it at outs[t] + (rt0 + r) * 16, the last tile (r = RT - 1) stores vlast columns.
// xg: the group's records at block 0 ([block][TK][64 B]). Blocks [b_lo, b_hi) (even for q4_g64); accum: add to the outputs.
// dsVI (A64FX PMU on the 1-thread bench): EPI 3 and EPI 9 (results stored, never read back) show FLA / FLB busy 4-6% and IPC
// 0.9: the compiler dropped most of their SDOT work, so their 86-114% "of peak" are artifacts, not ceilings. The real kern_p
// 2x12 (EPI 5): 14.0k cycles per call at 1.98 GHz, FLA 67% / FLB 64% busy, commit blocked by FP ops 24% / loads 11% of cycles;
// SDOTs are 12288 per call = 44% of 2-pipe issue, the other ~6k pipe-cycles are unpack, accumulator init and the float step.
// EPI (bench only, ggml_sdot_kern_bench 28-30): the per-64-block float step with fewer FP-pipe ops, to price a format change.
// 0 = real (per (tile, token): dup, scvtf, fmul dw*d, fmla, fmla min = 5 FP ops per 16 SDOTs); 1 = one activation scale per
// block shared by the group's tokens (fmul per tile, not per (tile, token)); 2 = 1 without the min term; 3 = no float step.
// dsVB (2x12 packed, L1): 0 48%, 1 46%, 2 48%, 3 87% of peak: fewer FP ops do not help, the cost is the float step sitting
// between the blocks' SDOT bursts (each (tile, token) chain: load res, convert, fma, fma, store, right after the SDOTs that
// feed it). 4 = deferred (q4_g64 only, GGML_SDOT_PK_DEFER): the int32 sums of each 64-block go to an L1 buffer (one store, as
// 3), and every KD 64-blocks a separate pass does the float step with the results in registers, in the same order of the same
// operations as 0, so the results are bit-identical
// dsVD: the deferred step (EPI 4) is slower (27% of peak in L1, pp2048 569 vs 753) with bit-identical results (KLD 0). Its
// flush pass is ~21 cycles per (tile, token, block) with nothing else to overlap: SCVTF looks like the slow op (EPI 1 / 2 cut
// FMUL / FMLA and gained nothing, EPI 3 dropped SCVTF too and ran at 85-87%). GGML_SDOT_PK_FSUB=1: EPI 5, the int-to-float
// conversion by the 2^23 mantissa trick (accumulators start at 0x4B400000, one FSUB), q4_g64 only, bit-identical. Default 0
// until measured. dsVE: same 48% on one thread, 48 threads 10.36 -> 10.97 TOPS, pp2048 755.7 / 720.4 -> 758.1 / 759.3, pp512
// unchanged, KLD 0.000000: SCVTF is not the cost. Default 1 (bit-identical, a little faster on 48 threads).
// GGML_SDOT_PK_FSUB=2: EPI 6, the float step of each block pipelined into the next block's SDOT groups; 0: SCVTF.
// dsVF: EPI 6 20% of peak (pp2048 472 vs 757), bit-identical: never use. GGML_SDOT_PK_FSUB=3: EPI 10, the float step batched by
// stage (bit-identical). dsVH: 40% of peak, pp2048 680 vs 758: slower, off
static int pk_fsub() { static const int v = getenv("GGML_SDOT_PK_FSUB") ? atoi(getenv("GGML_SDOT_PK_FSUB")) : 1; return v; }
template <int RT, int TK, int MD, int EPI = 0>
static __attribute__((noinline)) void kern_p(const uint8_t * wq, const uint16_t * ws, int rt0, const uint8_t * xg,
        float * const * outs, int b_lo, int b_hi, int nb, int vlast, bool accum, int pf) {
    // MD 0 q4_0, 2 q4_g64; 1 / 3: the same tiles pre-unpacked to bytes (GGML_SDOT_PK_U8: 8 x 64 B per tile-block, group g at
    // 64 g, the values the unpack would produce), so the loop loads instead of masking / shifting. Same results.
    static_assert(MD >= 0 && MD <= 6, "kern_p: q4_0 / q4_g64 (packed or unpacked), mxfp4, iq4_nl, q8_0");   // 6: signed bytes, no offset of 8 (the start value) to take off
    static_assert(RT >= 1 && RT <= 4 && TK >= 1 && TK <= 12 && RT * TK <= 24, "kern_p: 1-4 tiles x 1-12 tokens, at most 24 accumulators");
    constexpr bool G = MD == 2 || MD == 3, U = MD == 1 || MD == 3 || MD == 6;
    constexpr int WB = U ? 512 : 256;   // weight bytes per tile per 32-block
    constexpr int BS = G ? 2 : 1, XBS = TK * 64;
    constexpr int NA0 = 24 / (RT * TK), NACC = NA0 < 1 ? 1 : (NA0 > 4 ? 4 : NA0);
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const v_u8 lut = nib_lut<MD>(p8); (void) lut;
    const svbool_t pl = vlast < 16 ? svwhilelt_b32_s32(0, vlast) : p32;
    const uint8_t * wp[RT]; const uint16_t * sp[RT];
    UNR for (int r = 0; r < RT; r++) { wp[r] = wq + ((size_t) (rt0 + r) * nb + b_lo) * WB; sp[r] = sc_at<MD>(ws, ((size_t) (rt0 + r) * nb + b_lo) * 16); }
    const uint8_t * xp = xg + (size_t) b_lo * XBS;
    alignas(256) float res[RT * TK * 16];
    constexpr int KD = 16;   // 64-blocks per deferred pass: 16 x RT*TK x 64 B = 24 KB of int32 sums at 2x12
    alignas(256) int32_t pbuf[EPI == 4 ? KD * RT * TK * 16 : 16];
    int ci = 0; const uint16_t * sp0[RT]; const uint8_t * xe0 = xp;
    UNR for (int r = 0; r < RT; r++) sp0[r] = sp[r];
    static_assert((EPI < 4) || G, "kern_p: deferred / FSUB / pipelined float step for q4_g64 only");
    // EPI 6 (pipelined): block b's int32 sums go to pbuf6 at its end (one store each, as EPI 3), its weight scales (fp32) to
    // dwf / mwf; the float step of block b runs during block b+1, 1-2 (tile, token) units after each of its 16 SDOT groups,
    // so the dependent load / FSUB / FMLA / FMLA / store chains never pile up behind the SDOTs that feed them. Same operations
    // on the same values in the same order per (tile, token) as EPI 0 / 5: bit-identical
    constexpr int NU = RT * TK;
    alignas(256) int32_t pbuf6[EPI == 6 ? NU * 16 : 16];
    alignas(256) float dwf[EPI == 6 ? RT * 16 : 16], mwf[EPI == 6 ? RT * 16 : 16];
    const uint8_t * xe6 = nullptr;
    alignas(256) float ddbuf[EPI == 10 ? NU * 16 : 16];   // EPI 10: dw[r] * d_t of the current block, computed before its SDOTs
    auto unit6 = [&](int u) __attribute__((always_inline)) {
        const int t = u / RT, r = u % RT;
        const v_f32 sf = svsub_n_f32_x(p32, svreinterpret_f32_s32(svld1_s32(p32, pbuf6 + 16 * u)), 12582912.0f);
        float * R = res + 16 * (r * TK + t);
        v_f32 v = svmla_f32_x(p32, svld1_f32(p32, R), sf, svmul_n_f32_x(p32, svld1_f32(p32, dwf + 16 * r), *(const float *) (xe6 + t * 64 + 36)));
        v = svmla_n_f32_x(p32, v, svld1_f32(p32, mwf + 16 * r), *(const float *) (xe6 + t * 64 + 40));
        svst1_f32(p32, R, v);
    };
    auto pipe6 = [&](int q) __attribute__((always_inline)) {   // after SDOT group q (0..15) of a 64-block
        if constexpr (EPI == 6) { if (xe6) { UNR for (int u = NU * q / 16; u < NU * (q + 1) / 16; u++) unit6(u); } }
    };
    UNR for (int r = 0; r < RT; r++) {
        const svbool_t pr = r == RT - 1 ? pl : p32;
        UNR for (int t = 0; t < TK; t++)
            svst1_f32(p32, res + 16 * (r * TK + t), accum ? svld1_f32(pr, outs[t] + (size_t) (rt0 + r) * 16) : svdup_n_f32(0.0f));
    }
    for (int b = b_lo; b < b_hi; b += BS) {
        if constexpr (EPI == 10) {
            // the products dw * d the float step needs, while the registers are free (before the accumulators exist)
            v_f32 dwv[RT];
            UNR for (int r = 0; r < RT; r++) dwv[r] = sc_load<MD>(p32, sp[r]);
            UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++)
                svst1_f32(p32, ddbuf + 16 * (t * RT + r), svmul_n_f32_x(p32, dwv[r], *(const float *) (xp + t * 64 + 36)));
        }
        v_s32 acc[RT][TK][NACC];
        UNR for (int t = 0; t < TK; t++) {
            const v_s32 a0 = G ? svdup_n_s32(EPI == 5 || EPI == 6 || EPI == 7 || EPI == 9 || EPI == 10 ? 0x4B400000 : 0) : MD == 6 ? svdup_n_s32(0) : svdup_n_s32(*(const int32_t *) (xp + t * 64 + 32));
            UNR for (int r = 0; r < RT; r++) { acc[r][t][0] = a0; UNR for (int a = 1; a < NACC; a++) acc[r][t][a] = svdup_n_s32(0); }
        }
        const uint8_t * const xe = xp;   // even record (d @36, q4_g64: d * sum @40)
        if (pf & 1) { UNR for (int o = 0; o < BS * XBS; o += 256) __builtin_prefetch(xp + BS * XBS + o, 0, 3); }
        if (pf & 2) { UNR for (int r = 0; r < RT; r++) UNR for (int o = 0; o < BS * WB; o += 256) __builtin_prefetch(wp[r] + BS * WB + o, 0, 3); }
        UNR for (int h = 0; h < BS; h++) {
            // tokens 0-3 / 4-7 / 8-11 from three base registers: ld1rw's immediate offset reaches only 252 B
            const uint8_t * x0 = xp, * x1 = xp + 256, * x2 = xp + 512;
            if constexpr (TK > 8) __asm__("" : "+r"(x0), "+r"(x1), "+r"(x2));
            else if constexpr (TK > 4) __asm__("" : "+r"(x0), "+r"(x1));
            else __asm__("" : "+r"(x0));
            if (pf & 4) { UNR for (int r = 0; r < RT; r++) { PF2(wp[r] + (U ? 2 : 1) * g_pk_l2d); if constexpr (U) PF2(wp[r] + 2 * g_pk_l2d + 256); } }
            if constexpr (U) {
                // pre-unpacked: group g is one load; consecutive groups -> different accumulators (as the packed RT == 2 order)
                UNR for (int g0 = 0; g0 < 8; g0++) {
                    const int g = (g0 >> 1) + 4 * (g0 & 1), ai = g0 % NACC;   // order j0 lo, j0 hi, j1 lo, ...
                    v_s8 w[RT];
                    UNR for (int r = 0; r < RT; r++) w[r] = svld1_s8(p8, (const int8_t *) wp[r] + 64 * g);
                    UNR for (int t = 0; t < TK; t++) {
                        const uint8_t * xb = t < 4 ? x0 : (t < 8 ? x1 : x2);
                        const v_s8 xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xb + (t & 3) * 64 + 4 * g)));
                        UNR for (int r = 0; r < RT; r++) acc[r][t][ai] = svdot_s32(acc[r][t][ai], w[r], xv);
                    }
                    pipe6(8 * h + g0);
                }
            } else if constexpr (RT == 1) {
                // kern_m's order (dsTM bench: 59% of peak at 1 x 12 NACC 2): the 4 raw vectors loaded, one unpacked vector at a
                // time, groups g = 0..7 in order so consecutive groups go to different accumulators
                v_u8 v[4]; UNR for (int j = 0; j < 4; j++) v[j] = svld1_u8(p8, wp[0] + 64 * j);
                UNR for (int g = 0; g < 8; g++) {
                    const v_s8 w = svreinterpret_s8_u8(g < 4 ? nib_lo<MD>(p8, v[g & 3], lut) : nib_hi<MD>(p8, v[g & 3], lut));
                    UNR for (int t = 0; t < TK; t++) {
                        const uint8_t * xb = t < 4 ? x0 : (t < 8 ? x1 : x2);
                        acc[0][t][g % NACC] = svdot_s32(acc[0][t][g % NACC], w, svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xb + (t & 3) * 64 + 4 * g))));
                    }
                    pipe6(8 * h + g);
                }
            } else {
                UNR for (int j = 0; j < 4; j++) {
                    v_u8 raw[RT];
                    UNR for (int r = 0; r < RT; r++) raw[r] = svld1_u8(p8, wp[r] + 64 * j);
                    UNR for (int hn = 0; hn < 2; hn++) {   // low nibbles: group j, high nibbles: group j + 4
                        const int g = j + 4 * hn, ai = (2 * j + hn) % NACC;   // consecutive groups -> different accumulators
                        v_s8 w[RT];
                        UNR for (int r = 0; r < RT; r++) w[r] = svreinterpret_s8_u8(hn ? nib_hi<MD>(p8, raw[r], lut) : nib_lo<MD>(p8, raw[r], lut));
                        UNR for (int t = 0; t < TK; t++) {
                            const uint8_t * xb = t < 4 ? x0 : (t < 8 ? x1 : x2);
                            const v_s8 xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xb + (t & 3) * 64 + 4 * g)));
                            UNR for (int r = 0; r < RT; r++) acc[r][t][ai] = svdot_s32(acc[r][t][ai], w[r], xv);
                        }
                        pipe6(8 * h + 2 * j + hn);
                    }
                }
            }
            UNR for (int r = 0; r < RT; r++) wp[r] += WB;
            xp += XBS;
            // compiler barrier between the halves of a q4_g64 block: clang 18 -mcpu=a64fx otherwise interleaves the second half's
            // loads and the epilogue into the first half and spills (2 x 12: 37 spills / 48 reloads per 64-block -> 1 / 1; 2 x 11: 0)
            if constexpr (KP_HB && G && RT * TK > 16) if (h == 0) __asm__ volatile("" ::: "memory");
        }
        if constexpr (EPI == 6) {
            UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) {
                v_s32 sacc = acc[r][t][0];
                UNR for (int a = 1; a < NACC; a++) sacc = svadd_s32_x(p32, sacc, acc[r][t][a]);
                svst1_s32(p32, pbuf6 + 16 * (t * RT + r), sacc);
            }
            UNR for (int r = 0; r < RT; r++) {
                svst1_f32(p32, dwf + 16 * r, sc_load<MD>(p32, sp[r]));
                svst1_f32(p32, mwf + 16 * r, sc_load<MD>(p32, sp[r] + 16));
                sp[r] = sc_at<MD>(sp[r], 16 * BS);
            }
            xe6 = xe;
            continue;
        }
        if constexpr (EPI == 4) {
            UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) {
                v_s32 sacc = acc[r][t][0];
                UNR for (int a = 1; a < NACC; a++) sacc = svadd_s32_x(p32, sacc, acc[r][t][a]);
                svst1_s32(p32, pbuf + 16 * ((ci * RT + r) * TK + t), sacc);
            }
            UNR for (int r = 0; r < RT; r++) sp[r] = sc_at<MD>(sp[r], 16 * BS);
            if (++ci == KD || b + BS >= b_hi) {
                // the float step of the buffered blocks: per tile, the TK results in registers across the blocks
                UNR for (int r = 0; r < RT; r++) {
                    v_f32 rv[TK];
                    UNR for (int t = 0; t < TK; t++) rv[t] = svld1_f32(p32, res + 16 * (r * TK + t));
                    for (int c = 0; c < ci; c++) {
                        const v_f32 dwc = sc_load<MD>(p32, sp0[r] + 32 * c);
                        const v_f32 mwc = sc_load<MD>(p32, sp0[r] + 32 * c + 16);
                        const uint8_t * xc = xe0 + (size_t) c * 2 * XBS;
                        UNR for (int t = 0; t < TK; t++) {
                            const v_s32 sv = svld1_s32(p32, pbuf + 16 * ((c * RT + r) * TK + t));
                            rv[t] = svmla_f32_x(p32, rv[t], svcvt_f32_s32_x(p32, sv), svmul_n_f32_x(p32, dwc, *(const float *) (xc + t * 64 + 36)));
                            rv[t] = svmla_n_f32_x(p32, rv[t], mwc, *(const float *) (xc + t * 64 + 40));
                        }
                    }
                    UNR for (int t = 0; t < TK; t++) svst1_f32(p32, res + 16 * (r * TK + t), rv[t]);
                }
                ci = 0; xe0 = xp;
                UNR for (int r = 0; r < RT; r++) sp0[r] = sp[r];
            }
            continue;
        }
        v_f32 dw[RT], mw[RT];
        UNR for (int r = 0; r < RT; r++) {
            dw[r] = sc_load<MD>(p32, sp[r]);
            if constexpr (G) mw[r] = sc_load<MD>(p32, sp[r] + 16);
            sp[r] = sc_at<MD>(sp[r], 16 * BS);
        }
        if constexpr (EPI == 5) {
            // the int32 sum s (|s| <= 64 * 15 * 127 < 2^22) sits in the mantissa of 1.5 * 2^23 + s: the accumulator started at
            // 0x4B400000, so float(s) = bits - 1.5 * 2^23 exactly (FSUB) instead of SCVTF, the rest as EPI 0: bit-identical
            UNR for (int t = 0; t < TK; t++) {
                const float d = *(const float *) (xe + t * 64 + 36);
                UNR for (int r = 0; r < RT; r++) {
                    v_s32 sm = acc[r][t][0];
                    UNR for (int a = 1; a < NACC; a++) sm = svadd_s32_x(p32, sm, acc[r][t][a]);
                    float * R = res + 16 * (r * TK + t);
                    const v_f32 sf = svsub_n_f32_x(p32, svreinterpret_f32_s32(sm), 12582912.0f);
                    v_f32 v = svmla_f32_x(p32, svld1_f32(p32, R), sf, svmul_n_f32_x(p32, dw[r], d));
                    v = svmla_n_f32_x(p32, v, mw[r], *(const float *) (xe + t * 64 + 40));
                    svst1_f32(p32, R, v);
                }
            }
        } else if constexpr (EPI == 10) {
            // dsVG: the same FP ops at 38% of peak in clang's per-unit chains (FSUB -> FMAD -> FMLA on one register, 3 x 9 cycles)
            // and 95% batched by stage. So the float step by stage over all RT*TK units: all FSUBs (in place), then all
            // res + sf * (dw * d) (FMAD, products from ddbuf), then all + mw * ds, then all stores. Same operations on the same
            // values per unit as EPI 0 / 5 (FMAD(sf, dd, R) = FMLA(R, sf, dd), one rounding): bit-identical
            v_f32 sf[RT][TK];
            UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) {
                v_s32 sm = acc[r][t][0];
                UNR for (int a = 1; a < NACC; a++) sm = svadd_s32_x(p32, sm, acc[r][t][a]);
                sf[r][t] = svsub_n_f32_x(p32, svreinterpret_f32_s32(sm), 12582912.0f);
            }
            UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++)
                sf[r][t] = svmad_f32_x(p32, sf[r][t], svld1_f32(p32, ddbuf + 16 * (t * RT + r)), svld1_f32(p32, res + 16 * (r * TK + t)));
            UNR for (int t = 0; t < TK; t++) {
                const float ds = *(const float *) (xe + t * 64 + 40);
                UNR for (int r = 0; r < RT; r++) sf[r][t] = svmla_n_f32_x(p32, sf[r][t], mw[r], ds);
            }
            UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) svst1_f32(p32, res + 16 * (r * TK + t), sf[r][t]);
        } else if constexpr (EPI == 7 || EPI == 8 || EPI == 9) {
            // bench only, to split the float step's cost: 7 = its FP ops (FSUB, FMUL, FMLA, FMLA) with no load of res (the chain
            // starts from 0, result stored); 8 = the res round trip (load, integer add, store) with no FP op; 9 = 7, stages
            // batched across the 24 units in source order (all FSUBs, then all FMULs, ...) to give each op 24 independent
            // neighbours (wrong results, timing only)
            if constexpr (EPI == 9) {
                v_f32 sf[RT][TK];
                UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) sf[r][t] = svsub_n_f32_x(p32, svreinterpret_f32_s32(acc[r][t][0]), 12582912.0f);
                UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) sf[r][t] = svmul_n_f32_x(p32, sf[r][t], *(const float *) (xe + t * 64 + 36));
                UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) sf[r][t] = svmul_f32_x(p32, sf[r][t], dw[r]);
                UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) sf[r][t] = svmla_n_f32_x(p32, sf[r][t], mw[r], *(const float *) (xe + t * 64 + 40));
                UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) svst1_f32(p32, res + 16 * (r * TK + t), sf[r][t]);
            } else {
                UNR for (int t = 0; t < TK; t++) {
                    const float d = *(const float *) (xe + t * 64 + 36);
                    UNR for (int r = 0; r < RT; r++) {
                        float * R = res + 16 * (r * TK + t);
                        if constexpr (EPI == 7) {
                            const v_f32 sf = svsub_n_f32_x(p32, svreinterpret_f32_s32(acc[r][t][0]), 12582912.0f);
                            v_f32 v = svmul_f32_x(p32, sf, svmul_n_f32_x(p32, dw[r], d));
                            v = svmla_n_f32_x(p32, v, mw[r], *(const float *) (xe + t * 64 + 40));
                            svst1_f32(p32, R, v);
                        } else {
                            svst1_s32(p32, (int32_t *) R, svadd_s32_x(p32, svld1_s32(p32, (const int32_t *) R), acc[r][t][0]));
                        }
                    }
                }
            }
        } else if constexpr (EPI == 0) {
        UNR for (int t = 0; t < TK; t++) {
            const float d = *(const float *) (xe + t * 64 + 36);
            UNR for (int r = 0; r < RT; r++) {
                v_s32 s = acc[r][t][0];
                UNR for (int a = 1; a < NACC; a++) s = svadd_s32_x(p32, s, acc[r][t][a]);
                float * R = res + 16 * (r * TK + t);
                v_f32 v = svmla_f32_x(p32, svld1_f32(p32, R), svcvt_f32_s32_x(p32, s), svmul_n_f32_x(p32, dw[r], d));
                if constexpr (G) v = svmla_n_f32_x(p32, v, mw[r], *(const float *) (xe + t * 64 + 40));
                svst1_f32(p32, R, v);
            }
        }
        } else if constexpr (EPI == 1 || EPI == 2) {
            v_f32 dd[RT];
            const float d0 = *(const float *) (xe + 36);
            UNR for (int r = 0; r < RT; r++) dd[r] = svmul_n_f32_x(p32, dw[r], d0);
            UNR for (int t = 0; t < TK; t++) {
                UNR for (int r = 0; r < RT; r++) {
                    v_s32 s = acc[r][t][0];
                    UNR for (int a = 1; a < NACC; a++) s = svadd_s32_x(p32, s, acc[r][t][a]);
                    float * R = res + 16 * (r * TK + t);
                    v_f32 v = svmla_f32_x(p32, svld1_f32(p32, R), svcvt_f32_s32_x(p32, s), dd[r]);
                    if constexpr (G && EPI == 1) v = svmla_n_f32_x(p32, v, mw[r], *(const float *) (xe + t * 64 + 40));
                    svst1_f32(p32, R, v);
                }
            }
        } else {
            UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) {
                v_s32 s = acc[r][t][0];
                UNR for (int a = 1; a < NACC; a++) s = svadd_s32_x(p32, s, acc[r][t][a]);
                svst1_s32(p32, (int32_t *) (res + 16 * (r * TK + t)), s);
            }
        }
    }
    if constexpr (EPI == 6) { if (xe6) { UNR for (int u = 0; u < NU; u++) unit6(u); } }   // the last block's float step
    UNR for (int r = 0; r < RT; r++) {
        const svbool_t pr = r == RT - 1 ? pl : p32;
        UNR for (int t = 0; t < TK; t++) svst1_f32(pr, outs[t] + (size_t) (rt0 + r) * 16, svld1_f32(p32, res + 16 * (r * TK + t)));
    }
}
// nvfp4 prefill: RT tiles x TK tokens, one accumulator each: the four groups of the low nibbles, their float step, then those of the high ones
template <int RT, int TK>
static __attribute__((noinline)) void kern_nv(const uint8_t * wq, const uint16_t * ws, int rt0, const uint8_t * xg, float * const * outs, int b_lo, int b_hi, int nb, int vlast, bool accum, int pf) {
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32(), pl = vlast < 16 ? svwhilelt_b32_s32(0, vlast) : p32; const v_u8 lut = nib_lut<7>(p8);
    const uint8_t * wp[RT]; const uint16_t * sp[RT]; const uint8_t * xp = xg + (size_t) b_lo * TK * 64; alignas(256) float res[RT * TK * 16];
    UNR for (int r = 0; r < RT; r++) { wp[r] = wq + ((size_t) (rt0 + r) * nb + b_lo) * 256; sp[r] = ws + ((size_t) (rt0 + r) * nb + b_lo) * 16; }
    for (int r = 0; r < RT; r++) for (int t = 0; t < TK; t++) svst1_f32(p32, res + 16 * (t * RT + r), accum ? svld1_f32(r == RT - 1 ? pl : p32, outs[t] + (size_t) (rt0 + r) * 16) : svdup_n_f32(0.0f));
    for (int b = b_lo; b < b_hi; b++) {
        if (pf & 1) { UNR for (int o = 0; o < TK * 64; o += 256) __builtin_prefetch(xp + TK * 64 + o, 0, 3); }
        if (pf & 2) { UNR for (int r = 0; r < RT; r++) __builtin_prefetch(wp[r] + 256, 0, 3); }
        if (pf & 4) { UNR for (int r = 0; r < RT; r++) PF2(wp[r] + g_pk_l2d); }
        UNR for (int h = 0; h < 2; h++) {
            v_s32 a[TK][RT];
            UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) a[t][r] = svdup_n_s32(0);
            const uint8_t * x0 = xp, * x1 = xp + 256, * x2 = xp + 512;
            if constexpr (TK > 8) __asm__("" : "+r"(x0), "+r"(x1), "+r"(x2)); else if constexpr (TK > 4) __asm__("" : "+r"(x0), "+r"(x1)); else __asm__("" : "+r"(x0));
            UNR for (int j = 0; j < 4; j++) {
                v_s8 w[RT];
                UNR for (int r = 0; r < RT; r++) { const v_u8 v = svld1_u8(p8, wp[r] + 64 * j); w[r] = svreinterpret_s8_u8(h ? nib_hi<7>(p8, v, lut) : nib_lo<7>(p8, v, lut)); }
                UNR for (int t = 0; t < TK; t++) {
                    const uint8_t * xb = t < 4 ? x0 : (t < 8 ? x1 : x2);
                    const v_s8 xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xb + (t & 3) * 64 + 16 * h + 4 * j)));
                    UNR for (int r = 0; r < RT; r++) a[t][r] = svdot_s32(a[t][r], w[r], xv);
                }
            }
            v_f32 d[RT]; UNR for (int r = 0; r < RT; r++) d[r] = nv_scale(p32, sp[r], h);
            UNR for (int t = 0; t < TK; t++) { const v_f32 dx = svdup_n_f32(*(const float *) (xp + t * 64 + 36)); UNR for (int r = 0; r < RT; r++) {
                float * R = res + 16 * (t * RT + r); svst1_f32(p32, R, svmla_f32_x(p32, svld1_f32(p32, R), svcvt_f32_s32_x(p32, a[t][r]), svmul_f32_x(p32, d[r], dx))); } }
        }
        UNR for (int r = 0; r < RT; r++) { wp[r] += 256; sp[r] += 16; }
        xp += TK * 64;
    }
    for (int r = 0; r < RT; r++) for (int t = 0; t < TK; t++) svst1_f32(r == RT - 1 ? pl : p32, outs[t] + (size_t) (rt0 + r) * 16, svld1_f32(p32, res + 16 * (t * RT + r)));
}
// nvfp4 prefill, second form (GGML_SDOT_NV_PANEL, default 1): a tile pair unpacked once per expert into signed bytes ([block][nibble half][4 groups][tile][64 B]) with its scales as
// floats, shared by all token groups of the expert. No table look-ups or nibble work between the SDOTs, the float step by stages. bench-nv, bench-nv2 (q199 - q202): 7.0 TOPS on 48
// cores with the unpacking counted; kern_nv makes 5.7 or 2.8 depending on how clang happens to order it
static void nv_unpack(const uint8_t * wq, const uint16_t * ws, int nb, int RT, int8_t * w8, float * sf) {   // wq, ws: the first tile
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32(); const v_u8 lut = nib_lut<7>(p8);
    for (int b = 0; b < nb; b++) for (int r = 0; r < RT; r++) {
        const uint8_t * w = wq + ((size_t) r * nb + b) * 256; const uint16_t * s = ws + ((size_t) r * nb + b) * 16; int8_t * o = w8 + (size_t) 512 * b * RT + 64 * r;
        PF2(w + 4096); if (!(b & 7)) PF2(s + 16 * 16);
        for (int j = 0; j < 4; j++) { const v_u8 v = svld1_u8(p8, w + 64 * j); svst1_s8(p8, o + 64 * j * RT, svreinterpret_s8_u8(nib_lo<7>(p8, v, lut))); svst1_s8(p8, o + 64 * (4 + j) * RT, svreinterpret_s8_u8(nib_hi<7>(p8, v, lut))); }
        for (int h = 0; h < 2; h++) svst1_f32(p32, sf + 16 * ((size_t) (2 * b + h) * RT + r), nv_scale(p32, s, h));
    }
}
template <int RT, int TK>
static __attribute__((noinline)) void kern_nvp(const int8_t * w8, const float * sf, const uint8_t * xp, float * res, int nb) {   // res [TK][RT][16] += ...
    const svbool_t p8 = svptrue_b8(), p = svptrue_b32(); const int8_t * wp = w8;
    for (int b = 0; b < nb; b++) {
        UNR for (int h = 0; h < 2; h++) {
            v_s32 a[TK][RT]; UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) a[t][r] = svdup_n_s32(0);
            const uint8_t * x0 = xp, * x1 = xp + 256, * x2 = xp + 512; __asm__("" : "+r"(x0), "+r"(x1), "+r"(x2));
            UNR for (int j = 0; j < 4; j++) {
                v_s8 w[RT]; UNR for (int r = 0; r < RT; r++) w[r] = svld1_s8(p8, wp + 64 * (j * RT + r));
                UNR for (int t = 0; t < TK; t++) { const uint8_t * xb = t < 4 ? x0 : t < 8 ? x1 : x2; const v_s8 xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xb + (t & 3) * 64 + 16 * h + 4 * j)));
                    UNR for (int r = 0; r < RT; r++) a[t][r] = svdot_s32(a[t][r], w[r], xv); }
            }
            __asm__ volatile("" ::: "memory");
            v_f32 d[RT]; UNR for (int r = 0; r < RT; r++) d[r] = svld1_f32(p, sf + 16 * r);
            v_f32 f[TK][RT]; UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) f[t][r] = svcvt_f32_s32_x(p, a[t][r]);
            UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) f[t][r] = svmul_f32_x(p, f[t][r], d[r]);
            UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) f[t][r] = svmla_n_f32_x(p, svld1_f32(p, res + 16 * (t * RT + r)), f[t][r], *(const float *) (xp + t * 64 + 36));
            UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) svst1_f32(p, res + 16 * (t * RT + r), f[t][r]);
            __asm__ volatile("" ::: "memory"); wp += 64 * 4 * RT; sf += 16 * RT;
        }
        xp += (size_t) TK * 64;
    }
}
typedef void (*nvp_fn)(const int8_t *, const float *, const uint8_t *, float *, int);
static nvp_fn nvp_get(int rt, int tk) {
#define NP12(R) { &kern_nvp<R, 1>, &kern_nvp<R, 2>, &kern_nvp<R, 3>, &kern_nvp<R, 4>, &kern_nvp<R, 5>, &kern_nvp<R, 6>, &kern_nvp<R, 7>, &kern_nvp<R, 8>, &kern_nvp<R, 9>, &kern_nvp<R, 10>, &kern_nvp<R, 11>, &kern_nvp<R, 12> }
    static const nvp_fn tab[2][12] = { NP12(1), NP12(2) }; return tab[rt - 1][tk - 1];
#undef NP12
}
static const int NVP_NB = 128;   // longest row (blocks of 32) that takes this path
static bool nvp_on() { static const bool v = !(getenv("GGML_SDOT_NV_PANEL") && atoi(getenv("GGML_SDOT_NV_PANEL")) == 0); return v; }
// one tile pair of an expert, all its token groups: yo[j] = output row of token j
// nq, ns: tiles and scales of the item that comes next (or null): asked for as soon as this one's weights are in the cache. Each item began with some 30 reads from memory one after the other, which no
// stream had announced: 3.1 - 3.7 TOPS in the model (p134) against 7.4 for the kernel alone. GGML_SDOT_NV_NEXT=0: off
static bool nvp_next_on() { static const bool v = !(getenv("GGML_SDOT_NV_NEXT") && atoi(getenv("GGML_SDOT_NV_NEXT")) == 0); return v; }
static void nvp_item(const uint8_t * wq, const uint16_t * ws, int rt, int rc, const uint8_t * re, float * const * yo, int64_t c, int tgp, int nb, int vlast, const uint8_t * nq = nullptr, const uint16_t * ns = nullptr) {
    alignas(256) static thread_local int8_t w8[(size_t) 2 * NVP_NB * 512]; alignas(256) static thread_local float sf[2 * NVP_NB * 32]; alignas(256) float res[24 * 16];
    const svbool_t p32 = svptrue_b32(), pl = vlast < 16 ? svwhilelt_b32_s32(0, vlast) : p32;
    nv_unpack(wq + (size_t) rt * nb * 256, ws + (size_t) rt * nb * 16, nb, rc, w8, sf);
    if (nq) { for (size_t o = 0; o < (size_t) 2 * nb * 256; o += 256) PF2(nq + o); for (size_t o = 0; o < (size_t) 2 * nb * 32; o += 256) PF2((const uint8_t *) ns + o); }
    const int64_t ng = pk_ng(c, tgp);
    for (int64_t k = 0; k < ng; k++) {
        const int64_t s0 = pk_s(c, ng, k); const int wk = (int) (pk_s(c, ng, k + 1) - s0);
        for (int i = 0; i < wk * rc; i++) svst1_f32(p32, res + 16 * i, svdup_n_f32(0.0f));
        nvp_get(rc, wk)(w8, sf, re + (size_t) s0 * nb * 64, res, nb);
        for (int j = 0; j < wk; j++) for (int r = 0; r < rc; r++) svst1_f32(r == rc - 1 ? pl : p32, yo[s0 + j] + (size_t) (rt + r) * 16, svld1_f32(p32, res + 16 * (j * rc + r)));
    }
}
typedef void (*kp_fn)(const uint8_t *, const uint16_t *, int, const uint8_t *, float * const *, int, int, int, int, bool, int);
// hand-scheduled inline-asm kern_p for q4_g64 packed, 2 tiles (a64fx/tools/gen-kern-pa.py): GGML_SDOT_PK_ASM=1 chain epilogue,
// 2 staged epilogue; bit-identical to kern_p<2, TK, 2, 0>
#include "kern-pa.inc"
// SDOT throughput microbench (kern-pa.inc g_sdot_tp): entry i -> its accumulator count / ld1rw / unpack flags, time per call
extern "C" int ggml_sdot_tp_count(void) { return (int) (sizeof(g_sdot_tp) / sizeof(g_sdot_tp[0])); }
extern "C" double ggml_sdot_tp_bench(int i, long reps, int * n, int * ld, int * up) {
    static uint8_t buf[512] __attribute__((aligned(256))) = { 1 };
    const sdot_tp_ent & e = g_sdot_tp[i];
    *n = e.n; *ld = e.ld; *up = e.up;
    e.fn(16, buf);
    const auto t0 = std::chrono::steady_clock::now();
    e.fn(reps, buf);
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
}
// dsVL: ASM 3 (pipelined unpack, chain epilogue): 12.45k vs 13.98k cycles per call, pp2048 784.5 vs 756, pp512 856.9 vs 818.5,
// KLD 0.000000: default 3. 5 = 3 + L1 prefetch of the next 64-block's weights; 6 = 5 + all SCVTFs before the epilogue chains
// dsVM: ASM 6 pp2048 800.6 / pp512 878.3 (ASM 3: 787.8 / 857.9; 5: 797.1 / 875.3), 48 threads 12.06 TOPS, KLD 0: default 6.
// 7 = ilv: the float step of block b inside block b+1's first SDOT group (2 x TK <= 10; 2x11 / 2x12 fall back to 6): needs
// GGML_SDOT_PK_TG <= 10 to take effect. dsVN: 7 no gain (-2%). 8 = 6 with the accumulators zeroed by loads (MOV #0 is FLA-only);
// 9 = 8 + lo nibble by AND with a mask register (no MOVPRFX: a separate FL op on A64FX), one x register
static int pk_asm() { static const int v = getenv("GGML_SDOT_PK_ASM") ? atoi(getenv("GGML_SDOT_PK_ASM")) : 6; return v; }
template <int MD>
static kp_fn kp_get(int rt, int tk) {
#define KP12(R, E) { &kern_p<R, 1, MD, E>, &kern_p<R, 2, MD, E>, &kern_p<R, 3, MD, E>, &kern_p<R, 4, MD, E>, &kern_p<R, 5, MD, E>, &kern_p<R, 6, MD, E>, \
                     &kern_p<R, 7, MD, E>, &kern_p<R, 8, MD, E>, &kern_p<R, 9, MD, E>, &kern_p<R, 10, MD, E>, &kern_p<R, 11, MD, E>, &kern_p<R, 12, MD, E> }
    static const kp_fn tab[2][12] = { KP12(1, 0), KP12(2, 0) };
    if constexpr (MD == 2) {
        if (rt == 2 && pk_asm() == 1) return g_kpa_chain[tk - 1];
        if (rt == 2 && pk_asm() == 2) return g_kpa_staged[tk - 1];
        if (rt == 2 && pk_asm() == 3) return g_kpa_chain2[tk - 1];
        if (rt == 2 && pk_asm() == 4) return g_kpa_staged2[tk - 1];
        if (rt == 2 && pk_asm() == 5) return g_kpa_chain2p[tk - 1];
        if (rt == 2 && pk_asm() == 6) return g_kpa_chain2pf[tk - 1];
        if (rt == 2 && pk_asm() == 7) return g_kpa_ilv[tk - 1];
        if (rt == 2 && pk_asm() == 8) return g_kpa_c2z[tk - 1];
        if (rt == 2 && pk_asm() == 9) return g_kpa_c2zm[tk - 1];
    }
    if constexpr (MD == 2 || MD == 3) {
        static const kp_fn tabm[2][12] = { KP12(1, 5), KP12(2, 5) };
        static const kp_fn tabp[2][12] = { KP12(1, 6), KP12(2, 6) };
        static const kp_fn tabs[2][12] = { KP12(1, 10), KP12(2, 10) };
        if (pk_fsub() == 3) return tabs[rt - 1][tk - 1];
        if (pk_fsub() == 2) return tabp[rt - 1][tk - 1];
        if (pk_fsub() == 1) return tabm[rt - 1][tk - 1];
    }
#undef KP12
    return tab[rt - 1][tk - 1];
}
// up to 24 tokens the weights are streamed for one or two token groups only: also prefetch them into L2 (q167: 8 tokens 60.8 -> 57.6 ms,
// 16: 109 -> 105; long prompts are better off without, dsTN)
static inline bool pk_pf_set() { static const bool v = getenv("GGML_SDOT_PK_PF") != nullptr; return v; }
static inline int pk_pf_t(int64_t T) { static const bool set = getenv("GGML_SDOT_PK_PF") != nullptr; return !set && T <= 24 ? pk_pf(false) | 4 : pk_pf(false); }
// GGML_SDOT_PK_HEAD=1 (default 0): passes of up to 24 tokens request the first g_pk_l2d bytes of the tiles that come next while the present ones are computed. The kernel
// asks g_pk_l2d bytes ahead inside a tile only, so each tile pair began with a round trip to the HBM (q179: 4 tokens 53 ms, 8 tokens 56 ms, one token 27)
static inline bool pk_head() { static const bool v = getenv("GGML_SDOT_PK_HEAD") && atoi(getenv("GGML_SDOT_PK_HEAD")) != 0; return v; }
static inline void pk_ask_head(const uint8_t * wq, int64_t rt, int rc, int64_t nb) {
    const int64_t n = std::min<int64_t>(g_pk_l2d, nb * 256);
    for (int r = 0; r < rc; r++) for (int64_t o = 0; o < n; o += 256) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(wq + (size_t) (rt + r) * nb * 256 + o));
}
static inline kp_fn kp_get_md(int md, int rt, int tk) {
    switch (md) { case 1: return kp_get<1>(rt, tk); case 2: return kp_get<2>(rt, tk); case 3: return kp_get<3>(rt, tk); case 4: return kp_get<4>(rt, tk); case 5: return kp_get<5>(rt, tk); case 6: return kp_get<6>(rt, tk);
        case 7: {
#define KN12(R) { &kern_nv<R, 1>, &kern_nv<R, 2>, &kern_nv<R, 3>, &kern_nv<R, 4>, &kern_nv<R, 5>, &kern_nv<R, 6>, &kern_nv<R, 7>, &kern_nv<R, 8>, &kern_nv<R, 9>, &kern_nv<R, 10>, &kern_nv<R, 11>, &kern_nv<R, 12> }
            static const kp_fn tab[2][12] = { KN12(1), KN12(2) }; return tab[rt - 1][tk - 1];
#undef KN12
        }
        default: return kp_get<0>(rt, tk); }
}

// ---- GGML_SDOT_PK_U8 (default 0, see pk_u8_on): dense prefill weights pre-unpacked to bytes, built once per tensor on its first prefill call
// (~1.7 GB for this model's dense projections; MoE experts stay packed). Kernel bench: SDOT + loads 60-68% of peak, with the
// nibble unpack 46-48%. Each CMG's threads convert (and so first-touch) the tiles that CMG computes.
// default OFF (dsTX/dsTY/dsUA, dsUC-dsUF): +12% on the 2x12 kernel, but the ~1.7 GB copy (locked or not) makes the node swap: on 4
// nodes each U8 run swapped ~1-1.4k pages out and in, pp512 ranged 699-818 (mean ~750) against ~780 without, and runs after it
// suffered too (656.6 once). FX700 / FX1000 have 32 GB HBM with the model resident: no room. GGML_SDOT_PK_U8=1 on.
static bool pk_u8_on() { static const bool v = getenv("GGML_SDOT_PK_U8") && atoi(getenv("GGML_SDOT_PK_U8")) != 0; return v; }
// keyed by address, size and a hash of 64 sampled 8-byte words: a freed tensor's address can come back with other weights
struct pk_u8_ent { std::atomic<const void *> key{nullptr}; size_t bytes = 0; uint64_t h = 0; uint8_t * buf = nullptr; };
static pk_u8_ent g_pk_u8[1024];
static std::atomic<int> g_pk_u8_n{0};
static std::atomic<uint8_t *> g_pk_u8_new{nullptr};
static uint64_t pk_u8_hash(const uint8_t * p, size_t bytes) {
    uint64_t h = 1469598103934665603ull ^ bytes;
    for (int i = 0; i < 64; i++) { uint64_t v; memcpy(&v, p + (bytes - 8) * i / 63, 8); h = (h ^ v) * 1099511628211ull; }
    return h;
}
// guard (dsUB: +2.9% pp512 when built, but dsTY/dsTZ/dsUA swung to 360-540 on fx30/fx00/fx01 with it): a copy is built only while
// MemAvailable stays above its size + GGML_SDOT_PK_U8_RESERVE_MB (default 2048), and it is mlock'ed (GGML_SDOT_PK_U8_LOCK=0: not), so
// reclaim takes neither it nor, to make room for it, the weights. GGML_SDOT_PK_U8_SUMMARY=1 prints what was built at exit.
static std::atomic<int64_t> g_pk_u8_bytes{0}, g_pk_u8_locked{0}, g_pk_u8_skipped{0};
static int64_t pk_u8_mem_available() {
    FILE * f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256]; long long kb = -1;
    while (fgets(line, sizeof line, f)) if (sscanf(line, "MemAvailable: %lld kB", &kb) == 1) break;
    fclose(f);
    return kb < 0 ? -1 : (int64_t) kb * 1024;
}
static void pk_u8_summary() {
    fprintf(stderr, "pk_u8: %d tensors seen, %.0f MB built, %.0f MB locked, %lld skipped for memory (MemAvailable now %.0f MB)\n",
            g_pk_u8_n.load(), g_pk_u8_bytes.load() / 1048576.0, g_pk_u8_locked.load() / 1048576.0, (long long) g_pk_u8_skipped.load(),
            pk_u8_mem_available() / 1048576.0);
}
// found: the entry exists (buf may be null: skipped for memory, decided once; dsUC-dsUF: re-deciding on every call cost two
// barriers and a /proc/meminfo read per dense matmul, -5% pp512)
static bool pk_u8_find(const void * key, size_t bytes, uint64_t h, const uint8_t ** buf) {
    const int n = g_pk_u8_n.load(std::memory_order_acquire);
    for (int i = 0; i < n; i++) if (g_pk_u8[i].key.load(std::memory_order_acquire) == key && g_pk_u8[i].bytes == bytes && g_pk_u8[i].h == h) { *buf = g_pk_u8[i].buf; return true; }
    return false;
}
static void pk_u8_publish(const void * key, size_t bytes, uint64_t h, uint8_t * buf) {   // thread 0 only
    const int i = g_pk_u8_n.load();
    if (i >= (int) (sizeof(g_pk_u8) / sizeof(g_pk_u8[0]))) return;
    g_pk_u8[i].buf = buf; g_pk_u8[i].bytes = bytes; g_pk_u8[i].h = h; g_pk_u8[i].key.store(key, std::memory_order_release); g_pk_u8_n.store(i + 1, std::memory_order_release);
}
static inline void pk_u8_block(const uint8_t * src, uint8_t * dst) {   // one tile-block: 4 x 64 B packed -> 8 x 64 B bytes
    const svbool_t p8 = svptrue_b8();
    UNR for (int j = 0; j < 4; j++) {
        const v_u8 v = svld1_u8(p8, src + 64 * j);
        svst1_u8(p8, dst + 64 * j, svand_n_u8_x(p8, v, 0x0F));
        svst1_u8(p8, dst + 64 * (j + 4), svlsr_n_u8_x(p8, v, 4));
    }
}

// kern_p on L1-resident data (two 16-row tiles, 12 token records per block), as ggml_sdot_kern_bench: 19 = 2x12, 20 = 2x8,
// 21 = 1x12, 22 = 1x8, 23 = 1x6 (tiles x tokens; 1 x TK: kern_m order, NACC = 24 / TK up to 4). ns per call.
// variants 24-27: 3 x 8, 4 x 6, 3 x 6, 4 x 4 tiles x tokens (more row tiles per x broadcast: one ld1rw feeds RT SDOTs; 2 x 12 ran at
// 51% of peak in dsTM). Bench only for now.
static kp_fn kp_get_wide(int md, int variant) {
#define KW(MD) switch (variant) { case 31: return MD >= 2 ? (kp_fn) &kern_p<2, 12, (MD >= 2 ? MD : 2), 4> : (kp_fn) &kern_p<2, 12, MD>; \
                                  case 32: return MD >= 2 ? (kp_fn) &kern_p<2, 12, (MD >= 2 ? MD : 2), 5> : (kp_fn) &kern_p<2, 12, MD>; \
                                  case 33: return MD >= 2 ? (kp_fn) &kern_p<2, 12, (MD >= 2 ? MD : 2), 6> : (kp_fn) &kern_p<2, 12, MD>; \
                                  case 34: return MD >= 2 ? (kp_fn) &kern_p<2, 11, (MD >= 2 ? MD : 2), 6> : (kp_fn) &kern_p<2, 11, MD>; \
                                  case 35: return MD >= 2 ? (kp_fn) &kern_p<2, 12, (MD >= 2 ? MD : 2), 7> : (kp_fn) &kern_p<2, 12, MD>; \
                                  case 36: return MD >= 2 ? (kp_fn) &kern_p<2, 12, (MD >= 2 ? MD : 2), 8> : (kp_fn) &kern_p<2, 12, MD>; \
                                  case 37: return MD >= 2 ? (kp_fn) &kern_p<2, 12, (MD >= 2 ? MD : 2), 9> : (kp_fn) &kern_p<2, 12, MD>; \
                                  case 38: return &kern_p<2, 8, MD, 3>; \
                                  case 40: return MD >= 2 ? (kp_fn) &kern_p<2, 12, (MD >= 2 ? MD : 2), 10> : (kp_fn) &kern_p<2, 12, MD>; \
                                  case 42: return MD == 2 ? (kp_fn) g_kpa_chain[11] : (kp_fn) &kern_p<2, 12, MD>; \
                                  case 43: return MD == 2 ? (kp_fn) g_kpa_staged[11] : (kp_fn) &kern_p<2, 12, MD>; \
                                  case 44: return MD == 2 ? (kp_fn) g_kpa_chain[9] : (kp_fn) &kern_p<2, 10, MD>; \
                                  case 45: return MD == 2 ? (kp_fn) g_kpa_staged[9] : (kp_fn) &kern_p<2, 10, MD>; \
                                  case 46: return MD == 2 ? (kp_fn) g_kpa_chain2[11] : (kp_fn) &kern_p<2, 12, MD>; \
                                  case 47: return MD == 2 ? (kp_fn) g_kpa_staged2[11] : (kp_fn) &kern_p<2, 12, MD>; \
                                  case 48: return MD == 2 ? (kp_fn) g_kpa_chain2[9] : (kp_fn) &kern_p<2, 10, MD>; \
                                  case 49: return MD == 2 ? (kp_fn) g_kpa_staged2[9] : (kp_fn) &kern_p<2, 10, MD>; \
                                  case 50: return MD == 2 ? (kp_fn) g_kpa_chain2p[11] : (kp_fn) &kern_p<2, 12, MD>; \
                                  case 51: return MD == 2 ? (kp_fn) g_kpa_chain2pf[11] : (kp_fn) &kern_p<2, 12, MD>; \
                                  case 52: return MD == 2 ? (kp_fn) g_kpa_chain2pf[7] : (kp_fn) &kern_p<2, 8, MD>; \
                                  case 53: return MD == 2 ? (kp_fn) g_kpa_ilv[7] : (kp_fn) &kern_p<2, 8, MD>; \
                                  case 54: return MD == 2 ? (kp_fn) g_kpa_chain2pf[9] : (kp_fn) &kern_p<2, 10, MD>; \
                                  case 55: return MD == 2 ? (kp_fn) g_kpa_ilv[9] : (kp_fn) &kern_p<2, 10, MD>; \
                                  case 56: return MD == 2 ? (kp_fn) g_kpa_c2z[11] : (kp_fn) &kern_p<2, 12, MD>; \
                                  case 57: return MD == 2 ? (kp_fn) g_kpa_c2zm[11] : (kp_fn) &kern_p<2, 12, MD>; \
                                  case 41: return MD >= 2 ? (kp_fn) &kern_p<2, 8, (MD >= 2 ? MD : 2), 10> : (kp_fn) &kern_p<2, 8, MD>; \
                                  case 39: return MD >= 2 ? (kp_fn) &kern_p<2, 8, (MD >= 2 ? MD : 2), 5> : (kp_fn) &kern_p<2, 8, MD>; \
                                  case 28: return &kern_p<2, 12, MD, 1>; case 29: return &kern_p<2, 12, MD, 2>; case 30: return &kern_p<2, 12, MD, 3>; \
                                  case 24: return &kern_p<3, 8, MD>; case 25: return &kern_p<4, 6, MD>; case 26: return &kern_p<3, 6, MD>; default: return &kern_p<4, 4, MD>; }
    switch (md) { case 1: KW(1) case 2: KW(2) case 3: KW(3) default: KW(0) }
#undef KW
}
static double kp_bench(int variant, int md, int nb, int reps) {
    nb &= ~1; if (nb < 2) nb = 2; if (nb > 64) nb = 64;
    const bool wide = variant >= 24;   // 28-30: 2 x 12 with the EPI variants of the float step
    const int rt = wide ? (variant >= 28 ? 2 : variant == 24 || variant == 26 ? 3 : 4) : variant >= 21 ? 1 : 2;
    const int tk = wide ? (variant == 44 || variant == 45 || variant == 48 || variant == 49 || variant == 54 || variant == 55 ? 10 : variant == 38 || variant == 39 || variant == 41 || variant == 52 || variant == 53 ? 8 : variant == 34 ? 11 : variant >= 28 ? 12 : variant == 24 ? 8 : variant == 27 ? 4 : 6) : variant == 19 || variant == 21 ? 12 : variant == 20 || variant == 22 ? 8 : 6;
    const bool u8 = md == 1 || md == 3;   // pre-unpacked tiles (GGML_SDOT_PK_U8): 512 B per tile-block, values 0..15
    std::vector<uint8_t> wq(4 * (size_t) nb * (u8 ? 512 : 256) + 256), xr((size_t) nb * 12 * 64 + 1024);
    std::vector<uint16_t> ws(4 * (size_t) nb * 16 + 64);
    for (size_t i = 0; i < wq.size(); i++) wq[i] = (uint8_t) (i * 37 + 11) & (u8 ? 0x0F : 0xFF);
    for (size_t i = 0; i < xr.size(); i++) xr[i] = (uint8_t) (i * 13 + 5);
    for (size_t r = 0; r + 64 <= xr.size(); r += 64) { const float d = 0.0123f, ds = 0.5f; memcpy(&xr[r + 36], &d, 4); memcpy(&xr[r + 40], &ds, 4); }
    for (size_t i = 0; i < ws.size(); i++) ws[i] = 0x3c00;
    alignas(256) static thread_local float y[12 * 64];
    float * outs[12]; for (int t = 0; t < 12; t++) outs[t] = y + 64 * t;
    const kp_fn fn = wide ? kp_get_wide(md >= 0 && md <= 3 ? md : 0, variant) : kp_get_md(md >= 0 && md <= 3 ? md : 0, rt, tk);
    auto call = [&] { fn(wq.data(), ws.data(), 0, xr.data(), outs, 0, nb, nb, 16, false, 0); };
    for (int r = 0; r < 16; r++) call();
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; r++) call();
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / reps;
}

// 32 floats -> 64 B record
// activation pre-transform of ggml_sdot_xsilu_compute: 0 = none, else x -> silu(x * s) (per thread, set around one matmul)
static thread_local float g_xsilu_s = 0.0f;
static inline v_f32 xsilu(svbool_t pg, v_f32 v) { return ggml_v_silu(pg, svmul_n_f32_x(pg, v, g_xsilu_s)); }

static inline void quant_rec(const float * x, uint8_t * rec) {
    const svbool_t p32 = svptrue_b32();
    v_f32 a = svld1_f32(p32, x), b = svld1_f32(p32, x + 16);
    if (__builtin_expect(g_xsilu_s != 0.0f, 0)) { a = xsilu(p32, a); b = xsilu(p32, b); }
    const float amax = svmaxv_f32(p32, svmax_f32_x(p32, svabs_f32_x(p32, a), svabs_f32_x(p32, b)));
    // no FDIV: d = amax * (1/127); 127/amax by FRECPE estimate + 2 FRECPS steps
    const float d = amax * (1.0f / 127.0f);
    float id = 0.0f;
    if (amax != 0.0f) { float r = vrecpes_f32(amax); r *= vrecpss_f32(amax, r); r *= vrecpss_f32(amax, r); id = 127.0f * r; }
    const svfloat32_t vid = svdup_n_f32(id);
    const v_s32 qa = svcvt_s32_f32_x(p32, svrinta_f32_x(p32, svmul_f32_x(p32, a, vid)));
    const v_s32 qb = svcvt_s32_f32_x(p32, svrinta_f32_x(p32, svmul_f32_x(p32, b, vid)));
    svst1b_s32(p32, (int8_t *) rec, qa);
    svst1b_s32(p32, (int8_t *) rec + 16, qb);
    const int32_t off = -8 * (int32_t) svaddv_s32(p32, svadd_s32_x(p32, qa, qb));
    memcpy(rec + 32, &off, 4);
    memcpy(rec + 36, &d, 4);
}

// q4_g64: the 32-block bk of a row is half (bk & 1) of a 64-wide quantization block; both halves get the same d (from the
// amax of all 64), the even record also gets d * sum(q of all 64) @40 for the min term. Each half quantizes the full 64 itself,
// so callers may split blocks between threads anywhere.
// one 64-value block -> its two 32-block records r0 (even, gets d * sum @40) and r1; nullptr skips a half
static inline v_f32 swiglu_v(v_f32 g, v_f32 u, float lim = INFINITY);
static inline float glu_lim(const ggml_tensor * glu) { return glu && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_CLAMP ? ggml_get_op_params_f32(glu, 3) : INFINITY; }
static inline void quant_rec_g2(const float * x0, uint8_t * r0, uint8_t * r1) {
    const svbool_t p32 = svptrue_b32();
    v_f32 a = svld1_f32(p32, x0), b = svld1_f32(p32, x0 + 16), c = svld1_f32(p32, x0 + 32), e = svld1_f32(p32, x0 + 48);
    if (__builtin_expect(g_xsilu_s != 0.0f, 0)) { a = xsilu(p32, a); b = xsilu(p32, b); c = xsilu(p32, c); e = xsilu(p32, e); }
    const float amax = svmaxv_f32(p32, svmax_f32_x(p32, svmax_f32_x(p32, svabs_f32_x(p32, a), svabs_f32_x(p32, b)),
                                                       svmax_f32_x(p32, svabs_f32_x(p32, c), svabs_f32_x(p32, e))));
    const float d = amax * (1.0f / 127.0f);
    float id = 0.0f;
    if (amax != 0.0f) { float r = vrecpes_f32(amax); r *= vrecpss_f32(amax, r); r *= vrecpss_f32(amax, r); id = 127.0f * r; }
    const svfloat32_t vid = svdup_n_f32(id);
    const v_s32 qa = svcvt_s32_f32_x(p32, svrinta_f32_x(p32, svmul_f32_x(p32, a, vid)));
    const v_s32 qb = svcvt_s32_f32_x(p32, svrinta_f32_x(p32, svmul_f32_x(p32, b, vid)));
    const v_s32 qc = svcvt_s32_f32_x(p32, svrinta_f32_x(p32, svmul_f32_x(p32, c, vid)));
    const v_s32 qe = svcvt_s32_f32_x(p32, svrinta_f32_x(p32, svmul_f32_x(p32, e, vid)));
    const float sd = d * (float) svaddv_s32(p32, svadd_s32_x(p32, svadd_s32_x(p32, qa, qb), svadd_s32_x(p32, qc, qe)));
    const int32_t zero = 0;
    if (r0) { svst1b_s32(p32, (int8_t *) r0, qa); svst1b_s32(p32, (int8_t *) r0 + 16, qb); memcpy(r0 + 32, &zero, 4); memcpy(r0 + 36, &d, 4); memcpy(r0 + 40, &sd, 4); }
    if (r1) { svst1b_s32(p32, (int8_t *) r1, qc); svst1b_s32(p32, (int8_t *) r1 + 16, qe); memcpy(r1 + 32, &zero, 4); memcpy(r1 + 36, &d, 4); memcpy(r1 + 40, &sd, 4); }
}
// q4_g64: the 32-block bk of a row is half (bk & 1) of a 64-wide quantization block; both halves get the same d (from the
// amax of all 64), the even record also gets d * sum(q of all 64) @40 for the min term. Quantizes the full 64 for one half,
// so callers may split blocks between threads anywhere; contiguous even ranges use quant_range (each 64-block once).
static inline void quant_rec_g(const float * x, uint8_t * rec, int64_t bk) {
    if (bk & 1) quant_rec_g2(x - 32, nullptr, rec); else quant_rec_g2(x, rec, nullptr);
}
// 256 values (blocks b .. b + 7 of a row, records bst bytes apart) with one d: for weights that have one scale per 256 (kern-pa.inc, q). Every even record still has the sum of
// its 64 @40, so the other kernels read the same records; the last even one also has the sum of all 256 @44
static inline void quant_rec_g256(const float * x, uint8_t * r, size_t bst) {
    const svbool_t p32 = svptrue_b32();
    v_f32 m = svdup_n_f32(0.0f);
    UNR for (int i = 0; i < 16; i++) m = svmax_f32_x(p32, m, svabs_f32_x(p32, svld1_f32(p32, x + 16 * i)));
    const float amax = svmaxv_f32(p32, m), d = amax * (1.0f / 127.0f);
    float id = 0.0f, all = 0.0f;
    if (amax != 0.0f) { float t = vrecpes_f32(amax); t *= vrecpss_f32(amax, t); t *= vrecpss_f32(amax, t); id = 127.0f * t; }
    const v_f32 vid = svdup_n_f32(id); const int32_t zero = 0;
    for (int h = 0; h < 4; h++) {
        v_s32 q[4];
        UNR for (int i = 0; i < 4; i++) q[i] = svcvt_s32_f32_x(p32, svrinta_f32_x(p32, svmul_f32_x(p32, svld1_f32(p32, x + 64 * h + 16 * i), vid)));
        const float sd = d * (float) svaddv_s32(p32, svadd_s32_x(p32, svadd_s32_x(p32, q[0], q[1]), svadd_s32_x(p32, q[2], q[3])));
        all += sd;
        for (int k = 0; k < 2; k++) {
            uint8_t * w = r + (size_t) (2 * h + k) * bst;
            svst1b_s32(p32, (int8_t *) w, q[2 * k]); svst1b_s32(p32, (int8_t *) w + 16, q[2 * k + 1]);
            memcpy(w + 32, &zero, 4); memcpy(w + 36, &d, 4); memcpy(w + 40, &sd, 4);
        }
    }
    memcpy(r + 6 * bst + 44, &all, 4);
}
// does a q4_g64 matrix have one scale and one minimum per 256 weights everywhere? Every scale is compared once, the answer kept per tensor (address + sampled hash)
static bool pk_g256_on() { static const bool v = !(getenv("GGML_SDOT_PK_G256") && atoi(getenv("GGML_SDOT_PK_G256")) == 0); return v; }
static bool pk_same256(const ggml_tensor * t) {
    const int64_t nb = t->ne[0] / 32, N = (t->ne[1] + 15) / 16;
    if (!pk_g256_on() || t->type != GGML_TYPE_Q4_G64 || nb % 8) return false;
    const uint16_t * ws = (const uint16_t *) ((const uint8_t *) t->data + (size_t) N * nb * 256);
    uint64_t h = 1469598103934665603ull ^ (uint64_t) (N * nb);
    for (int i = 0; i < 16; i++) { uint64_t v; memcpy(&v, (const uint8_t *) ws + ((size_t) N * nb * 32 - 8) * i / 15, 8); h = (h ^ v) * 1099511628211ull; }
    struct ent { uint64_t h; bool ok; };
    static thread_local std::unordered_map<const void *, ent> tl;
    auto it = tl.find(t->data);
    if (it != tl.end() && it->second.h == h) return it->second.ok;
    static std::mutex mu; static std::unordered_map<const void *, ent> all;
    std::lock_guard<std::mutex> l(mu);
    auto ia = all.find(t->data);
    if (ia == all.end() || ia->second.h != h) {
        bool ok = true; const svbool_t p16 = svptrue_b16();
        for (int64_t b = 0; b < N * nb && ok; b += 8) {
            const svuint16_t a = svld1_u16(p16, ws + b * 16);   // scales, then minimums of the first 64
            for (int k = 2; k < 8; k += 2) ok &= !svptest_any(p16, svcmpne_u16(p16, a, svld1_u16(p16, ws + (b + k) * 16)));
        }
        ia = all.insert_or_assign(t->data, ent { h, ok }).first;
    }
    tl[t->data] = ia->second;
    return ia->second.ok;
}
static inline void quant_rec_m(bool g64, const float * x, uint8_t * rec, int64_t bk) {
    if (g64) quant_rec_g(x, rec, bk); else quant_rec(x, rec);
}
// blocks [lo, hi) of one row whose records are contiguous (rec + bk * 64); q4_g64 with an even range quantizes each 64-block
// once and writes both halves (decode: per-thread quantization is comparable to the per-thread matmul)
static inline void quant_range(bool g64, const float * x, uint8_t * rec, int64_t lo, int64_t hi) {
    if (g64 && !(lo & 1) && !(hi & 1)) {
        for (int64_t bk = lo; bk < hi; bk += 2) quant_rec_g2(x + bk * 32, rec + (size_t) bk * 64, rec + (size_t) (bk + 1) * 64);
    } else {
        for (int64_t bk = lo; bk < hi; bk++) quant_rec_m(g64, x + bk * 32, rec + (size_t) bk * 64, bk);
    }
}

// all threads of the CMG call this for the same nr rows (nth % 4 == 0, at most 16 threads per CMG): the records of all of them
static const uint8_t * cmg_quant(const void * pool, int ith, int nth, bool g64, const float * x, int64_t nb, int64_t nr = 1, size_t stride = 0) {
    const int gsz = nth / 4, g = ith / gsz, w = ith % gsz;
    cmgq * q = cmgq_get(pool, nth, g);
    const uint32_t me = q->mine[w].n++;
    uint8_t * rec = q->rec[me & 1];
    const int64_t all = nb * nr;
    int64_t lo = all * w / gsz, hi = all * (w + 1) / gsz;
    if (g64) { lo &= ~(int64_t) 1; if (w + 1 < gsz) hi &= ~(int64_t) 1; }
    if (nr == 1) { if (lo < hi) quant_range(g64, x, rec, lo, hi); }
    else for (int64_t u = lo; u < hi; ) { const int64_t k = u / nb, b = u % nb, e = std::min<int64_t>(nb, b + hi - u); quant_range(g64, (const float *) ((const char *) x + k * stride), rec + (size_t) k * nb * 64, b, e); u += e - b; }
    const uint32_t want = (me + 1) * (uint32_t) gsz;
    __atomic_fetch_add(&q->cnt, 1u, __ATOMIC_ACQ_REL);
    for (int spin = 1; (int32_t) (__atomic_load_n(&q->cnt, __ATOMIC_ACQUIRE) - want) < 0; spin++) { __asm__ volatile("yield"); sk_yield(spin); }
    return rec;
}

// run tiles [tlo, thi) of one weight matrix over token blocks [b0, b1) of 8 (and the T%8 remainder if do_rem);
// xr = records of all T tokens
template <bool GATHER, int PFD, int MD = 0>
static void run_tiles_r(const uint8_t * wq, const uint16_t * ws, int tlo, int thi, const uint8_t * xr,
                        float * y, float * const * yp, int ldy, int nb, int T, int b0, int b1, bool do_rem) {
    const int T8 = T / 8, Tr = T - T8 * 8;
    // MoE prefill experts with 2..7 tokens (GATHER), and the T%8 remainder. Fewer weight passes (moeS: 370 single-token passes per
    // call otherwise) but no gain in time: tlA (fx21) MUL_MAT_ID 222.6 ms either way; ppK2 (fx21, per-rep medians, mirrored)
    // 511.8 on vs 520.3 off; ppG +3.6% on came with drifting defaults. Off unless GGML_SDOT_KM_GATHER=1.
    static const bool km_gather = getenv("GGML_SDOT_KM_GATHER") && atoi(getenv("GGML_SDOT_KM_GATHER"));
    if (km_on() && T >= 2 && T <= km_maxt() && tlo < thi && (!GATHER || km_gather)) {
        // tokens of the token groups [b0, b1) (interleaved records, stride 8 x 64 B) and, if do_rem, the T%8 remainder (64 B)
        std::vector<tok_quad> & Q = quad_buf(); Q.clear();
        for (int g = b0; g < b1; g++)
            for (int h = 0; h < 2; h++) {
                tok_quad q; q.n = 4; q.xbs = 8 * 64;
                for (int i = 0; i < 4; i++) {
                    const int t = g * 8 + h * 4 + i;
                    q.xb[i] = xr + ((size_t) g * nb * 8 + h * 4 + i) * 64;
                    q.yo[i] = GATHER ? yp[t] : y + (size_t) t * ldy;
                }
                Q.push_back(q);
            }
        if (do_rem)
            for (int t0 = 0; t0 < Tr; t0 += 4) {
                tok_quad q; q.n = std::min(4, Tr - t0); q.xbs = 64;
                for (int i = 0; i < q.n; i++) {
                    const int t = T8 * 8 + t0 + i;
                    q.xb[i] = xr + (size_t) T8 * 8 * nb * 64 + (size_t) (t0 + i) * nb * 64;
                    q.yo[i] = GATHER ? yp[t] : y + (size_t) t * ldy;
                }
                Q.push_back(q);
            }
        const int ntiles = GATHER ? 0 : (ldy + 15) / 16, tail = GATHER ? 0 : (ldy & 15);
        blk_run<PFD, MD>(wq, ws, tlo, thi, Q.data(), (int) Q.size(), nb, tail, ntiles);
        return;
    }
    // ragged M (dense only): the last tile has fewer than 16 valid rows; compute it into scratch and copy the valid columns
    const int tail = GATHER ? 0 : (ldy & 15);
    const int ntiles = (ldy + 15) / 16;
    const bool do_tail = tail && thi == ntiles && tlo < thi;
    if (do_tail) thi--;
    if (b1 > b0) {
        const bool k12 = MD != 1 && MD < 4 && k12_on() && b1 - b0 >= 3;
        for (int rt = tlo; rt < thi; rt++) {
            int b = b0;
            if constexpr (MD != 1 && MD < 4) if (k12) {
                // three 8-token groups as two 12-token passes: (g: 0-7, g+1: 0-3) and (g+1: 4-7, g+2: 0-7)
                const int nb3 = (b1 - b0) / 3 * 3;
                int kc = k12_kc(); if (kc <= 0 || kc >= nb) kc = nb; kc = (kc + 1) & ~1;
                for (int k0 = 0; k0 < nb; k0 += kc)
                for (b = b0; b < b0 + nb3; b += 3) {
                    const int k1 = std::min(nb, k0 + kc);
                    const uint8_t * g0 = xr + (size_t) b * nb * 8 * 64, * g1 = g0 + (size_t) nb * 8 * 64, * g2 = g1 + (size_t) nb * 8 * 64;
                    float * oa[12], * ob[12];
                    for (int i = 0; i < 12; i++) {
                        const int ta = b * 8 + i, tb = b * 8 + 12 + i;
                        oa[i] = GATHER ? yp[ta] : y + (size_t) ta * ldy;
                        ob[i] = GATHER ? yp[tb] : y + (size_t) tb * ldy;
                    }
                    const uint8_t * qa[3] = { g0, g0 + 4 * 64, g1 }, * qb[3] = { g1 + 4 * 64, g2, g2 + 4 * 64 };
                    kern_12<GATHER, MD>(wq, ws, rt, qa, oa, nb, k0, k1, k0 > 0);
                    kern_12<GATHER, MD>(wq, ws, rt, qb, ob, nb, k0, k1, k0 > 0);
                }
                b = b0 + nb3;
            }
            for (; b < b1; b++) kern_g<8, 2, GATHER, MD>(wq, ws, rt, xr, y, yp, ldy, nb, b * 8);
        }
    }
    if (do_rem && Tr) {
        const uint8_t * xr1 = xr + (size_t) T8 * 8 * nb * 64;
        float * yr = GATHER ? nullptr : y + (size_t) T8 * 8 * ldy;
        float * const * ypr = GATHER ? yp + T8 * 8 : nullptr;
        int rt = tlo;
        for (; rt + 4 <= thi; rt += 4)
            for (int t = 0; t < Tr; t++) kern_rt<4, 4, PFD, GATHER, MD>(wq, ws, rt, xr1, yr, ypr, ldy, nb, t);
        for (; rt < thi; rt++)
            for (int t = 0; t < Tr; t++) kern_rt<1, 4, PFD, GATHER, MD>(wq, ws, rt, xr1, yr, ypr, ldy, nb, t);
    }
    if (do_tail) {
        const int rt = thi;
        alignas(256) float sc[8 * 16];
        if (b1 > b0) {
            for (int b = b0; b < b1; b++) {
                float * ys = (float *) ((char *) sc - ((size_t) b * 8 * 16 + (size_t) rt * 16) * 4);
                kern_g<8, 2, false, MD>(wq, ws, rt, xr, ys, nullptr, 16, nb, b * 8);
                for (int t = 0; t < 8; t++) memcpy(y + (size_t) (b * 8 + t) * ldy + (size_t) rt * 16, sc + t * 16, tail * 4);
            }
        }
        if (do_rem && Tr) {
            const uint8_t * xr1 = xr + (size_t) T8 * 8 * nb * 64;
            for (int t = 0; t < Tr; t++) {
                float * ys = (float *) ((char *) sc - ((size_t) t * 16 + (size_t) rt * 16) * 4);
                kern_rt<1, 4, 0, false, MD>(wq, ws, rt, xr1, ys, nullptr, 16, nb, t);
                memcpy(y + (size_t) (T8 * 8 + t) * ldy + (size_t) rt * 16, sc, tail * 4);
            }
        }
    }
}
template <bool GATHER, int PFD, int MD = 0>
static void run_tiles(const uint8_t * wq, const uint16_t * ws, int tlo, int thi, const uint8_t * xr,
                      float * y, float * const * yp, int ldy, int nb, int T) {
    run_tiles_r<GATHER, PFD, MD>(wq, ws, tlo, thi, xr, y, yp, ldy, nb, T, 0, T / 8, true);
}

// 2-D split of the gsz threads of one CMG: s token slices x (gsz/s) tile slices; picks the s (divisor of gsz,
// at most T8) with the smallest per-thread work chunk, preferring fewer token slices (more weight reuse) on ties
static inline int pick_split(int64_t nq, int64_t T8, int gsz) {
    int best = 1; int64_t bestc = INT64_MAX;
    for (int s = 1; s <= gsz && s <= std::max<int64_t>(1, T8); s++) {
        if (gsz % s) continue;
        const int64_t tg = gsz / s, ct = (nq + tg - 1) / tg, cb = T8 ? (T8 + s - 1) / s : 1;
        if (ct * cb < bestc) { bestc = ct * cb; best = s; }
    }
    return best;
}

// ---------------------------------------------------------------- partitioning (CMG-aware)
static inline int sdot_groups(int nth) { return (nth >= 4 && nth % 4 == 0) ? 4 : 1; }

// quarter of the N tiles owned by group g (of G)
static inline void group_range(int64_t N, int G, int g, int64_t & lo, int64_t & hi) {
    lo = N * g / G; hi = N * (g + 1) / G;
}
static inline void thread_range(int64_t lo, int64_t hi, int w, int gsz, int64_t & a, int64_t & b) {
    a = lo + (hi - lo) * w / gsz; b = lo + (hi - lo) * (w + 1) / gsz;
}

// ---------------------------------------------------------------- tensor eligibility / conversion
static inline bool sdot_is_q8_type(ggml_type t) { return t == GGML_TYPE_BF16 || t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q8_0; }
static bool sdot_eligible(const struct ggml_tensor * t) {
    if (t->type == GGML_TYPE_BF16) {
        static const bool on = !(getenv("GGML_SDOT_BF16") && atoi(getenv("GGML_SDOT_BF16")) == 0);
        static const bool grp = !(getenv("GGML_SDOT_Q8_GRP") && atoi(getenv("GGML_SDOT_Q8_GRP")) == 0);   // the DSpark drafter's attn_output_a
        if (!on || (t->ne[2] != 1 && (!grp || t->ne[2] > 16))) return false;
    } else if (t->type == GGML_TYPE_Q6_K) {
        static const bool on = !(getenv("GGML_SDOT_Q6") && atoi(getenv("GGML_SDOT_Q6")) == 0);
        if (!on || t->ne[2] != 1) return false;
    } else if (t->type == GGML_TYPE_Q8_0) {
        // q8_0 is the int8-tile format already (fp16 scale per 32, int8 values): converted exactly (dsUI: the MTP head's q8_0
        // attention / hc weights ran on CPU_REPACK at 0.11-0.14 TOPS, ~2.3 ms per d2 step). GGML_SDOT_Q8=0: off
        // ne[2] > 1: a matrix per output group (DeepSeek V4.x attn_output_a: 8 x [4096, 1024], s002: 105 ms per 1024 tokens on the
        // generic code, 0.66 TOPS). GGML_SDOT_Q8_GRP=0: off
        static const bool on = !(getenv("GGML_SDOT_Q8") && atoi(getenv("GGML_SDOT_Q8")) == 0);
        static const bool grp = !(getenv("GGML_SDOT_Q8_GRP") && atoi(getenv("GGML_SDOT_Q8_GRP")) == 0);
        // more: experts (Inkling 2 Mini's layers 20 - 23, q191: 0.14 TOPS on the generic code). GGML_SDOT_Q8_MOE=0: off
        static const bool moe = !(getenv("GGML_SDOT_Q8_MOE") && atoi(getenv("GGML_SDOT_Q8_MOE")) == 0);
        if (!on || (t->ne[2] != 1 && !(t->ne[2] > 16 ? moe : grp))) return false;
    } else if (t->type == GGML_TYPE_IQ4_NL) {   // expert tensors only
        static const bool on = getenv("GGML_SDOT_NL") && atoi(getenv("GGML_SDOT_NL")) != 0;   // off by default: Qwen4 gives NaN with 1 - 2 tokens a pass (s025, s026; not seen in small models, cause open)
        if (!on || t->ne[2] == 1) return false;
    } else if (t->type == GGML_TYPE_NVFP4) {   // expert tensors only
        static const bool on = !(getenv("GGML_SDOT_NV") && atoi(getenv("GGML_SDOT_NV")) == 0);
        if (!on || t->ne[2] == 1 || t->ne[0] % 64) return false;
    } else if (t->type == GGML_TYPE_Q4_G64) {
        static const bool on = !(getenv("GGML_SDOT_G64") && atoi(getenv("GGML_SDOT_G64")) == 0);
        if (!on || t->ne[0] % 64) return false;
    } else if (t->type == GGML_TYPE_MXFP4) {   // expert tensors only
        static const bool on = !(getenv("GGML_SDOT_FP4") && atoi(getenv("GGML_SDOT_FP4")) == 0);
        if (!on || t->ne[2] == 1 || ((t->ne[1] / 16) * (t->ne[0] / 32)) % 16) return false;   // 272 B per tile block: every expert 256 B aligned
    } else if (t->type != GGML_TYPE_Q4_0) return false;
    const int64_t K = t->ne[0], M = t->ne[1];
    if (t->ne[3] != 1 || K % 32) return false;
    if (M % 16 && (t->ne[2] != 1 || M < (sdot_is_q8_type(t->type) ? 12 : 64))) return false;  // ragged M: dense only (expert stride is the q4_0 one), last tile zero-padded
    if ((((M + 15) / 16) * (K / 32)) % 8) return false;  // keeps every expert's tile stream 256 B aligned
    return true;
}

static inline bool sdot_is_q8(const struct ggml_tensor * t) { return t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_Q6_K || t->type == GGML_TYPE_Q8_0; }
// row tiles of the stored layout (the scales follow all tiles): a view of the first rows of a dense SDOT tensor (offset 0, same K)
// computes those rows only but finds the scales where its source keeps them (LLAMA_MTP_VOCAB: the draft head over a vocab prefix)
static inline int64_t sdot_wtiles(const struct ggml_tensor * t) {
    const struct ggml_tensor * b = (t->view_src && t->view_offs == 0 && t->view_src->ne[0] == t->ne[0] && t->view_src->ne[2] == 1 &&
                                    t->view_src->type == t->type) ? t->view_src : t;
    return (b->ne[1] + 15) / 16;
}
static inline bool sdot_is_g64(const struct ggml_tensor * t) { return t->type == GGML_TYPE_Q4_G64; }
static inline bool sdot_is_fp4(const struct ggml_tensor * t) { return t->type == GGML_TYPE_MXFP4; }
static inline bool sdot_is_nl(const struct ggml_tensor * t) { return t->type == GGML_TYPE_IQ4_NL; }
static inline int sdot_mode(const struct ggml_tensor * t) { return sdot_is_q8(t) ? 1 : sdot_is_g64(t) ? 2 : sdot_is_fp4(t) ? 4 : sdot_is_nl(t) ? 5 : t->type == GGML_TYPE_NVFP4 ? 7 : 0; }
// nvfp4 experts stored as bytes for reading nodes (x8.inc)
static inline int x8_bits() { static const int v = getenv("GGML_SDOT_X8") ? atoi(getenv("GGML_SDOT_X8")) : 0; return v; }
static inline bool sdot_is_x8(const struct ggml_tensor * t) { return (t->type == GGML_TYPE_NVFP4 || t->type == GGML_TYPE_MXFP4 || t->type == GGML_TYPE_Q4_G64 || t->type == GGML_TYPE_IQ4_NL) && (x8_bits() & 2) && t->ne[2] > 1 && t->ne[3] == 1 && t->ne[0] % 128 == 0 && t->ne[1] % 128 == 0; }
static inline size_t sdot_tile_bytes(const struct ggml_tensor * t) { return sdot_is_q8(t) || sdot_is_x8(t) ? 512 : 256; }
static inline size_t sdot_blk_bytes(const struct ggml_tensor * t) { return sdot_is_x8(t) ? 528 : sdot_is_q8(t) ? 544 : sdot_is_fp4(t) ? 272 : 288; }   // tile x 32-block, with scales

// The experts of a mixture, cut by memory group: [group][expert][the group's tiles, then their scales] in place of [expert][tiles, scales]. A group's quarter of one expert is often less than a
// page (64 KB): with the experts one after the other no page belonged to one group, and the threads read from the other groups' memory (a038: a share of Flash-Next's experts took 50 us from memory,
// 15 from the cache; the same bytes from the thread's own memory take 14 - 20). The same size, no padding. GGML_SDOT_SEG=0: one expert after the other
static inline bool sdot_seg(const struct ggml_tensor * t) {
    static const bool on = !(getenv("GGML_SDOT_SEG") && atoi(getenv("GGML_SDOT_SEG")) == 0);
    return on && t->ne[2] > 1 && t->ne[3] == 1 && t->ne[1] >= 64 && !sdot_is_q8(t) && (!sdot_is_fp4(t) || sdot_is_x8(t));
}
// tiles and scales of expert e, to be indexed by the tile number within the matrix; for a cut tensor valid for the tiles of rt's group only, up to sdot_seg_end
struct sdot_etile { const uint8_t * wq; const uint16_t * ws; };
static inline int64_t sdot_seg_end(const struct ggml_tensor * t, int64_t rt) {
    const int64_t N = (t->ne[1] + 15) / 16; if (!sdot_seg(t)) return N;
    for (int g = 0; g < 4; g++) if (rt < N * (g + 1) / 4) return N * (g + 1) / 4;
    return N;
}
static inline sdot_etile sdot_etile_of(const struct ggml_tensor * t, int64_t e, int64_t rt) {
    const size_t nb = (size_t) t->ne[0] / 32, N = (size_t) (t->ne[1] + 15) / 16, WB = sdot_tile_bytes(t), BB = sdot_blk_bytes(t), SB = BB - WB; const uint8_t * d = (const uint8_t *) t->data;
    if (!sdot_seg(t)) { const uint8_t * wq = d + (t->ne[2] > 1 ? (size_t) e * N * nb * BB : 0); return { wq, (const uint16_t *) (wq + N * nb * WB) }; }
    int g = 0; while (g < 3 && (size_t) rt >= N * (g + 1) / 4) g++;
    const size_t lo = N * g / 4, n = N * (g + 1) / 4 - lo; const uint8_t * b = d + ((size_t) t->ne[2] * lo + (size_t) e * n) * nb * BB;
    return { b - lo * nb * WB, (const uint16_t *) (b + n * nb * WB - lo * nb * SB) };
}

static std::vector<int> sdot_cpu_list() {
    std::vector<int> v;
    cpu_set_t s; CPU_ZERO(&s);
    if (sched_getaffinity(0, sizeof(s), &s) == 0)
        for (int i = 0; i < CPU_SETSIZE; i++) if (CPU_ISSET(i, &s)) v.push_back(i);
    return v;
}

static std::string sdot_backing_path(const void * p) {
    FILE * f = fopen("/proc/self/maps", "r");
    if (!f) return "";
    char line[4096]; std::string res;
    const uintptr_t a = (uintptr_t) p;
    while (fgets(line, sizeof(line), f)) {
        unsigned long lo, hi; char perms[8]; unsigned long off; char dev[16]; unsigned long ino; int n = 0;
        if (sscanf(line, "%lx-%lx %7s %lx %15s %lu %n", &lo, &hi, perms, &off, dev, &ino, &n) >= 6 && a >= lo && a < hi) {
            if (n > 0 && line[n] == '/') { res = line + n; while (!res.empty() && (res.back() == '\n')) res.pop_back(); }
            break;
        }
    }
    fclose(f);
    return res;
}

// drop the source pages of a converted tensor so file cache does not eat the per-CMG memory
static void sdot_drop_source(const void * data, size_t size, size_t & since_drop) {
    static const bool keep = getenv("GGML_SDOT_KEEP_CACHE") && atoi(getenv("GGML_SDOT_KEEP_CACHE"));
    if (keep) return;
    const size_t ps = (size_t) sysconf(_SC_PAGESIZE);
    uintptr_t a = ((uintptr_t) data + ps - 1) & ~(ps - 1), e = ((uintptr_t) data + size) & ~(ps - 1);
    if (e > a) madvise((void *) a, e - a, MADV_DONTNEED);
    since_drop += size;
    if (since_drop < ((size_t) 1 << 30)) return;
    since_drop = 0;
    static std::map<std::string, int> fds;
    const std::string path = sdot_backing_path(data);
    if (path.empty()) return;
    auto it = fds.find(path);
    if (it == fds.end()) it = fds.emplace(path, open(path.c_str(), O_RDONLY)).first;
    if (it->second >= 0) posix_fadvise(it->second, 0, 0, POSIX_FADV_DONTNEED);
}

#include "x8.inc"

static int g_conv_cnt[3];  // q4_0, bf16, q6_K tensors converted (printed at exit with GGML_SDOT_STATS=1)
static void sdot_convert(struct ggml_tensor * t, const void * data) {
    {
        static const bool reg = [] { if (getenv("GGML_SDOT_STATS")) atexit([] { fprintf(stderr, "SDOT_STATS converted tensors: q4_0=%d bf16=%d q6_K=%d\n", g_conv_cnt[0], g_conv_cnt[1], g_conv_cnt[2]); }); return true; }();
        (void) reg;
        g_conv_cnt[t->type == GGML_TYPE_BF16 ? 1 : t->type == GGML_TYPE_Q6_K ? 2 : 0]++;
        if (sdot_is_q8(t) && getenv("GGML_SDOT_STATS")) fprintf(stderr, "SDOT_STATS q8 tensor %s %s K=%ld M=%ld\n", t->name, ggml_type_name(t->type), (long) t->ne[0], (long) t->ne[1]);
    }
    const int64_t K = t->ne[0], M = t->ne[1], E = t->ne[2];
    const int64_t nb = K / 32, N = (M + 15) / 16;
    const bool q8 = sdot_is_q8(t);
    const size_t WBK = q8 ? 512 : 256;
    const sdot_blk_q4_0 * src = (const sdot_blk_q4_0 *) data;
    const uint16_t * srcb = (const uint16_t *) data;

    std::vector<int> cpus = sdot_cpu_list();
    int nth = (int) std::min<size_t>(cpus.size(), 48);
    if (getenv("GGML_SDOT_LOAD_THREADS")) nth = std::max(1, atoi(getenv("GGML_SDOT_LOAD_THREADS")));
    nth = std::min<int>(nth, (int) cpus.size());
    const int G = sdot_groups(nth), gsz = nth / G;

    auto work = [&](int ith) {
        if (nth > 1) {
            cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus[ith], &s);
            pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
        }
        const int g = std::min(ith / gsz, G - 1), w = ith - g * gsz;
        int64_t glo, ghi, a, b;
        group_range(N, G, g, glo, ghi);
        thread_range(glo, ghi, std::min(w, gsz - 1), gsz, a, b);
        if (ith >= G * gsz) return;
        const int64_t a0 = a, b0 = b;
        if (x8_dense(t)) {   // the copy for many tokens (x8.inc), on pages of the group that reads them
            const int64_t np = (M + 31) / 32, nc = x8_nc(K); int64_t pa, pb; thread_range(np * g / G, np * (g + 1) / G, std::min(w, gsz - 1), gsz, pa, pb);
            int8_t * xw = (int8_t *) t->data + x8_dense_off(t); float * xs = (float *) (xw + (size_t) np * nc * 4096);
            for (int64_t p = pa; p < pb; p++) x8_convert_pair(K, p * 32, xw + (size_t) p * nc * 4096, xs + (size_t) p * nc * 32, [&](int64_t row, float * o) {
                if (row >= M) { memset(o, 0, (size_t) K * 4); return; }
                if (t->type == GGML_TYPE_Q8_0) { dequantize_row_q8_0((const block_q8_0 *) data + (size_t) row * nb, o, K); return; }
                const uint16_t * sb = srcb + (size_t) row * K; for (int64_t k = 0; k < K; k++) { const uint32_t u = (uint32_t) sb[k] << 16; memcpy(&o[k], &u, 4); } });
        }
        for (int64_t e = 0; e < E; e++) for (int64_t sa = a0, se_; sa < b0; sa = se_) {
            se_ = std::min<int64_t>(b0, sdot_seg_end(t, sa)); a = sa; b = se_;
            const sdot_etile et = sdot_etile_of(t, e, sa);
            uint8_t * wq = (uint8_t *) et.wq;
            uint16_t * ws = (uint16_t *) et.ws;
            const sdot_blk_q4_0 * se = src + (size_t) e * M * nb;
            if (q8) {
                // bf16 / q6_K -> int8 per 32-block (q8_0-style, fp16 scale); byte [64 g + 4 r + i] = q(row r, k = 4 g + i)
                std::vector<float> rowbuf(K);
                for (int64_t rt = a; rt < b; rt++)
                    for (int r = 0; r < 16; r++) {
                        const int64_t row = rt * 16 + r;
                        if (row >= M) {
                            for (int64_t bk = 0; bk < nb; bk++) {
                                ws[(size_t) (rt * nb + bk) * 16 + r] = 0;
                                for (int g = 0; g < 8; g++) memset(wq + (size_t) (rt * nb + bk) * WBK + 64 * g + 4 * r, 0, 4);
                            }
                            continue;
                        }
                        if (t->type == GGML_TYPE_Q8_0) {   // exact: same scale, same int8 values
                            const block_q8_0 * qb = (const block_q8_0 *) data + (size_t) (e * M + row) * nb;
                            for (int64_t bk = 0; bk < nb; bk++) {
                                uint16_t dbits; memcpy(&dbits, &qb[bk].d, 2);
                                ws[(size_t) (rt * nb + bk) * 16 + r] = dbits;
                                uint8_t * wt = wq + (size_t) (rt * nb + bk) * WBK;
                                for (int g = 0; g < 8; g++) memcpy(wt + 64 * g + 4 * r, qb[bk].qs + 4 * g, 4);
                            }
                            continue;
                        }
                        if (t->type == GGML_TYPE_BF16) {
                            const uint16_t * sb = srcb + (size_t) (e * M + row) * K;
                            for (int64_t k = 0; k < K; k++) { const uint32_t u = (uint32_t) sb[k] << 16; memcpy(&rowbuf[k], &u, 4); }
                        } else {
                            dequantize_row_q6_K((const block_q6_K *) data + (size_t) row * (K / 256), rowbuf.data(), K);
                        }
                        for (int64_t bk = 0; bk < nb; bk++) {
                            const float * xv = rowbuf.data() + bk * 32; float amax = 0.0f;
                            for (int k = 0; k < 32; k++) amax = std::max(amax, std::fabs(xv[k]));
                            const __fp16 d16 = (__fp16) (amax / 127.0f); uint16_t dbits; memcpy(&dbits, &d16, 2);
                            const float d = (float) d16, id = d != 0.0f ? 1.0f / d : 0.0f;
                            ws[(size_t) (rt * nb + bk) * 16 + r] = dbits;
                            uint8_t * wt = wq + (size_t) (rt * nb + bk) * WBK;
                            for (int g = 0; g < 8; g++)
                                for (int i = 0; i < 4; i++) {
                                    int q = (int) std::lrintf(xv[4 * g + i] * id); q = std::max(-127, std::min(127, q));
                                    wt[64 * g + 4 * r + i] = (uint8_t) (int8_t) q;
                                }
                        }
                    }
                continue;
            }
            if (sdot_is_x8(t)) {
                const size_t rb = ggml_row_size(t->type, K); const auto to_float = ggml_get_type_traits(t->type)->to_float; const char * sn = (const char *) data + (size_t) e * M * rb;
                for (int64_t rt = (a + 1) & ~(int64_t) 1; rt < b; rt += 2)   // the pairs that begin in this thread's tiles
                    x8_convert_pair(K, rt * 16, (int8_t *) wq + (size_t) rt * nb * 512, (float *) ((uint8_t *) ws + (size_t) rt * nb * 16), [&](int64_t row, float * o) { to_float(sn + (size_t) row * rb, o, K); });
                continue;
            }
            if (sdot_is_fp4(t)) {   // the nibble order is q4_0's (value j low, j + 16 high): codes as they are, exponents next to each other
                const block_mxfp4 * sf = (const block_mxfp4 *) data + (size_t) e * M * nb;
                for (int64_t rt = a; rt < b; rt++)
                    for (int64_t bk = 0; bk < nb; bk++) {
                        uint8_t * wt = wq + (size_t) (rt * nb + bk) * WBK, * st = (uint8_t *) ws + (size_t) (rt * nb + bk) * 16;
                        for (int r = 0; r < 16; r++) {
                            const block_mxfp4 * p = sf + (size_t) (rt * 16 + r) * nb + bk;
                            if (p->e < 2) { st[r] = 0; for (int j = 0; j < 4; j++) memset(wt + 64 * j + 4 * r, 0, 4); continue; }   // below 2^-126: zero
                            st[r] = p->e - 1;
                            for (int j = 0; j < 4; j++) memcpy(wt + 64 * j + 4 * r, p->qs + 4 * j, 4);
                        }
                    }
                continue;
            }
            if (t->type == GGML_TYPE_NVFP4) {   // values 0 .. 15 of a 32-block low, 16 .. 31 high; in the file: two values 8 apart in a byte, a scale per 16
                const block_nvfp4 * sn = (const block_nvfp4 *) data + (size_t) e * M * (nb / 2);
                for (int64_t rt = a; rt < b; rt++)
                    for (int64_t bk = 0; bk < nb; bk++) {
                        uint8_t * wt = wq + (size_t) (rt * nb + bk) * WBK, * st = (uint8_t *) (ws + (size_t) (rt * nb + bk) * 16);
                        for (int r = 0; r < 16; r++) {
                            const block_nvfp4 * p = sn + (size_t) (rt * 16 + r) * (nb / 2) + bk / 2; const int s0 = (int) (bk & 1) * 2; const uint8_t * q0 = p->qs + 8 * s0, * q1 = q0 + 8;
                            const auto val = [](const uint8_t * q, int v) { return v < 8 ? q[v] & 15 : q[v - 8] >> 4; };
                            for (int h = 0; h < 2; h++) { const uint8_t d = p->d[s0 + h]; st[16 * h + r] = d == 0x7F ? 0 : d & 0x7F; }
                            for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) wt[64 * j + 4 * r + i] = (uint8_t) (val(q0, 4 * j + i) | (val(q1, 4 * j + i) << 4));
                        }
                    }
                continue;
            }
            if (sdot_is_g64(t)) {
                // q4_g64 -> two q4_0-layout 32-blocks per 64-block: half h holds values 32 h .. 32 h + 31 (nibble h of qs[]),
                // byte [64 j + 4 r + i] = value 4 j + i (low) | value 16 + 4 j + i (high); slot of block 2 bp = d, of 2 bp + 1 = m
                const sdot_blk_g64 * sg = (const sdot_blk_g64 *) data + (size_t) e * M * (nb / 2);
                for (int64_t rt = a; rt < b; rt++)
                    for (int64_t bk = 0; bk < nb; bk++) {
                        uint8_t * wt = wq + (size_t) (rt * nb + bk) * WBK;
                        uint16_t * st = ws + (size_t) (rt * nb + bk) * 16;
                        const int h = (int) (bk & 1);
                        for (int r = 0; r < 16; r++) {
                            if (rt * 16 + r >= M) { st[r] = 0; for (int j = 0; j < 4; j++) memset(wt + 64 * j + 4 * r, 0, 4); continue; }
                            const sdot_blk_g64 * p = sg + (size_t) (rt * 16 + r) * (nb / 2) + bk / 2;
                            st[r] = h ? p->m : p->d;
                            for (int j = 0; j < 4; j++)
                                for (int i = 0; i < 4; i++) {
                                    const int lo = (p->qs[4 * j + i] >> (4 * h)) & 15, hi = (p->qs[16 + 4 * j + i] >> (4 * h)) & 15;
                                    wt[64 * j + 4 * r + i] = (uint8_t) (lo | (hi << 4));
                                }
                        }
                    }
                continue;
            }
            for (int64_t rt = a; rt < b; rt++)
                for (int64_t bk = 0; bk < nb; bk++) {
                    uint8_t * wt = wq + (size_t) (rt * nb + bk) * WBK;
                    uint16_t * st = ws + (size_t) (rt * nb + bk) * 16;
                    for (int r = 0; r < 16; r++) {
                        if (rt * 16 + r >= M) { st[r] = 0; for (int j = 0; j < 4; j++) memset(wt + 64 * j + 4 * r, 0, 4); continue; }
                        const sdot_blk_q4_0 * p = se + (size_t) (rt * 16 + r) * nb + bk;
                        st[r] = p->d;
                        for (int j = 0; j < 4; j++) memcpy(wt + 64 * j + 4 * r, p->qs + 4 * j, 4);
                    }
                }
        }
    };
    if (nth == 1) { work(0); return; }
    std::vector<std::thread> th;
    for (int i = 0; i < nth; i++) th.emplace_back(work, i);
    for (auto & x : th) x.join();
}

// ---------------------------------------------------------------- traits
namespace ggml::cpu::sdot {

struct moe_layout {
    size_t cnt, start, nact, act, rows, yptr, rec, cntT, pos, total;
};
struct pair_t { int32_t slot, tok, e, j; };

static moe_layout make_layout(const struct ggml_tensor * op) {
    const int64_t n_exp = op->src[0]->ne[2], P = op->src[2]->ne[0] * op->src[2]->ne[1];
    const int64_t nb = op->src[0]->ne[0] / 32;
    moe_layout L; size_t o = 0;
    auto take = [&](size_t n) { size_t r = o; o += GGML_PAD(n, 64); return r; };
    L.cnt = take(n_exp * 4); L.start = take(n_exp * 4); L.nact = take(64); L.act = take(n_exp * 4);
    L.rows = take(P * sizeof(pair_t)); L.yptr = take(P * sizeof(float *));
    L.rec = take((size_t) P * nb * 64);
    L.cntT = take((size_t) 64 * n_exp * 4);   // per-thread expert counts of the parallel route (up to 64 threads)
    L.pos = take((size_t) P * 4);             // pair index of (token, slot)
    L.total = o;
    return L;
}

// largest pass (in tokens) that takes the barrier-free paths; GGML_SDOT_PRIV_MAXT=2 reproduces the behaviour before 62eb8b743
static int priv_max_t() {
    static const int v = getenv("GGML_SDOT_PRIV_MAXT") ? std::max(1, std::min(8, atoi(getenv("GGML_SDOT_PRIV_MAXT")))) : 8;
    return v;
}

static int skt_max() {   // largest token count of the multi-token stream-K path (GGML_SDOT_SKT, 1 = off)
    static const int v = getenv("GGML_SDOT_SKT") ? std::max(1, std::min(4, atoi(getenv("GGML_SDOT_SKT")))) : 4;
    return v;
}
// GGML_SDOT_SKT_CQ=0: every thread quantizes its own part of the rows, and T x nb is at most 1024 blocks
static inline bool skt_shared(int64_t nb, int64_t T, int nth) {
    static const bool on = !(getenv("GGML_SDOT_SKT_CQ") && atoi(getenv("GGML_SDOT_SKT_CQ")) == 0);
    return on && nb >= 64 && (nb & 1) == 0 && nb * T <= CMGQ_REC && nth >= 16 && nth % 4 == 0 && nth <= 64 && cmgq_on();
}
// stream-K over NT tokens: the (tile, block) space of a CMG's tiles cut into gsz equal ranges as for one token; a tile spanning
// threads is finished by the thread that owns its first block (partial results of the later threads, NT vectors, in sk_slot)
template <int NT>
static void streamk_t(const struct ggml_compute_params * params, struct ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0]; const ggml_tensor * src1 = op->src[1];
    const int64_t K = src0->ne[0], M = src0->ne[1], nb = K / 32, N = (M + 15) / 16;
    const int ith = params->ith, nth = params->nth;
    const int G = 4, gsz = nth / G, g = ith / gsz, w = ith % gsz;
    int64_t glo, ghi; group_range(N, G, g, glo, ghi);
    const int64_t ng = ghi - glo;
    if (ng <= 0) return;
    const int64_t U = ng * nb;
    const bool g64 = sdot_is_g64(src0), q8 = sdot_is_q8(src0);
    auto ustart = [&](int ww) { const int64_t v = U * ww / gsz; return g64 ? v & ~(int64_t) 1 : v; };
    // the rows quantized once per CMG (skt_shared), else every thread its own block range
    const bool cq = skt_shared(nb, NT, nth);
    const uint8_t * xr = cq ? cmg_quant(params->threadpool, ith, nth, g64, (const float *) src1->data, nb, NT, src1->nb[1]) : nullptr;
    const int64_t u0 = ustart(w), u1 = ustart(w + 1);
    if (u0 >= u1) return;
    const int64_t len = u1 - u0, q0 = u0 % nb;
    uint8_t * own = cq ? nullptr : rec_scratch((size_t) NT * nb * 64 + 256);
    if (!cq) xr = own;
    static const bool acc4 = !(getenv("GGML_SDOT_KT_ACC") && atoi(getenv("GGML_SDOT_KT_ACC")) == 2);   // 4 accumulators per token for 2 and 3 tokens
    static const bool acc44 = !(getenv("GGML_SDOT_KT_ACC44") && atoi(getenv("GGML_SDOT_KT_ACC44")) == 0);   // for 4 tokens too: 16 accumulators, all registers taken (s044: + 8 - 14%)
    for (int t = 0; t < NT && !cq; t++) {
        const float * xt = (const float *) ((const char *) src1->data + t * src1->nb[1]);
        uint8_t * rt0 = own + (size_t) t * nb * 64;
        if (len >= nb) quant_range(g64, xt, rt0, 0, nb);
        else if (q0 + len <= nb) quant_range(g64, xt, rt0, q0, q0 + len);
        else { quant_range(g64, xt, rt0, q0, nb); quant_range(g64, xt, rt0, 0, q0 + len - nb); }
    }
    const uint8_t * wq = (const uint8_t *) src0->data;
    const uint16_t * ws = (const uint16_t *) (wq + (size_t) sdot_wtiles(src0) * nb * (q8 ? 512 : 256));
    float * y = (float *) op->data;
    const size_t ldy = op->nb[1] / sizeof(float);
    sk_slot * S = sk_get(params->threadpool);
    const svbool_t p32 = svptrue_b32();
    for (int64_t u = u0; u < u1;) {
        const int64_t tl = u / nb, bs = u % nb, be = std::min<int64_t>(nb, bs + (u1 - u));
        const int rt = (int) (glo + tl);
        v_f32 acc[NT];
        if ((NT <= 3 || (NT == 4 && acc44)) && acc4 && g64) kern_kt<SDOT_PFD, 2, NT, NT <= 4 ? 4 : 2>(wq, ws, rt, xr, (int) nb, (int) bs, (int) be, acc);
        else if (q8)  kern_kt<SDOT_PFD, 1, NT>(wq, ws, rt, xr, (int) nb, (int) bs, (int) be, acc);
        else if (g64) kern_kt<SDOT_PFD, 2, NT>(wq, ws, rt, xr, (int) nb, (int) bs, (int) be, acc);
        else          kern_kt<SDOT_PFD, 0, NT>(wq, ws, rt, xr, (int) nb, (int) bs, (int) be, acc);
        const uint32_t tag = sk_tag(y + (size_t) rt * 16);
        if (bs != 0) {   // head of a tile owned by an earlier thread
            for (int spin = 1; __atomic_load_n(&S[ith].flag, __ATOMIC_ACQUIRE) != 0; spin++) { __asm__ volatile("yield"); sk_yield(spin); }
            for (int t = 0; t < NT; t++) svst1_f32(p32, S[ith].v + 16 * t, acc[t]);
            __atomic_store_n(&S[ith].flag, tag, __ATOMIC_RELEASE);
        } else {
            if (be < nb) {
                const int64_t tile_end = (tl + 1) * nb;
                for (int ww = w + 1; ww < gsz; ww++) {
                    const int64_t a0 = ustart(ww);
                    if (a0 >= tile_end) break;
                    if (a0 >= ustart(ww + 1)) continue;
                    sk_slot & sl = S[g * gsz + ww];
                    for (int spin = 1; __atomic_load_n(&sl.flag, __ATOMIC_ACQUIRE) != tag; spin++) {
                        __asm__ volatile("yield");
                        sk_yield(spin);
                    }
                    for (int t = 0; t < NT; t++) acc[t] = svadd_f32_x(p32, acc[t], svld1_f32(p32, sl.v + 16 * t));
                    __atomic_store_n(&sl.flag, 0u, __ATOMIC_RELEASE);
                }
            }
            for (int t = 0; t < NT; t++) {
                float * o = y + (size_t) t * ldy + (size_t) rt * 16;
                if (rt == N - 1 && (M & 15)) { alignas(64) float sc[16]; svst1_f32(p32, sc, acc[t]); memcpy(o, sc, (size_t) (M & 15) * 4); }
                else svst1_f32(p32, o, acc[t]);
            }
        }
        u += be - bs;
    }
}

class tensor_traits_sdot : public ggml::cpu::tensor_traits {
  public:
    // decode paths without internal barrier: every thread quantizes what it needs into a private record area
    static bool dense_priv(const struct ggml_tensor * op) {
        const int64_t T = op->src[1]->ne[1] * op->src[1]->ne[2] * op->src[1]->ne[3], nb = op->src[0]->ne[0] / 32;
        // decode and speculative-verification passes (up to 8 tokens): each thread quantizes all T x nb blocks itself,
        // which costs less than the barrier that the shared-record path needs
        return T <= priv_max_t() && nb <= (splitk_on() ? 256 : 128) && T * nb <= 512 && !sdot_nopriv();
    }
    static bool moe_priv(const struct ggml_tensor * op) {
        // n_tok tokens x n_used slots; activation rows (one per token x source row) are tracked in a 64-bit mask
        const int64_t n_tok = op->src[2]->ne[1], P = op->src[2]->ne[0] * n_tok, rows = op->src[1]->ne[1] * op->src[1]->ne[2];
        return n_tok <= (priv_max_t() > 2 ? priv_max_t() : 1) && P <= 64 && rows <= 64 && op->src[1]->ne[2] == n_tok && op->src[2]->ne[0] <= 16 &&
               !sdot_nopriv();
    }
    static size_t priv_stride(const struct ggml_tensor * op) {
        const int64_t nb = op->src[0]->ne[0] / 32;
        if (op->op == GGML_OP_MUL_MAT) {
            const int64_t T = op->src[1]->ne[1] * op->src[1]->ne[2] * op->src[1]->ne[3];
            return GGML_PAD((size_t) T * nb * 64, 256) + 256;
        }
        return GGML_PAD((size_t) op->src[1]->ne[1] * op->src[1]->ne[2] * nb * 64, 256) + 256;
    }

    bool work_size(int n_threads, const struct ggml_tensor * op, size_t & size) override {
        const int64_t nb = op->src[0]->ne[0] / 32;
        if (op->op == GGML_OP_MUL_MAT) {
            const int64_t T = op->src[1]->ne[1] * op->src[1]->ne[2] * op->src[1]->ne[3];
            size = (size_t) T * nb * 64 + 512;   // shared records (private records live in per-thread scratch)
            GGML_UNUSED(n_threads);
            return true;
        }
        if (op->op == GGML_OP_MUL_MAT_ID) {
            if (sdot_is_x8(op->src[0])) { size = x8_id_wsize(op); return true; }
            size = moe_priv(op) ? (size_t) n_threads * priv_stride(op) + 256 : make_layout(op).total + 64;
            return true;
        }
        return false;
    }

    bool compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op) override {
        if (params->ith == 0) {
            static long mm[3] = {0, 0, 0};
            static const bool reg = [] { if (getenv("GGML_SDOT_STATS")) atexit([] { fprintf(stderr, "SDOT_STATS mul_mat calls: q4_0=%ld bf16=%ld q6_K=%ld\n", mm[0], mm[1], mm[2]); }); return true; }();
            (void) reg;
            if (op->op == GGML_OP_MUL_MAT) mm[op->src[0]->type == GGML_TYPE_BF16 ? 1 : op->src[0]->type == GGML_TYPE_Q6_K ? 2 : 0]++;
        }
        if (op->op == GGML_OP_MUL_MAT && op->src[0]->ne[2] > 1 && mul_mat_groups1(params, op)) return true;
        if (op->op == GGML_OP_MUL_MAT && op->src[0]->ne[2] > 1) {   // one matrix per group: a plain matmul after the other, on views
            for (int64_t g = 0; g < op->src[0]->ne[2]; g++) {
                struct ggml_tensor o = *op, w = *op->src[0], x = *op->src[1];
                w.data = (char *) w.data + g * (w.ne[1] / 16 * (w.ne[0] / 32) * 544); w.ne[2] = 1; x.data = (char *) x.data + g * x.nb[2]; x.ne[2] = 1;
                o.data = (char *) o.data + g * o.nb[2]; o.ne[2] = 1; o.src[0] = &w; o.src[1] = &x;
                mul_mat(params, &o);
                if (x.ne[1] > 1) ggml_barrier(params->threadpool);   // the shared activation records are used again
            }
            return true;
        }
        if (op->op == GGML_OP_MUL_MAT && ggml_nrows(op->src[1]) >= x8_mint() && params->nth <= 64 && x8_dense(op->src[0]) && ggml_is_contiguous(op)) { mul_mat_x8(params, op); return true; }
        if (op->op == GGML_OP_MUL_MAT) { mul_mat(params, op); return true; }
        if (op->op == GGML_OP_MUL_MAT_ID && sdot_is_x8(op->src[0])) { mul_mat_id_x8(params, op); return true; }
        if (op->op == GGML_OP_MUL_MAT_ID) { mul_mat_id(params, op); return true; }
        return false;
    }

  private:
    // one token, a q8_0 matrix per group: whole tiles of all groups in one pass (one group after the other, each cut over 48 threads
    // with its partial sums, ran at 240 GB/s: 150 us per DeepSeek layer). A thread quantizes the inputs of its 1-2 groups itself.
    // GGML_SDOT_GRP1=0: off
    static bool mul_mat_groups1(struct ggml_compute_params * params, struct ggml_tensor * op) {
        static const bool on = !(getenv("GGML_SDOT_GRP1") && atoi(getenv("GGML_SDOT_GRP1")) == 0);
        const ggml_tensor * w = op->src[0]; const ggml_tensor * x = op->src[1];
        const int64_t nb = w->ne[0] / 32, N = w->ne[1] / 16, E = w->ne[2];
        const int ith = params->ith, nth = params->nth;
        if (!on || x->ne[1] != 1 || w->ne[1] % 16 || !sdot_is_q8(w) || nth % 4 || nth > 64) return false;
        const int gsz = nth / 4, g = ith / gsz, t = ith % gsz;
        int64_t glo, ghi; group_range(N, 4, g, glo, ghi);
        const int64_t ng = ghi - glo, a = ng * E * t / gsz, b = ng * E * (t + 1) / gsz;
        const bool cq = nb >= 64 && nb * E <= CMGQ_MAX && nth >= 16 && cmgq_on();
        const uint8_t * shared = cq ? cmg_quant(params->threadpool, ith, nth, false, (const float *) x->data, nb, E, x->nb[2]) : nullptr;
        uint8_t * xr = cq ? nullptr : rec_scratch(GGML_PAD((size_t) nb * 64, 256) + 256);
        int64_t have = -1;
        for (int64_t i = a; i < b; i++) {
            const int64_t e = i / ng; const int rt = (int) (glo + i % ng);
            if (cq) xr = (uint8_t *) shared + (size_t) e * nb * 64;
            else if (e != have) { quant_range(false, (const float *) ((const char *) x->data + e * x->nb[2]), xr, 0, nb); have = e; }
            const uint8_t * wq = (const uint8_t *) w->data + e * (N * nb * 544);   // the converted size, q8_0's nb[2] (bf16 has its own)
            const uint16_t * ws = (const uint16_t *) (wq + (size_t) N * nb * 512);
            svst1_f32(svptrue_b32(), (float *) ((char *) op->data + e * op->nb[2]) + (size_t) rt * 16, kern_k<SDOT_PFD, 1>(wq, ws, rt, xr, (int) nb, 0, (int) nb));
        }
        return true;
    }
    static void mul_mat(struct ggml_compute_params * params, struct ggml_tensor * op) {
        const ggml_tensor * src0 = op->src[0]; const ggml_tensor * src1 = op->src[1];
        const int64_t K = src0->ne[0], M = src0->ne[1], nb = K / 32, N = (M + 15) / 16;
        const int64_t ne11 = src1->ne[1], ne12 = src1->ne[2], ne13 = src1->ne[3];
        const int64_t T = ne11 * ne12 * ne13;
        const int ith = params->ith, nth = params->nth;
        GGML_ASSERT(src1->type == GGML_TYPE_F32 && src1->nb[0] == 4 && src0->ne[2] == 1);
        GGML_ASSERT(op->type == GGML_TYPE_F32 && ggml_is_contiguous(op));
        const bool priv = dense_priv(op);
        uint8_t * xr = priv ? rec_scratch(priv_stride(op)) : (uint8_t *) GGML_PAD((uintptr_t) params->wdata, 256);
        bool have_xr = false;   // the CMG's shared records already hold the input row

        // stream-K (decode, one token): the (tile, block) space of a CMG's tiles is cut into gsz equal ranges, so that a CMG with
        // fewer tiles than threads (or a ragged tile count) keeps all its threads busy. A tile that spans threads is finished by
        // the thread that owns its first block, which adds the partial results of the later threads (left in sk_slot).
        // stream-K over 2..4 tokens (MTP / speculative verification). The tile path quantized all T x nb blocks on every thread and
        // split whole tiles (dsSF, 3 tokens: K=4096 M=2048 45.9 us / 103 GB/s, K=2048 M=512 14.2 us / 42 GB/s). Here each thread
        // quantizes T tokens of its own block range and reads its weight segment once for all T. GGML_SDOT_SKT=1: off (max T)
        // T = 5, int8: the output head for a block of the DSpark drafter (p057: 2.07 ms on the tile path, 339 GB/s; one token 0.93 ms)
        if (T >= 2 && (T <= skt_max() || (T == 5 && skt_max() >= 4 && sdot_is_q8(src0))) && (T * nb <= 1024 || skt_shared(nb, T, nth)) && splitk_on() && nth % 4 == 0 && nth <= 64 && nb >= 16 && ne12 == 1 && ne13 == 1) {
            switch (T) {
                case 2: streamk_t<2>(params, op); return;
                case 3: streamk_t<3>(params, op); return;
                case 5: streamk_t<5>(params, op); return;
                default: streamk_t<4>(params, op); return;
            }
        }
        // GGML_SDOT_XPF=1: one-token matvecs prefetch their whole input row first (all lines in flight at once), for an input just
        // written by threads of other CMGs (dsXE: the indexer k_proj after the hc mix, 40 us)
        static const bool xpf = getenv("GGML_SDOT_XPF") && atoi(getenv("GGML_SDOT_XPF")) != 0;
        if (xpf && T == 1) {
            const char * px = (const char *) src1->data;
            for (size_t o = 0; o < (size_t) K * 4; o += 256) __builtin_prefetch(px + o, 0, 3);
        }
        const ra_stream::seg * ra = T == 1 ? ra_enter(src0->data) : nullptr;
        // GGML_SDOT_SKALL (default on): every one-token 4-bit matrix on this path, also wide ones (the shared input row makes up for
        // the barrier) and those whose tiles do not divide by the threads (Muse: 104 or 64 tiles for 12 threads)
        static const bool skall_on = !(getenv("GGML_SDOT_SKALL") && atoi(getenv("GGML_SDOT_SKALL")) == 0);   // q171: Muse 36.0 -> 38.0 tok/s
        const bool skall = (ra || skall_on) && T == 1 && !sdot_is_q8(src0) && nth % 4 == 0 && nth >= 16 && nb >= 64 && nb <= CMGQ_MAX && cmgq_on();
        if (T == 1 && (priv || skall) && splitk_on() && nth % 4 == 0 && nth <= 64 && nb >= 16) {
            const int G = 4, gsz = nth / G, g = ith / gsz, w = ith % gsz;
            int64_t glo, ghi; group_range(N, G, g, glo, ghi);
            const int64_t ng = ghi - glo;
            if (nb >= 64 && nb <= CMGQ_MAX && nth >= 16 && ne11 == 1 && cmgq_on()) { xr = (uint8_t *) cmg_quant(params->threadpool, ith, nth, sdot_is_g64(src0), (const float *) src1->data, nb); have_xr = true; }
            // GGML_SDOT_SK_MIN=U (default 0): a CMG range of fewer than U (tile, block) units takes the tile path instead (dsXD: the
            // indexer k_proj, 2 tiles x 64 blocks per CMG, 40 us in the model vs 9 us for q_proj's 8 tiles)
            static const int64_t sk_min = getenv("GGML_SDOT_SK_MIN") ? atoll(getenv("GGML_SDOT_SK_MIN")) : 0;
            // int8 matrices with at least a tile per thread but little work: whole tiles, though uneven, beat waiting for the partial sums of
            // the neighbours (s005, DeepSeek q_a 5120 x 1280: 14 us quantize, 12 us wait, 16 us kernel). With fewer tiles than threads too while a tile is
            // short (p057, last stage: 5120 x 512 took 347 us there against 20 elsewhere, all of it waiting). GGML_SDOT_Q8_WT=0: off, 1: only
            // with a tile per thread
            static const int wt_on = getenv("GGML_SDOT_Q8_WT") ? atoi(getenv("GGML_SDOT_Q8_WT")) : 2;
            const bool whole = wt_on && sdot_is_q8(src0) && ng * nb < 4000 && (ng >= gsz || (wt_on >= 2 && ((2 * ng >= gsz && nb <= 256) || ng * nb <= 512)));   // s006: 512 x 128, two tiles per CMG: 177 us, waiting too
            if (ng > 0 && !whole && ng * nb >= sk_min && (skall || ra || ((ng * nb + gsz - 1) / gsz) * 115 < ((ng + gsz - 1) / gsz) * nb * 100)) {
                const int64_t U = ng * nb;
                const bool g64 = sdot_is_g64(src0);   // q4_g64: segments start on even blocks (pairs share one epilogue)
                auto ustart = [&](int ww) { const int64_t v = U * ww / gsz; return g64 ? v & ~(int64_t) 1 : v; };
                const int64_t u0 = ustart(w), u1 = ustart(w + 1);
                if (u0 >= u1) return;
                const int64_t len = u1 - u0, q0 = u0 % nb;
                // GGML_PK_PROF=1 also times this path per shape: thread 0's quantize, head waits and kernel; every thread's total
                pkprof::slot * sks = pkprof::on() ? pkprof::get(K, M, 2) : nullptr;
                const uint64_t st0 = sks ? pkprof::tick() : 0; uint64_t swait = 0;
                auto quant_blocks = [&](int64_t lo, int64_t hi) {
                    quant_range(g64, (const float *) src1->data, xr, lo, hi);
                };
                if (have_xr) {}
                else if (len >= nb) quant_blocks(0, nb);
                else if (q0 + len <= nb) quant_blocks(q0, q0 + len);
                else { quant_blocks(q0, nb); quant_blocks(0, q0 + len - nb); }
                const uint64_t st1 = sks ? pkprof::tick() : 0;
                struct sk_done { pkprof::slot * s; uint64_t t0, t1; const uint64_t * wt; int ith, nth;
                    ~sk_done() { if (!s) return; const uint64_t t2 = pkprof::tick();
                        if (ith == 0) { s->calls++; s->q += t1 - t0; s->b += *wt; s->cmax += (t2 - t1) - *wt; }
                        s->csum += (t2 - t0) / (uint64_t) nth; if (ith < 64) { s->tq[ith] += t1 - t0; s->tt[ith] += t2 - t0; } } } skd { sks, st0, st1, &swait, ith, nth };
                const uint8_t * wq = (const uint8_t *) src0->data;
                const bool q8 = sdot_is_q8(src0);
                const uint16_t * ws = (const uint16_t *) (wq + (size_t) sdot_wtiles(src0) * nb * (q8 ? 512 : 256));
                float * y = (float *) op->data;
                sk_slot * S = sk_get(params->threadpool);
                const svbool_t p32 = svptrue_b32();
                const int pfx = pfx_mode();
                for (int64_t u = u0; u < u1;) {
                    const int64_t tl = u / nb, bs = u % nb, be = std::min<int64_t>(nb, bs + (u1 - u));
                    const int rt = (int) (glo + tl);
                    pf_next nx; nx.ext = (int) (bs + (u1 - u)); nx.cold = u == u0; if (ra) ra_next(nx, ra, 1);   // this thread's tiles lie one after the other
                    // GGML_SDOT_SKPFD=16: half the decode prefetch distance (32 default) for the one-token stream-K matvecs
                    static const bool pf16 = getenv("GGML_SDOT_SKPFD") && atoi(getenv("GGML_SDOT_SKPFD")) == 16;
                    v_f32 acc = pf16 ? (q8  ? kern_k<16, 1>(wq, ws, rt, xr, (int) nb, (int) bs, (int) be)
                                      : g64 ? kern_k<16, 2>(wq, ws, rt, xr, (int) nb, (int) bs, (int) be)
                                            : kern_k<16, 0>(wq, ws, rt, xr, (int) nb, (int) bs, (int) be))
                                     : (q8  ? kern_kx<SDOT_PFD, 1>(pfx, wq, ws, rt, xr, (int) nb, (int) bs, (int) be, nx)
                                      : g64 ? kern_kx<SDOT_PFD, 2>(pfx, wq, ws, rt, xr, (int) nb, (int) bs, (int) be, nx)
                                            : kern_kx<SDOT_PFD, 0>(pfx, wq, ws, rt, xr, (int) nb, (int) bs, (int) be, nx));
                    if (bs != 0) {   // head of a tile owned by an earlier thread
                        for (int spin = 1; __atomic_load_n(&S[ith].flag, __ATOMIC_ACQUIRE) != 0; spin++) { __asm__ volatile("yield"); sk_yield(spin); }   // previous node's head not consumed yet (batched nodes)
                        svst1_f32(p32, S[ith].v, acc);
                        __atomic_store_n(&S[ith].flag, sk_tag(y + (size_t) rt * 16), __ATOMIC_RELEASE);
                    } else {
                        if (be < nb) {   // the tile goes on in later threads: collect their heads
                            const int64_t tile_end = (tl + 1) * nb;
                            for (int ww = w + 1; ww < gsz; ww++) {
                                const int64_t a0 = ustart(ww);
                                if (a0 >= tile_end) break;
                                if (a0 >= ustart(ww + 1)) continue;
                                sk_slot & sl = S[g * gsz + ww];
                                const uint32_t tag = sk_tag(y + (size_t) rt * 16);
                                const uint64_t sw0 = sks ? pkprof::tick() : 0;
                                for (int spin = 1; __atomic_load_n(&sl.flag, __ATOMIC_ACQUIRE) != tag; spin++) {
                                    __asm__ volatile("yield");
                                    sk_yield(spin);
                                }
                                if (sks) swait += pkprof::tick() - sw0;
                                acc = svadd_f32_x(p32, acc, svld1_f32(p32, sl.v));
                                __atomic_store_n(&sl.flag, 0u, __ATOMIC_RELEASE);
                            }
                        }
                        if (rt == N - 1 && (M & 15)) {
                            alignas(64) float sc[16]; svst1_f32(p32, sc, acc);
                            memcpy(y + (size_t) rt * 16, sc, (size_t) (M & 15) * 4);
                        } else {
                            svst1_f32(p32, y + (size_t) rt * 16, acc);
                        }
                    }
                    u += be - bs;
                }
                return;
            }
        }

        // few tiles, 2..16 tokens (speculative verification, small batches): with tiles alone as the work items most threads have
        // nothing to do (M=64: 4 tiles for 48 threads; M=260: 17), so the items are (tile, token chunk). Activations are quantized
        // per thread when that is cheap, else once into shared per-token records (one barrier).
        static const bool tsplit_on = !(getenv("GGML_SDOT_TSPLIT") && atoi(getenv("GGML_SDOT_TSPLIT")) == 0);
        if (tsplit_on && km_on() && T >= 2 && T <= 16 && nth >= 8 && N < nth) {
            const int64_t C = std::min<int64_t>(T, (nth + N - 1) / N), W = N * C;
            const bool g64 = sdot_is_g64(src0);
            const bool own = T * nb <= 256;
            uint8_t * rec = own ? rec_scratch((size_t) T * nb * 64) : (uint8_t *) GGML_PAD((uintptr_t) params->wdata, 256);
            auto tok_src = [&](int64_t t) {
                const int64_t i13 = t / (ne11 * ne12), i12 = (t / ne11) % ne12, i11 = t % ne11;
                return (const float *) ((const char *) src1->data + i11 * src1->nb[1] + i12 * src1->nb[2] + i13 * src1->nb[3]);
            };
            int64_t a, b; thread_range(0, W, ith, nth, a, b);
            if (own) {
                uint32_t done = 0;   // tokens this thread has quantized (T <= 16)
                for (int64_t i = a; i < b; i++) {
                    const int64_t c = i % C, t0 = T * c / C, t1 = T * (c + 1) / C;
                    for (int64_t t = t0; t < t1; t++) if (!((done >> t) & 1)) {
                        const float * xt = tok_src(t);
                        quant_range(g64, xt, rec + (size_t) t * nb * 64, 0, nb);
                        done |= 1u << t;
                    }
                }
            } else {
                const int64_t items = T * nb, q0 = items * ith / nth, q1 = items * (ith + 1) / nth;
                for (int64_t q = q0; q < q1; q++) quant_rec_m(g64, tok_src(q / nb) + (q % nb) * 32, rec + (size_t) q * 64, q % nb);
                ggml_barrier(params->threadpool);
            }
            const uint8_t * wq = (const uint8_t *) src0->data;
            const bool q8 = sdot_is_q8(src0);
            const uint16_t * ws = (const uint16_t *) (wq + (size_t) sdot_wtiles(src0) * nb * (q8 ? 512 : 256));
            const int tail = (int) (M & 15);
            for (int64_t i = a; i < b; i++) {
                const int64_t rt = i / C, c = i % C, t0 = T * c / C, t1 = T * (c + 1) / C;
                const int vlast = (tail && rt == N - 1) ? tail : 16;
                for (int64_t q = t0; q < t1; q += 4) {
                    tok_quad Q; Q.n = (int) std::min<int64_t>(4, t1 - q); Q.xbs = 64;
                    for (int j = 0; j < Q.n; j++) { Q.xb[j] = rec + (size_t) (q + j) * nb * 64; Q.yo[j] = (float *) ((char *) op->data + (size_t) (q + j) * op->nb[1]); }
                    if (q8)       kb_call<SDOT_PFD, 1, false>(1, Q, wq, ws, (int) rt, (int) nb, vlast);
                    else if (g64) kb_call<SDOT_PFD, 2, false>(1, Q, wq, ws, (int) rt, (int) nb, vlast);
                    else          kb_call<SDOT_PFD, 0, false>(1, Q, wq, ws, (int) rt, (int) nb, vlast);
                }
            }
            return;
        }

        if (pk_on() && !sdot_is_q8(src0) && T >= pk_mint() && nth <= 64) { mul_mat_pk(params, op); return; }

        // 1. quantize activations (private copy per thread for decode, shared + barrier otherwise)
        const int64_t items = T * nb, i0 = priv ? 0 : items * ith / nth, i1 = priv ? items : items * (ith + 1) / nth;
        const bool g64 = sdot_is_g64(src0);
        for (int64_t t = i0 / nb; t * nb < i1 && !have_xr; t++) {   // divisions once per token, not per 32-float block
            const int64_t i13 = t / (ne11 * ne12), i12 = (t / ne11) % ne12, i11 = t % ne11;
            const float * xt = (const float *) ((const char *) src1->data + i11 * src1->nb[1] + i12 * src1->nb[2] + i13 * src1->nb[3]);
            const int64_t bl = std::max<int64_t>(0, i0 - t * nb), bh = std::min<int64_t>(nb, i1 - t * nb);
            const size_t base = rec_off(t, 0, T, nb), bstride = (t < (T / 8) * 8) ? 8 * 64 : 64;
            for (int64_t b = bl; b < bh; b++) quant_rec_m(g64, xt + b * 32, xr + base + (size_t) b * bstride, b);
        }
        if (!priv) ggml_barrier(params->threadpool);

        // 2. matmul over this thread's tiles
        // Few tiles (prefill of the 260-row hc matmul: 17 tiles, the last one 4 rows): four CMG groups of 4/4/4/5 tiles leave the
        // 5-tile group 25% behind; one group over all threads splits 17 x 64 token blocks within 6% of even. Pick it when it is
        // >= 15% cheaper in (tile, token block) items per thread. GGML_SDOT_G1=0: always the CMG groups.
        const int T8 = (int) (T / 8);
        int G = sdot_groups(nth);
        {
            static const bool g1_on = !(getenv("GGML_SDOT_G1") && atoi(getenv("GGML_SDOT_G1")) == 0);
            auto units = [](int64_t nq, int64_t t8, int gs) {
                const int s = pick_split(nq, t8, gs); const int64_t tg = gs / s;
                return ((nq + tg - 1) / tg) * (t8 ? (t8 + s - 1) / s : 1);
            };
            if (g1_on && G > 1 && T8 >= 8) {
                int64_t c4 = 0;
                for (int gg = 0; gg < G; gg++) { int64_t l, h; group_range(N, G, gg, l, h); c4 = std::max(c4, units(h - l, T8, nth / G)); }
                if (units(N, T8, nth) * 100 < c4 * 85) G = 1;
            }
        }
        const int gsz = nth / G, g = ith / gsz, w = ith % gsz;
        int64_t glo, ghi, a, b;
        group_range(N, G, g, glo, ghi);
        const int sp = pick_split(ghi - glo, T8, gsz);
        const int ti = w % sp, gi = w / sp, tg = gsz / sp;
        thread_range(glo, ghi, gi, tg, a, b);
        const int b0 = (int) ((int64_t) T8 * ti / sp), b1 = (int) ((int64_t) T8 * (ti + 1) / sp);
        const bool do_rem = ti == sp - 1;
        const uint8_t * wq = (const uint8_t *) src0->data;
        const bool q8 = sdot_is_q8(src0);
        const uint16_t * ws = (const uint16_t *) (wq + (size_t) sdot_wtiles(src0) * nb * (q8 ? 512 : 256));
        float * y = (float *) op->data;
        static const bool pf = !(getenv("GGML_SDOT_PF") && atoi(getenv("GGML_SDOT_PF")) == 0);
        if (q8) {
            if (pf && T < 8 && (size_t) N * nb * 512 > ((size_t) 8 << 20))
                run_tiles_r<false, SDOT_PFD, 1>(wq, ws, (int) a, (int) b, xr, y, nullptr, (int) M, (int) nb, (int) T, b0, b1, do_rem);
            else
                run_tiles_r<false, 0, 1>(wq, ws, (int) a, (int) b, xr, y, nullptr, (int) M, (int) nb, (int) T, b0, b1, do_rem);
        } else if (g64) {
            if (pf && T < 8 && (size_t) N * nb * 256 > ((size_t) 8 << 20))
                run_tiles_r<false, SDOT_PFD, 2>(wq, ws, (int) a, (int) b, xr, y, nullptr, (int) M, (int) nb, (int) T, b0, b1, do_rem);
            else
                run_tiles_r<false, 0, 2>(wq, ws, (int) a, (int) b, xr, y, nullptr, (int) M, (int) nb, (int) T, b0, b1, do_rem);
        } else if (pf && T < 8 && (size_t) N * nb * 256 > ((size_t) 8 << 20))
            run_tiles_r<false, SDOT_PFD>(wq, ws, (int) a, (int) b, xr, y, nullptr, (int) M, (int) nb, (int) T, b0, b1, do_rem);
        else
            run_tiles_r<false, 0>(wq, ws, (int) a, (int) b, xr, y, nullptr, (int) M, (int) nb, (int) T, b0, b1, do_rem);
    }

    // dense prefill on kern_p: records in balanced token groups (one barrier), then (tile pair, token group) blocks. Each CMG owns
    // a quarter of the tiles (where sdot_numa_place put them); its threads split them 2-D (tile pairs x token groups, pick_split).
    // (pkprof: see GGML_PK_PROF in mul_mat_pk)
    // the pre-unpacked copy of a dense q4 tensor (GGML_SDOT_PK_U8), built on its first prefill call by all threads together
    static const uint8_t * pk_u8_get(struct ggml_compute_params * params, const ggml_tensor * src0, int64_t N, int64_t nb) {
        const void * key = src0->data;
        const size_t bytes = (size_t) N * nb * 256;
        const uint64_t h = pk_u8_hash((const uint8_t *) key, bytes);
        { const uint8_t * b = nullptr; if (pk_u8_find(key, bytes, h, &b)) return b; }
        const int ith = params->ith, nth = params->nth;
        ggml_barrier(params->threadpool);   // every thread has looked up before the new entry can appear
        if (ith == 0) {
            void * p = nullptr;
            // the reserve is what must stay available after the copy; with the model resident a node has ~6 GB (dsUC-dsUF)
            static const int64_t reserve = (int64_t) (getenv("GGML_SDOT_PK_U8_RESERVE_MB") ? atoll(getenv("GGML_SDOT_PK_U8_RESERVE_MB")) : 2048) << 20;
            static std::atomic<bool> reg{false};
            if (!reg.exchange(true) && getenv("GGML_SDOT_PK_U8_SUMMARY") && atoi(getenv("GGML_SDOT_PK_U8_SUMMARY"))) atexit(pk_u8_summary);
            const int64_t need = (int64_t) N * nb * 512, avail = pk_u8_mem_available();
            if (g_pk_u8_n.load() >= (int) (sizeof(g_pk_u8) / sizeof(g_pk_u8[0])) || (avail >= 0 && avail < need + reserve)) {
                g_pk_u8_skipped++;
            } else if (posix_memalign(&p, 65536, (size_t) need) != 0) {
                p = nullptr;
            }
            g_pk_u8_new.store((uint8_t *) p);
        }
        ggml_barrier(params->threadpool);
        uint8_t * p = g_pk_u8_new.load();
        if (!p) {
            if (ith == 0) pk_u8_publish(key, bytes, h, nullptr);   // remembered: this tensor stays packed
            return nullptr;
        }
        const uint8_t * wq = (const uint8_t *) src0->data;
        const int G = sdot_groups(nth), gsz = nth / G, g = ith / gsz, w = ith % gsz;
        int64_t lo, hi; group_range(N, G, g, lo, hi);
        const int64_t a = lo * nb + (hi - lo) * nb * w / gsz, b = lo * nb + (hi - lo) * nb * (w + 1) / gsz;
        for (int64_t i = a; i < b; i++) pk_u8_block(wq + (size_t) i * 256, p + (size_t) i * 512);
        ggml_barrier(params->threadpool);
        if (ith == 0) {
            static const bool lock = !(getenv("GGML_SDOT_PK_U8_LOCK") && atoi(getenv("GGML_SDOT_PK_U8_LOCK")) == 0);
            const size_t sz = (size_t) N * nb * 512;
            g_pk_u8_bytes += (int64_t) sz;
            if (lock && mlock(p, sz) == 0) g_pk_u8_locked += (int64_t) sz;
            const int i = g_pk_u8_n.load();
            pk_u8_publish(key, bytes, h, p);
            static const bool dbg = getenv("GGML_SDOT_PK_U8_DEBUG") != nullptr;
            if (dbg) fprintf(stderr, "pk_u8: %s %lld x %lld -> %.1f MB (total %d tensors)\n", src0->name, (long long) src0->ne[0], (long long) src0->ne[1], N * nb * 512 / 1e6, i + 1);
        }
        return p;
    }

  public:   // also called by the fused prefill gate + up + SwiGLU node
    // up / glu: op is the gate; every (tile block, token group) runs the gate tiles, then the up tiles on the same records into a
    // per-thread scratch, then SwiGLU into glu's rows
    static void mul_mat_pk(struct ggml_compute_params * params, struct ggml_tensor * op, const ggml_tensor * up = nullptr, ggml_tensor * glu = nullptr) {
        const ggml_tensor * src0 = op->src[0]; const ggml_tensor * src1 = op->src[1];
        const ggml_tensor * dsto = glu ? glu : op;
        const float glim = glu_lim(glu);
        const int64_t K = src0->ne[0], M = src0->ne[1], nb = K / 32, N = (M + 15) / 16;
        const int64_t ne11 = src1->ne[1], ne12 = src1->ne[2];
        const int64_t T = ne11 * ne12 * src1->ne[3];
        const int ith = params->ith, nth = params->nth;
        const bool g64 = sdot_is_g64(src0);
        const uint8_t * wq8 = (pk_u8_on() && (g64 || src0->type == GGML_TYPE_Q4_0)) ? pk_u8_get(params, src0, N, nb) : nullptr;
        const uint8_t * wq8u = (up && wq8) ? pk_u8_get(params, up->src[0], N, nb) : nullptr;
        const bool g256 = g64 && !wq8 && !wq8u && pk_same256(src0) && (!up || pk_same256(up->src[0]));   // one float step per 256 weights
        const int tg = pk_tg();
        GGML_ASSERT(!up || (tg <= 12 && (M & 15) == 0));
        const int64_t ng = pk_ng(T, tg);
        uint8_t * xr = (uint8_t *) GGML_PAD((uintptr_t) params->wdata, 256);
        auto tok_src = [&](int64_t t) {
            const int64_t i13 = t / (ne11 * ne12), i12 = (t / ne11) % ne12, i11 = t % ne11;
            return (const float *) ((const char *) src1->data + i11 * src1->nb[1] + i12 * src1->nb[2] + i13 * src1->nb[3]);
        };
        // GGML_PK_PROF=1: per (K, M) shape, thread 0's quantize and barrier time and every thread's compute time, printed at exit
        pkprof::slot * prs = pkprof::on() ? pkprof::get(K, M, up != nullptr ? 1 : 0) : nullptr;
        const uint64_t pt0 = prs ? pkprof::tick() : 0;
        // 1. quantize: T x nb blocks split evenly over the threads, token by token (q4_g64: whole 64-blocks where the range allows)
        {
            const int64_t items = T * nb, al = g256 ? ~(int64_t) 7 : ~(int64_t) 0, i0 = (items * ith / nth) & al, i1 = (items * (ith + 1) / nth) & al;
            for (int64_t t = i0 / nb; t * nb < i1; t++) {
                const float * xt = tok_src(t);
                const int64_t bl = std::max<int64_t>(0, i0 - t * nb), bh = std::min<int64_t>(nb, i1 - t * nb);
                const int64_t k = ((t + 1) * ng + T - 1) / T - 1, s0 = pk_s(T, ng, k), w = pk_s(T, ng, k + 1) - s0;
                uint8_t * base = xr + (size_t) (s0 * nb + (t - s0)) * 64;
                const size_t bst = (size_t) w * 64;
                int64_t b = bl;
                if (g256) for (; b < bh; b += 8) quant_rec_g256(xt + b * 32, base + b * bst, bst);
                if (g64 && (b & 1)) { quant_rec_g(xt + b * 32, base + b * bst, b); b++; }
                if (g64) for (; b + 1 < bh; b += 2) quant_rec_g2(xt + b * 32, base + b * bst, base + (b + 1) * bst);
                for (; b < bh; b++) quant_rec_m(g64, xt + b * 32, base + b * bst, b);
            }
        }
        const uint64_t pt1 = prs ? pkprof::tick() : 0;
        ggml_barrier(params->threadpool);
        const uint64_t pt2 = prs ? pkprof::tick() : 0;
        struct pk_done { pkprof::slot * s; uint64_t t2; int ith, nth; uint64_t q, b; ~pk_done() { if (s) pkprof::add(s, ith, nth, q, b, pkprof::tick() - t2); } }
            pkd { prs, pt2, ith, nth, pt1 - pt0, pt2 - pt1 };

        // 2. CMG groups over the tiles (one group over all threads when that is >= 15% cheaper in work items per thread, as the old
        // path: few-tile matmuls such as K8192 M260), then pick_split within the group over tile pairs x token groups
        int G = sdot_groups(nth);
        auto units = [](int64_t npair, int64_t ngr, int gs) {
            const int sp = pick_split(npair, ngr, gs); const int64_t tgs = gs / sp;
            return ((npair + tgs - 1) / tgs) * ((ngr + sp - 1) / sp);
        };
        if (G > 1) {
            int64_t c4 = 0;
            const int R = pk_rt();
            for (int gg = 0; gg < G; gg++) { int64_t l, h; group_range(N, G, gg, l, h); c4 = std::max(c4, units((h - l + R - 1) / R, ng, nth / G)); }
            if (units((N + R - 1) / R, ng, nth) * 100 < c4 * 85) G = 1;
        }
        const int gsz = nth / G, g = ith / gsz, w = ith % gsz;
        int64_t glo, ghi; group_range(N, G, g, glo, ghi);
        const int RT = pk_rt();
        const int64_t npair = (ghi - glo + RT - 1) / RT;   // tile blocks of RT tiles
        if (npair <= 0) return;
        const int sp = pick_split(npair, ng, gsz);
        const int ti = w % sp, gi = w / sp, tgs = gsz / sp;
        int64_t pa, pb; thread_range(0, npair, gi, tgs, pa, pb);
        const int64_t k0 = ng * ti / sp, k1 = ng * (ti + 1) / sp;
        const uint16_t * ws = (const uint16_t *) ((const uint8_t *) src0->data + (size_t) sdot_wtiles(src0) * nb * 256);
        const uint8_t * wq = wq8 ? wq8 : (const uint8_t *) src0->data;
        const int md = (g64 ? 2 : 0) + (wq8 ? 1 : 0), pf = pk_pf_t(T) & (g256 && !pk_pf_set() ? ~1 : ~0), tail = (int) (M & 15);   // g256: the record prefetch costs 11% (q174)
        // up (fused): its own weights, packed or pre-unpacked (md may differ from the gate's if only one copy was built)
        const uint16_t * wsu = up ? (const uint16_t *) ((const uint8_t *) up->src[0]->data + (size_t) N * nb * 256) : nullptr;
        const uint8_t * wqu = up ? (wq8u ? wq8u : (const uint8_t *) up->src[0]->data) : nullptr;
        const int mdu = (g64 ? 2 : 0) + (wq8u ? 1 : 0);
        int kc = pk_kc(); if (kc <= 0 || kc >= nb || pk_ord(nb) == 2) kc = (int) nb; if (g64) kc = (kc + 1) & ~1;
        if (g256) kc = (kc + 7) & ~7;
        auto kp = [&](int m, int r, int tk) { return g256 && r == 2 ? (kp_fn) g_kpa_q256[tk - 1] : kp_get_md(m, r, tk); };
        const bool opf = pk_opf(), head = pk_head() && T <= 24 && !wq8 && !wq8u;
        float * outs[12];
        // fused and cut along K: the up results of this thread's tokens wait here (32 floats each) until the last chunk
        static thread_local std::vector<float> upw;
        if (up && kc < nb) { const size_t need = (size_t) (pk_s(T, ng, k1) - pk_s(T, ng, k0)) * 32 + 64; if (upw.size() < need) upw.resize(need); }
        float * const ub = up && kc < nb ? (float *) GGML_PAD((uintptr_t) upw.data(), 256) : nullptr;
        const int64_t us0 = pk_s(T, ng, k0);
        auto blk = [&](int64_t p, int64_t k, int c0, int c1) {
            const int rt = (int) (glo + RT * p), rc = (int) std::min<int64_t>(RT, ghi - rt);
            const int vlast = (tail && rt + rc == N) ? tail : 16;
            const int64_t s0 = pk_s(T, ng, k), wk = pk_s(T, ng, k + 1) - s0;
            for (int i = 0; i < wk; i++) outs[i] = (float *) ((char *) dsto->data + (size_t) (s0 + i) * dsto->nb[1]);
            if (opf && c0 == 0 && rt + RT < ghi) pk_prefetch_out(outs, (int) wk, (size_t) (rt + RT) * 16);
            const bool more = head && c0 == 0 && p + 1 < pb;
            if (head && c0 == 0 && up) pk_ask_head(wqu, rt, rc, nb); else if (more) pk_ask_head(wq, rt + RT, (int) std::min<int64_t>(RT, ghi - rt - RT), nb);
            kp(md, rc, (int) wk)(wq, ws, rt, xr + (size_t) s0 * nb * 64, outs, c0, c1, (int) nb, vlast, c0 > 0, pf);
            if (up) {
                alignas(256) static thread_local float usl[12 * 32];
                float * const us = ub ? ub + (s0 - us0) * 32 : usl;
                float * uo[12]; for (int j = 0; j < (int) wk; j++) uo[j] = us + 32 * j - (ptrdiff_t) rt * 16;
                if (more) pk_ask_head(wq, rt + RT, (int) std::min<int64_t>(RT, ghi - rt - RT), nb);
                kp(mdu, rc, (int) wk)(wqu, wsu, rt, xr + (size_t) s0 * nb * 64, uo, c0, c1, (int) nb, 16, c0 > 0, pf);
                if (c1 < nb) return;
                const svbool_t p32 = svptrue_b32();
                for (int j = 0; j < (int) wk; j++)
                    for (int r = 0; r < rc; r++) {
                        float * gp = outs[j] + (size_t) (rt + r) * 16;
                        svst1_f32(p32, gp, swiglu_v(svld1_f32(p32, gp), svld1_f32(p32, us + 32 * j + 16 * r), glim));
                    }
            }
        };
        if (pk_ord(nb) == 2) {
            for (int64_t k = k0; k < k1; k++) for (int64_t p = pa; p < pb; p++) blk(p, k, 0, (int) nb);
        } else {
            for (int64_t p = pa; p < pb; p++)
                for (int c0 = 0; c0 < nb; c0 += kc)
                    for (int64_t k = k0; k < k1; k++) blk(p, k, c0, (int) std::min<int64_t>(nb, c0 + kc));
        }
    }

    // few-token MoE (decode: 1 token, speculative verification: up to 8): no routing tables, no shared records, no barrier.
    // Every (token, slot) pair is processed by the threads of every CMG over that CMG's quarter of the tiles; a thread
    // quantizes only the source rows it actually needs. Weights of an expert shared by several pairs are streamed per pair
    // (consecutive items of a thread are tiles of one pair, so a shared expert is often still in L2).
    static void mul_mat_id_priv(struct ggml_compute_params * params, struct ggml_tensor * op) {
        const ggml_tensor * src0 = op->src[0]; const ggml_tensor * src1 = op->src[1]; const ggml_tensor * ids = op->src[2];
        const int64_t K = src0->ne[0], M = src0->ne[1], n_exp = src0->ne[2], nb = K / 32, N = (M + 15) / 16;
        const int64_t n_used = ids->ne[0], n_tok = ids->ne[1], ne11 = src1->ne[1], P = n_used * n_tok;
        const int ith = params->ith, nth = params->nth;
        uint8_t * rec = rec_scratch(priv_stride(op));
        const bool g64 = sdot_is_g64(src0), fp4 = sdot_is_fp4(src0), nl = sdot_is_nl(src0), nv = src0->type == GGML_TYPE_NVFP4, q8 = sdot_is_q8(src0); const int64_t wbk = q8 ? 512 : 256;
        int32_t eid[64];
        for (int64_t tk = 0; tk < n_tok; tk++)
            for (int64_t s = 0; s < n_used; s++) {
                const int32_t e = *(const int32_t *) ((const char *) ids->data + tk * ids->nb[1] + s * ids->nb[0]);
                GGML_ASSERT(e >= 0 && e < n_exp);
                eid[tk * n_used + s] = e;
            }
        const int G = sdot_groups(nth), gsz = nth / G, g = ith / gsz, w = ith % gsz;
        int64_t glo, ghi; group_range(N, G, g, glo, ghi);
        const int64_t qn = ghi - glo, W = P * qn;
        if (qn == 0) return;
        static const bool moepf_g = !(getenv("GGML_SDOT_MOEPF") && atoi(getenv("GGML_SDOT_MOEPF")) == 0);
        if (n_tok >= 2 && km_on()) {
            // several tokens (speculative verification): group the (token, slot) pairs by expert, so an expert picked by k tokens
            // is streamed once and applied to all k with the blocked kernel (2 tiles x up to 4 tokens per register block)
            int32_t ue[64], ucnt[64], up[64][8]; int nue = 0; bool ok = true;
            for (int64_t p = 0; p < P && ok; p++) {
                int k = 0; while (k < nue && ue[k] != eid[p]) k++;
                if (k == nue) { ue[nue] = eid[p]; ucnt[nue] = 0; nue++; }
                if (ucnt[k] >= 8) ok = false; else up[k][ucnt[k]++] = (int32_t) p;
            }
            if (ok) {
                const int64_t W2 = (int64_t) nue * qn;
                int64_t a2, b2; thread_range(0, W2, w, gsz, a2, b2);
                uint64_t done2 = 0;
                for (int64_t i = a2; i < b2;) {
                    const int64_t k = i / qn, t0 = glo + i % qn, run = std::min<int64_t>(std::min<int64_t>(qn - i % qn, b2 - i), sdot_seg_end(src0, t0) - t0);
                    tok_quad Q[2]; int nq = 0;
                    for (int j = 0; j < ucnt[k]; j++) {
                        const int64_t p = up[k][j], tk = p / n_used, s = p % n_used, r = tk * ne11 + s % ne11;
                        if (!((done2 >> r) & 1)) {
                            const float * x = (const float *) ((const char *) src1->data + (s % ne11) * src1->nb[1] + tk * src1->nb[2]);
                            quant_range(g64, x, rec + (size_t) r * nb * 64, 0, nb);
                            done2 |= 1ull << r;
                        }
                        if (j % 4 == 0) { Q[nq].n = 0; Q[nq].xbs = 64; nq++; }
                        tok_quad & q = Q[nq - 1];
                        q.xb[q.n] = rec + (size_t) r * nb * 64;
                        q.yo[q.n] = (float *) ((char *) op->data + s * op->nb[1] + tk * op->nb[2]);
                        q.n++;
                    }
                    const sdot_etile et = sdot_etile_of(src0, ue[k], t0); const uint8_t * wq = et.wq; const uint16_t * ws = et.ws;
                    if (nv)           blk_run<SDOT_PFD, 7>(wq, ws, (int) t0, (int) (t0 + run), Q, nq, (int) nb, 0, 0);
                    else if (nl)      blk_run<SDOT_PFD, 5>(wq, ws, (int) t0, (int) (t0 + run), Q, nq, (int) nb, 0, 0);
                    else if (q8)      blk_run<SDOT_PFD, 1>(wq, ws, (int) t0, (int) (t0 + run), Q, nq, (int) nb, 0, 0);
                    else if (fp4)     { if (moepf_g) blk_run<SDOT_PFD, 4>(wq, ws, (int) t0, (int) (t0 + run), Q, nq, (int) nb, 0, 0);
                                        else         blk_run<0, 4>(wq, ws, (int) t0, (int) (t0 + run), Q, nq, (int) nb, 0, 0); }
                    else if (g64)     { if (moepf_g) blk_run<SDOT_PFD, 2>(wq, ws, (int) t0, (int) (t0 + run), Q, nq, (int) nb, 0, 0);
                                        else         blk_run<0, 2>(wq, ws, (int) t0, (int) (t0 + run), Q, nq, (int) nb, 0, 0); }
                    else if (moepf_g) blk_run<SDOT_PFD, 0>(wq, ws, (int) t0, (int) (t0 + run), Q, nq, (int) nb, 0, 0);
                    else              blk_run<0, 0>(wq, ws, (int) t0, (int) (t0 + run), Q, nq, (int) nb, 0, 0);
                    i += run;
                }
                return;
            }
        }
        int64_t a, b; thread_range(0, W, w, gsz, a, b);
        uint64_t done = 0;
        static const bool moepf = !(getenv("GGML_SDOT_MOEPF") && atoi(getenv("GGML_SDOT_MOEPF")) == 0);
        // cold start of a stream: pull the first blocks of the first (up to 4) tiles of the item at (p, t0) into L2
        auto pf_item = [&](int64_t p, int64_t t0, int64_t run) {
            const int32_t e = eid[p];
            const sdot_etile et = sdot_etile_of(src0, e, t0); const uint8_t * wq = et.wq; const uint16_t * ws = et.ws;
            const int64_t nbk = std::min<int64_t>(nb, SDOT_PFD);
            for (int64_t r = 0; r < std::min<int64_t>(run, 4); r++) {
                const uint8_t * t = wq + (size_t) (t0 + r) * nb * wbk; const uint16_t * st = ws + (size_t) (t0 + r) * nb * 16;
                for (int64_t j = 0; j < nbk; j++) PF2(t + 256 * j);
                for (int64_t j = 0; j < nbk; j += 8) PF2(st + 16 * j);
            }
        };
        if (moepf && a < b) { const int64_t p = a / qn; pf_item(p, glo + a % qn, std::min<int64_t>(qn - a % qn, b - a)); }
        for (int64_t i = a; i < b;) {
            const int64_t p = i / qn, t0 = glo + i % qn, run = std::min<int64_t>(std::min<int64_t>(qn - i % qn, b - i), sdot_seg_end(src0, t0) - t0);
            const int64_t tk = p / n_used, s = p % n_used;
            if (moepf && i + run < b) { const int64_t i2 = i + run; pf_item(i2 / qn, glo + i2 % qn, std::min<int64_t>(qn - i2 % qn, b - i2)); }
            const int64_t r = tk * ne11 + s % ne11;   // activation row slot in this thread's private records
            if (!((done >> r) & 1)) {
                const float * x = (const float *) ((const char *) src1->data + (s % ne11) * src1->nb[1] + tk * src1->nb[2]);
                quant_range(g64, x, rec + (size_t) r * nb * 64, 0, nb);
                done |= 1ull << r;
            }
            const sdot_etile et = sdot_etile_of(src0, eid[p], t0); const uint8_t * wq = et.wq; const uint16_t * ws = et.ws;
            float * row = (float *) ((char *) op->data + s * op->nb[1] + tk * op->nb[2]);
            float * const yp1[1] = { row };
            if (nv)         run_tiles<true, SDOT_PFD, 7>(wq, ws, (int) t0, (int) (t0 + run), rec + (size_t) r * nb * 64, nullptr, yp1, 0, (int) nb, 1);
            else if (nl)    run_tiles<true, SDOT_PFD, 5>(wq, ws, (int) t0, (int) (t0 + run), rec + (size_t) r * nb * 64, nullptr, yp1, 0, (int) nb, 1);
            else if (q8)    run_tiles<true, SDOT_PFD, 1>(wq, ws, (int) t0, (int) (t0 + run), rec + (size_t) r * nb * 64, nullptr, yp1, 0, (int) nb, 1);
            else if (fp4)   { if (moepf) run_tiles<true, SDOT_PFD, 4>(wq, ws, (int) t0, (int) (t0 + run), rec + (size_t) r * nb * 64, nullptr, yp1, 0, (int) nb, 1);
                              else       run_tiles<true, 0, 4>(wq, ws, (int) t0, (int) (t0 + run), rec + (size_t) r * nb * 64, nullptr, yp1, 0, (int) nb, 1); }
            else if (g64)   { if (moepf) run_tiles<true, SDOT_PFD, 2>(wq, ws, (int) t0, (int) (t0 + run), rec + (size_t) r * nb * 64, nullptr, yp1, 0, (int) nb, 1);
                              else       run_tiles<true, 0, 2>(wq, ws, (int) t0, (int) (t0 + run), rec + (size_t) r * nb * 64, nullptr, yp1, 0, (int) nb, 1); }
            else if (moepf) run_tiles<true, SDOT_PFD>(wq, ws, (int) t0, (int) (t0 + run), rec + (size_t) r * nb * 64, nullptr, yp1, 0, (int) nb, 1);
            else            run_tiles<true, 0>(wq, ws, (int) t0, (int) (t0 + run), rec + (size_t) r * nb * 64, nullptr, yp1, 0, (int) nb, 1);
            i += run;
        }
    }

  public:   // the fused gate + up + SwiGLU node calls mul_mat_id directly
    // up / glu (prefill gate + up + SwiGLU in one node, GGML_FUSE_GLU_PP): op is the gate; route and quantize once, every
    // (expert, tile pair) item runs the gate and the up tiles of its token groups and writes SwiGLU into glu's rows.
    static void mul_mat_id(struct ggml_compute_params * params, struct ggml_tensor * op, const ggml_tensor * up = nullptr, ggml_tensor * glu = nullptr) {
        const ggml_tensor * src0 = op->src[0]; const ggml_tensor * src1 = op->src[1]; const ggml_tensor * ids = op->src[2];
        const ggml_tensor * dsto = glu ? glu : op;   // output rows (gate's own output is not written when fused)
        const float glim = glu_lim(glu);
        const int64_t K = src0->ne[0], M = src0->ne[1], n_exp = src0->ne[2], nb = K / 32, N = (M + 15) / 16;
        const int64_t wbk = sdot_is_q8(src0) ? 512 : 256;
        const int64_t n_used = ids->ne[0], n_tok = ids->ne[1], P = n_used * n_tok, ne11 = src1->ne[1];
        const int ith = params->ith, nth = params->nth;
        GGML_ASSERT(src1->type == GGML_TYPE_F32 && src1->nb[0] == 4 && ids->type == GGML_TYPE_I32 && src1->ne[3] == 1);
        GGML_ASSERT(op->type == GGML_TYPE_F32 && op->nb[0] == 4);
        if (!glu && moe_priv(op)) { mul_mat_id_priv(params, op); return; }
        const moe_layout L = make_layout(op);
        const bool g64 = sdot_is_g64(src0);
        const int tgp = pk_moe_on() ? (sdot_is_nl(src0) ? std::min(pk_tg(), nl_tg()) : pk_tg()) : 0;   // kern_p: records in balanced token groups of <= tgp per expert
        GGML_ASSERT(!glu || (tgp > 0 && tgp <= 12 && ne11 == 1 && nth <= 64));
        const bool mst = moestat::on(); uint64_t ts[6] = {0, 0, 0, 0, 0, 0};
        const int mkd = ne11 == 1 ? 0 : 1;   // moestat kind: shared activation (gate / up) or per-slot (down)
        if (mst) ts[0] = moestat::now();
        char * base = (char *) GGML_PAD((uintptr_t) params->wdata, 64);
        int32_t * cnt = (int32_t *) (base + L.cnt), * start = (int32_t *) (base + L.start), * nact = (int32_t *) (base + L.nact);
        int32_t * act = (int32_t *) (base + L.act);
        pair_t * rows = (pair_t *) (base + L.rows); float ** yptr = (float **) (base + L.yptr);
        uint8_t * rec = (uint8_t *) (base + L.rec);

        // GGML_SDOT_MOE_V2=1 (default): route and quantize in parallel, each thread over its own tokens. moeS (FX700, pp512): the
        // route ran on thread 0 alone while 47 threads waited (157 us per call), and quantize re-quantized each token's activation
        // once per selected expert (8x for gate / up, whose activation is shared): 353 us per call. Same pairs, same order, same
        // records: results are bit-identical. 0 = previous code.
        static const bool v2 = !(getenv("GGML_SDOT_MOE_V2") && atoi(getenv("GGML_SDOT_MOE_V2")) == 0);
        if ((v2 || glu) && nth <= 64) {
            int32_t * cntT = (int32_t *) (base + L.cntT), * pos = (int32_t *) (base + L.pos);
            const int64_t tk0 = n_tok * ith / nth, tk1 = n_tok * (ith + 1) / nth;
            auto eid_of = [&](int64_t tk, int64_t s) { return *(const int32_t *) ((const char *) ids->data + tk * ids->nb[1] + s * ids->nb[0]); };
            // 1a. per-thread expert counts over own tokens
            int32_t * my = cntT + (size_t) ith * n_exp;
            memset(my, 0, n_exp * 4);
            for (int64_t tk = tk0; tk < tk1; tk++)
                for (int64_t s = 0; s < n_used; s++) { const int32_t e = eid_of(tk, s); GGML_ASSERT(e >= 0 && e < n_exp); my[e]++; }
            if (mst) ts[1] = moestat::now();
            ggml_barrier(params->threadpool);
            // 1b. thread 0: totals, expert starts, active list; then each thread's first slot per expert (in cntT, in place)
            if (ith == 0) {
                int32_t acc = 0, na = 0;
                for (int64_t e = 0; e < n_exp; e++) {
                    int32_t c = 0;
                    for (int t = 0; t < nth; t++) { int32_t & v = cntT[(size_t) t * n_exp + e]; const int32_t n = v; v = c; c += n; }
                    cnt[e] = c; start[e] = acc; acc += c; if (c) act[na++] = (int32_t) e;
                }
                *nact = na;
                if (mst) moestat::count(cnt, act, na, tgp, mkd, nb * 32);
            }
            ggml_barrier(params->threadpool);
            if (mst) ts[2] = moestat::now();
            // 1c. own tokens' pairs: tokens of earlier threads come first within each expert, as in the serial counting sort
            for (int64_t tk = tk0; tk < tk1; tk++)
                for (int64_t s = 0; s < n_used; s++) {
                    const int32_t e = eid_of(tk, s), j = my[e]++, q = start[e] + j;
                    rows[q] = { (int32_t) s, (int32_t) tk, e, j };
                    yptr[q] = (float *) ((char *) dsto->data + s * dsto->nb[1] + tk * dsto->nb[2]);
                    pos[tk * n_used + s] = q;
                }
            // 2. quantize own tokens: gate / up (one activation row per token) once per block, copied to every selected expert
            alignas(64) uint8_t tmp[128];
            alignas(256) static thread_local uint8_t qrow[16384];
            static const bool qord = !(getenv("GGML_SDOT_MOE_QORD") && atoi(getenv("GGML_SDOT_MOE_QORD")) == 0);   // dsTQ: 156 vs 174 us
            uint8_t * rb[64]; size_t rs[64];
            GGML_ASSERT(n_used <= 64);
            for (int64_t tk = tk0; tk < tk1; tk++) {
                for (int64_t s = 0; s < n_used; s++) {   // record base and block stride of each (token, slot) pair
                    const pair_t & p = rows[pos[tk * n_used + s]];
                    rb[s] = rec + (size_t) start[p.e] * nb * 64 + rec_base(p.j, cnt[p.e], nb, tgp, rs[s]);
                }
                if (ne11 == 1 && qord && nb * 64 <= (int64_t) sizeof(qrow)) {
                    // GGML_SDOT_MOE_QORD (default 1): the whole row into a local buffer first, then one strided copy stream per slot
                    // (the default interleaves the 8 destinations block by block). Same records, bit-identical.
                    const float * x = (const float *) ((const char *) src1->data + tk * src1->nb[2]);
                    if (g64) for (int64_t b = 0; b < nb; b += 2) quant_rec_g2(x + b * 32, qrow + b * 64, qrow + (b + 1) * 64);
                    else     for (int64_t b = 0; b < nb; b++) quant_rec(x + b * 32, qrow + b * 64);
                    for (int64_t s = 0; s < n_used; s++) {
                        uint8_t * d = rb[s]; const size_t st = rs[s];
                        if (st == 64) memcpy(d, qrow, (size_t) nb * 64);
                        else for (int64_t b = 0; b < nb; b++) memcpy(d + b * st, qrow + b * 64, 64);
                    }
                } else if (ne11 == 1) {
                    const float * x = (const float *) ((const char *) src1->data + tk * src1->nb[2]);
                    for (int64_t b = 0; b < nb; b += g64 ? 2 : 1) {
                        if (g64) quant_rec_g2(x + b * 32, tmp, tmp + 64); else quant_rec(x + b * 32, tmp);
                        for (int64_t s = 0; s < n_used; s++) {
                            memcpy(rb[s] + b * rs[s], tmp, 64);
                            if (g64) memcpy(rb[s] + (b + 1) * rs[s], tmp + 64, 64);
                        }
                    }
                } else {
                    for (int64_t s = 0; s < n_used; s++) {
                        const float * x = (const float *) ((const char *) src1->data + (s % ne11) * src1->nb[1] + tk * src1->nb[2]);
                        if (g64) for (int64_t b = 0; b < nb; b += 2) quant_rec_g2(x + b * 32, rb[s] + b * rs[s], rb[s] + (b + 1) * rs[s]);
                        else     for (int64_t b = 0; b < nb; b++) quant_rec(x + b * 32, rb[s] + b * rs[s]);
                    }
                }
            }
        } else {
            // 1. route (thread 0): counting sort of (slot, token) pairs by expert
            if (ith == 0) {
                memset(cnt, 0, n_exp * 4);
                for (int64_t tk = 0; tk < n_tok; tk++)
                    for (int64_t s = 0; s < n_used; s++) {
                        const int32_t e = *(const int32_t *) ((const char *) ids->data + tk * ids->nb[1] + s * ids->nb[0]);
                        GGML_ASSERT(e >= 0 && e < n_exp);
                        cnt[e]++;
                    }
                int32_t acc = 0, na = 0;
                for (int64_t e = 0; e < n_exp; e++) { start[e] = acc; acc += cnt[e]; if (cnt[e]) act[na++] = (int32_t) e; }
                *nact = na;
                if (mst) moestat::count(cnt, act, na, tgp, mkd, nb * 32);
                std::vector<int32_t> fill(n_exp, 0);
                for (int64_t tk = 0; tk < n_tok; tk++)
                    for (int64_t s = 0; s < n_used; s++) {
                        const int32_t e = *(const int32_t *) ((const char *) ids->data + tk * ids->nb[1] + s * ids->nb[0]);
                        const int32_t j = fill[e]++, q = start[e] + j;
                        rows[q] = { (int32_t) s, (int32_t) tk, e, j };
                        yptr[q] = (float *) ((char *) dsto->data + s * dsto->nb[1] + tk * dsto->nb[2]);
                    }
            }
            if (mst) ts[1] = moestat::now();
            ggml_barrier(params->threadpool);
            if (mst) ts[2] = moestat::now();

            // 2. quantize activations straight into per-expert interleaved record regions
            const int64_t items = P * nb, i0 = items * ith / nth, i1 = items * (ith + 1) / nth;
            for (int64_t i = i0; i < i1; i++) {
                const int64_t q = i / nb, b = i % nb;
                const pair_t & p = rows[q];
                const float * x = (const float *) ((const char *) src1->data + (p.slot % ne11) * src1->nb[1] + (int64_t) p.tok * src1->nb[2]) + b * 32;
                size_t st; const size_t bo = rec_base(p.j, cnt[p.e], nb, tgp, st);
                quant_rec_m(g64, x, rec + (size_t) start[p.e] * nb * 64 + bo + b * st, b);
            }
        }
        if (mst) ts[3] = moestat::now();
        if (ith == 0) for (int gq = 0; gq < 8; gq++) g_moe_next[gq].v.store(0, std::memory_order_relaxed);   // before the barrier: nobody is in step 3
        ggml_barrier(params->threadpool);
        if (mst) ts[4] = moestat::now();

        // 3. matmul: every thread handles its CMG's quarter of the tiles of every active expert
        const int G = sdot_groups(nth), gsz = nth / G, g = ith / gsz, w = ith % gsz;
        int64_t glo, ghi; group_range(N, G, g, glo, ghi);
        const int64_t qn = ghi - glo, W = (int64_t) *nact * qn;
        if (qn == 0 || W == 0) { if (mst) { ts[5] = moestat::now(); moestat::add(ith, nth, ts, mkd); } return; }
        if (tgp) {
            // kern_p: items (expert, tile pair) of this CMG's tiles, split by cost (token count + fixed per-pair cost); every item
            // runs the expert's balanced token groups (<= tgp tokens, 2 tiles x group per register block)
            const int RT = G != 4 && sdot_seg(src0) ? 1 : pk_rt();   // (a pair of tiles must not cross from one group's part to the next)
            const int64_t npair = (qn + RT - 1) / RT, W2 = (int64_t) *nact * npair, na = *nact;
            auto cost = [&](int64_t k) { return (int64_t) cnt[act[k]] + 2; };
            int64_t tot = 0;
            for (int64_t k = 0; k < na; k++) tot += cost(k) * npair;
            auto first_at = [&](int64_t x) -> int64_t {
                if (x >= tot) return W2;
                int64_t c = 0;
                for (int64_t k = 0; k < na; k++) {
                    const int64_t ck = cost(k), blk = ck * npair;
                    if (c + blk > x) return k * npair + (x - c + ck - 1) / ck;
                    c += blk;
                }
                return W2;
            };
            const int64_t a2 = first_at(tot * w / gsz), b2 = first_at(tot * (w + 1) / gsz);
            const int md = sdot_is_q8(src0) ? 6 : sdot_mode(src0), pf = pk_pf(true), tail = (int) (M & 15);
            const bool opf = pk_opf();
            auto item = [&](int64_t i, int64_t nxt = -1) {   // nxt: the item this thread takes next, if known
                const int64_t ai = i / npair, pp = i % npair;
                const int32_t e = act[ai];
                const int64_t c = cnt[e], ng = pk_ng(c, tgp);
                const int rt = (int) (glo + RT * pp), rc = (int) std::min<int64_t>(RT, ghi - rt);
                const int vlast = (tail && rt + rc == N) ? tail : 16;
                const sdot_etile et = sdot_etile_of(src0, e, rt); const uint8_t * wq = et.wq; const uint16_t * ws = et.ws;
                const uint8_t * re = rec + (size_t) start[e] * nb * 64;
                const uint64_t it0 = mst ? moestat::now() : 0;
                if (md == 7 && !up && nb <= NVP_NB && nvp_on()) {
                    const uint8_t * nq = nullptr; const uint16_t * ns = nullptr;
                    if (nxt >= 0 && nxt < W2 && RT == 2 && nvp_next_on()) { const int64_t r2 = glo + RT * (nxt % npair); const sdot_etile n2 = sdot_etile_of(src0, act[nxt / npair], r2); nq = n2.wq + (size_t) r2 * nb * 256; ns = n2.ws + (size_t) r2 * nb * 16; }
                    nvp_item(wq, ws, rt, rc, re, yptr + start[e], c, tgp, (int) nb, vlast, nq, ns);
                }
                else for (int64_t k = 0; k < ng; k++) {
                    const int64_t s0 = pk_s(c, ng, k), wk = pk_s(c, ng, k + 1) - s0;
                    float ** yo = yptr + start[e] + s0;
                    if (opf && rt + RT < ghi) pk_prefetch_out(yo, (int) wk, (size_t) (rt + RT) * 16);
                    kp_get_md(md, rc, (int) wk)(wq, ws, rt, re + (size_t) s0 * nb * 64, yo, 0, (int) nb, (int) nb, vlast, false, pf);
                    if (up) {
                        // up tiles into a per-thread scratch (row j at us + 32 j, addressed by the kernel at outs[j] + rt * 16),
                        // then SwiGLU in place over the gate values already in the output rows
                        alignas(256) static thread_local float us[12 * 32];
                        float * uo[12]; for (int j = 0; j < (int) wk; j++) uo[j] = us + 32 * j - (ptrdiff_t) rt * 16;
                        const sdot_etile eu = sdot_etile_of(up->src[0], e, rt); const uint8_t * wqu = eu.wq; const uint16_t * wsu = eu.ws;
                        kp_get_md(md, rc, (int) wk)(wqu, wsu, rt, re + (size_t) s0 * nb * 64, uo, 0, (int) nb, (int) nb, vlast, false, pf);
                        const svbool_t p32 = svptrue_b32();
                        for (int j = 0; j < (int) wk; j++)
                            for (int r = 0; r < rc; r++) {
                                float * gp = yo[j] + (size_t) (rt + r) * 16;
                                svst1_f32(p32, gp, swiglu_v(svld1_f32(p32, gp), svld1_f32(p32, us + 32 * j + 16 * r), glim));
                            }
                    }
                }
                if (mst) moestat::item(ith, mkd, c, (double) (moestat::now() - it0), (up ? 2.0 : 1.0) * (double) rc * (double) src0->nb[2] / (double) N,
                                       (up ? 2.0 : 1.0) * 2.0 * 16.0 * rc * 32.0 * (double) nb * (double) c);
            };
            if ((moe_dyn_mask() & (up ? 1 : 2)) && G <= 8) {
                // dynamic: the CMG's threads take chunks of consecutive items (expert-major, so a chunk mostly shares one expert's
                // records) from a CMG-local counter. dsUV timeline: the cost-model split left 25.9 of 193.5 ms (13%) as imbalance in
                // the fused gate/up and 7.1 of 103 ms in down per 1024-token graph
                const int chs = up ? moe_dyn_ch_gu() : moe_dyn_ch();
                const int64_t CH = chs > 0 ? chs : std::max<int64_t>(1, std::min<int64_t>(npair, W2 / ((int64_t) gsz * 24)));
                // the chunk after this one is taken along with it, so that its first item can be asked for in time
                for (int64_t i0d = g_moe_next[g].v.fetch_add((int) CH, std::memory_order_relaxed); i0d < W2;) {
                    const int64_t i1d = g_moe_next[g].v.fetch_add((int) CH, std::memory_order_relaxed), ie = std::min<int64_t>(W2, i0d + CH);
                    for (int64_t i = i0d; i < ie; i++) item(i, i + 1 < ie ? i + 1 : i1d);
                    i0d = i1d;
                }
            } else {
                for (int64_t i = a2; i < b2; i++) item(i, i + 1 < b2 ? i + 1 : -1);
            }
            if (mst) { ts[5] = moestat::now(); moestat::add(ith, nth, ts, mkd); }
            return;
        }
        int64_t a, b;
        // An (expert, tile) item costs about the expert's token count, which is ragged (1 to ~50 at 512 tokens). Equal item counts
        // per thread left thread 0 waiting ~44% of MUL_MAT_ID time in pp512. GGML_SDOT_MOE_BAL=1 (default) splits by cost.
        static const int bal = [] { const char * e = getenv("GGML_SDOT_MOE_BAL"); return e ? atoi(e) : 1; }();
        if (bal) {
            const int na = *nact;
            auto cost = [&](int k) { return (int64_t) cnt[act[k]] + 2; };   // + fixed per-tile cost (weight unpack, epilogue)
            int64_t tot = 0;
            for (int k = 0; k < na; k++) tot += cost(k) * qn;
            // first item whose cost-start is >= x (items of expert k start at C_k + j * cost(k))
            auto first_at = [&](int64_t x) -> int64_t {
                if (x >= tot) return W;
                int64_t c = 0;
                for (int k = 0; k < na; k++) {
                    const int64_t ck = cost(k), blk = ck * qn;
                    if (c + blk > x) return (int64_t) k * qn + (x - c + ck - 1) / ck;
                    c += blk;
                }
                return W;
            };
            a = first_at(tot * w / gsz);
            b = first_at(tot * (w + 1) / gsz);
        } else {
            thread_range(0, W, w, gsz, a, b);
        }
        for (int64_t i = a; i < b;) {
            const int64_t ai = i / qn, t0 = glo + i % qn, run = std::min<int64_t>(std::min<int64_t>(qn - i % qn, b - i), sdot_seg_end(src0, t0) - t0);
            const int32_t e = act[ai];
            const sdot_etile et = sdot_etile_of(src0, e, t0); const uint8_t * wq = et.wq; const uint16_t * ws = et.ws;
            if (src0->type == GGML_TYPE_NVFP4) run_tiles<true, 0, 7>(wq, ws, (int) t0, (int) (t0 + run), rec + (size_t) start[e] * nb * 64, nullptr,
                                                         yptr + start[e], 0, (int) nb, cnt[e]);
            else if (sdot_is_nl(src0)) run_tiles<true, 0, 5>(wq, ws, (int) t0, (int) (t0 + run), rec + (size_t) start[e] * nb * 64, nullptr,
                                                         yptr + start[e], 0, (int) nb, cnt[e]);
            else if (sdot_is_q8(src0)) run_tiles<true, 0, 1>(wq, ws, (int) t0, (int) (t0 + run), rec + (size_t) start[e] * nb * 64, nullptr,
                                                         yptr + start[e], 0, (int) nb, cnt[e]);
            else if (sdot_is_fp4(src0)) run_tiles<true, 0, 4>(wq, ws, (int) t0, (int) (t0 + run), rec + (size_t) start[e] * nb * 64, nullptr,
                                                         yptr + start[e], 0, (int) nb, cnt[e]);
            else if (g64) run_tiles<true, 0, 2>(wq, ws, (int) t0, (int) (t0 + run), rec + (size_t) start[e] * nb * 64, nullptr,
                                           yptr + start[e], 0, (int) nb, cnt[e]);
            else     run_tiles<true, 0>(wq, ws, (int) t0, (int) (t0 + run), rec + (size_t) start[e] * nb * 64, nullptr,
                                        yptr + start[e], 0, (int) nb, cnt[e]);
            i += run;
        }
        if (mst) { ts[5] = moestat::now(); moestat::add(ith, nth, ts, mkd); }
    }
};

static tensor_traits_sdot g_traits;

class extra_buffer_type : ggml::cpu::extra_buffer_type {
    bool supports_op(ggml_backend_dev_t, const struct ggml_tensor * op) override {
        if (op->op == GGML_OP_CUSTOM) {
            const char * id = ggml_internal_op_id(op);
            if (id && !strcmp(id, GGML_SDOT_MOE_OP_ID)) return ggml_sdot_moe_op_supported(op);
            if (id && !strcmp(id, GGML_SDOT_HC_MIX_OP_ID)) return ggml_sdot_hc_mix_op_supported(op);
            if (id && !strcmp(id, GGML_SDOT_FFN_HALF_OP_ID)) return ggml_sdot_ffn_half_op_supported(op);
            if (id && !strcmp(id, GGML_SDOT_MIXER_OP_ID)) return ggml_sdot_mixer_op_supported(op);
            if (id && !strcmp(id, GGML_SDOT_MIXER_RP_OP_ID)) return ggml_sdot_mixer_rp_op_supported(op);
            return false;
        }
        if (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID) return false;
        const ggml_tensor * w = op->src[0];
        if (!w->buffer || w->buffer->buft != ggml_backend_cpu_sdot_buffer_type() || !sdot_eligible(w)) return false;
        if (op->src[1]->buffer && !ggml_backend_buft_is_host(op->src[1]->buffer->buft)) return false;
        if (op->src[1]->type != GGML_TYPE_F32 || op->src[1]->nb[0] != 4) return false;
        if (op->op == GGML_OP_MUL_MAT) return ggml_is_contiguous(op) && (ggml_n_dims(w) == 2 ||
            (ggml_n_dims(w) == 3 && (w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_BF16) && op->src[1]->ne[2] == w->ne[2] && op->src[1]->ne[3] == 1));
        return ggml_n_dims(w) == 3 && op->src[2]->type == GGML_TYPE_I32;
    }
    ggml::cpu::tensor_traits * get_tensor_traits(const struct ggml_tensor * op) override {
        if ((op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID) && op->src[0]->buffer &&
            op->src[0]->buffer->buft == ggml_backend_cpu_sdot_buffer_type())
            return (ggml::cpu::tensor_traits *) op->src[0]->extra;
        return nullptr;
    }
};
}  // namespace ggml::cpu::sdot

// decode node that runs without any barrier or shared work buffer (so it can be batched with other such nodes)
extern "C" bool ggml_sdot_batchable(const struct ggml_tensor * op, int nth) {
    static const ggml_backend_buffer_type_t bt = ggml_backend_cpu_sdot_buffer_type();
    const ggml_tensor * w = op->src[0];
    if (!bt || !w || !w->extra || !w->buffer || w->buffer->buft != bt || !op->src[1] || op->src[1]->type != GGML_TYPE_F32 || sdot_is_x8(w)) return false;
    using TT = ggml::cpu::sdot::tensor_traits_sdot;
    if (op->op == GGML_OP_MUL_MAT)
        return op->src[1]->ne[1] * op->src[1]->ne[2] * op->src[1]->ne[3] == 1 && TT::dense_priv(op) && ggml_is_contiguous(op) && op->type == GGML_TYPE_F32;
    if (op->op == GGML_OP_MUL_MAT_ID)
        return (w->type == GGML_TYPE_Q4_0 || w->type == GGML_TYPE_Q4_G64 || w->type == GGML_TYPE_MXFP4 || w->type == GGML_TYPE_IQ4_NL || w->type == GGML_TYPE_NVFP4 || w->type == GGML_TYPE_Q8_0) && !op->src[3] /* its scale is applied behind a barrier */ && op->src[2] && op->src[2]->ne[1] == 1 && TT::moe_priv(op) && nth > 0;
    return false;
}

extern "C" bool ggml_sdot_xsilu_eligible(const struct ggml_tensor * mm, const struct ggml_tensor * x, int nth) {
    static const bool on = !(getenv("GGML_FUSE_XSILU") && atoi(getenv("GGML_FUSE_XSILU")) == 0);   // =0: SCALE / SILU nodes, for A/B
    if (!on || !mm || mm->op != GGML_OP_MUL_MAT || !x || x->type != GGML_TYPE_F32 || x->nb[0] != 4) return false;
    if (x->ne[0] != mm->src[0]->ne[0] || x->ne[1] * x->ne[2] * x->ne[3] != 1) return false;   // one row of K values (decode)
    return ggml_sdot_batchable(mm, nth);   // T = 1, private per-thread records: no barrier or shared buffer inside
}
extern "C" void ggml_sdot_xsilu_compute(const struct ggml_compute_params * params, struct ggml_tensor * mm, const struct ggml_tensor * x, float s) {
    struct ggml_tensor op = *mm;   // per-thread copy that reads x in place of the (unwritten) SILU output
    op.src[1] = (struct ggml_tensor *) x;
    g_xsilu_s = s;
    ggml::cpu::sdot::g_traits.compute_forward((struct ggml_compute_params *) params, &op);
    g_xsilu_s = 0.0f;
}

// ---------------------------------------------------------------- buffer type
static enum ggml_status sdot_buffer_init_tensor(ggml_backend_buffer_t, struct ggml_tensor * t) {
    t->extra = sdot_eligible(t) ? (void *) &ggml::cpu::sdot::g_traits : nullptr;
    return GGML_STATUS_SUCCESS;
}
// ---- NUMA placement of the repacked weights --------------------------------------------------------------------------------
// CMG g (threads 12g..12g+11 at 48 threads) streams tiles group_range(N, 4, g) of every matrix (every expert), so those tiles
// should sit in CMG g's HBM. Conversion writes them from CMG g (first touch), but that only holds if the pages were not touched
// before and node g had free memory then (page cache of the model file fills node 0 first; with zone_reclaim_mode=0 the kernel
// then places new pages on another node instead of evicting cache).
// GGML_SDOT_NUMA_CHECK=1: tally where the tile bytes of each CMG group actually are (printed at exit).
// GGML_SDOT_NUMA_MOVE=1: migrate every group's pages to its node after conversion (move_pages).
static int sdot_cpu_node(int cpu) {
    for (int n = 0; n < 64; n++) {
        char p[128]; snprintf(p, sizeof(p), "/sys/devices/system/cpu/cpu%d/node%d", cpu, n);
        if (access(p, F_OK) == 0) return n;
    }
    return -1;
}
static bool sdot_numa_move_on() {
    static const bool v = getenv("GGML_SDOT_NUMA_MOVE") && atoi(getenv("GGML_SDOT_NUMA_MOVE"));
    return v;
}
// move the pages that start inside [p, p + bytes) to the NUMA node of the CPU this thread runs on (pinned workers)
static void sdot_move_to_own_node(const void * p, size_t bytes, int, int) {
    static thread_local int node = -2;
    if (node == -2) { const int cpu = sched_getcpu(); node = cpu >= 0 ? sdot_cpu_node(cpu) : -1; }
    if (node < 0) return;
    const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGESIZE), a = (uintptr_t) p, b = a + bytes;
    std::vector<void *> pages; std::vector<int> nodes, status;
    for (uintptr_t q = (a + pg - 1) & ~(pg - 1); q < b; q += pg) { pages.push_back((void *) q); nodes.push_back(node); }
    if (pages.empty()) return;
    status.resize(pages.size());
    syscall(SYS_move_pages, 0, (unsigned long) pages.size(), pages.data(), nodes.data(), status.data(), 2 /* MPOL_MF_MOVE */);
}
// GGML_MPOL_LOCAL (default 1): give the process an explicit "local" memory policy before any worker thread exists. Allocation stays
// first-touch local, but automatic NUMA balancing skips memory whose policy lacks MPOL_F_MOF, so its hinting faults (a thread
// stalled in the fault while the other 47 spin at the next sync) stop. dsSO: decode tokens p50 13.1 ms, p90 48.9 ms, max 72.7 ms.
__attribute__((constructor)) static void sdot_mpol_local() {
    const char * e = getenv("GGML_MPOL_LOCAL");
    if (e && atoi(e) == 0) return;
    syscall(SYS_set_mempolicy, 4 /* MPOL_LOCAL */, nullptr, 0ul);
}
static double g_numa_bytes[4][8];   // [group][node], node 7 = unknown / not resident
static void sdot_numa_place(struct ggml_tensor * t) {
    static const bool check = getenv("GGML_SDOT_NUMA_CHECK") && atoi(getenv("GGML_SDOT_NUMA_CHECK"));
    static const bool move  = getenv("GGML_SDOT_NUMA_MOVE")  && atoi(getenv("GGML_SDOT_NUMA_MOVE"));
    // GGML_SDOT_NUMA_BIND=1: mbind(MPOL_BIND, MPOL_MF_MOVE) each tile quarter to its CMG's node instead of move_pages. Pages under an
    // explicit policy are skipped by automatic NUMA balancing, whose hinting faults stall a thread while every other spins (dsY)
    static const bool bind  = getenv("GGML_SDOT_NUMA_BIND")  && atoi(getenv("GGML_SDOT_NUMA_BIND"));
    if (!check && !move && !bind) return;
    static int gnode[4] = {-1, -1, -1, -1};
    static bool init = [] {
        std::vector<int> cpus = sdot_cpu_list();
        if (cpus.size() >= 4) for (int g = 0; g < 4; g++) gnode[g] = sdot_cpu_node(cpus[cpus.size() * g / 4]);
        if (getenv("GGML_SDOT_NUMA_CHECK")) atexit([] {
            fprintf(stderr, "SDOT_NUMA tile bytes (GiB) by CMG group (rows) and NUMA node (cols 0..3, 7 = not resident); intended node per group:");
            for (int g = 0; g < 4; g++) fprintf(stderr, " %d", gnode[g]);
            fprintf(stderr, "\n");
            double loc = 0, tot = 0;
            for (int g = 0; g < 4; g++) {
                fprintf(stderr, "SDOT_NUMA  group %d:", g);
                for (int n = 0; n < 8; n++) if (n < 4 || n == 7) fprintf(stderr, " %7.3f", g_numa_bytes[g][n] / 1073741824.0);
                fprintf(stderr, "\n");
                for (int n = 0; n < 8; n++) tot += g_numa_bytes[g][n];
                if (gnode[g] >= 0 && gnode[g] < 8) loc += g_numa_bytes[g][gnode[g]];
            }
            fprintf(stderr, "SDOT_NUMA local fraction %.1f%%\n", tot > 0 ? 100.0 * loc / tot : 0.0);
        });
        return true;
    }();
    (void) init;
    if (gnode[0] < 0) return;
    const int64_t K = t->ne[0], M = t->ne[1], E = t->ne[2], nb = K / 32, N = (M + 15) / 16;
    const size_t WBK = sdot_tile_bytes(t), SBK = sdot_blk_bytes(t) - WBK, exp_bytes = (size_t) N * nb * (WBK + SBK);
    const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
    if (bind && !sdot_seg(t)) {
        static int nbind_err = 0;
        for (int64_t e = 0; e < E; e++) {
            uint8_t * base = (uint8_t *) t->data + e * exp_bytes;
            for (int g = 0; g < 4; g++) {
                int64_t glo, ghi; group_range(N, 4, g, glo, ghi);
                const uint8_t * spans[2][2] = { { base + (size_t) glo * nb * WBK, base + (size_t) ghi * nb * WBK },
                                                { base + (size_t) N * nb * WBK + (size_t) glo * nb * SBK, base + (size_t) N * nb * WBK + (size_t) ghi * nb * SBK } };
                for (auto & sp : spans) {
                    uintptr_t a = ((uintptr_t) sp[0] + pg - 1) & ~(uintptr_t) (pg - 1), b = (uintptr_t) sp[1] & ~(uintptr_t) (pg - 1);
                    if (a >= b) continue;
                    unsigned long mask = 1UL << gnode[g];
                    if (syscall(SYS_mbind, (void *) a, (unsigned long) (b - a), 2 /* MPOL_BIND */, &mask, 8 * sizeof(mask) + 1,
                                2 /* MPOL_MF_MOVE */) != 0 && nbind_err++ < 3)
                        fprintf(stderr, "SDOT_NUMA mbind %s: %s\n", t->name, strerror(errno));
                }
            }
        }
    }
    std::vector<void *> pages; std::vector<int> nodes, status, grp;
    if (sdot_seg(t)) {   // one run per group over all experts
        uintptr_t p0 = (uintptr_t) t->data;
        for (int g = 0; g < 4; g++) {
            int64_t glo, ghi; group_range(N, 4, g, glo, ghi); const uintptr_t p1 = p0 + (size_t) (ghi - glo) * E * nb * (WBK + SBK);
            for (uintptr_t q = (p0 + pg / 2) & ~(uintptr_t) (pg - 1); q + pg / 2 <= p1; q += pg) if (q >= (uintptr_t) t->data) { pages.push_back((void *) q); nodes.push_back(gnode[g]); grp.push_back(g); }
            p0 = p1;
        }
    }
    // hc up matrices (blk.N.hc_*_up, [n_lo, hc*E], hc = 4): the hc mix reads tile s*N/4 + j of every stream s for the element groups j
    // of its CMG (gated stream mean, no sync), so tile s*N/4 + j belongs to the CMG owning j, not to quarter s (that was 3/4 remote)
    static const bool hc_place = !(getenv("GGML_SDOT_HCUP_PLACE") && atoi(getenv("GGML_SDOT_HCUP_PLACE")) == 0);
    const bool hc_up = hc_place && E == 1 && N % 16 == 0 && strstr(t->name, ".hc_") && strstr(t->name, "_up") && !strstr(t->name, "inject");
    if (hc_up && move) {
        const int64_t TS = N / 4;
        for (int64_t sseg = 0; sseg < 4; sseg++)
            for (int g = 0; g < 4; g++) {
                int64_t jlo, jhi; group_range(TS, 4, g, jlo, jhi);
                const uint8_t * lo = (uint8_t *) t->data + (size_t) (sseg * TS + jlo) * nb * WBK, * hi = (uint8_t *) t->data + (size_t) (sseg * TS + jhi) * nb * WBK;
                uintptr_t pa = ((uintptr_t) lo + pg - 1) & ~(uintptr_t) (pg - 1), pb = (uintptr_t) hi & ~(uintptr_t) (pg - 1);
                for (uintptr_t q = pa; q < pb; q += pg) { pages.push_back((void *) q); nodes.push_back(gnode[g]); grp.push_back(g); }
            }
    }
    for (int64_t e = 0; e < E && !(hc_up && move) && !sdot_seg(t); e++) {
        uint8_t * base = (uint8_t *) t->data + e * exp_bytes;
        for (int g = 0; g < 4; g++) {
            int64_t glo, ghi; group_range(N, 4, g, glo, ghi);
            const uint8_t * spans[2][2] = { { base + (size_t) glo * nb * WBK, base + (size_t) ghi * nb * WBK },
                                            { base + (size_t) N * nb * WBK + (size_t) glo * nb * SBK, base + (size_t) N * nb * WBK + (size_t) ghi * nb * SBK } };
            for (auto & sp : spans) {
                // whole pages inside the span (a boundary page shared with the next group stays where it is)
                uintptr_t a = ((uintptr_t) sp[0] + pg - 1) & ~(uintptr_t) (pg - 1), b = (uintptr_t) sp[1] & ~(uintptr_t) (pg - 1);
                for (uintptr_t q = a; q < b; q += pg) { pages.push_back((void *) q); nodes.push_back(gnode[g]); grp.push_back(g); }
            }
        }
    }
    if (pages.empty()) return;
    status.assign(pages.size(), -1);
    if (move) syscall(SYS_move_pages, 0, (unsigned long) pages.size(), pages.data(), nodes.data(), status.data(), 2 /* MPOL_MF_MOVE */);
    if (check) {
        syscall(SYS_move_pages, 0, (unsigned long) pages.size(), pages.data(), nullptr, status.data(), 0);
        for (size_t i = 0; i < pages.size(); i++) {
            const int n = (status[i] >= 0 && status[i] < 7) ? status[i] : 7;
            g_numa_bytes[grp[i]][n] += (double) pg;
        }
    }
}

static size_t sdot_buft_alloc_size(ggml_backend_buffer_type_t, const struct ggml_tensor * t);
static void sdot_buffer_set_tensor(ggml_backend_buffer_t, struct ggml_tensor * t, const void * data, size_t offset, size_t size) {
    static size_t since_drop = 0;
    if (!t->extra) { memcpy((char *) t->data + offset, data, size); return; }
    GGML_ASSERT(offset == 0 && size == ggml_nbytes(t));
    sdot_convert(t, data);
    sdot_drop_source(data, size, since_drop);
    sdot_numa_place(t);
    // dsSZ: locking only after the whole load left the tiles exposed while it ran: node 0's reclaim swapped some out, and the final
    // mlock swapped them back in on the main thread's node, not their CMG's (pinned runs: p50 14.1 ms vs 13.3 ms when nothing had
    // been swapped). Lock each tile as soon as it is converted and placed. LLAMA_PIN_WEIGHTS=0: off
    static const bool pin = !(getenv("LLAMA_PIN_WEIGHTS") && atoi(getenv("LLAMA_PIN_WEIGHTS")) == 0);
    if (pin) {
        const size_t bytes = sdot_buft_alloc_size(nullptr, t);
        static int nerr = 0;
        if (mlock(t->data, bytes) != 0 && nerr++ < 3) fprintf(stderr, "SDOT: mlock %s: %s\n", t->name, strerror(errno));
    }
}
static const char * sdot_buft_name(ggml_backend_buffer_type_t) { return "CPU_SDOT_Q4"; }
static void * sdot_buffer_get_base(ggml_backend_buffer_t buffer) {
    return (void *) GGML_PAD((uintptr_t) buffer->context, 256);  // CPU buffer context = malloc'd block (64 B aligned)
}
static ggml_backend_buffer_t sdot_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size + 256);
    if (!buffer) return nullptr;
#if defined(__linux__)
    // tiles are placed by first touch per CMG during conversion: undo GGML_CPU_BUF_INTERLEAVE for this buffer
    {
        const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGESIZE), p = (uintptr_t) buffer->context;
        const uintptr_t a = (p + pg - 1) & ~(pg - 1), b = (p + size + 256) & ~(pg - 1);
        if (a < b) syscall(SYS_mbind, (void *) a, (unsigned long) (b - a), 0 /* MPOL_DEFAULT */, nullptr, 0ul, 0u);
    }
#endif
    buffer->buft = buft;
    buffer->iface.get_base    = sdot_buffer_get_base;
    buffer->iface.init_tensor = sdot_buffer_init_tensor;
    buffer->iface.set_tensor  = sdot_buffer_set_tensor;
    buffer->iface.get_tensor  = nullptr;
    buffer->iface.cpy_tensor  = nullptr;
    return buffer;
}
static size_t sdot_buft_alignment(ggml_backend_buffer_type_t) { return 256; }
static size_t sdot_buft_alloc_size(ggml_backend_buffer_type_t, const struct ggml_tensor * t) {
    if (!sdot_eligible(t)) return ggml_nbytes(t);
    if (x8_dense(t)) return x8_dense_off(t) + x8_dense_bytes(t);
    return std::max<size_t>(ggml_nbytes(t), (size_t) t->ne[2] * ((t->ne[1] + 15) / 16) * (t->ne[0] / 32) * sdot_blk_bytes(t));
}

ggml_backend_buffer_type_t ggml_backend_cpu_sdot_buffer_type(void) {
    const char * e = getenv("GGML_SDOT_Q4");
    if (!e || atoi(e) == 0) return nullptr;
    static struct ggml_backend_buffer_type bt = {
        /* .iface   = */ {
            /* .get_name         = */ sdot_buft_name,
            /* .alloc_buffer     = */ sdot_buft_alloc,
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ sdot_buft_alignment,
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ sdot_buft_alloc_size,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ nullptr,
        },
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ new ggml::cpu::sdot::extra_buffer_type(),
    };
    return &bt;
}

// Software prefetch of the weights that `op` (MUL_MAT / MUL_MAT_ID on a sdot tensor) will stream, issued by threads that would otherwise
// idle while thread 0 runs a chain of tiny nodes. Each CMG prefetches its own quarter of the tiles into its own L2; the lines are split
// over the CMG's prefetching threads (thread 0 never prefetches). Returns the number of lines issued by this thread (0 = nothing to do).

// ---------------------------------------------------------------- gate + up + SwiGLU, one node (decode, one token)

// two row-tile streams (gate, up) x one token over blocks [b0, b1). MD 2 = q4_g64 (b0, b1 even; pairs share scale + min)
template <int PFD, int MD = 0, int X = 0>
static inline __attribute__((always_inline)) void kern_pair(const uint8_t * wg, const uint16_t * sg, const uint8_t * wu, const uint16_t * su,
        int rt, const uint8_t * xr, int nb, int b0, int b1, v_f32 & og, v_f32 & ou, const pf_next & nx = pf_next()) {
    constexpr bool G = MD == 2, NV = MD == 7;
    constexpr int WB = 256, NACC = 4, BS = G ? 2 : 1;
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    rt = oracle_rt(rt);
    const uint8_t * wp[2] = { wg + ((size_t) rt * nb + b0) * WB, wu + ((size_t) rt * nb + b0) * WB };
    const uint16_t * sp[2] = { sc_at<MD>(sg, ((size_t) rt * nb + b0) * 16), sc_at<MD>(su, ((size_t) rt * nb + b0) * 16) };
    const v_u8 lut = nib_lut<MD>(p8);
    const uint8_t * xp = xr + (size_t) b0 * 64;
    v_f32 res[2] = { svdup_n_f32(0.0f), svdup_n_f32(0.0f) };
    if constexpr (X != 0) { pfx_start<PFD, MD, WB>(wp[0], sp[0], b0, X, nx); pfx_start<PFD, MD, WB>(wp[1], sp[1], b0, X, nx); }
    else if (PFD) {
        UNR for (int r = 0; r < 2; r++)
            for (int j = 0; j < PFD && b0 + j < b1; j++) { PF2(wp[r] + (size_t) WB * j); if (!(j & 7)) PF2(sc_at<MD>(sp[r], 16 * j)); }
    }
    for (int b = b0; b < b1; b += BS) {
        v_f32 dw[2], mw[2];
        v_s32 acc[2][NACC];
        UNR for (int r = 0; r < 2; r++) {
            acc[r][0] = (G || NV) ? svdup_n_s32(0) : svdup_n_s32(*(const int32_t *) (xp + 32));
            UNR for (int a = 1; a < NACC; a++) acc[r][a] = svdup_n_s32(0);
        }
        UNR for (int h = 0; h < BS; h++) {
            v_u8 lo[2][4], hi[2][4];
            UNR for (int r = 0; r < 2; r++) {
                if constexpr (X != 0) pfx_step<PFD, MD, WB>(wp[r], sp[r], b + h, X, nx, r);
                else if (PFD && b + h + PFD < b1) { PF2(wp[r] + (size_t) WB * PFD); if (!((b + h) & 7)) PF2(sc_at<MD>(sp[r], 16 * PFD)); }
                UNR for (int j = 0; j < 4; j++) {
                    v_u8 v = svld1_u8(p8, wp[r] + 64 * j);
                    lo[r][j] = nib_lo<MD>(p8, v, lut);
                    hi[r][j] = nib_hi<MD>(p8, v, lut);
                }
                if constexpr (NV) { dw[r] = nv_scale(p32, sp[r], 0); mw[r] = nv_scale(p32, sp[r], 1); } else
                if (h == 0) dw[r] = sc_load<MD>(p32, sp[r]);
                else        mw[r] = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, sp[r])));
                wp[r] += WB; sp[r] = sc_at<MD>(sp[r], 16);
            }
            const uint8_t * xh = xp + 64 * h;
            UNR for (int g = 0; g < 8; g++) {
                const v_s8 xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xh + 4 * g)));
                UNR for (int r = 0; r < 2; r++) {
                    const v_s8 w = svreinterpret_s8_u8(g < 4 ? lo[r][g & 3] : hi[r][g & 3]);
                    constexpr int NH = NACC / 2; const int ai = NV ? (g >> 2) * NH + g % NH : g % NACC;
                    acc[r][ai] = svdot_s32(acc[r][ai], w, xv);
                }
            }
        }
        const v_f32 dxv = svdup_n_f32(*(const float *) (xp + 36));
        UNR for (int r = 0; r < 2; r++) {
            if constexpr (NV) {
                res[r] = svmla_f32_x(p32, res[r], svmla_f32_x(p32, svmul_f32_x(p32, svcvt_f32_s32_x(p32, svadd_s32_x(p32, acc[r][0], acc[r][1])), dw[r]),
                                                              svcvt_f32_s32_x(p32, svadd_s32_x(p32, acc[r][2], acc[r][3])), mw[r]), dxv);
                continue;
            }
            v_s32 s = acc[r][0];
            UNR for (int a = 1; a < NACC; a++) s = svadd_s32_x(p32, s, acc[r][a]);
            res[r] = svmla_f32_x(p32, res[r], svcvt_f32_s32_x(p32, s), svmul_f32_x(p32, dw[r], dxv));
            if constexpr (G) res[r] = svmla_f32_x(p32, res[r], mw[r], svdup_n_f32(*(const float *) (xp + 40)));
        }
        xp += 64 * BS;
    }
    og = res[0]; ou = res[1];
}
template <int PFD, int MD>
static inline __attribute__((always_inline)) void kern_pairx(int X, const uint8_t * wg, const uint16_t * sg, const uint8_t * wu, const uint16_t * su,
        int rt, const uint8_t * xr, int nb, int b0, int b1, v_f32 & og, v_f32 & ou, const pf_next & nx) {
    if constexpr (PFD != 0) {
        if (nx.ra) { kern_pair<PFD, MD, 3>(wg, sg, wu, su, rt, xr, nb, b0, b1, og, ou, nx); return; }
        if (X == 1) { kern_pair<PFD, MD, 1>(wg, sg, wu, su, rt, xr, nb, b0, b1, og, ou, nx); return; }
        if (X >= 2) { kern_pair<PFD, MD, 2>(wg, sg, wu, su, rt, xr, nb, b0, b1, og, ou, nx); return; }
    }
    kern_pair<PFD, MD>(wg, sg, wu, su, rt, xr, nb, b0, b1, og, ou);
}

// kern_pair with the prefetch policy open (bench-tok1): PF = distance of the L2 prefetch in 256 B lines (0 = none), P1 = distance of an
// L1 prefetch, NX: the last PF lines of a tile request the first lines of the next tile pair (ng, nu) instead of leaving its start cold
template <int PF, int P1, bool NX, bool KEEP = false>
static inline __attribute__((always_inline)) void kern_pair_x(const uint8_t * wg, const uint16_t * sg, const uint8_t * wu, const uint16_t * su,
        const uint8_t * ng, const uint16_t * nsg, const uint8_t * nu, const uint16_t * nsu, bool cold, const uint8_t * xr, int nb, v_f32 & og, v_f32 & ou) {
    constexpr int WB = 256, NACC = 4;
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const uint8_t * wp[2] = { wg, wu }; const uint16_t * sp[2] = { sg, su };
    const uint8_t * np[2] = { ng, nu }; const uint16_t * nsp[2] = { nsg, nsu };
    const uint8_t * xp = xr;
    v_f32 res[2] = { svdup_n_f32(0.0f), svdup_n_f32(0.0f) };
    auto p2 = [](const void * p) { if (KEEP) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(p)); else PF2(p); };
    if (PF && (cold || !NX)) {
        UNR for (int r = 0; r < 2; r++) for (int j = 0; j < PF && j < nb; j++) { p2(wp[r] + (size_t) WB * j); if (!(j & 7)) p2(sp[r] + 16 * j); }
    }
    if (P1 && (cold || !NX)) { UNR for (int r = 0; r < 2; r++) { for (int j = 0; j < P1; j++) PF1K(wp[r] + (size_t) WB * j); PF1K(sp[r]); } }
    for (int b = 0; b < nb; b += 2) {
        v_f32 dw[2], mw[2]; v_s32 acc[2][NACC];
        UNR for (int r = 0; r < 2; r++) UNR for (int a = 0; a < NACC; a++) acc[r][a] = svdup_n_s32(0);
        UNR for (int h = 0; h < 2; h++) {
            v_u8 lo[2][4], hi[2][4];
            UNR for (int r = 0; r < 2; r++) {
                const int c = b + h;
                if (PF) {
                    if (c + PF < nb) { p2(wp[r] + (size_t) WB * PF); if (!(c & 7)) p2(sp[r] + 16 * PF); }
                    else if (NX && np[r]) { const int q = c + PF - nb; p2(np[r] + (size_t) WB * q); if (!(q & 7)) p2(nsp[r] + 16 * q); }
                }
                if (P1) {
                    if (c + P1 < nb) { PF1K(wp[r] + (size_t) WB * P1); if (!(c & 7)) PF1K(sp[r] + 16 * 8); }
                    else if (NX && np[r]) { const int q = c + P1 - nb; PF1K(np[r] + (size_t) WB * q); if (!q) PF1K(nsp[r]); }
                }
                UNR for (int j = 0; j < 4; j++) {
                    v_u8 v = svld1_u8(p8, wp[r] + 64 * j);
                    lo[r][j] = svand_n_u8_x(p8, v, 0x0F); hi[r][j] = svlsr_n_u8_x(p8, v, 4);
                }
                if (h == 0) dw[r] = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, sp[r])));
                else        mw[r] = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, sp[r])));
                wp[r] += WB; sp[r] += 16;
            }
            const uint8_t * xh = xp + 64 * h;
            UNR for (int g = 0; g < 8; g++) {
                const v_s8 xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xh + 4 * g)));
                UNR for (int r = 0; r < 2; r++) {
                    const v_s8 w = svreinterpret_s8_u8(g < 4 ? lo[r][g & 3] : hi[r][g & 3]);
                    acc[r][g % NACC] = svdot_s32(acc[r][g % NACC], w, xv);
                }
            }
        }
        const v_f32 dxv = svdup_n_f32(*(const float *) (xp + 36));
        UNR for (int r = 0; r < 2; r++) {
            v_s32 q = acc[r][0];
            UNR for (int a = 1; a < NACC; a++) q = svadd_s32_x(p32, q, acc[r][a]);
            res[r] = svmla_f32_x(p32, res[r], svcvt_f32_s32_x(p32, q), svmul_f32_x(p32, dw[r], dxv));
            res[r] = svmla_f32_x(p32, res[r], mw[r], svdup_n_f32(*(const float *) (xp + 40)));
        }
        xp += 128;
    }
    og = res[0]; ou = res[1];
}
// n tile pairs (wq[2i], wq[2i + 1] with scales ws[..]; nb blocks each) x one record vector; out[16] = sum of the results
extern "C" void ggml_sdot_pair_bench(int mode, const uint8_t * const * wq, const uint16_t * const * ws, int n, const uint8_t * xr, int nb, float * out) {
    const svbool_t p32 = svptrue_b32();
    v_f32 sum = svdup_n_f32(0.0f);
    auto old = [&](auto fn) { for (int i = 0; i < n; i++) { v_f32 a, b; fn(i, a, b); sum = svadd_f32_x(p32, sum, svadd_f32_x(p32, a, b)); } };
#define PB_OLD(k, PFD_) case k: old([&](int i, v_f32 & a, v_f32 & b) { kern_pair<PFD_, 2>(wq[2 * i], ws[2 * i], wq[2 * i + 1], ws[2 * i + 1], 0, xr, nb, 0, nb, a, b); }); break;
#define PB_X(k, ...) case k: old([&](int i, v_f32 & a, v_f32 & b) { const bool l = i + 1 == n; \
        kern_pair_x<__VA_ARGS__>(wq[2 * i], ws[2 * i], wq[2 * i + 1], ws[2 * i + 1], l ? nullptr : wq[2 * i + 2], l ? nullptr : ws[2 * i + 2], \
                                 l ? nullptr : wq[2 * i + 3], l ? nullptr : ws[2 * i + 3], i == 0, xr, nb, a, b); }); break;
    switch (mode) {
        PB_OLD(0, 16) PB_OLD(1, 0) PB_OLD(2, 8) PB_OLD(3, 32)
        case 4: old([&](int i, v_f32 & a, v_f32 & b) { a = kern_k<16, 2>(wq[2 * i], ws[2 * i], 0, xr, nb, 0, nb); b = kern_k<16, 2>(wq[2 * i + 1], ws[2 * i + 1], 0, xr, nb, 0, nb); }); break;
        PB_X(5, 16, 2, false) PB_X(6, 16, 4, false) PB_X(7, 16, 8, false) PB_X(8, 16, 0, true) PB_X(9, 16, 4, true) PB_X(10, 32, 4, true)
        PB_X(11, 0, 4, true) PB_X(12, 0, 8, true) PB_X(13, 16, 4, true, true)
        default: break;
    }
#undef PB_OLD
#undef PB_X
    svst1_f32(p32, out, sum);
}

static inline v_f32 swiglu_v(v_f32 g, v_f32 u, float lim) {   // lim: ggml_swiglu_clamp's (DeepSeek V4.x), silu(min(g, lim)) * clamp(u, -lim, lim)
    const svbool_t p32 = svptrue_b32();
    if (lim < INFINITY) { g = svmin_n_f32_x(p32, g, lim); u = svmin_n_f32_x(p32, svmax_n_f32_x(p32, u, -lim), lim); }
    return svmul_f32_x(p32, ggml_v_silu(p32, g), u);
}
static bool glu_pf_on() {   // software prefetch inside the fused kernels
    static const bool v = !(getenv("GGML_SDOT_GLUPF") && atoi(getenv("GGML_SDOT_GLUPF")) == 0);
    return v;
}

// glu's buffer may be the freed memory of the input (or of the expert ids): then every thread must have read them before any thread writes
static bool glu_overlaps(const struct ggml_tensor * glu, const struct ggml_tensor * t) {
    if (!t) return false;
    const ggml_tensor * r = t->view_src ? t->view_src : t;
    const char * d0 = (const char *) glu->data; const size_t dn = ggml_nbytes(glu);
    return d0 < (const char *) r->data + ggml_nbytes(r) && (const char *) r->data < d0 + dn;
}

template <int PFD, int MD = 0>
static void glu_dense_t(const struct ggml_compute_params * params, const struct ggml_tensor * gate, const struct ggml_tensor * up, struct ggml_tensor * glu) {
    const ggml_tensor * wg = gate->src[0]; const ggml_tensor * wu = up->src[0]; const ggml_tensor * x = gate->src[1];
    const int64_t K = wg->ne[0], M = wg->ne[1], nb = K / 32, N = M / 16;
    const int ith = params->ith, nth = params->nth;
    const int G = 4, gsz = nth / G, g = ith / gsz, w = ith % gsz;
    int64_t glo, ghi; group_range(N, G, g, glo, ghi);
    const int64_t ng = ghi - glo, U = ng * nb;
    constexpr bool g64 = MD == 2;   // q4_g64: stream-K segments start on even blocks
    auto ustart = [&](int ww) { const int64_t v = U * ww / gsz; return g64 ? v & ~(int64_t) 1 : v; };
    const int64_t u0 = ustart(w), u1 = ustart(w + 1);
    const bool ov = glu_overlaps(glu, x);
    // one shared input row per CMG, as the plain matvecs (every thread of the CMG takes part, also one without a segment)
    const bool cq = nth % 4 == 0 && nth >= 16 && nth <= 64 && nb >= 64 && nb <= CMGQ_MAX && cmgq_on();
    const uint8_t * shared = cq ? cmg_quant(params->threadpool, ith, nth, g64, (const float *) x->data, nb) : nullptr;
    const int pfx = pfx_mode();
    const ra_stream::seg * ra = ra_enter(wg->data);
    if (u0 >= u1 && !ov) return;
    uint8_t * xr = cq ? (uint8_t *) shared : rec_scratch((size_t) nb * 64);
    const int64_t len = u1 - u0, q0 = u0 % nb;
    auto quant_blocks = [&](int64_t lo, int64_t hi) { quant_range(g64, (const float *) x->data, xr, lo, hi); };
    if (u0 < u1 && !cq) {
        if (len >= nb) quant_blocks(0, nb);
        else if (q0 + len <= nb) quant_blocks(q0, q0 + len);
        else { quant_blocks(q0, nb); quant_blocks(0, q0 + len - nb); }
    }
    if (ov) ggml_barrier(params->threadpool);
    const uint8_t * wqg = (const uint8_t *) wg->data; const uint16_t * wsg = (const uint16_t *) (wqg + (size_t) N * nb * 256);
    const uint8_t * wqu = (const uint8_t *) wu->data; const uint16_t * wsu = (const uint16_t *) (wqu + (size_t) N * nb * 256);
    float * out = (float *) glu->data;
    const float glim = glu_lim(glu);
    sk_slot * S = sk_get(params->threadpool);
    const svbool_t p32 = svptrue_b32();
    for (int64_t u = u0; u < u1;) {
        const int64_t tl = u / nb, bs = u % nb, be = std::min<int64_t>(nb, bs + (u1 - u));
        const int rt = (int) (glo + tl);
        v_f32 ag, au;
        pf_next nx; nx.ext = (int) (bs + (u1 - u)); nx.cold = u == u0; if (ra) ra_next(nx, ra, 2);
        kern_pairx<PFD, MD>(pfx, wqg, wsg, wqu, wsu, rt, xr, (int) nb, (int) bs, (int) be, ag, au, nx);
        if (bs != 0) {
            for (int spin = 1; __atomic_load_n(&S[ith].flag, __ATOMIC_ACQUIRE) != 0; spin++) { __asm__ volatile("yield"); sk_yield(spin); }
            svst1_f32(p32, S[ith].v, ag); svst1_f32(p32, S[ith].v + 16, au);
            __atomic_store_n(&S[ith].flag, sk_tag(out + (size_t) rt * 16), __ATOMIC_RELEASE);
        } else {
            if (be < nb) {
                const int64_t tile_end = (tl + 1) * nb;
                for (int ww = w + 1; ww < gsz; ww++) {
                    const int64_t a0 = ustart(ww);
                    if (a0 >= tile_end) break;
                    if (a0 >= ustart(ww + 1)) continue;
                    sk_slot & sl = S[g * gsz + ww];
                    const uint32_t tag = sk_tag(out + (size_t) rt * 16);
                    for (int spin = 1; __atomic_load_n(&sl.flag, __ATOMIC_ACQUIRE) != tag; spin++) {
                        __asm__ volatile("yield");
                        sk_yield(spin);
                    }
                    ag = svadd_f32_x(p32, ag, svld1_f32(p32, sl.v)); au = svadd_f32_x(p32, au, svld1_f32(p32, sl.v + 16));
                    __atomic_store_n(&sl.flag, 0u, __ATOMIC_RELEASE);
                }
            }
            svst1_f32(p32, out + (size_t) rt * 16, swiglu_v(ag, au, glim));
        }
        u += be - bs;
    }
}

template <int PFD, int MD = 0>
static void glu_moe_t(const struct ggml_compute_params * params, const struct ggml_tensor * gate, const struct ggml_tensor * up, struct ggml_tensor * glu) {
    const ggml_tensor * wg = gate->src[0]; const ggml_tensor * wu = up->src[0]; const ggml_tensor * x = gate->src[1]; const ggml_tensor * ids = gate->src[2];
    const int64_t K = wg->ne[0], M = wg->ne[1], n_exp = wg->ne[2], nb = K / 32, N = M / 16;
    const int64_t n_used = ids->ne[0], ne11 = x->ne[1];
    const float glim = glu_lim(glu);
    const int ith = params->ith, nth = params->nth;
    int32_t eid[16];
    for (int64_t s = 0; s < n_used; s++) {
        eid[s] = *(const int32_t *) ((const char *) ids->data + s * ids->nb[0]);
        GGML_ASSERT(eid[s] >= 0 && eid[s] < n_exp);
    }
    const int G = sdot_groups(nth), gsz = nth / G, g = ith / gsz, w = ith % gsz;
    int64_t glo, ghi; group_range(N, G, g, glo, ghi);
    const int64_t qn = ghi - glo, W = n_used * qn;
    const bool ov = glu_overlaps(glu, x) || glu_overlaps(glu, ids);
    const bool cq = ne11 == 1 && G == 4 && nth % 4 == 0 && nth >= 16 && nth <= 64 && nb >= 64 && nb <= CMGQ_MAX && cmgq_on();
    const uint8_t * shared = cq ? cmg_quant(params->threadpool, ith, nth, MD == 2, (const float *) x->data, nb) : nullptr;
    if (qn == 0 && !ov) return;
    int64_t a = 0, b = 0; if (qn > 0) thread_range(0, W, w, gsz, a, b);
    uint8_t * rec = cq ? (uint8_t *) shared : rec_scratch((size_t) ne11 * nb * 64);
    uint32_t done = cq ? 1 : 0;
    const int pfx = pfx_mode();
    const svbool_t p32 = svptrue_b32();
    if (ov) {   // quantize every row this thread needs first, then wait for all threads before the first output store
        for (int64_t i = a; i < b; i += std::max<int64_t>(1, std::min<int64_t>(qn - i % qn, b - i))) {
            const int64_t r = (i / qn) % ne11;
            if (!((done >> r) & 1)) {
                const float * xr = (const float *) ((const char *) x->data + r * x->nb[1]);
                quant_range(MD == 2, xr, rec + (size_t) r * nb * 64, 0, nb);
                done |= 1u << r;
            }
        }
        ggml_barrier(params->threadpool);
    }
    for (int64_t i = a; i < b;) {
        const int64_t p = i / qn, t0 = glo + i % qn, run = std::min<int64_t>(std::min<int64_t>(qn - i % qn, b - i), sdot_seg_end(wg, t0) - t0);
        const int64_t r = p % ne11;
        if (!((done >> r) & 1)) {
            const float * xr = (const float *) ((const char *) x->data + r * x->nb[1]);
            quant_range(MD == 2, xr, rec + (size_t) r * nb * 64, 0, nb);
            done |= 1u << r;
        }
        const sdot_etile eg = sdot_etile_of(wg, eid[p], t0), eu = sdot_etile_of(wu, eid[p], t0); const uint8_t * wqg = eg.wq, * wqu = eu.wq; const uint16_t * wsg = eg.ws, * wsu = eu.ws;
        float * orow = (float *) ((char *) glu->data + p * glu->nb[1]);
        for (int64_t rt = t0; rt < t0 + run; rt++) {
            v_f32 ag, au;
            pf_next nx; nx.ext = (int) ((t0 + run - rt) * nb); nx.cold = i == a && rt == t0;
            if (pfx && i + run < b) {   // then the first tiles of the next expert
                const int64_t p2 = p + 1; const sdot_etile g2 = sdot_etile_of(wg, eid[p2 < n_used ? p2 : p], glo), v2 = sdot_etile_of(wu, eid[p2 < n_used ? p2 : p], glo);
                nx.nn = (int) (std::min<int64_t>(qn, b - i - run) * nb);
                nx.q[0] = g2.wq + (size_t) glo * nb * 256; nx.s[0] = sc_at<MD>(g2.ws, (size_t) glo * nb * 16);
                nx.q[1] = v2.wq + (size_t) glo * nb * 256; nx.s[1] = sc_at<MD>(v2.ws, (size_t) glo * nb * 16);
            }
            kern_pairx<PFD, MD>(pfx, wqg, wsg, wqu, wsu, (int) rt, rec + (size_t) r * nb * 64, (int) nb, 0, (int) nb, ag, au, nx);
            svst1_f32(p32, orow + (size_t) rt * 16, swiglu_v(ag, au, glim));
        }
        i += run;
    }
}

// one token, int8 gate and up (DeepSeek's shared expert, 5120 x 2304): one shared input row, whole tiles of both matrices side by side
static void glu_dense_q8(const struct ggml_compute_params * params, const struct ggml_tensor * gate, const struct ggml_tensor * up, struct ggml_tensor * glu) {
    const ggml_tensor * wg = gate->src[0]; const ggml_tensor * wu = up->src[0]; const ggml_tensor * x = gate->src[1];
    const int64_t K = wg->ne[0], M = wg->ne[1], nb = K / 32, N = M / 16;
    const int ith = params->ith, nth = params->nth, gsz = nth / 4, g = ith / gsz, w = ith % gsz;
    const uint8_t * xr = cmg_quant(params->threadpool, ith, nth, false, (const float *) x->data, nb);
    if (glu_overlaps(glu, x)) ggml_barrier(params->threadpool);
    int64_t glo, ghi; group_range(N, 4, g, glo, ghi);
    const int64_t ng = ghi - glo, a = glo + ng * w / gsz, b = glo + ng * (w + 1) / gsz;
    const uint8_t * wqg = (const uint8_t *) wg->data; const uint16_t * wsg = (const uint16_t *) (wqg + (size_t) N * nb * 512);
    const uint8_t * wqu = (const uint8_t *) wu->data; const uint16_t * wsu = (const uint16_t *) (wqu + (size_t) N * nb * 512);
    const float glim = glu_lim(glu);
    for (int64_t rt = a; rt < b; rt++) {
        pf_next ng, nu; ng.cold = rt == a; nu.cold = false; ng.ext = nu.ext = (int) nb;   // gate tile, up tile, next gate tile, ...
        ng.nn = (int) nb; ng.q[0] = wqu + (size_t) rt * nb * 512; ng.s[0] = wsu + (size_t) rt * nb * 16;
        if (rt + 1 < b) { nu.nn = (int) nb; nu.q[0] = wqg + (size_t) (rt + 1) * nb * 512; nu.s[0] = wsg + (size_t) (rt + 1) * nb * 16; }
        const int pfx = pfx_mode();
        const v_f32 ag = kern_kx<SDOT_PFD, 1>(pfx, wqg, wsg, (int) rt, xr, (int) nb, 0, (int) nb, ng), au = kern_kx<SDOT_PFD, 1>(pfx, wqu, wsu, (int) rt, xr, (int) nb, 0, (int) nb, nu);
        svst1_f32(svptrue_b32(), (float *) glu->data + (size_t) rt * 16, swiglu_v(ag, au, glim));
    }
}
static bool glu_q8_ok(const struct ggml_tensor * gate, const struct ggml_tensor * up, const struct ggml_tensor * glu, int nth) {
    static const bool on = !(getenv("GGML_FUSE_GLU_Q8") && atoi(getenv("GGML_FUSE_GLU_Q8")) == 0);
    const ggml_tensor * wg = gate->src[0]; const ggml_tensor * x = gate->src[1];
    const int64_t nb = wg->ne[0] / 32;
    return on && cmgq_on() && gate->op == GGML_OP_MUL_MAT && wg->type == up->src[0]->type && sdot_is_q8(wg) && sdot_is_q8(up->src[0]) && nth >= 16 &&
        nb >= 64 && nb <= CMGQ_MAX && wg->ne[1] / 16 >= nth && ggml_nelements(x) == x->ne[0] && ggml_nelements(glu) == glu->ne[0] && wg->ne[2] == 1;
}

extern "C" bool ggml_sdot_glu_eligible(const struct ggml_tensor * gate, const struct ggml_tensor * up, const struct ggml_tensor * glu, int nth) {
    static const ggml_backend_buffer_type_t bt = ggml_backend_cpu_sdot_buffer_type();
    if (!bt || nth % 4 != 0 || nth > 64) return false;
    if (gate->op != up->op || (gate->op != GGML_OP_MUL_MAT && gate->op != GGML_OP_MUL_MAT_ID)) return false;
    const ggml_tensor * wg = gate->src[0]; const ggml_tensor * wu = up->src[0]; const ggml_tensor * x = gate->src[1];
    if (!wg || !wu || !x || up->src[1] != x) return false;
    if (sdot_is_x8(wg) || sdot_is_x8(wu)) return false;   // byte experts: products of their own (x8.inc)
    const bool q8 = wg->type == GGML_TYPE_Q8_0 || wg->type == GGML_TYPE_BF16;
    for (const ggml_tensor * t : {wg, wu}) if (!t->extra || !t->buffer || t->buffer->buft != bt || (!q8 && t->type != GGML_TYPE_Q4_0 && t->type != GGML_TYPE_Q4_G64 && t->type != GGML_TYPE_MXFP4)) return false;
    if (wg->type == GGML_TYPE_MXFP4 && gate->op != GGML_OP_MUL_MAT_ID) return false;
    if (wg->type != wu->type || (wg->type == GGML_TYPE_Q4_G64 && wg->ne[0] % 64)) return false;
    for (int d = 0; d < 4; d++) if (wg->ne[d] != wu->ne[d]) return false;
    const int64_t K = wg->ne[0], M = wg->ne[1];
    if (K % 32 || M % 16 || K / 32 > 512) return false;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != 4 || gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32) return false;
    if (glu->type != GGML_TYPE_F32 || glu->nb[0] != 4 || glu->ne[0] != M) return false;
    if (q8) return glu_q8_ok(gate, up, glu, nth);
    if (gate->op == GGML_OP_MUL_MAT) {
        if (wg->ne[2] != 1) return false;
        const int64_t T = x->ne[1] * x->ne[2] * x->ne[3];
        if (T > 1) {
            // prefill (shared expert, dense FFNs): one kern_p node, gate and up tiles of a token group back to back on the same
            // records, SwiGLU epilogue (GGML_FUSE_GLU_PP=0: off)
            static const bool pp = !(getenv("GGML_FUSE_GLU_PP") && atoi(getenv("GGML_FUSE_GLU_PP")) == 0) &&
                                   !(getenv("GGML_FUSE_GLU_PP_DENSE") && atoi(getenv("GGML_FUSE_GLU_PP_DENSE")) == 0);
            if (!pp || !pk_on() || T < pk_mint() || x->ne[2] != 1 || x->ne[3] != 1) return false;
            if (glu->ne[1] != x->ne[1] || glu->ne[2] != 1 || glu->ne[3] != 1 || glu->nb[1] < (size_t) M * 4) return false;
            return true;
        }
        if (glu->ne[1] * glu->ne[2] * glu->ne[3] != 1) return false;
        return true;
    }
    const ggml_tensor * ids = gate->src[2];
    if (ids && up->src[2] == ids && ids->type == GGML_TYPE_I32 && ids->ne[1] > 1) {
        // prefill: one node runs route + quantize once and both expert matmuls with a SwiGLU epilogue (kern_p path only)
        static const bool pp = !(getenv("GGML_FUSE_GLU_PP") && atoi(getenv("GGML_FUSE_GLU_PP")) == 0);
        using TT = ggml::cpu::sdot::tensor_traits_sdot;
        if (!pp || !pk_moe_on() || pk_tg() < 1 || pk_tg() > 12 || TT::moe_priv(gate)) return false;
        if (x->ne[1] != 1 || x->ne[2] != ids->ne[1] || x->ne[3] != 1 || ids->ne[0] > 64) return false;   // one shared activation row per token
        if (glu->ne[1] != ids->ne[0] || glu->ne[2] != ids->ne[1] || glu->ne[3] != 1 || glu->nb[1] < (size_t) M * 4) return false;
        if (gate->src[1] != up->src[1]) return false;
        return true;
    }
    if (!ids || up->src[2] != ids || ids->type != GGML_TYPE_I32 || ids->ne[1] != 1 || ids->ne[0] > 16 || ids->ne[0] < 1) return false;
    if (x->ne[2] != 1 || x->ne[3] != 1 || (x->ne[1] != 1 && x->ne[1] != ids->ne[0])) return false;
    if (glu->ne[1] != ids->ne[0] || glu->ne[2] != 1 || glu->ne[3] != 1) return false;
    return true;
}

extern "C" void ggml_sdot_glu_compute(const struct ggml_compute_params * params, struct ggml_tensor * gate, struct ggml_tensor * up, struct ggml_tensor * glu) {
    if (glu->src[0] && glu->src[1]) { gate = glu->src[0]; up = glu->src[1]; }   // the matcher accepts either node order
    const bool pf = glu_pf_on();
    if (params->ith == 0) {
        static const bool dbg = getenv("GGML_FUSE_DEBUG") && atoi(getenv("GGML_FUSE_DEBUG"));
        static bool once_k[2][2] = {{false, false}, {false, false}};
        const int kg = gate->src[0]->type == GGML_TYPE_Q4_G64;
        bool & once = once_k[kg][gate->op == GGML_OP_MUL_MAT ? 0 : 1];
        if (dbg && !once) { once = true; fprintf(stderr, "glu fused (%s%s)\n", gate->op == GGML_OP_MUL_MAT ? "dense" : "moe", kg ? ", q4_g64" : ""); }
    }
    if (sdot_is_q8(gate->src[0])) { glu_dense_q8(params, gate, up, glu); return; }
    const bool g64 = gate->src[0]->type == GGML_TYPE_Q4_G64;
    if (gate->op == GGML_OP_MUL_MAT && gate->src[1]->ne[1] > 1) {
        ggml::cpu::sdot::tensor_traits_sdot::mul_mat_pk(const_cast<struct ggml_compute_params *>(params), gate, up, glu);
        return;
    }
    if (gate->op == GGML_OP_MUL_MAT_ID && gate->src[2]->ne[1] > 1) {
        if (params->ith == 0) {
            static const bool dbg = getenv("GGML_FUSE_DEBUG") && atoi(getenv("GGML_FUSE_DEBUG"));
            static bool once = false; if (dbg && !once) { once = true; fprintf(stderr, "glu fused (moe prefill, %lld tokens)\n", (long long) gate->src[2]->ne[1]); }
        }
        ggml::cpu::sdot::tensor_traits_sdot::mul_mat_id(const_cast<struct ggml_compute_params *>(params), gate, up, glu);
        return;
    }
    if (gate->op == GGML_OP_MUL_MAT) {
        if (g64) { if (pf) glu_dense_t<SDOT_PFD, 2>(params, gate, up, glu); else glu_dense_t<0, 2>(params, gate, up, glu); }
        else     { if (pf) glu_dense_t<SDOT_PFD>(params, gate, up, glu);    else glu_dense_t<0>(params, gate, up, glu); }
    } else {
        if (gate->src[0]->type == GGML_TYPE_MXFP4) { if (pf) glu_moe_t<SDOT_PFD, 4>(params, gate, up, glu); else glu_moe_t<0, 4>(params, gate, up, glu); }
        else if (g64) { if (pf) glu_moe_t<SDOT_PFD, 2>(params, gate, up, glu); else glu_moe_t<0, 2>(params, gate, up, glu); }
        else     { if (pf) glu_moe_t<SDOT_PFD>(params, gate, up, glu);    else glu_moe_t<0>(params, gate, up, glu); }
    }
}

extern "C" bool ggml_sdot_ra_on(void) { return ra_kb() > 0; }
extern "C" bool ggml_sdot_ra_begin(uint64_t uid, int nth) {
    ra_stream & R = tl_ra;
    if (uid != 0 && R.uid == uid && R.nth == nth) { R.cur = 0; return false; }
    R.v.clear(); R.total = 0; R.uid = uid; R.nth = nth; R.cur = 0;
    return true;
}
extern "C" void ggml_sdot_ra_add(const struct ggml_tensor * gate, const struct ggml_tensor * up, int ith, int nth) {
    const struct ggml_tensor * a = gate->src[0], * x = gate->src[1];
    if (!a || !x || !a->extra || !a->buffer || a->buffer->buft != ggml_backend_cpu_sdot_buffer_type() || ggml_nelements(x) != x->ne[0]) return;
    if ((a->type != GGML_TYPE_Q4_G64 && a->type != GGML_TYPE_Q4_0) || a->ne[2] != 1 || nth % 4 || nth < 16 || nth > 64 || !cmgq_on()) return;
    const int64_t nb = a->ne[0] / 32, N = (a->ne[1] + 15) / 16; if (nb < 64 || nb > CMGQ_MAX) return;
    const int gsz = nth / 4, g = ith / gsz, w = ith % gsz; int64_t glo, ghi; group_range(N, 4, g, glo, ghi);
    const int64_t U = (ghi - glo) * nb; const bool g64 = sdot_is_g64(a);
    auto us = [&](int ww) { const int64_t v = U * ww / gsz; return g64 ? v & ~(int64_t) 1 : v; };
    ra_stream::seg s = {}; s.q0 = a->data; s.n = us(w + 1) - us(w); s.np = up ? 2 : 1; s.pos = tl_ra.total;
    if (s.n <= 0) return;
    for (int r = 0; r < s.np; r++) {
        const uint8_t * q = (const uint8_t *) (r ? up->src[0] : a)->data;
        s.q[r] = q + (size_t) (glo * nb + us(w)) * 256; s.s[r] = (const uint16_t *) (q + (size_t) N * nb * 256) + (size_t) (glo * nb + us(w)) * 16;
    }
    tl_ra.v.push_back(s); tl_ra.total += s.n * s.np;
}

extern "C" void ggml_sdot_prefetch_start(const struct ggml_tensor * op, int ith, int nth, int lines) {
    const struct ggml_tensor * a = op->src[0], * x = op->src[1];
    if (!a || !x || !a->extra || a->buffer == nullptr || a->buffer->buft != ggml_backend_cpu_sdot_buffer_type()) return;
    if (a->ne[2] != 1 || ggml_nelements(x) != x->ne[0] || nth % 4 != 0 || nth > 64 || a->type == GGML_TYPE_MXFP4) return;
    const int64_t nb = a->ne[0] / 32, N = (a->ne[1] + 15) / 16; const bool q8 = sdot_is_q8(a);
    const int gsz = nth / 4, g = ith / gsz, w = ith % gsz;
    int64_t glo, ghi; group_range(N, 4, g, glo, ghi);
    const int64_t u0 = glo * nb + (((ghi - glo) * nb * w / gsz) & ~(int64_t) 1), WB = q8 ? 512 : 256, end = ghi * nb;   // the split of the stream-K matvecs
    const char * wq = (const char *) a->data, * ws = wq + (size_t) N * nb * WB;
    for (int64_t i = 0; i < lines * 256 / WB && u0 + i < end; i++) { PF2(wq + (u0 + i) * WB); if (WB > 256) PF2(wq + (u0 + i) * WB + 256); }
    for (int64_t i = 0; i < lines / 8 + 1; i++) PF2(ws + u0 * 32 + i * 256);
}

extern "C" long ggml_sdot_prefetch(const struct ggml_tensor * op, int ith, int nth) {
    const struct ggml_tensor * src0 = op->src[0];
    if (!src0 || !src0->extra || src0->buffer == nullptr || src0->buffer->buft != ggml_backend_cpu_sdot_buffer_type()) return 0;
    if (ith == 0) return 0;
    const int64_t K = src0->ne[0], M = src0->ne[1], nb = K / 32, N = (M + 15) / 16;
    const bool q8 = sdot_is_q8(src0);
    const int64_t tile_b = nb * (q8 ? 512 : 256), scale_b = nb * 32;
    const int G = sdot_groups(nth), gsz = nth / G, g = ith / gsz, w = ith % gsz;
    int64_t glo, ghi; group_range(N, G, g, glo, ghi);
    const int np = gsz - (g == 0 ? 1 : 0), pidx = w - (g == 0 ? 1 : 0);
    if (np <= 0 || pidx < 0 || ghi <= glo) return 0;
    const int64_t data_lines = (ghi - glo) * tile_b / 256, scale_lines = ((ghi - glo) * scale_b + 255) / 256;
    const int64_t per = data_lines + scale_lines;
    int32_t eids[16]; int ne_act = 0;
    if (op->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * ids = op->src[2];
        const int64_t n_used = ids->ne[0], n_tok = ids->ne[1];
        if (n_tok * n_used > 64 || ids->type != GGML_TYPE_I32) return 0;
        for (int64_t tk = 0; tk < n_tok; tk++)
            for (int64_t sl = 0; sl < n_used; sl++) {
                const int32_t e = *(const int32_t *) ((const char *) ids->data + tk * ids->nb[1] + sl * ids->nb[0]);
                if (e < 0 || e >= src0->ne[2]) return 0;
                bool seen = false; for (int i = 0; i < ne_act; i++) seen |= eids[i] == e;
                if (!seen && ne_act < 16) eids[ne_act++] = e;
            }
    } else if (op->op == GGML_OP_MUL_MAT) {
        eids[0] = 0; ne_act = 1;
    } else return 0;
    static const int64_t cap = (getenv("GGML_WPF_CAP_KB") ? atoll(getenv("GGML_WPF_CAP_KB")) : 4096) * 1024 / 256;   // lines per CMG
    int64_t total = per * ne_act;
    if (total > cap) total = cap;
    const int64_t lo = total * pidx / np, hi = total * (pidx + 1) / np;
    for (int64_t i = lo; i < hi; i++) {
        const int64_t ei = i / per, off = i % per;
        const sdot_etile et = sdot_etile_of(src0, op->op == GGML_OP_MUL_MAT_ID ? eids[ei] : 0, glo);
        const uint8_t * a = off < data_lines ? et.wq + glo * tile_b + off * 256
                                             : (const uint8_t *) et.ws + glo * scale_b + (off - data_lines) * 256;
        __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(a));
    }
    return hi - lo;
}

// ---------------------------------------------------------------- static decode engine, stage 1: persistent MoE FFN sublayer
namespace moe_engine {
constexpr int GMAX = 4, KMAX = 8192, EMAX = 512, FMAX = 4096, NUSED = 16;
// mixer half (delta-net layer): in_proj rows (qkv + z), conv channels, GDN output, ssm_out row tiles
constexpr int MX_QKVZ = 16384, MX_CONV = 12288, MX_O = 8192, MX_T = KMAX / 16, MX_KC = 4;

// counters and release flags each on their own 256 B line: dsR, one shared line for 48 spinners across 4 CMGs cost 325 us per
// 3 syncs (514 us at 48 threads vs 189 us at 24)
struct alignas(256) line_i { std::atomic<int> v{0}; char pad[252]; };
struct bar { line_i cnt, gen; };

}  // namespace moe_engine

struct ggml_sdot_moe_ctx {
    int nth, G, gsz;
    moe_engine::bar gbar;                   // the CMG leaders (hierarchical global barrier)
    moe_engine::bar cbar[moe_engine::GMAX]; // per CMG group: arrival, and the release of a CMG-only sync
    moe_engine::line_i grel[moe_engine::GMAX]; // per CMG: release of a global sync, set by its leader
    alignas(256) float logits[moe_engine::EMAX];
    alignas(256) float shg;                 // shared-expert gate logit
    alignas(256) float hs[moe_engine::FMAX];                              // shared expert SwiGLU output
    alignas(256) float he[moe_engine::NUSED][moe_engine::FMAX];           // routed experts' SwiGLU outputs, by selection slot
    alignas(256) float part[moe_engine::GMAX][moe_engine::KMAX];          // per-CMG partial outputs
    alignas(256) float ys[moe_engine::KMAX];                              // shared expert's down projection (weighted)
    // hc mix op: per-thread K-split partials of the down/inject matmul (up to 3 tile segments each) and the SiLU'd lo vector
    // one 256 B line per thread: partials and their tile numbers (were packed: 21 threads' tile numbers per line, written by all CMGs)
    struct alignas(256) hpl { float v[3][16]; int t[3]; } hp[256];
    alignas(256) float hfull[64][16];   // down tiles computed whole by one thread
    alignas(256) float hlov[4][1024];   // GGML_HC_RED_CMG: the CMG's reduced, SiLU'd lo vector
    // the same for the hc mix of 2..4 tokens at once (hc_mix_core_nt: verify passes)
    struct alignas(256) hplt { float v[8][3][16]; int t[3]; } hpt[256];
    alignas(256) float hfullt[8][64][16];
    // MoE phase C: the routed experts' h and the shared expert's, quantized once per CMG (split over its threads)
    alignas(256) uint8_t hq[moe_engine::GMAX][(moe_engine::NUSED + 1) * (moe_engine::FMAX / 32) * 64];
    alignas(256) float hlo[1024];
    alignas(256) float fmix[moe_engine::KMAX + 64];
    // x quantized once per CMG (split over its threads, CMG-only sync); dsSL: every thread quantizing all of x took 3-4 us
    alignas(256) uint8_t xq[moe_engine::GMAX][moe_engine::KMAX / 32 * 64];
    alignas(256) uint8_t xqh[moe_engine::GMAX][16384 / 32 * 64];   // the same for a hyper-connection mix wider than KMAX (Qwen3.8-Flash-Next: 4 x 2560)
    // and a float copy of x per CMG for the router's F32 dot products: x was written by all 48 threads (hc mix up phase), so its
    // 256 B lines sit modified in other CMGs' caches; each router thread pulled all 32 of them across (dsSU: A2 11 us mean, and
    // prefetching the router row changed nothing)
    alignas(256) float xf[moe_engine::GMAX][moe_engine::KMAX];
    // phase B work items handed out per CMG (dsSL: static split, threads 10.9-24.7 us, 9.7 us mean wait after)
    struct alignas(256) ctr { std::atomic<int64_t> v; } bctr[moe_engine::GMAX];
    // routers whose rows were moved to the HBM of the CMG reading them in phase A (host F32, first-touched by the loader)
    const void * placed[512]; int nplaced;   // FFN half node: the hc mix output (mixed vector, then the inject logits)
    // GGML_MOE_PROF=1: per-thread time per phase (timer ticks), each thread on its own 256 B line
    bool prof; int64_t ncalls;
    // expert parallelism (ggml-xgroup.h): nodes in the group, this node's rank
    int xg_n, xg_r;
    static constexpr int NH = 16384; uint32_t hist[NH];   // thread 0's per-call duration (ticks), first NH calls
    struct alignas(256) pl { uint64_t t[18]; } pt[256];
    // mixer half node (delta-net layer): in_proj output (qkv rows, then z), beta/alpha, conv + silu output (q, k L2-normalized, then
    // v), GDN output, its gated norm quantized once per CMG, ssm_out K-chunk partials; recurrent states already moved to the CMGs
    alignas(256) float mqkvz[moe_engine::MX_QKVZ];
    alignas(256) float mba[256];
    alignas(256) float mcv[moe_engine::MX_CONV];
    alignas(256) float mo[moe_engine::MX_O];
    alignas(256) uint8_t moq[moe_engine::GMAX][moe_engine::MX_O / 32 * 64];
    alignas(256) float mpart[moe_engine::MX_T][moe_engine::MX_KC][16];
    const void * mplaced[1024]; int nmplaced;
    int64_t mcalls; struct alignas(256) mpl { uint64_t t[11]; } mpt[256];
};

namespace moe_engine {
// spin with sched_yield() every GGML_HBAR_YIELD spins (default 4096, as ggml's barriers; 0 = never). dsZ: without it 0.5% of
// calls took 18-60 ms (55% of all time) while the graph, whose barriers yield, had none: a task woken on a spinning core
// otherwise waits for the 10 ms tick (HZ=100, sched_wakeup_granularity 15 ms) to preempt it
static int spin_yield_n() {
    static const int v = [] { const char * e = getenv("GGML_HBAR_YIELD"); return e ? atoi(e) : 4096; }();
    return v;
}
static inline void spin(unsigned & n) {
    __asm__ volatile("yield" ::: "memory");
    const int y = spin_yield_n();
    if (y > 0 && ++n >= (unsigned) y) { n = 0; sched_yield(); }
}
static inline void wait(bar & b, int n) {   // flat barrier over n threads (a CMG's own threads)
    const int g = b.gen.v.load(std::memory_order_acquire);
    if (b.cnt.v.fetch_add(1, std::memory_order_acq_rel) == n - 1) {
        b.cnt.v.store(0, std::memory_order_relaxed);
        b.gen.v.store(g + 1, std::memory_order_release);
    } else {
        unsigned sp = 0;
        while (b.gen.v.load(std::memory_order_acquire) == g) spin(sp);
    }
}

// global barrier: the CMG's threads arrive on its own counter; its last arrival meets the other CMGs' last arrivals on the
// global counter, then releases its CMG through the CMG's own flag. Spinners only read lines of their own CMG.
static inline void wait_all(ggml_sdot_moe_ctx * c, int ith) {
    const int g = ith / c->gsz;
    bar & cb = c->cbar[g]; line_i & rel = c->grel[g];
    const int r = rel.v.load(std::memory_order_acquire);
    if (cb.cnt.v.fetch_add(1, std::memory_order_acq_rel) == c->gsz - 1) {
        cb.cnt.v.store(0, std::memory_order_relaxed);
        wait(c->gbar, c->G);
        rel.v.store(r + 1, std::memory_order_release);
    } else {
        unsigned sp = 0;
        while (rel.v.load(std::memory_order_acquire) == r) spin(sp);
    }
}

static inline uint64_t tick() { uint64_t v; __asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(v) :: "memory"); return v; }
// phase marks: P(k) adds the time since the previous mark to slot k of this thread
// GGML_MOE_PROF_SKIP=N (default 400): the engine phase tables count only calls after each thread's first N engine calls (dsXN:
// the first decode token's calls, with the one-time router page moves, took 2-4 ms each and inflated every phase mean ~20 us)
static inline bool moe_prof_live() {
    static const long skip = [] { const char * e = getenv("GGML_MOE_PROF_SKIP"); return e ? atol(e) : 400L; }();
    static thread_local long n = 0;
    return ++n > skip;
}
// GGML_MOE_PROF_TOK=N (0: all): only calls with N tokens; GGML_MOE_PROF_AT=N: the tables also after N such calls (a server whose end is a kill prints nothing at exit)
static inline bool moe_prof_tok(int nt) { static const int n = [] { const char * e = getenv("GGML_MOE_PROF_TOK"); return e ? atoi(e) : 0; }(); return (!n || n == nt) && moe_prof_live(); }
static inline int64_t moe_prof_at() { static const int64_t n = [] { const char * e = getenv("GGML_MOE_PROF_AT"); return e ? atoll(e) : 0ll; }(); return n; }
// GGML_ITEM_PROF=1 (with GGML_MOE_PROF=1): time per work item inside the phases, by kind and by order within the call, all threads.
// dsZz17: the expert kernel alone runs a 256 B line in 21 / 23 / 31 cycles (L1 / L2 / HBM, 48 threads); phase B takes ~60
struct alignas(256) itprof { uint64_t t[10][16], n[10][16]; };
static itprof g_itp[256];
static bool item_prof() {
    static const bool v = [] {
        const char * e = getenv("GGML_ITEM_PROF"); if (!e || !atoi(e)) return false;
        atexit([] {
            static const char * nm[10] = { "B: tile pair (kernel + swiglu + store)", "B: counter, own CMG", "B: counter, other CMGs", "C: down tiles of an expert", "C: shared expert's down tiles",
                                           "hc: x norm + quantize (CMG share)", "hc: wait after quantize", "hc: down segment kernel", "hc: up kernel", "hc: up combine (x, gw, sigmoid)" };
            uint64_t f; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
            fprintf(stderr, "ITEM_PROF: mean us per item by order in the call (all threads; count relative to the first), then the sum per call\n");
            for (int k = 0; k < 10; k++) {
                uint64_t t[16] = {}, n[16] = {}; for (auto & p : g_itp) for (int i = 0; i < 16; i++) { t[i] += p.t[k][i]; n[i] += p.n[k][i]; }
                if (!n[0]) continue;
                double sum = 0; fprintf(stderr, "ITEM %-40s", nm[k]);
                for (int i = 0; i < 16; i++) if (n[i]) { const double u = t[i] * 1e6 / f / n[i], w = (double) n[i] / n[0]; sum += u * w; if (w > 0.995) fprintf(stderr, " %.2f", u); else fprintf(stderr, " %.2f(%.0f%%)", u, 100 * w); }
                fprintf(stderr, " | %.2f\n", sum);
            }
        });
        return true;
    }();
    return v;
}
#define ITB uint64_t it_ = ip ? tick() : 0
#define ITE(k, i) do { if (ip) { const uint64_t e_ = tick(); int i_ = (int) (i); if (i_ > 15) i_ = 15; g_itp[ith].t[k][i_] += e_ - it_; g_itp[ith].n[k][i_]++; it_ = e_; } } while (0)
#define P(k) do { if (pr) { const uint64_t t_ = tick(); c->pt[ith].t[k] += t_ - t_last; t_last = t_; } } while (0)

static inline float dot_f32(const float * a, const float * b, int64_t n) {
    const svbool_t pt = svptrue_b32();
    svfloat32_t s0 = svdup_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    const int64_t vl = svcntw();
    int64_t i = 0;
    // a (the router row, cold in HBM) prefetched 8 lines (2 KB) ahead: without it the row streamed at ~4 GB/s per thread, one miss at
    // a time (dsST: phase A2, 8 router rows per thread, 10.8 us mean, 21 us for the slowest thread; 2 MB per layer)
    // dsTK: tg128 @ d256 93.7 with GGML_DOT_PFD=32 GGML_GDN_PFD=16 vs 93.7 with both 0 (mirrored): no effect, both default 0
    // GGML_DOT_PFD: prefetch distance in 256 B lines, paced one line per iteration (dsTH: 256 bulk L2 requests per thread at node
    // entry changed nothing, most of them dropped; the router rows still stream at ~3 GB/s per thread with 8 lines)
    // dsTJ: L1 prefetches (pldl1keep) 8-48 lines ahead all ran the same: the L1 miss queue caps them. The SDOT kernels that stream at
    // 13+ GB/s per thread use pldl2strm, tracked by the CMG's L2: same here, started at once for the first pfd lines, then one per step
    static const int64_t pfd = [] { const char * e = getenv("GGML_DOT_PFD"); return (int64_t) (e ? atoi(e) : 0); }();
    for (int64_t j = 0; j < pfd * 64 && j < n; j += 64) PF2(a + j);
    for (; i + 4 * vl <= n; i += 4 * vl) {
        PF2(a + i + pfd * 64);
        s0 = svmla_f32_x(pt, s0, svld1_f32(pt, a + i), svld1_f32(pt, b + i));
        s1 = svmla_f32_x(pt, s1, svld1_f32(pt, a + i + vl), svld1_f32(pt, b + i + vl));
        s2 = svmla_f32_x(pt, s2, svld1_f32(pt, a + i + 2 * vl), svld1_f32(pt, b + i + 2 * vl));
        s3 = svmla_f32_x(pt, s3, svld1_f32(pt, a + i + 3 * vl), svld1_f32(pt, b + i + 3 * vl));
    }
    for (; i < n; i += vl) { const svbool_t pg = svwhilelt_b32_s64(i, n); s0 = svmla_f32_m(pg, s0, svld1_f32(pg, a + i), svld1_f32(pg, b + i)); }
    return svaddv_f32(pt, svadd_f32_x(pt, svadd_f32_x(pt, s0, s1), svadd_f32_x(pt, s2, s3)));
}

struct wmat { const uint8_t * wq; const uint16_t * ws; int nb; int N; };   // one SDOT matrix (one expert): tiles of 16 rows
// GGML_ORACLE=<bits> (experiment, the output is garbage): what would decode cost if every weight were in L2 when it is read, as with a
// perfect prefetch running ahead of the compute? Every layer reads the first layer's tensor of the same name, so the weights are
// reused from token step to token step and stay in L2. 1: hc mix weights, 2: delta-net projections, shared expert and router,
// 8: experts (expert index mod 8), 16: fold the row tiles (oracle_rt()): without it a layer reads ~40 MB, more than the 32 MB of L2
// (dsZz14: the shared weights were evicted within a layer, no bound). 32: no change of data, the cost of the lookup alone. Same instructions, loads and sharing between threads
static const int g_oracle = getenv("GGML_ORACLE") ? atoi(getenv("GGML_ORACLE")) : 0;
static const ggml_tensor * oracle_find(const ggml_tensor * t) {
    static thread_local std::unordered_map<const void *, const ggml_tensor *> tl;   // by data: engines may pass copies of the header
    const auto it = tl.find(t->data);
    if (it != tl.end()) return it->second;
    static std::mutex mu; static std::map<std::string, ggml_tensor> first;
    std::lock_guard<std::mutex> lock(mu);
    const char * n = t->name;
    const int cls = strstr(n, "hc_") ? 1 : strstr(n, "_exps") ? 8 : 2;
    const ggml_tensor * r = t;
    if (g_oracle & cls) {
        const char * p = strncmp(n, "blk.", 4) == 0 ? strchr(n + 4, '.') : nullptr;
        const std::string key = (p ? std::string(p) : std::string("?")) + "/" + std::to_string(t->type) + "/" + std::to_string(t->ne[0]) + "/" + std::to_string(t->ne[1]) + "/" + std::to_string(t->ne[2]);
        const auto ins = first.emplace(key, *t);
        if (ins.second) fprintf(stderr, "GGML_ORACLE class %d: %s stands for all %s (%.2f MiB)\n", cls, n, key.c_str(), ggml_nbytes(t) / 1048576.0);
        r = &ins.first->second;
    }
    tl.emplace(t->data, r);
    return r;
}
static inline const ggml_tensor * oracle(const ggml_tensor * t) { return __builtin_expect(g_oracle != 0, 0) && t ? oracle_find(t) : t; }

static inline wmat mat(const ggml_tensor * t, int64_t e, int64_t rt = 0) {   // rt: a tile of the part that will be read (sdot_etile_of)
    if (__builtin_expect(g_oracle != 0, 0)) {
        t = oracle_find(t);
        if ((g_oracle & 8) && t->ne[2] > 1) e &= 7;
    }
    const int nb = (int) (t->ne[0] / 32), N = (int) ((t->ne[1] + 15) / 16);
    const sdot_etile et = sdot_etile_of(t, e, rt);
    return { et.wq, et.ws, nb, N };
}

// expert e's gate and up matrices: separate tensors, or the two row halves of the merged gate_up (up tile t = merged tile Nf + t)
static inline void gate_up_of(const ggml_sdot_moe_layer * L, int64_t e, wmat & mg, wmat & mu, int64_t rt) {
    mg = mat(L->gate, e, rt);
    if (L->up) { mu = mat(L->up, e, rt); return; }
    const int Nf = mg.N / 2; const wmat m2 = mat(L->gate, e, Nf + rt);
    mu = { m2.wq + (size_t) Nf * mg.nb * 256, m2.ws + (size_t) Nf * mg.nb * 16, mg.nb, Nf };
    mg.N = Nf;
}

// Phase A's data (this thread's router rows and shared-expert gate/up tile pairs, the split decode_t uses) pulled into L2 ahead of
// time: the FFN half node calls it before its hc mix, so the reads overlap the mix. dsSR (in the model): phase A 13.4-14.3 us,
// slowest thread 19-23 us, then 18-20 us of wait; in the test, with the router hot in L2, 3 + 3 us.
static void prefetch_phase_a(const ggml_sdot_moe_layer * L, int ith, int nth) {
    const int64_t K = L->router->ne[0], E = L->router->ne[1], Fs = L->sh_gate ? L->sh_gate->ne[1] : 0;
    const int nbx = (int) (K / 32);
    static const int64_t a_rw = [] { const char * e = getenv("GGML_MOE_A_RW"); const int v = e ? atoi(e) : 1; return (int64_t) (v < 1 ? 1 : v > 16 ? 16 : v); }();   // same split as phase A
    const int64_t rb = K * 4 * a_rw, sb = (int64_t) nbx * 2 * (256 + 32);
    const int64_t Ns = Fs / 16, total = Ns * sb + E * rb + (L->sh_gate_inp ? rb : 0);
    const int64_t lo = total * ith / nth, hi = total * (ith + 1) / nth;
    auto pf = [](const void * p, size_t n) {
        const char * a = (const char *) p;
        for (size_t o = 0; o < n; o += 256) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(a + o));
    };
    for (int64_t i = 0, off = 0; i < Ns; i++, off += sb) {
        if (off < lo || off >= hi) continue;
        const wmat mg = mat(L->sh_gate, 0), mu = mat(L->sh_up, 0);
        pf(mg.wq + (size_t) i * nbx * 256, (size_t) nbx * 256); pf(mg.ws + (size_t) i * nbx * 16, (size_t) nbx * 32);
        pf(mu.wq + (size_t) i * nbx * 256, (size_t) nbx * 256); pf(mu.ws + (size_t) i * nbx * 16, (size_t) nbx * 32);
    }
    const int64_t r0 = Ns * sb;
    for (int64_t e = 0; e < E; e++) {
        const int64_t off = r0 + e * rb;
        if (off < lo || off >= hi) continue;
        pf((const char *) L->router->data + e * L->router->nb[1], (size_t) K * 4);
    }
}

// GGML_MOE_ROUTER_Q8=1 (test, default off): the f32 router (256 x 2048, 2 MB per layer) as an int8 SDOT matrix (q8_0 per 32,
// 0.53 MB), read by kern_k at tile speed. The f32 rows stream at 3-5 GB/s per thread through dot_f32 (phase A, dsST/dsTG/dsTH); the
// top-8 selection sees logits with ~0.3% weight rounding. Converted once per router, on its first call (a copy beside the f32 one)
// the nu largest of E logits, largest first, the first of equals first. Blocks of 16 without a candidate are passed over: a scalar pass over 512 logits took 5 us a token, in every thread
static inline int top_logits(const float * lg, int64_t E, int nu, int32_t * sel, float * tv) {
    int n = 0; const svbool_t p32 = svptrue_b32();
    const auto one = [&](int64_t e) {
        const float v = lg[e]; if (n == nu && !(v > tv[nu - 1])) return;
        int q = n < nu ? n++ : nu - 1;
        while (q > 0 && v > tv[q - 1]) { tv[q] = tv[q - 1]; sel[q] = sel[q - 1]; q--; }
        tv[q] = v; sel[q] = (int32_t) e;
    };
    int64_t e = 0; for (; e < E && (n < nu || e % 16); e++) one(e);
    for (; e + 16 <= E; e += 16) { if (svptest_any(p32, svcmpgt_n_f32(p32, svld1_f32(p32, lg + e), tv[nu - 1]))) for (int j = 0; j < 16; j++) one(e + j); }
    for (; e < E; e++) one(e);
    return n;
}
// GGML_MOE_ROUTER_BF16 (default 1): an f32 router whose weights are all bf16 numbers (the model's own format) is read from a bf16 copy: the same logits from half the bytes
struct router_bf { const void * key; uint16_t * w; };   // w: null if the weights need more bits
static router_bf g_rbf[512]; static std::atomic<int> g_nrbf{0}; static std::mutex g_rbf_mx;
static const uint16_t * router_bf_get(const ggml_tensor * r) {
    static const bool on = !(getenv("GGML_MOE_ROUTER_BF16") && atoi(getenv("GGML_MOE_ROUTER_BF16")) == 0); if (!on) return nullptr;
    const int n = g_nrbf.load(std::memory_order_acquire); for (int i = 0; i < n; i++) if (g_rbf[i].key == r->data) return g_rbf[i].w;
    std::lock_guard<std::mutex> lk(g_rbf_mx);
    const int n2 = g_nrbf.load(std::memory_order_relaxed); for (int i = 0; i < n2; i++) if (g_rbf[i].key == r->data) return g_rbf[i].w;
    if (n2 >= 512 || r->type != GGML_TYPE_F32) return nullptr;
    const int64_t K = r->ne[0], E = r->ne[1]; bool ok = true; uint32_t lo = 0;
    for (int64_t e = 0; e < E; e++) { const uint32_t * x = (const uint32_t *) ((const char *) r->data + e * r->nb[1]); for (int64_t k = 0; k < K; k++) lo |= x[k] & 0xffff; }
    ok = lo == 0; uint16_t * w = ok ? (uint16_t *) aligned_alloc(65536, ((size_t) (K * E) * 2 + 65535) & ~(size_t) 65535) : nullptr;
    if (w) for (int64_t e = 0; e < E; e++) { const uint32_t * x = (const uint32_t *) ((const char *) r->data + e * r->nb[1]); for (int64_t k = 0; k < K; k++) w[e * K + k] = (uint16_t) (x[k] >> 16); }
    if (n2 == 0) GGML_LOG_INFO("%s: routers %s\n", __func__, w ? "as bf16, exact" : "stay f32");
    g_rbf[n2] = { r->data, w }; g_nrbf.store(n2 + 1, std::memory_order_release); return w;
}
// one row against NT tokens, added up in the order of dot_f32: the same bits
template <int NT> static inline void dot_bf(const uint16_t * a, const float * const * b, int64_t n, float * out) {
    const svbool_t pt = svptrue_b32(); const int64_t vl = svcntw();
    v_f32 s[4][4]; static_assert(NT <= 4, "registers");
    for (int t = 0; t < NT; t++) for (int j = 0; j < 4; j++) s[t][j] = svdup_n_f32(0);
    int64_t i = 0;
    for (; i + 4 * vl <= n; i += 4 * vl) for (int j = 0; j < 4; j++) {
        const v_f32 w = svreinterpret_f32_u32(svlsl_n_u32_x(pt, svld1uh_u32(pt, a + i + j * vl), 16));
        for (int t = 0; t < NT; t++) s[t][j] = svmla_f32_x(pt, s[t][j], w, svld1_f32(pt, b[t] + i + j * vl));
    }
    for (; i < n; i += vl) { const svbool_t pg = svwhilelt_b32_s64(i, n); const v_f32 w = svreinterpret_f32_u32(svlsl_n_u32_x(pt, svld1uh_u32(pg, a + i), 16));
        for (int t = 0; t < NT; t++) s[t][0] = svmla_f32_m(pg, s[t][0], w, svld1_f32(pg, b[t] + i)); }
    for (int t = 0; t < NT; t++) out[t] = svaddv_f32(pt, svadd_f32_x(pt, svadd_f32_x(pt, s[t][0], s[t][1]), svadd_f32_x(pt, s[t][2], s[t][3])));
}
static bool router_q8_on() {
    static const bool v = getenv("GGML_MOE_ROUTER_Q8") && atoi(getenv("GGML_MOE_ROUTER_Q8")) != 0;
    return v;
}
struct router_q8 { const void * key; wmat m; };
static router_q8 g_rq8[512];
static std::atomic<int> g_nrq8{0};
static std::mutex g_rq8_mx;
static const wmat * router_q8_get(const ggml_tensor * r) {
    const int n = g_nrq8.load(std::memory_order_acquire);
    for (int i = 0; i < n; i++) if (g_rq8[i].key == r->data) return &g_rq8[i].m;
    std::lock_guard<std::mutex> lk(g_rq8_mx);
    const int n2 = g_nrq8.load(std::memory_order_relaxed);
    for (int i = 0; i < n2; i++) if (g_rq8[i].key == r->data) return &g_rq8[i].m;
    if (n2 >= 512 || r->type != GGML_TYPE_F32 || r->ne[0] % 32 || r->ne[1] % 16) return nullptr;
    const int64_t K = r->ne[0], E = r->ne[1], nb = K / 32, N = E / 16;
    uint8_t * wq = (uint8_t *) aligned_alloc(256, (size_t) N * nb * (512 + 32) + 256);
    uint16_t * ws = (uint16_t *) (wq + (size_t) N * nb * 512);
    for (int64_t row = 0; row < E; row++) {
        const float * src = (const float *) ((const char *) r->data + row * r->nb[1]);
        const int64_t rt = row / 16, rr = row % 16;
        for (int64_t bk = 0; bk < nb; bk++) {
            float amax = 0; for (int j = 0; j < 32; j++) amax = std::max(amax, fabsf(src[bk * 32 + j]));
            const float d = amax / 127.0f, id = d > 0 ? 1.0f / d : 0.0f;
            const ggml_fp16_t dh = GGML_FP32_TO_FP16(d);
            memcpy(&ws[(size_t) (rt * nb + bk) * 16 + rr], &dh, 2);
            uint8_t * wt = wq + (size_t) (rt * nb + bk) * 512;
            for (int g = 0; g < 8; g++) for (int j = 0; j < 4; j++)
                wt[64 * g + 4 * rr + j] = (uint8_t) (int8_t) lrintf(src[bk * 32 + 4 * g + j] * id);
        }
    }
    g_rq8[n2] = { r->data, { wq, ws, (int) nb, (int) N } };
    g_nrq8.store(n2 + 1, std::memory_order_release);
    return &g_rq8[n2].m;
}

// whole experts shared out over a group of nodes (p042: right, but no gain for Qwen4-35B-A3B): only with GGML_XG_EXPERTS=1
static bool xg_experts_on() { static const bool v = getenv("GGML_XG_EXPERTS") && atoi(getenv("GGML_XG_EXPERTS")) != 0; return v; }
// tensor parallelism: every thread has written its tiles of this node's part (n floats) to ggml_xg_send_buf(round); after this the parts of all nodes can be read, in the nodes' order
// GGML_TP_F16 (default 1, like GGML_XG_F16 for the sums of ggml-xgroup.cpp): 16-bit floats on the wire. Four users' parts are 41 kB as floats, sent to three nodes each: 10 us of the card's time alone, 84 times a pass.
// Every node adds its own part as sent, so all get the same bits
static bool tp_half() { static const bool v = !(getenv("GGML_TP_F16") && atoi(getenv("GGML_TP_F16")) == 0); return v; }
static inline v_f32 tp_get(const void * b, int64_t at) {
    const svbool_t p32 = svptrue_b32();
    return tp_half() ? svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, (const uint16_t *) b + at))) : svld1_f32(p32, (const float *) b + at);
}
static inline void tp_put(void * b, int64_t at, v_f32 v) {
    const svbool_t p32 = svptrue_b32();
    if (tp_half()) svst1h_u32(p32, (uint16_t *) b + at, svreinterpret_u32_f16(svcvt_f16_f32_x(p32, v))); else svst1_f32(p32, (float *) b + at, v);
}
struct tp_parts { const void * p[16]; int n; v_f32 sum(int64_t at) const { const svbool_t p32 = svptrue_b32(); v_f32 v = tp_get(p[0], at); for (int q = 1; q < n; q++) v = svadd_f32_x(p32, v, tp_get(p[q], at)); return v; } };
static tp_parts tp_exchange(ggml_sdot_moe_ctx * c, uint64_t round, size_t n, int ith, uint64_t * sent = nullptr) {
    wait_all(c, ith);
    if (ith == 0) ggml_xg_post(n * (tp_half() ? 2 : 4)); else while (ggml_xg_next() == round) __asm__ volatile("yield");   // the next call of this node reads the round anew
    if (sent) *sent = tick();
    tp_parts r; r.n = c->xg_n; for (int q = 0; q < r.n; q++) r.p[q] = ggml_xg_wait(q, round);
    return r;
}
// a per-expert (or per-tensor) factor of a weight, 1 without one (NVFP4: the ".scale" tensors)
static inline float wscale(const ggml_tensor * t, int64_t e) { return !t || t->ne[1] > 1 ? 1.0f : ((const float *) t->data)[t->ne[0] > 1 ? e : 0]; }
// the same for the 16 rows of row tile rt, for factors per row and expert ([M, E]), too
static inline __attribute__((always_inline)) v_f32 wscale_v(const ggml_tensor * t, int64_t e, int64_t rt) {
    return t->ne[1] > 1 ? svld1_f32(svptrue_b32(), (const float *) t->data + e * t->ne[0] + rt * 16) : svdup_n_f32(wscale(t, e));
}
// MD: the experts' format, MS: the shared expert's (both read the same x records: MS != MD only for formats with a record per 32 values)
template <int MD, int PFD, int MS = MD>
static void decode_t(ggml_sdot_moe_ctx * c, const ggml_sdot_moe_layer * L, const float * x, float * y, int ith) {
    const int nth = c->nth, G = c->G, gsz = c->gsz, g = ith / gsz, w = ith % gsz;
    const int64_t K = L->router->ne[0], E = L->router->ne[1], F = L->up ? L->gate->ne[1] : L->gate->ne[1] / 2;
    const int64_t Fs = L->sh_gate ? L->sh_gate->ne[1] : 0;
    const int nbx = (int) (K / 32);
    const svbool_t p32 = svptrue_b32();
    const bool pr = c->prof && moe_prof_tok(1); uint64_t t_last = pr ? tick() : 0;
    const uint64_t t_call = t_last;
    if (pr && ith == 0) c->ncalls++;

    // GGML_MOE_RPF=1 (default 0): this thread's phase-A router rows requested into L2 before quant x and its CMG sync. dsTG: the router
    // rows (64 KB per thread, contiguous) streamed at ~4.6 GB/s per thread (A2 14.3 us mean, 26.4 us slowest, then 21.8 us of wait),
    // while the SDOT tiles with their deep software prefetch run at 15+ GB/s per thread: dot_f32 only prefetches 2 KB ahead
    static const bool rpf = getenv("GGML_MOE_RPF") && atoi(getenv("GGML_MOE_RPF")) != 0;   // dsTH: no gain (bulk requests dropped), default off
    if (rpf) {
        const int64_t rb = K * 4, sb = (int64_t) nbx * 2 * ((MS == 1 ? 512 : 256) + 32);
        const int64_t Ns = Fs / 16, total = Ns * sb + E * rb + (L->sh_gate_inp ? rb : 0);
        const int64_t lo = total * ith / nth, hi = total * (ith + 1) / nth, r0 = Ns * sb;
        for (int64_t e = 0; e < E; e++) {
            const int64_t off = r0 + e * rb;
            if (off < lo || off >= hi) continue;
            const char * row = (const char *) L->router->data + e * L->router->nb[1];
            for (int64_t o = 0; o < rb; o += 256) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(row + o));
        }
    }
    // x quantized once per CMG: block pairs split over its threads, then a CMG-only sync. GGML_MOE_XQ_CMG=0: every thread
    static const bool xq_cmg = !(getenv("GGML_MOE_XQ_CMG") && atoi(getenv("GGML_MOE_XQ_CMG")) == 0);
    alignas(256) uint8_t xr_own[xq_cmg ? 64 : KMAX / 32 * 64];
    const uint8_t * xr = xr_own;
    if (xq_cmg) {
        const int np = nbx / 2, pa = np * w / gsz, pb = np * (w + 1) / gsz;
        if (pb > pa) quant_range(MD == 2, x, c->xq[g], 2 * pa, 2 * pb);
        if (pb > pa) memcpy(c->xf[g] + 2 * pa * 32, x + 2 * pa * 32, (size_t) (pb - pa) * 64 * sizeof(float));
        if (w == 0) c->bctr[g].v.store(0, std::memory_order_relaxed);   // this call's B items (the last call's B ended at its sync)
        wait(c->cbar[g], gsz);
        xr = c->xq[g];
    } else {
        quant_range(MD == 2, x, xr_own, 0, nbx);
        if (w == 0) c->bctr[g].v.store(0, std::memory_order_relaxed);
    }
    P(0);

    // phase A: router rows and the shared expert's gate/up tile pairs, split over all threads by bytes read
    {
        const wmat * rq = router_q8_on() ? router_q8_get(L->router) : nullptr;
        const uint16_t * const rbf = rq ? nullptr : router_bf_get(L->router);
        // router row (f32), or 16-row int8 tile (GGML_MOE_ROUTER_Q8); shared gate+up tile pair
        // GGML_MOE_A_RW=w (default 1): an f32 router row counts w times its bytes in the split. The rows stream at ~3-5 GB/s per thread
        // through dot_f32 against 15+ GB/s for the SDOT tile pairs, so a split by bytes left the ~30 router threads at ~25 us while
        // the shared-tile threads finished in ~2 us (dsXL: A2 min 0.76 / max 25.9 us, A: wait_all mean 21.6 us per FFN half)
        static const int64_t a_rw = [] { const char * e = getenv("GGML_MOE_A_RW"); const int v = e ? atoi(e) : 1; return (int64_t) (v < 1 ? 1 : v > 16 ? 16 : v); }();
        const int64_t rb = rq ? (int64_t) nbx * (512 + 32) : K * (rbf ? 2 : 4) * a_rw, sb = (int64_t) nbx * 2 * ((MS == 1 ? 512 : 256) + 32);
        const int64_t NR = rq ? E / 16 : E;
        const int64_t Ns = Fs / 16, total = Ns * sb + NR * rb + (L->sh_gate_inp ? K * 4 * a_rw : 0);
        const int64_t lo = total * ith / nth, hi = total * (ith + 1) / nth;
        // units in order: shared tile pairs [0, Ns), router rows [0, E), the shared gate row; a unit is ours if it starts in [lo, hi)
        for (int64_t i = 0, off = 0; i < Ns; i++, off += sb) {
            if (off < lo || off >= hi) continue;
            const wmat mg = mat(L->sh_gate, 0), mu = mat(L->sh_up, 0);
            v_f32 ag, au;
            pf_next nx; nx.cold = i == 0 || off - sb < lo; nx.ext = nbx * (off + sb < hi && i + 1 < Ns ? 2 : 1);
            if constexpr (MS == 1) { ag = kern_k<PFD, 1>(mg.wq, mg.ws, (int) i, xr, nbx, 0, nbx); au = kern_k<PFD, 1>(mu.wq, mu.ws, (int) i, xr, nbx, 0, nbx); }
            else kern_pairx<PFD, MS>(pfx_mode(), mg.wq, mg.ws, mu.wq, mu.ws, (int) i, xr, nbx, 0, nbx, ag, au, nx);
            svst1_f32(p32, c->hs + i * 16, swiglu_v(ag, au));
        }
        P(15);   // A1: shared-expert gate/up pairs; the rest of phase A (router rows) stays in slot 1
        const int64_t r0 = Ns * sb;
        // first call with this router: move the pages that start in this thread's rows to its CMG's node (GGML_SDOT_NUMA_MOVE)
        static const bool rplace = !(getenv("GGML_MOE_ROUTER_PLACE") && atoi(getenv("GGML_MOE_ROUTER_PLACE")) == 0);
        bool place = rplace && sdot_numa_move_on();
        float lg[64]; int le[64]; int nlg = 0;
        for (int i = 0; place && i < c->nplaced; i++) if (c->placed[i] == L->router->data) place = false;
        if (rq) {
            for (int64_t rt = 0; rt < NR; rt++) {
                const int64_t off = r0 + rt * rb;
                if (off < lo || off >= hi) continue;
                svst1_f32(p32, c->logits + rt * 16, kern_k<PFD, 1>(rq->wq, rq->ws, (int) rt, xr, nbx, 0, nbx));
            }
        }
        // GGML_MOE_ROUTER_COPY=1 (test): this thread's router rows (contiguous, the same every call) copied once into memory it
        // first-touches, so they sit on its CMG's node. dsXM: phase A reads 2 MB in ~25 us whatever the split (A2 mean 14.8 us at
        // every GGML_MOE_A_RW): ~85 GB/s aggregate, the bench-numa rate of a matrix on one node (93.7 GB/s), not of local quarters
        static const bool rcopy = getenv("GGML_MOE_ROUTER_COPY") && atoi(getenv("GGML_MOE_ROUTER_COPY")) != 0;
        const float * myrows = nullptr; int64_t e_first = 0;
        if (rcopy && !rq && !rbf) {
            static thread_local std::unordered_map<const void *, std::pair<float *, int64_t>> tlm;
            auto it = tlm.find(L->router->data);
            if (it == tlm.end()) {
                int64_t e0 = -1, e1 = -1;
                for (int64_t e = 0; e < E; e++) { const int64_t off = r0 + e * rb; if (off >= lo && off < hi) { if (e0 < 0) e0 = e; e1 = e + 1; } }
                float * buf = nullptr;
                if (e0 >= 0) {
                    buf = (float *) aligned_alloc(256, (size_t) (((e1 - e0) * K * 4 + 255) & ~(int64_t) 255));
                    for (int64_t e = e0; e < e1; e++) memcpy(buf + (e - e0) * K, (const char *) L->router->data + e * L->router->nb[1], (size_t) K * 4);
                }
                it = tlm.emplace(L->router->data, std::make_pair(buf, e0)).first;
            }
            myrows = it->second.first; e_first = it->second.second;
            if (myrows) place = false;
        }
        for (int64_t e = 0; e < (rq ? 0 : E); e++) {
            const int64_t off = r0 + e * rb;
            if (off < lo || off >= hi) continue;
            const char * row = rbf ? (const char *) (rbf + e * K) : myrows ? (const char *) (myrows + (e - e_first) * K) : (const char *) L->router->data + e * L->router->nb[1];
            if (place) sdot_move_to_own_node(row, rbf ? (size_t) K * 2 : L->router->nb[1], ith, nth);
            // GGML_MOE_LOGIT_LOCAL (default 1): this thread's logits kept in registers and stored together after its rows: 8
            // threads' logits share each 256 B line of c->logits, and one store per row pulled that line across CMGs per row
            static const bool ll = !(getenv("GGML_MOE_LOGIT_LOCAL") && atoi(getenv("GGML_MOE_LOGIT_LOCAL")) == 0);
            static const bool xloc = !(getenv("GGML_MOE_XF_CMG") && atoi(getenv("GGML_MOE_XF_CMG")) == 0);
            float v; { const float * xs = xloc && xq_cmg ? c->xf[g] : x; if (rbf) dot_bf<1>((const uint16_t *) row, &xs, K, &v); else v = dot_f32((const float *) row, xs, K); }
            if (!ll) { c->logits[e] = v; continue; }
            if (nlg < 64) { lg[nlg] = v; le[nlg] = (int) e; nlg++; } else c->logits[e] = v;
        }
        for (int i = 0; i < nlg; i++) c->logits[le[i]] = lg[i];
        if (L->sh_gate_inp) {
            const int64_t off = r0 + NR * rb;
            if (off >= lo && off < hi) c->shg = dot_f32((const float *) L->sh_gate_inp->data, x, K);
        }
    }
    P(1);
    // GGML_MOE_XPF1=1 (test): the CMG's x records (4 KB, written by all its threads) into this thread's L1 while others finish phase A.
    // dsZz20: phase B's first tile pair takes 5.4 us, the later ones 3.0-3.5
    static const bool xpf1 = getenv("GGML_MOE_XPF1") && atoi(getenv("GGML_MOE_XPF1")) != 0;
    if (xpf1) for (int64_t o = 0; o < (int64_t) nbx * 64; o += 256) __asm__ volatile("prfm pldl1keep, [%0]" :: "r"(xr + o));
    wait_all(c, ith);
    if (ith == 0 && sdot_numa_move_on() && !(getenv("GGML_MOE_ROUTER_PLACE") && atoi(getenv("GGML_MOE_ROUTER_PLACE")) == 0)) {   // record the router as placed (between this sync and the next call's phase A)
        bool seen = false;
        for (int i = 0; i < c->nplaced; i++) if (c->placed[i] == L->router->data) seen = true;
        if (!seen && c->nplaced < 512) c->placed[c->nplaced++] = L->router->data;
    }
    P(2);

    // routing, by every thread (same inputs, same result): top n_used of the logits (softmax is monotonic), weights softmax-
    // normalized over the selected only (the full softmax sum cancels): 8 expf instead of 256 and one pass instead of n_used
    int nu = L->n_used;
    int32_t sel[NUSED]; float sw[NUSED];
    {
        float tv[NUSED]; int n = 0;
        n = top_logits(c->logits, E, nu, sel, tv); (void) n;
        float ws = 0;
        for (int q = 0; q < nu; q++) { sw[q] = expf(tv[q] - tv[0]); ws += sw[q]; }
        for (int q = 0; q < nu; q++) sw[q] = sw[q] / ws * L->w_scale;
    }
    if (L->s_down) for (int q = 0; q < nu; q++) sw[q] *= wscale(L->s_down, sel[q]);
    const float shw = L->sh_gate_inp ? 1.0f / (1.0f + expf(-c->shg)) : 1.0f;
    // a group of nodes (GGML_XG_HOSTS): every node has made the same selection; it computes every xg_n-th of the selected experts (the first
    // node also the shared expert's down projection), and the parts are summed in rank order on every node: identical everywhere
    const int xn = c->xg_n > 1 && (L->tp || xg_experts_on()) ? c->xg_n : 1, xr_ = xn > 1 ? c->xg_r : 0; const uint64_t xround = xn > 1 ? ggml_xg_next() : 0;   // read before the sync that this call's post follows
    if (xn > 1 && !L->tp) { int n = 0; for (int s = xr_; s < nu; s += xn) { sel[n] = sel[s]; sw[n] = sw[s]; n++; } nu = n; }
    const bool sh_here = Fs && (L->tp || xr_ == 0);
    P(3);

    const int64_t Nf = F / 16, NK = K / 16;
    const int nbf = (int) (F / 32);
    static const bool own_exp = getenv("GGML_MOE_OWN") && !strcmp(getenv("GGML_MOE_OWN"), "expert");
    const bool by_tile = !own_exp || L->s_gate || MS != MD;
    GGML_ASSERT(by_tile || xn == 1);
    if (by_tile) {
        // Tile ownership (default): CMG g computes its quarter of the row tiles of every selected expert, the quarter that
        // GGML_SDOT_NUMA_MOVE places in its own HBM stack (the graph's split). B: gate/up quarter of all experts; global sync
        // (each expert's SwiGLU output is spread over the CMGs); C: the CMG's quarter of the output rows, summed over all experts
        // and the shared expert, written straight to y: no partials, no phase D.
        int64_t glo, ghi; group_range(Nf, G, g, glo, ghi);
        {
            // items (expert slot, tile) handed out from the CMG's counter: a thread whose reads come in slowly takes fewer.
            // GGML_MOE_BDYN=1 (off by default: slower in dsSM)
            static const bool bdyn = getenv("GGML_MOE_BDYN") && atoi(getenv("GGML_MOE_BDYN")) != 0;   // off: dsSM B + wait 22.9 us dynamic vs 21.7 static
            // GGML_MOE_BSTEAL=pct (default 40, dsXQ: per-call p50 58.1 vs 61.5 us, tg 91.7/92.1 vs 90.0/91.6): the last pct% of each CMG's items are a tail handed out from the CMG's counter, and a
            // thread done with its own CMG's tail takes items from the other CMGs' tails (their tiles, remote reads). dsXP: B per
            // group 23.7 / 20.8 / 18.3 / 23.9 us (static, tiles 100% local), the fast groups then waited 11-14 us
            static const int bsteal = [] { const char * e = getenv("GGML_MOE_BSTEAL"); const int v = e ? atoi(e) : 40; return v < 0 ? 0 : v > 100 ? 100 : v; }();
            const int64_t qn = ghi - glo, W = (int64_t) nu * qn;
            const bool ip = pr && item_prof(); int nit = 0; ITB;
            const int pfx = pfx_mode(); int64_t warm = -1;   // warm: the item whose start the previous one has requested
            auto item = [&](int64_t lo_g, int64_t qn_g, int64_t i, int64_t nxt = -1) {   // nxt: the item this thread takes next, if known (same CMG)
                const int s = (int) (i / qn_g); const int64_t rt = lo_g + i % qn_g;
                wmat mg, mu; gate_up_of(L, sel[s], mg, mu, rt);
                v_f32 ag, au;
                pf_next nx; nx.ext = nbx; nx.cold = i != warm || lo_g != glo;
                if (pfx && nxt >= 0) {
                    const int s2 = (int) (nxt / qn_g); const int64_t r2 = lo_g + nxt % qn_g;
                    if (s2 == s && r2 == rt + 1) nx.ext = 2 * nbx;
                    else { wmat g2, u2; gate_up_of(L, sel[s2], g2, u2, r2); nx.nn = nbx;
                           nx.q[0] = g2.wq + (size_t) r2 * nbx * 256; nx.s[0] = g2.ws + (size_t) r2 * nbx * 16; nx.q[1] = u2.wq + (size_t) r2 * nbx * 256; nx.s[1] = u2.ws + (size_t) r2 * nbx * 16; }
                    warm = nxt;
                }
                kern_pairx<PFD, MD>(pfx, mg.wq, mg.ws, mu.wq, mu.ws, (int) rt, xr, nbx, 0, nbx, ag, au, nx);
                if (L->s_gate) { ag = svmul_f32_x(p32, ag, wscale_v(L->s_gate, sel[s], rt)); au = svmul_f32_x(p32, au, wscale_v(L->s_up, sel[s], rt)); }
                svst1_f32(p32, c->he[s] + rt * 16, swiglu_v(ag, au));
                ITE(0, nit++);
            };
            if (bsteal > 0 && !bdyn) {
                const int64_t S = W - W * bsteal / 100, a = S * w / gsz, b = S * (w + 1) / gsz;
                for (int64_t i = a; i < b; i++) item(glo, qn, i, i + 1 < b ? i + 1 : -1);
                for (int d = 0; d < G; d++) {   // own CMG's tail first, then the others'
                    const int gg = (g + d) % G;
                    int64_t lo_g, hi_g; group_range(Nf, G, gg, lo_g, hi_g);
                    const int64_t qn_g = hi_g - lo_g, W_g = (int64_t) nu * qn_g, S_g = W_g - W_g * bsteal / 100;
                    for (int nf = 0;; nf++) {
                        const int64_t i = S_g + c->bctr[gg].v.fetch_add(1, std::memory_order_relaxed);
                        ITE(d ? 2 : 1, d ? d - 1 : nf);
                        if (i >= W_g) break;
                        item(lo_g, qn_g, i);
                    }
                }
            } else {
                const int64_t a = W * w / gsz, b = W * (w + 1) / gsz;
                for (int64_t i = bdyn ? c->bctr[g].v.fetch_add(1, std::memory_order_relaxed) : a; i < (bdyn ? W : b);
                     i = bdyn ? c->bctr[g].v.fetch_add(1, std::memory_order_relaxed) : i + 1) item(glo, qn, i);
            }
        }
        P(4);
        int64_t olo, ohi; group_range(NK, G, g, olo, ohi);
        const int64_t ta = olo + (ohi - olo) * w / gsz, tb = olo + (ohi - olo) * (w + 1) / gsz;
        for (int s = 0; s < nu; s++) {   // prefetch this thread's down tiles while the other CMGs finish B
            const wmat md = mat(L->down, sel[s], ta);
            for (int64_t rt = ta; rt < tb; rt++) {
                const uint8_t * a = md.wq + (size_t) oracle_rt((int) rt) * nbf * 256;
                for (int j = 0; j < nbf * 256; j += 256) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(a + j));
                __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(md.ws + (size_t) oracle_rt((int) rt) * nbf * 16));
            }
        }
        P(5);
        wait_all(c, ith);
        P(6);
        // h of the routed and shared experts quantized once per CMG: block pairs split over the CMG's threads, then a CMG-only sync
        // (dsV: every thread quantizing all of it took 9-11 us per call)
        const int nbs = (int) (Fs / 32);
        uint8_t * Q = c->hq[g];
        static const bool qsplit = !(getenv("GGML_MOE_QSPLIT") && atoi(getenv("GGML_MOE_QSPLIT")) == 0);
        if (qsplit) {
            const int64_t NP = ((int64_t) nu * nbf + nbs) / 2, pa = NP * w / gsz, pb = NP * (w + 1) / gsz;
            for (int64_t pi = pa; pi < pb; pi++) {
                const int64_t b = 2 * pi;
                if (b < (int64_t) nu * nbf) { const int s = (int) (b / nbf); quant_range(MD == 2, c->he[s], Q + (size_t) s * nbf * 64, b % nbf, b % nbf + 2); }
                else { const int64_t bb = b - (int64_t) nu * nbf; quant_range(MD == 2, c->hs, Q + (size_t) nu * nbf * 64, bb, bb + 2); }
            }
            wait(c->cbar[g], gsz);
        }
        if (ta < tb) {
            alignas(256) uint8_t hr_own[qsplit ? 1 : (NUSED + 1) * (FMAX / 32) * 64];
            const uint8_t * hr = Q;
            if (!qsplit) {
                for (int s = 0; s < nu; s++) quant_range(MD == 2, c->he[s], hr_own + (size_t) s * nbf * 64, 0, nbf);
                if (Fs) quant_range(MD == 2, c->hs, hr_own + (size_t) nu * nbf * 64, 0, nbs);
                hr = hr_own;
            }
            const uint8_t * sr = hr + (size_t) nu * nbf * 64;
            // FFN half node: the hc combine on this thread's own tiles in place of y
            float pv[8]; const int hcn = L->comb_dst ? L->comb_hc : 0;
            for (int q = 0; q < hcn; q++) pv[q] = 2.0f / (1.0f + expf(-L->comb_inj[q] / (float) hcn));
            auto put = [&](int64_t rt, v_f32 v) {
                if (xn > 1) { tp_put(ggml_xg_send_buf(xround), rt * 16, v); return; }
                if (!hcn) { svst1_f32(p32, y + rt * 16, v); return; }
                for (int q = 0; q < hcn; q++)
                    svst1_f32(p32, L->comb_dst + q * K + rt * 16, svmla_n_f32_x(p32, svld1_f32(p32, L->comb_res + q * K + rt * 16), v, pv[q]));
            };
            P(7);
            static const bool eouter = !(getenv("GGML_MOE_EOUTER") && atoi(getenv("GGML_MOE_EOUTER")) == 0);
            if (eouter && tb - ta <= 8) {
                // expert-outer: this thread's tiles of one expert are adjacent in memory, so each expert is one stream of
                // (tb - ta) x nbf x 256 B instead of (tb - ta) separate short ones
                v_f32 accs[8]; const int pfxc = pfx_mode();
                const bool ip = pr && item_prof(); ITB;
                for (int64_t i = 0; i < tb - ta; i++) accs[i] = svdup_n_f32(0.0f);
                for (int s = 0; s < nu; s++) {
                    wmat md = mat(L->down, sel[s], ta);
                    const bool rowf = L->s_down && L->s_down->ne[1] > 1;   // factors per output row
                    v_f32 wsv = svdup_n_f32(sw[s]);
                    for (int64_t rt = ta; rt < tb; rt++) {
                        if (G != 4) md = mat(L->down, sel[s], rt);
                        pf_next nx; nx.ext = (int) (tb - rt) * nbf; nx.cold = s == 0 && rt == ta;
                        if (pfxc && s + 1 < nu) { const wmat m2 = mat(L->down, sel[s + 1], ta); nx.nn = (int) (tb - ta) * nbf; nx.q[0] = m2.wq + (size_t) ta * nbf * 256; nx.s[0] = m2.ws + (size_t) ta * nbf * 16; }
                        if (rowf) wsv = svmul_n_f32_x(p32, wscale_v(L->s_down, sel[s], rt), sw[s]);
                        accs[rt - ta] = svmla_f32_x(p32, accs[rt - ta], kern_kx<PFD, MD>(pfxc, md.wq, md.ws, (int) rt, hr + (size_t) s * nbf * 64, nbf, 0, nbf, nx), wsv);
                    }
                    ITE(3, s);
                }
                if (sh_here) {
                    const wmat md = mat(L->sh_down, 0);
                    for (int64_t rt = ta; rt < tb; rt++)
                        accs[rt - ta] = svmla_f32_x(p32, accs[rt - ta], kern_k<PFD, MS>(md.wq, md.ws, (int) rt, sr, nbs, 0, nbs), svdup_n_f32(shw));
                    ITE(4, 0);
                }
                for (int64_t rt = ta; rt < tb; rt++) put(rt, accs[rt - ta]);
            } else
            for (int64_t rt = ta; rt < tb; rt++) {
                v_f32 acc = svdup_n_f32(0.0f);
                for (int s = 0; s < nu; s++) {
                    const wmat md = mat(L->down, sel[s], rt);
                    acc = svmla_f32_x(p32, acc, kern_k<PFD, MD>(md.wq, md.ws, (int) rt, hr + (size_t) s * nbf * 64, nbf, 0, nbf), L->s_down && L->s_down->ne[1] > 1 ? svmul_n_f32_x(p32, wscale_v(L->s_down, sel[s], rt), sw[s]) : svdup_n_f32(sw[s]));
                }
                if (sh_here) {
                    const wmat md = mat(L->sh_down, 0);
                    acc = svmla_f32_x(p32, acc, kern_k<PFD, MS>(md.wq, md.ws, (int) rt, sr, nbs, 0, nbs), svdup_n_f32(shw));
                }
                put(rt, acc);
            }
        }
        P(8);
        if (xn > 1) {   // this node's part is complete: thread 0 sends it, every thread waits for the others' and sums its own tiles
            wait_all(c, ith);
            if (ith == 0) ggml_xg_post((size_t) K * (tp_half() ? 2 : 4));
            P(16);
            tp_parts tp; tp.n = xn; for (int q = 0; q < xn; q++) tp.p[q] = ggml_xg_wait(q, xround);
            P(17);
            float pv[8]; const int hcn = L->comb_dst ? L->comb_hc : 0;
            for (int q = 0; q < hcn; q++) pv[q] = 2.0f / (1.0f + expf(-L->comb_inj[q] / (float) hcn));
            for (int64_t rt = ta; rt < tb; rt++) {
                const v_f32 v = tp.sum(rt * 16);
                if (!hcn) { svst1_f32(p32, y + rt * 16, v); continue; }
                for (int q = 0; q < hcn; q++)
                    svst1_f32(p32, L->comb_dst + q * K + rt * 16, svmla_n_f32_x(p32, svld1_f32(p32, L->comb_res + q * K + rt * 16), v, pv[q]));
            }
        }
        if (!L->comb_dst) wait_all(c, ith);   // y complete for every thread (the FFN half node's own barrier follows instead)
        P(9);
        if (pr && ith == 0 && c->ncalls <= ggml_sdot_moe_ctx::NH) c->hist[c->ncalls - 1] = (uint32_t) (t_last - t_call);
        return;
    }

    // Expert ownership (GGML_MOE_OWN=expert): CMG g takes selection slots g, g + G, ...: gate/up + SwiGLU, tiles split over its
    // gsz threads

    int my_slots[NUSED]; int nms = 0;
    for (int s = g; s < nu; s += G) my_slots[nms++] = s;
    {
        const int64_t W = (int64_t) nms * Nf, a = W * w / gsz, b = W * (w + 1) / gsz;
        for (int64_t i = a; i < b; i++) {
            const int s = my_slots[i / Nf]; const int64_t rt = i % Nf;
            wmat mg, mu; gate_up_of(L, sel[s], mg, mu, rt);
            v_f32 ag, au;
            kern_pair<PFD, MD>(mg.wq, mg.ws, mu.wq, mu.ws, (int) rt, xr, nbx, 0, nbx, ag, au);
            svst1_f32(p32, c->he[s] + rt * 16, swiglu_v(ag, au));
        }
    }
    // phase C tiles of this thread: output tiles [ta, tb) of K/16 for the CMG's experts; prefetch them while others finish B
    const int64_t ta = NK * w / gsz, tb = NK * (w + 1) / gsz;
    for (int q = 0; q < nms; q++) {
        const wmat md = mat(L->down, sel[my_slots[q]], ta);
        for (int64_t rt = ta; rt < tb; rt++) {
            const uint8_t * a = md.wq + (size_t) oracle_rt((int) rt) * nbf * 256;
            for (int j = 0; j < nbf * 256; j += 256) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(a + j));
            __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(md.ws + (size_t) oracle_rt((int) rt) * nbf * 16));
        }
    }
    wait(c->cbar[g], gsz);

    // phase C: down projections of the CMG's experts into its partial; the shared expert's down tiles over all threads
    {
        alignas(256) uint8_t hr[NUSED][FMAX / 32 * 64];
        for (int q = 0; q < nms; q++) quant_range(MD == 2, c->he[my_slots[q]], hr[q], 0, nbf);
        for (int64_t rt = ta; rt < tb; rt++) {
            v_f32 acc = svdup_n_f32(0.0f);
            for (int q = 0; q < nms; q++) {
                const wmat md = mat(L->down, sel[my_slots[q]], rt);
                acc = svmla_f32_x(p32, acc, kern_k<PFD, MD>(md.wq, md.ws, (int) rt, hr[q], nbf, 0, nbf), svdup_n_f32(sw[my_slots[q]]));
            }
            svst1_f32(p32, c->part[g] + rt * 16, acc);
        }
        if (Fs) {
            const int64_t sa = NK * ith / nth, sbb = NK * (ith + 1) / nth;
            if (sa < sbb) {
                const int nbs = (int) (Fs / 32);
                alignas(256) uint8_t sr[FMAX / 32 * 64];
                quant_range(MD == 2, c->hs, sr, 0, nbs);
                const wmat md = mat(L->sh_down, 0);
                for (int64_t rt = sa; rt < sbb; rt++)
                    svst1_f32(p32, c->ys + rt * 16, svmul_n_f32_x(p32, kern_k<PFD, MD>(md.wq, md.ws, (int) rt, sr, nbs, 0, nbs), shw));
            }
        }
    }
    wait_all(c, ith);

    // phase D: y = sum of the CMG partials (+ shared expert), 16-float tiles split over all threads
    {
        const int64_t a = NK * ith / nth, b = NK * (ith + 1) / nth;
        float pv[8]; const int hcn = L->comb_dst ? L->comb_hc : 0;
        for (int q = 0; q < hcn; q++) pv[q] = 2.0f / (1.0f + expf(-L->comb_inj[q] / (float) hcn));
        for (int64_t rt = a; rt < b; rt++) {
            v_f32 s = Fs ? svld1_f32(p32, c->ys + rt * 16) : svdup_n_f32(0.0f);
            for (int q = 0; q < std::min(G, nu); q++) s = svadd_f32_x(p32, s, svld1_f32(p32, c->part[q] + rt * 16));
            if (hcn) {   // hc combine of the FFN half node: the same tiles, no sync
                for (int q = 0; q < hcn; q++)
                    svst1_f32(p32, L->comb_dst + q * K + rt * 16, svmla_n_f32_x(p32, svld1_f32(p32, L->comb_res + q * K + rt * 16), s, pv[q]));
            } else {
                svst1_f32(p32, y + rt * 16, s);
            }
        }
    }
}
}  // namespace moe_engine

extern "C" struct ggml_sdot_moe_ctx * ggml_sdot_moe_ctx_new(int nth) {
    auto * c = new ggml_sdot_moe_ctx();
    c->nth = nth; c->G = sdot_groups(nth); c->gsz = nth / c->G;
    c->prof = getenv("GGML_MOE_PROF") && atoi(getenv("GGML_MOE_PROF")); c->ncalls = 0;
    c->xg_n = ggml_xg_size(); c->xg_r = ggml_xg_rank();
    return c;
}
// per-phase time per call (tile-ownership path): mean, min, max over threads, and the thread with the max
static void ggml_sdot_mixer_prof_print(struct ggml_sdot_moe_ctx * c) {
    if (!c->prof || c->mcalls == 0) return;
    uint64_t f; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    static const char * nm[11] = { "M1: hc mix + wait_all", "M2/6: quant x, norm+quant o (+CMG)", "M3/7: in_proj, ssm_out chunks", "M3/7: wait (all / CMG)",
                                  "M4/7: conv+silu+l2, reduce+combine", "M4: wait_all", "M5: delta rule", "M5: wait_all",
                                  "M7: own part to the buffer", "M7: wait_all, send", "M7: other nodes' parts" };
    printf("mixer half node, us per call over %lld calls (%d threads)\n", (long long) c->mcalls, c->nth);
    printf("  %-36s %8s %8s %8s  %s\n", "phase", "mean", "min", "max", "argmax thread (group)");
    double tot = 0;
    for (int k = 0; k < 11; k++) {
        if (k >= 8 && c->mpt[0].t[k] == 0) continue;
        double sm = 0, mn = 1e30, mx = -1; int am = 0;
        for (int i = 0; i < c->nth; i++) { const double v = (double) c->mpt[i].t[k] / f * 1e6 / c->mcalls; sm += v; mn = std::min(mn, v); if (v > mx) { mx = v; am = i; } }
        tot += sm / c->nth;
        static const bool pg = getenv("GGML_MOE_PROF") && atoi(getenv("GGML_MOE_PROF")) >= 2;   // per-group means
        char gb[96] = ""; int gl = 0;
        if (pg) for (int g = 0; g < c->G && gl < 80; g++) {
            double gs = 0; for (int i = g * c->gsz; i < (g + 1) * c->gsz && i < c->nth; i++) gs += (double) c->mpt[i].t[k] / f * 1e6 / c->mcalls;
            gl += snprintf(gb + gl, sizeof gb - gl, " %6.2f", gs / c->gsz);
        }
        printf("  %-36s %8.2f %8.2f %8.2f  %d (%d)%s%s\n", nm[k], sm / c->nth, mn, mx, am, am / c->gsz, pg ? "  groups:" : "", gb);
    }
    printf("  %-36s %8.2f\n", "sum of means", tot);
}
extern "C" void ggml_sdot_moe_prof_print(struct ggml_sdot_moe_ctx * c) {
    if (!c->prof) return;
    if (c->ncalls == 0) { ggml_sdot_mixer_prof_print(c); return; }
    uint64_t f; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    static const char * nm[18] = { "quant x", "A2: router rows (of A)", "A: wait_all", "routing (top-k, weights)",
                                   "B: routed gate/up quarter", "B: down prefetch", "B: wait_all", "C: quant h (8 + shexp)",
                                   "C: down + shexp down", "C: wait_all (end)",
                                   "hc: per-stream rms", "hc: down/inject matmul", "hc: wait_all", "hc: reduce + silu", "hc: up + gated mean",
                                   "A1: shared gate/up (of A)", "group: wait_all, send", "group: other nodes' parts" };
    printf("persistent per-phase time, us per call over %lld calls (%d threads, %d groups of %d; timer %.0f MHz)\n",
           (long long) c->ncalls, c->nth, c->G, c->gsz, f / 1e6);
    printf("  %-28s %8s %8s %8s  %s\n", "phase", "mean", "min", "max", "argmax thread (group)");
    double tot = 0;
    for (int k = 0; k < 18; k++) {
        if (k >= 10 && c->pt[0].t[k] == 0) continue;   // no hc mix in these calls
        double sm = 0, mn = 1e30, mx = -1; int am = 0;
        for (int i = 0; i < c->nth; i++) {
            const double v = (double) c->pt[i].t[k] / f * 1e6 / c->ncalls;
            sm += v; mn = std::min(mn, v); if (v > mx) { mx = v; am = i; }
        }
        tot += sm / c->nth;
        // GGML_MOE_PROF=2: also the mean of each CMG group (which group is slow, and by how much)
        static const bool pg = getenv("GGML_MOE_PROF") && atoi(getenv("GGML_MOE_PROF")) >= 2;
        char gb[96] = ""; int gl = 0;
        if (pg) for (int g = 0; g < c->G && gl < 80; g++) {
            double gs = 0; for (int i = g * c->gsz; i < (g + 1) * c->gsz && i < c->nth; i++) gs += (double) c->pt[i].t[k] / f * 1e6 / c->ncalls;
            gl += snprintf(gb + gl, sizeof gb - gl, " %6.2f", gs / c->gsz);
        }
        printf("  %-28s %8.2f %8.2f %8.2f  %d (%d)%s%s\n", nm[k], sm / c->nth, mn, mx, am, am / c->gsz, pg ? "  groups:" : "", gb);
    }
    printf("  %-28s %8.2f\n", "sum of means", tot);
    // per-call distribution (thread 0, entry to exit): a typical call vs rare long ones (a thread preempted or stalled
    // while the others spin at a sync)
    const int n = (int) std::min<int64_t>(c->ncalls, ggml_sdot_moe_ctx::NH);
    std::vector<double> d(n); for (int i = 0; i < n; i++) d[i] = c->hist[i] / (double) f * 1e6;
    std::sort(d.begin(), d.end());
    auto q = [&](double p) { return d[std::min(n - 1, (int) (p * n))]; };
    double sum = 0, over = 0; int nover = 0;
    for (double v : d) { sum += v; if (v > 2 * q(0.5)) { over += v - q(0.5); nover++; } }
    printf("  per call (thread 0, %d calls): min %.1f  p10 %.1f  p50 %.1f  p90 %.1f  p99 %.1f  max %.1f  mean %.1f us\n",
           n, d[0], q(0.10), q(0.50), q(0.90), q(0.99), d[n - 1], sum / n);
    printf("  calls over 2x median: %d (%.1f%%), their excess over the median is %.1f%% of all time\n",
           nover, 100.0 * nover / n, 100.0 * over / sum);
    ggml_sdot_mixer_prof_print(c);
}
extern "C" void ggml_sdot_moe_ctx_free(struct ggml_sdot_moe_ctx * c) { delete c; }
extern "C" void ggml_sdot_moe_barrier(struct ggml_sdot_moe_ctx * c, int ith) { moe_engine::wait_all(c, ith); }
extern "C" void ggml_sdot_moe_decode(struct ggml_sdot_moe_ctx * c, const struct ggml_sdot_moe_layer * L, const float * x, float * y, int ith) {
    GGML_ASSERT(L->router->ne[0] <= moe_engine::KMAX && L->router->ne[1] <= moe_engine::EMAX && L->gate->ne[1] <= moe_engine::FMAX);
    GGML_ASSERT(L->n_used <= moe_engine::NUSED && L->router->ne[0] % 64 == 0 && (L->up ? L->gate->ne[1] : L->gate->ne[1] / 2) % 64 == 0);
    // GGML_MOE_PFD: software prefetch distance of the engine's weight streams, in 256 B tiles (8, 16 default, 32)
    static const int pfd = [] { const char * e = getenv("GGML_MOE_PFD"); const int v = e ? atoi(e) : 16; return v >= 32 ? 32 : v >= 16 ? 16 : 8; }();   // dsSO: 16 best (B 13.4 vs 18.7 us at 8, 17.7 at 32)
    if (L->gate->type == GGML_TYPE_NVFP4) {
        if (L->sh_gate && sdot_is_q8(L->sh_gate)) moe_engine::decode_t<7, 16, 1>(c, L, x, y, ith); else moe_engine::decode_t<7, 16>(c, L, x, y, ith);
        return;
    }
    const bool g = sdot_is_g64(L->gate);
    if (pfd == 32)      { if (g) moe_engine::decode_t<2, 32>(c, L, x, y, ith); else moe_engine::decode_t<0, 32>(c, L, x, y, ith); }
    else if (pfd == 16) { if (g) moe_engine::decode_t<2, 16>(c, L, x, y, ith); else moe_engine::decode_t<0, 16>(c, L, x, y, ith); }
    else                { if (g) moe_engine::decode_t<2, 8>(c, L, x, y, ith);  else moe_engine::decode_t<0, 8>(c, L, x, y, ith); }
}
#undef P

// ---- the engine as the internal op GGML_SDOT_MOE_OP_ID ----
static bool sdot_moe_mat_ok(const ggml_tensor * t, int64_t K, int64_t M, int64_t E, int md) {
    static const ggml_backend_buffer_type_t bt = ggml_backend_cpu_sdot_buffer_type();
    if (!t || !t->extra || !t->buffer || t->buffer->buft != bt || !sdot_eligible(t) || (sdot_is_q8(t) != (md == 1))) return false;
    if (md != 1 && t->type != (md == 2 ? GGML_TYPE_Q4_G64 : md == 7 ? GGML_TYPE_NVFP4 : GGML_TYPE_Q4_0)) return false;   // kernels for these two only (IQ4_NL read as Q4_0 gave NaN, s025 dpE)
    return t->ne[0] == K && t->ne[1] == M && t->ne[2] == E && M % 64 == 0;
}

// s_gate, s_up, s_down: factors of the experts' weights (F32, one per expert or one in all), all or none. NVFP4 needs them and separate gate and up. GGML_SDOT_MOE_NV=0: no NVFP4 here
static bool sdot_moe_ok(const struct ggml_tensor * op, const ggml_tensor * s_gate, const ggml_tensor * s_up, const ggml_tensor * s_down) {
    static const bool on = !(getenv("GGML_SDOT_MOE_OP") && atoi(getenv("GGML_SDOT_MOE_OP")) == 0);
    if (!on || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) return false;
    for (int i = 0; i < GGML_MAX_SRC; i++) if (op->src[i] && sdot_is_x8(op->src[i])) return false;
    const ggml_tensor * x = op->src[0], * r = op->src[1], * g = op->src[2], * d = op->src[3];
    const ggml_tensor * sg = op->src[4], * su = op->src[5], * sd = op->src[6], * si = op->src[7], * u = op->src[8];
    if (!x || !r || !g || !d) return false;
    const int64_t K = x->ne[0];
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || ggml_nelements(x) != K || op->ne[0] != K || ggml_nelements(op) != K) return false;
    if (K > moe_engine::KMAX || K % 64) return false;
    if (r->type != GGML_TYPE_F32 || r->ne[0] != K || r->ne[1] > moe_engine::EMAX || r->nb[0] != 4 || r->ne[2] != 1) return false;
    if (r->buffer && !ggml_backend_buft_is_host(r->buffer->buft)) return false;
    const int64_t E = r->ne[1];
    static const bool nv_on = !(getenv("GGML_SDOT_MOE_NV") && atoi(getenv("GGML_SDOT_MOE_NV")) == 0);
    const int md = sdot_is_g64(g) ? 2 : g->type == GGML_TYPE_NVFP4 ? 7 : 0;
    if (md == 7 ? (!nv_on || !u || !s_gate) : (s_gate || s_up || s_down)) return false;
    if (md == 7) {   // one factor in all, one per expert, or one per row and expert
        const ggml_tensor * sc[3] = { s_gate, s_up, s_down }, * w[3] = { g, u, d };
        for (int i = 0; i < 3; i++) {
            const ggml_tensor * t = sc[i];
            if (!t || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || (t->buffer && !ggml_backend_buft_is_host(t->buffer->buft) && t->buffer->buft != ggml_backend_cpu_sdot_buffer_type())) return false;   // the loader puts them beside their weight; F32 is stored as it is there
            const bool one = ggml_nelements(t) == 1, per_e = ggml_nelements(t) == E && t->ne[0] == E, per_row = t->ne[0] == w[i]->ne[1] && t->ne[1] == E && ggml_nelements(t) == w[i]->ne[1] * E;
            if (!one && !per_e && !per_row) return false;
        }
    }
    const int64_t F = u ? g->ne[1] : g->ne[1] / 2;
    if (F > moe_engine::FMAX) return false;
    if (!sdot_moe_mat_ok(g, K, u ? F : 2 * F, E, md) || (u && !sdot_moe_mat_ok(u, K, F, E, md)) || !sdot_moe_mat_ok(d, F, K, E, md)) return false;
    if (sg || su || sd) {
        if (!sg || !su || !sd) return false;
        const int64_t Fs = sg->ne[1];
        const int ms = md == 7 && sdot_is_q8(sg) ? 1 : md;
        if (ms == 7) return false;   // a scale for these, too: not needed so far
        if (Fs > moe_engine::FMAX || !sdot_moe_mat_ok(sg, K, Fs, 1, ms) || !sdot_moe_mat_ok(su, K, Fs, 1, ms) || !sdot_moe_mat_ok(sd, Fs, K, 1, ms)) return false;
    }
    if (si && (si->type != GGML_TYPE_F32 || ggml_nelements(si) != K || !ggml_is_contiguous(si) ||
               (si->buffer && !ggml_backend_buft_is_host(si->buffer->buft)))) return false;
    const int32_t nu = op->op_params[GGML_INTERNAL_OP_PARAMS];
    return nu >= 1 && nu <= moe_engine::NUSED && nu <= E;
}
extern "C" bool ggml_sdot_moe_op_supported(const struct ggml_tensor * op) { return sdot_moe_ok(op, nullptr, nullptr, nullptr); }

// one engine ctx per thread count: its sync lines are reused by every layer and token (MoE and hc mix ops alike)
static ggml_sdot_moe_ctx * engine_ctx(int nth) {
    static std::atomic<ggml_sdot_moe_ctx *> tab[257];
    static std::mutex mu;
    GGML_ASSERT(nth >= 1 && nth <= 256);
    ggml_sdot_moe_ctx * c = tab[nth].load(std::memory_order_acquire);
    if (!c) {
        std::lock_guard<std::mutex> lk(mu);
        c = tab[nth].load(std::memory_order_relaxed);
        if (!c) {
            c = ggml_sdot_moe_ctx_new(nth); tab[nth].store(c, std::memory_order_release);
            // GGML_MOE_PROF=1 in a model run: the engine's phase table for the whole run at exit (stderr)
            if (c->prof) {
                static ggml_sdot_moe_ctx * at_exit = nullptr;
                if (!at_exit) { at_exit = c; atexit([] { fflush(stdout); dup2(2, 1); ggml_sdot_moe_prof_print(at_exit); fflush(stdout); }); }
            }
        }
    }
    return c;
}

extern "C" void ggml_sdot_moe_op_compute(struct ggml_tensor * dst, int ith, int nth) {
    ggml_sdot_moe_ctx * c = engine_ctx(nth);
    ggml_sdot_moe_layer L = {};
    L.router = dst->src[1]; L.gate = dst->src[2]; L.down = dst->src[3];
    L.sh_gate = dst->src[4]; L.sh_up = dst->src[5]; L.sh_down = dst->src[6]; L.sh_gate_inp = dst->src[7]; L.up = dst->src[8];
    L.n_used = dst->op_params[GGML_INTERNAL_OP_PARAMS];
    memcpy(&L.w_scale, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 1], sizeof(float));
    ggml_sdot_moe_decode(c, &L, (const float *) dst->src[0]->data, (float *) dst->data, ith);
}

// ---- stage 2: the hyper-connection mix of one token as one node (internal op GGML_SDOT_HC_MIX_OP_ID) ----
// x [E, hc] (hc residual streams) -> xn = rms_norm(x) * w_norm; lo_inject = W_di xn (n_lo + hc rows); lo = silu(lo / hc);
// gate = W_up lo (hc*E rows); mixed[e] = (1/hc) sum_c xn[c][e] * sigmoid(gate[c][e]). dst [E + hc] = mixed, raw inject logits.
// Graph: RMS_NORM, MUL, MUL_MAT (K = hc*E, M = n_lo + hc), SCALE, SILU, MUL_MAT (K = n_lo, M = hc*E), DSV4_HC_PRE with a barrier
// after each (dsAE: ~25 us per mix, 80 mixes per token, for 2.4 MB of weights). Here: two syncs. The down matmul has few tiles
// (17 for 48 threads), so its (tile, block) space is cut into equal ranges (stream-K) and the 17 tiles are reduced after sync 1.
// GGML_SDOT_HC_Q8=0: the hyper-connection and mixer nodes take 4-bit weights only (8-bit ones run as separate matmuls, as before)
static bool hc_q8_on() { static const bool v = !(getenv("GGML_SDOT_HC_Q8") && atoi(getenv("GGML_SDOT_HC_Q8")) == 0); return v; }
static inline int hc_md(const ggml_tensor * t) { return sdot_is_g64(t) ? 2 : sdot_is_q8(t) ? 1 : 0; }
static bool hc_mat_ok(const ggml_tensor * t, int64_t K, int64_t M, int md) {
    static const ggml_backend_buffer_type_t bt = ggml_backend_cpu_sdot_buffer_type();
    if (!t || !t->extra || !t->buffer || t->buffer->buft != bt || !sdot_eligible(t)) return false;
    // int8 tiles (md 1: Q8_0, BF16, Q6_K): in the 4-bit files the hyper-connections and the delta-net projections cost most of the accuracy (a027, s051)
    if (md == 1 ? !hc_q8_on() || !sdot_is_q8(t) : t->type != (md == 2 ? GGML_TYPE_Q4_G64 : GGML_TYPE_Q4_0)) return false;   // IQ4_NL read as Q4_0 gave NaN, s025 dpE
    return t->ne[0] == K && t->ne[1] == M && t->ne[2] == 1;
}

static bool hc_mix_pp_on();
extern "C" bool ggml_sdot_hc_mix_op_supported(const struct ggml_tensor * op) {
    static const bool on = !(getenv("GGML_SDOT_HC_MIX_OP") && atoi(getenv("GGML_SDOT_HC_MIX_OP")) == 0);
    if (!on || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) return false;
    const ggml_tensor * x = op->src[0], * wn = op->src[1], * wd = op->src[2], * wu = op->src[3];
    if (!x || !wn || !wd || !wu) return false;
    const int64_t E = x->ne[0], hc = x->ne[1];
    const int32_t n_lo = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    // ne[2] = T > 1: a prefill ubatch (hc_mix_pp; dst [E x T] mixed, then [hc x T] inject)
    const int64_t T = x->ne[2];
    if (x->type != GGML_TYPE_F32 || x->ne[3] != 1 || hc < 1 || hc > 8 || T < 1 || T > 8192) return false;
    if (T == 1 ? !ggml_is_contiguous(x) : (x->nb[0] != sizeof(float) || x->nb[1] != (size_t) E * sizeof(float) || !hc_mix_pp_on())) return false;
    if (op->op_params[GGML_INTERNAL_OP_PARAMS] != hc || ggml_nelements(op) != (E + hc) * T) return false;
    if (wn->type != GGML_TYPE_F32 || !ggml_is_contiguous(wn) || wn->ne[0] != E || wn->ne[1] != hc) return false;
    if (wn->buffer && !ggml_backend_buft_is_host(wn->buffer->buft)) return false;
    if (E % 64 || hc * E > 16384 || n_lo < 64 || n_lo > 1024 || n_lo % 64) return false;
    const int md = hc_md(wd);
    const int64_t ND = (n_lo + hc + 15) / 16;
    if (ND > 64) return false;
    return hc_mat_ok(wd, hc * E, n_lo + hc, md) && hc_mat_ok(wu, n_lo, hc * E, md);
}

// out [E + hc]: the gated stream mean, then the raw inject logits (thread 0). No end sync.
#define HP(k) do { if (pr) { const uint64_t t_ = tick(); c->pt[ith].t[k] += t_ - t_last; t_last = t_; } } while (0)
static void hc_mix_prefetch(const ggml_tensor * wd, const ggml_tensor * wu, int64_t E, int64_t hc, int ith, int nth);
template <int MD, int PFD>
static void hc_mix_core(ggml_sdot_moe_ctx * c, const ggml_tensor * x, const ggml_tensor * wn, const ggml_tensor * wd, const ggml_tensor * wu,
                        int32_t n_lo, float eps, float * out, int ith, int nth) {
    using namespace moe_engine;
    const int64_t E = x->ne[0], hc = x->ne[1], KD = hc * E, nbd = KD / 32;
    const float * xf = (const float *) x->data, * gw = (const float *) moe_engine::oracle(wn)->data;
    const svbool_t p32 = svptrue_b32();
    const bool g64 = MD == 2;
    // GGML_MOE_PROF: hc mix phases in timer slots 10..14 (printed with the MoE phases)
    const bool pr = c->prof && moe_prof_live(); uint64_t t_last = pr ? tick() : 0;
    // GGML_HC_UPF=1: request this thread's down/inject range and up tiles into L2 at entry (the up matmul's ~11 scattered 2 KB tile
    // streams per thread start cold ~19 us later: dsXR, up 11 us and down/inject 15 us for 2.4 MB per mix, ~1.9 ms per token).
    // GGML_HC_NEXT_PF issued the same requests at the end of the previous node (up 11 -> 7 us, tg unchanged)
    static const bool upf = getenv("GGML_HC_UPF") && atoi(getenv("GGML_HC_UPF")) != 0;
    if (upf) hc_mix_prefetch(wd, wu, E, hc, ith, nth);

    // per-stream 1/rms, by every thread (hc*E floats, from L2 after the first readers)
    float inv[8];
    for (int64_t s = 0; s < hc; s++) {
        const float * r = xf + s * E;
        v_f32 a0 = svdup_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
        for (int64_t i = 0; i < E; i += 64) {
            const v_f32 v0 = svld1_f32(p32, r + i), v1 = svld1_f32(p32, r + i + 16), v2 = svld1_f32(p32, r + i + 32), v3 = svld1_f32(p32, r + i + 48);
            a0 = svmla_f32_x(p32, a0, v0, v0); a1 = svmla_f32_x(p32, a1, v1, v1); a2 = svmla_f32_x(p32, a2, v2, v2); a3 = svmla_f32_x(p32, a3, v3, v3);
        }
        const float ss = svaddv_f32(p32, svadd_f32_x(p32, svadd_f32_x(p32, a0, a1), svadd_f32_x(p32, a2, a3)));
        inv[s] = 1.0f / sqrtf(ss / (float) E + eps);
    }

    HP(10);
    // down / inject matmul: this thread's (tile, block) range, xn quantized for the blocks it reads
    const int64_t ND = (n_lo + hc + 15) / 16, U = ND * nbd;
    auto ustart = [&](int w) { const int64_t v = U * w / nth; return g64 ? v & ~(int64_t) 1 : v; };
    const int64_t u0 = ustart(ith), u1 = ustart(ith + 1);
    {
        alignas(256) float xn[16384];
        alignas(256) uint8_t xr[16384 / 32 * 64];
        const int64_t len = u1 - u0, q0 = len > 0 ? u0 % nbd : 0;
        // GGML_HC_GW_COPY=1 (test): this thread's slice of the hc norm weight (f32, 32 KB per layer, a host tensor read cold every
        // token) copied once into memory it first-touches; same values. dsXT: prep (xn = x * inv * gw, then its records) 10.3 of the
        // 15.4 us of down/inject, the weight kernel 5.1
        static const bool gwcopy = getenv("GGML_HC_GW_COPY") && atoi(getenv("GGML_HC_GW_COPY")) != 0;
        const float * gwl = nullptr;
        if (gwcopy && len > 0) {
            static thread_local std::unordered_map<const void *, float *> tlg;
            auto it = tlg.find(gw);
            if (it == tlg.end()) {
                const int64_t nb = std::min<int64_t>(len, nbd);
                float * buf = (float *) aligned_alloc(256, (size_t) ((nb * 32 * 4 + 255) & ~(int64_t) 255));
                for (int64_t k = 0; k < nb; k++) memcpy(buf + k * 32, gw + ((q0 + k) % nbd) * 32, 32 * sizeof(float));
                it = tlg.emplace(gw, buf).first;
            }
            gwl = it->second;
        }
        auto gwp = [&](int64_t b) { return gwl ? gwl + ((b - q0 + nbd) % nbd) * 32 : gw + b * 32; };
        // GGML_HC_PREP_PROF=2: thread 0's xn time and quantize time per hc mix, printed at exit
        static const bool pp2 = getenv("GGML_HC_PREP_PROF") && atoi(getenv("GGML_HC_PREP_PROF")) == 2;
        static std::atomic<uint64_t> pp_n{0}, pp_x{0}, pp_q{0};
        uint8_t * xdst = xr;   // where prep writes the records (this thread's, or its CMG's shared copy)
        auto prep = [&](int64_t b0, int64_t b1) {   // xn and its records for blocks [b0, b1)
            const uint64_t ta = pp2 && ith == 0 ? tick() : 0;
            for (int64_t b = b0; b < b1; b++) {
                const int64_t s = b * 32 / E; const float sc = inv[s];
                const float * g = gwp(b);
                for (int64_t i = b * 32, j = 0; i < b * 32 + 32; i += 16, j += 16)
                    svst1_f32(p32, xn + i, svmul_f32_x(p32, svmul_n_f32_x(p32, svld1_f32(p32, xf + i), sc), svld1_f32(p32, g + j)));
            }
            const uint64_t tb = pp2 && ith == 0 ? tick() : 0;
            quant_range(g64, xn, xdst, b0, b1);
            if (pp2 && ith == 0) {
                static const bool reg = [] { atexit([] { uint64_t f; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f)); const double n = (double) pp_n.load();
                    if (n > 0) fprintf(stderr, "HC_PREP_PROF thread 0 per hc mix (%.0f): xn %.2f us, quantize %.2f us\n", n, pp_x.load() * 1e6 / f / n, pp_q.load() * 1e6 / f / n); }); return true; }();
                (void) reg; pp_x += tb - ta; pp_q += tick() - tb;
            }
        };
        if (pp2 && ith == 0) pp_n++;
        // GGML_HC_XQ_CMG=1: the CMG's threads quantize all nbd blocks of xn once (even-aligned shares) into the CMG's shared records,
        // then a CMG-only sync. The per-thread prep re-quantized each block once per tile row it reads (17 x 256 block records per
        // mix for 256 distinct ones): dsXU, prep ~11 us mean per thread (thread 0: xn 1.6, quantize 3.7) of down/inject's 15.4
        static const bool xq_cmg = !(getenv("GGML_HC_XQ_CMG") && atoi(getenv("GGML_HC_XQ_CMG")) == 0);   // default on (dsXV: tg +2.5%, hashes equal)
        const uint8_t * xrk = xr;
        const bool ip = pr && item_prof(); ITB;
        if (xq_cmg && KD <= 16384 && c->G * c->gsz == nth && !gwl) {
            const int gsz = c->gsz, g = ith / gsz, w = ith % gsz;
            const int64_t np = nbd / 2, pa = 2 * (np * w / gsz), pb = 2 * (np * (w + 1) / gsz);
            xdst = KD <= moe_engine::KMAX ? c->xq[g] : c->xqh[g];
            if (pb > pa) prep(pa, pb);
            ITE(5, 0);
            wait(c->cbar[g], gsz);
            ITE(6, 0);
            xrk = xdst;
        } else {
            if (len >= nbd) prep(0, nbd);
            else if (len > 0 && q0 + len <= nbd) prep(q0, q0 + len);
            else if (len > 0) { prep(q0, nbd); prep(0, q0 + len - nbd); }
        }
        // GGML_HC_PREP_PROF=1 (with GGML_MOE_PROF): the prep (xn from the freshly written x, then its records) is charged to the
        // "per-stream rms" slot, so "down/inject" is the weight kernel alone
        static const bool prep_prof = getenv("GGML_HC_PREP_PROF") && atoi(getenv("GGML_HC_PREP_PROF")) != 0;
        if (prep_prof) HP(10);
        const wmat md = mat(wd, 0);
        int k = 0;   // partial tiles (at most the first and the last of the range), whole tiles straight to hfull
        for (int64_t u = u0; u < u1;) {
            const int64_t tl = u / nbd, bs = u % nbd, be = std::min<int64_t>(nbd, bs + (u1 - u));
            pf_next nx; nx.ext = (int) (bs + (u1 - u)); nx.cold = u == u0;
            const v_f32 r = kern_kx<PFD, MD>(pfx_mode(), md.wq, md.ws, (int) tl, xrk, (int) nbd, (int) bs, (int) be, nx);
            ITE(7, u != u0);
            if (bs == 0 && be == nbd) svst1_f32(p32, c->hfull[tl], r);
            else { GGML_ASSERT(k < 3); svst1_f32(p32, c->hp[ith].v[k], r); c->hp[ith].t[k] = (int) tl; k++; }
            u += be - bs;
        }
        for (; k < 3; k++) c->hp[ith].t[k] = -1;
    }
    HP(11);
    // GGML_HC_UPW (default on): this thread's tiles of the up matmul (~11 short cold streams of 2 KB) requested now, so they arrive while it waits for the others and reduces.
    // At the node's start (GGML_HC_UPF) the same requests got in the way of the down matmul
    static const bool upw = !(getenv("GGML_HC_UPW") && atoi(getenv("GGML_HC_UPW")) == 0);   // q170 / q171: Qwen4 +0.8%, above in every round
    if (upw) {
        constexpr int WBU = MD == 1 ? 512 : 256;
        const wmat mu = mat(wu, 0); const int64_t nbu = n_lo / 32, NG = E / 16, ga = NG * ith / nth, gb = NG * (ith + 1) / nth;
        for (int64_t s = 0; s < hc; s++) {
            for (int64_t t = (s * NG + ga) * nbu; t < (s * NG + gb) * nbu; t++) pf2_block<WBU>(mu.wq + (size_t) t * WBU);
            for (int64_t t = (s * NG + ga) * nbu; t < (s * NG + gb) * nbu; t += 8) PF2(mu.ws + (size_t) t * 16);
        }
    }
    wait_all(c, ith);
    HP(12);

    // every thread reduces the down tiles itself (17 x a few partial vectors) and applies silu(v / hc) to the lo rows: no second sync.
    // Thread 0 writes the raw inject logits.
    alignas(256) float lov_own[1024];
    // GGML_HC_RED_CMG=1: the CMG's threads split the ND tiles and reduce each once into the CMG's shared lo vector, then a CMG-only
    // sync (every thread reduced all 17 tiles, ~51 partial lines from other CMGs per thread: dsXS reduce + silu ~5.7 us per mix)
    static const bool red_cmg = !(getenv("GGML_HC_RED_CMG") && atoi(getenv("GGML_HC_RED_CMG")) == 0);   // default on (dsXY: reduce 5.8 -> 3.3 us, hashes equal)
    const bool rc = red_cmg && c->G * c->gsz == nth && c->G <= 4 && n_lo <= 1024;
    const int rg = rc ? ith / c->gsz : 0, rw = rc ? ith % c->gsz : 0;
    float * lov = rc ? c->hlov[rg] : lov_own;
    const int64_t t_lo = rc ? ND * rw / c->gsz : 0, t_hi = rc ? ND * (rw + 1) / c->gsz : ND;
    const bool inj_w = rc ? rg == 0 : ith == 0;   // one writer of the raw inject logits
    for (int64_t t = t_lo; t < t_hi; t++) {
        v_f32 acc = svdup_n_f32(0.0f);
        // start at the first thread whose range can reach tile t (ustart(w) <= t * nbd, with the g64 even rounding): ~3 contributors
        // per tile instead of scanning from thread 0 (dsSL: 8.2 us of remote-line reads per thread per call)
        int w0 = (int) std::min<int64_t>(nth - 1, (t * nbd) * nth / U);
        while (w0 > 0 && ustart(w0) > t * nbd) w0--;
        for (int w = w0; w < nth; w++) {
            const int64_t a = ustart(w), b = ustart(w + 1);
            if (a >= (t + 1) * nbd) break;
            if (b <= t * nbd) continue;
            if (a <= t * nbd && b >= (t + 1) * nbd) { acc = svld1_f32(p32, c->hfull[t]); break; }
            for (int k = 0; k < 3; k++) if (c->hp[w].t[k] == (int) t) acc = svadd_f32_x(p32, acc, svld1_f32(p32, c->hp[w].v[k]));
        }
        if (t * 16 + 16 <= n_lo) {
            svst1_f32(p32, lov + t * 16, ggml_v_silu(p32, svmul_n_f32_x(p32, acc, 1.0f / (float) hc)));
        } else {
            alignas(64) float v[16]; svst1_f32(p32, v, acc);
            for (int r = 0; r < 16; r++) {
                const int64_t row = t * 16 + r;
                if (row < n_lo) { const float z = v[r] / (float) hc; lov[row] = z / (1.0f + expf(-z)); }
                else if (row < n_lo + hc && inj_w) out[E + (row - n_lo)] = v[r];
            }
        }
    }
    if (rc) moe_engine::wait(c->cbar[rg], c->gsz);

    HP(13);
    // up matmul + gated mean: element groups of 16, the hc gate tiles of a group computed together, mixed written directly
    {
        const int nbu = n_lo / 32;
        alignas(256) uint8_t lr[1024 / 32 * 64];
        quant_range(g64, lov, lr, 0, nbu);
        const wmat mu = mat(wu, 0);
        const int64_t NG = E / 16, ga = NG * ith / nth, gb = NG * (ith + 1) / nth, TS = E / 16;
        const float ih = 1.0f / (float) hc;
        // GGML_HC_UP_LOCAL=1 (test): this thread's up tiles ((gb - ga) groups x hc streams, ~11 tiles of 2 KB at stride TS: short cold
        // streams, dsXS/dsXV up ~11 us) copied once into one contiguous private region it first-touches (data, then scales), read
        // as local tiles (j - ga) * hc + s. Same tiles, same kernel: same results
        static const bool up_local = getenv("GGML_HC_UP_LOCAL") && atoi(getenv("GGML_HC_UP_LOCAL")) != 0;
        const uint8_t * uq = mu.wq; const uint16_t * us = mu.ws; bool uloc = false;
        if (up_local && gb > ga) {
            struct uc { uint8_t * q; uint16_t * sc; int64_t ga, gb; uint64_t sig; };
            static thread_local std::unordered_map<const void *, uc> tlu;
            constexpr int WBU = MD == 1 ? 512 : 256;
            // the copy is checked against a sample of its source each call (first and last tile's first 8 bytes, first scales): a
            // tensor rebuilt at the same address (tests, a reloaded model) must not reuse a stale copy (dsXW: test-ffnhalf failed)
            auto sig_of = [&]() {
                const int64_t t0 = ga, t1 = (hc - 1) * TS + (gb - 1);
                uint64_t a, b, d; memcpy(&a, mu.wq + (size_t) t0 * nbu * WBU, 8); memcpy(&b, mu.wq + (size_t) t1 * nbu * WBU, 8);
                memcpy(&d, mu.ws + (size_t) t0 * nbu * 16, 8);
                return a ^ (b * 0x9e3779b97f4a7c15ull) ^ (d * 0xc2b2ae3d27d4eb4full);
            };
            const uint64_t sig = sig_of();
            auto it = tlu.find(wu->data);
            if (it != tlu.end() && (it->second.ga != ga || it->second.gb != gb || it->second.sig != sig)) {
                free(it->second.q); free(it->second.sc); tlu.erase(it); it = tlu.end();
            }
            if (it == tlu.end()) {
                const int64_t nt = (gb - ga) * hc;
                uint8_t * q = (uint8_t *) aligned_alloc(256, (size_t) ((nt * nbu * WBU + 255) & ~(int64_t) 255));
                uint16_t * sc = (uint16_t *) aligned_alloc(256, (size_t) ((nt * nbu * 32 + 255) & ~(int64_t) 255));
                for (int64_t j = ga; j < gb; j++) for (int64_t s = 0; s < hc; s++) {
                    const int64_t lt = (j - ga) * hc + s, t = s * TS + j;
                    memcpy(q + (size_t) lt * nbu * WBU, mu.wq + (size_t) t * nbu * WBU, (size_t) nbu * WBU);
                    memcpy(sc + (size_t) lt * nbu * 16, mu.ws + (size_t) t * nbu * 16, (size_t) nbu * 32);
                }
                it = tlu.insert_or_assign(wu->data, uc{ q, sc, ga, gb, sig }).first;
            }
            uq = it->second.q; us = it->second.sc; uloc = true;
        }
        const bool ip = pr && item_prof(); ITB;
        for (int64_t j = ga; j < gb; j++) {
            v_f32 acc = svdup_n_f32(0.0f);
            for (int64_t s = 0; s < hc; s++) {
                const v_f32 g = kern_k<PFD, MD>(uq, us, uloc ? (int) ((j - ga) * hc + s) : (int) (s * TS + j), lr, nbu, 0, nbu);
                ITE(8, (j - ga) * hc + s);
                const int64_t i = s * E + j * 16;
                const v_f32 xnv = svmul_f32_x(p32, svmul_n_f32_x(p32, svld1_f32(p32, xf + i), inv[s]), svld1_f32(p32, gw + i));
                acc = svmla_f32_x(p32, acc, xnv, ggml_v_sigmoid(p32, g));
                ITE(9, (j - ga) * hc + s);
            }
            svst1_f32(p32, out + j * 16, svmul_n_f32_x(p32, acc, ih));
        }
        // GGML_HC_OUT_CLEAN=1 (dc cvac) / 2 (dc civac): clean this thread's output lines to the point of coherence, so that the
        // first one-token matvec reading the mixed vector from every CMG (the indexer k_proj, dsXE: 40 us vs 9 for the next reader)
        // does not snoop each line out of the writer CMG's L2
        static const int oclean = getenv("GGML_HC_OUT_CLEAN") ? atoi(getenv("GGML_HC_OUT_CLEAN")) : 0;
        if (oclean && gb > ga) {
            __asm__ volatile("dsb ish" ::: "memory");
            for (uintptr_t a = ((uintptr_t) (out + ga * 16)) & ~(uintptr_t) 255; a < (uintptr_t) (out + gb * 16); a += 256) {
                if (oclean == 2) __asm__ volatile("dc civac, %0" :: "r"(a) : "memory");
                else             __asm__ volatile("dc cvac, %0"  :: "r"(a) : "memory");
            }
        }
    }
    HP(14);
    // no end sync: the node's barrier follows
}

// GGML_HC_NEXT_PF=1: at the end of an engine node, each thread requests into L2 the part of the next engine node's hc mix weights
// (W_di over K = hc*E, W_up) it will read there (same split as hc_mix_core). dsUP: the hc mixes stream their 2.4 MB at ~2 GB/s per
// thread (down/inject 15.2 us, up 11.2 us per FFN half; 41 us of its 127 with the reduce and the sync; 24 us per mixer half): short
// per-thread streams from HBM, no reuse. The requests overlap the node barrier and the executor step instead.
static bool hc_next_pf_on() {
    static const bool v = getenv("GGML_HC_NEXT_PF") && atoi(getenv("GGML_HC_NEXT_PF")) != 0;
    return v;
}
static void hc_mix_prefetch(const ggml_tensor * wd, const ggml_tensor * wu, int64_t E, int64_t hc, int ith, int nth) {
    if (!wd || !wu || !wd->data || !wu->data) return;
    const bool g64 = sdot_is_g64(wd); const int64_t WB = sdot_is_q8(wd) ? 512 : 256;
    const int64_t n_lo = wd->ne[1] - hc, KD = hc * E, nbd = KD / 32;
    const int64_t ND = (n_lo + hc + 15) / 16, U = ND * nbd;
    auto ustart = [&](int w) { const int64_t v = U * w / nth; return g64 ? v & ~(int64_t) 1 : v; };
    const int64_t u0 = ustart(ith), u1 = ustart(ith + 1);
    const moe_engine::wmat md = moe_engine::mat(wd, 0);
    for (int64_t u = u0; u < u1;) {
        const int64_t tl = u / nbd, bs = u % nbd, be = std::min<int64_t>(nbd, bs + (u1 - u));
        const char * a = (const char *) (md.wq + (size_t) (tl * nbd + bs) * WB);
        for (int64_t o = 0; o < (be - bs) * WB; o += 256) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(a + o));
        const char * sa = (const char *) (md.ws + (size_t) (tl * nbd + bs) * 16);
        for (int64_t o = 0; o < (be - bs) * 32; o += 256) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(sa + o));
        u += be - bs;
    }
    const moe_engine::wmat mu = moe_engine::mat(wu, 0);
    const int64_t nbu = n_lo / 32, NG = E / 16, ga = NG * ith / nth, gb = NG * (ith + 1) / nth, TS = E / 16;
    for (int64_t j = ga; j < gb; j++) for (int64_t s = 0; s < hc; s++) {
        const int64_t t = s * TS + j;
        const char * a = (const char *) (mu.wq + (size_t) t * nbu * WB);
        for (int64_t o = 0; o < nbu * WB; o += 256) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(a + o));
        __asm__ volatile("prfm pldl2keep, [%0]" :: "r"((const char *) (mu.ws + (size_t) t * nbu * 16)));
    }
}

// GGML_HC_PFD: the hc mix's prefetch distance (8, 16, 32; default: GGML_MOE_PFD's, 16)
static int hc_pfd() {
    static const int v = [] { const char * e = getenv("GGML_HC_PFD"); if (!e) e = getenv("GGML_MOE_PFD");
                              const int p = e ? atoi(e) : 16; return p >= 32 ? 32 : p >= 16 ? 16 : 8; }();
    return v;
}
// The same with the work that every thread used to repeat shared by the 12 threads of a CMG: the sums of squares, the input's records, the reduced and quantized low vector (a037: 4 tokens took 80 - 86 us
// against 21 for one, with 1 us of products; each thread read all streams of all tokens from the other threads' caches). The up tiles are asked for while the threads wait. GGML_HC_NT_SHARE=0: as before.
// Only the order of the sums of squares differs
struct hc_nt_bufs { alignas(256) uint8_t xr[8 * (16384 / 32) * 64]; alignas(256) float sq[64][32]; alignas(256) float lov[8][1024]; alignas(256) uint8_t lr[8 * (1024 / 32) * 64]; };
static hc_nt_bufs * hc_nt_get(int g) { static hc_nt_bufs * b = (hc_nt_bufs *) aligned_alloc(65536, (8 * sizeof(hc_nt_bufs) + 65535) / 65536 * 65536); return b + g; }
template <int MD, int PFD, int NT>
static void hc_mix_core_ns(ggml_sdot_moe_ctx * c, const ggml_tensor * x, const ggml_tensor * wn, const ggml_tensor * wd, const ggml_tensor * wu,
                           int32_t n_lo, float eps, float * const * mix, float * const * inj, int ith, int nth) {
    using namespace moe_engine;
    const int64_t E = x->ne[0], hc = x->ne[1], KD = hc * E, nbd = KD / 32;
    const int gsz = c->gsz, g = ith / gsz, w = ith % gsz; hc_nt_bufs * B = hc_nt_get(g);
    const float * gw = (const float *) wn->data; const svbool_t p32 = svptrue_b32(); const bool g64 = MD == 2;
    const float * xf[NT]; for (int t = 0; t < NT; t++) xf[t] = (const float *) ((const char *) x->data + t * x->nb[2]);
    const bool pr = c->prof && moe_prof_live(); uint64_t t_last = pr ? tick() : 0;
    // 1. sums of squares: this thread's slice of the elements, for every stream of every token
    {
        float * sq = B->sq[w]; const int64_t nc = E / 64, a = nc * w / gsz * 64, b = nc * (w + 1) / gsz * 64;
        for (int t = 0; t < NT; t++) for (int64_t s = 0; s < hc; s++) {
            const float * r = xf[t] + s * E; v_f32 a0 = svdup_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
            for (int64_t i = a; i < b; i += 64) {
                const v_f32 v0 = svld1_f32(p32, r + i), v1 = svld1_f32(p32, r + i + 16), v2 = svld1_f32(p32, r + i + 32), v3 = svld1_f32(p32, r + i + 48);
                a0 = svmla_f32_x(p32, a0, v0, v0); a1 = svmla_f32_x(p32, a1, v1, v1); a2 = svmla_f32_x(p32, a2, v2, v2); a3 = svmla_f32_x(p32, a3, v3, v3);
            }
            sq[t * hc + s] = svaddv_f32(p32, svadd_f32_x(p32, svadd_f32_x(p32, a0, a1), svadd_f32_x(p32, a2, a3)));
        }
        wait(c->cbar[g], gsz);
    }
    float inv[NT][8];
    for (int t = 0; t < NT; t++) for (int64_t s = 0; s < hc; s++) { float ss = 0; for (int k = 0; k < gsz; k++) ss += B->sq[k][t * hc + s]; inv[t][s] = 1.0f / sqrtf(ss / (float) E + eps); }
    HP(10);
    // 2. the input's records once per CMG
    {
        alignas(256) float xn[1024]; const int64_t np = nbd / 2, W = np * NT, pa = W * w / gsz, pb = W * (w + 1) / gsz;
        for (int64_t q = pa; q < pb; ) {
            const int t = (int) (q / np); const int64_t p0 = q % np, n = std::min<int64_t>({ 16, np - p0, pb - q }), b0 = 2 * p0;
            for (int64_t b = 0; b < 2 * n; b++) { const float sc = inv[t][(b0 + b) * 32 / E];
                for (int64_t i = 0; i < 32; i += 16) svst1_f32(p32, xn + b * 32 + i, svmul_f32_x(p32, svmul_n_f32_x(p32, svld1_f32(p32, xf[t] + (b0 + b) * 32 + i), sc), svld1_f32(p32, gw + (b0 + b) * 32 + i))); }
            quant_range(g64, xn - b0 * 32, B->xr + (size_t) t * nbd * 64, b0, b0 + 2 * n); q += n;
        }
        wait(c->cbar[g], gsz);
    }
    const int64_t ND = (n_lo + hc + 15) / 16, U = ND * nbd;
    auto ustart = [&](int v_) { const int64_t v = U * v_ / nth; return g64 ? v & ~(int64_t) 1 : v; };
    const int64_t u0 = ustart(ith), u1 = ustart(ith + 1);
    {
        const wmat md = mat(wd, 0); int k = 0;
        for (int64_t u = u0; u < u1;) {
            const int64_t tl = u / nbd, bs = u % nbd, be = std::min<int64_t>(nbd, bs + (u1 - u));
            v_f32 r[NT]; kern_kt<PFD, MD, NT>(md.wq, md.ws, (int) tl, B->xr, (int) nbd, (int) bs, (int) be, r);
            if (bs == 0 && be == nbd) { for (int t = 0; t < NT; t++) svst1_f32(p32, c->hfullt[t][tl], r[t]); }
            else { GGML_ASSERT(k < 3); for (int t = 0; t < NT; t++) svst1_f32(p32, c->hpt[ith].v[t][k], r[t]); c->hpt[ith].t[k] = (int) tl; k++; }
            u += be - bs;
        }
        for (; k < 3; k++) c->hpt[ith].t[k] = -1;
    }
    HP(11);
    const int nbu = n_lo / 32; const int64_t NG = E / 16, ga = NG * ith / nth, gb = NG * (ith + 1) / nth, TS = E / 16; const wmat mu = mat(wu, 0);
    {   // this thread's up tiles: one run of neighbours in each stream
        const size_t WB = MD == 1 ? 512 : 256;
        for (int64_t s = 0; s < hc; s++) { const char * a = (const char *) (mu.wq + (size_t) (s * TS + ga) * nbu * WB); for (size_t o = 0; o < (size_t) (gb - ga) * nbu * WB; o += 256) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(a + o));
            const char * z = (const char *) (mu.ws + (size_t) (s * TS + ga) * nbu * 16); for (size_t o = 0; o < (size_t) (gb - ga) * nbu * 32; o += 256) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(z + o)); }
    }
    wait_all(c, ith);
    HP(12);
    // 3. the low vector reduced, activated and quantized once per CMG
    {
        const int64_t W = ND * NT, a_ = W * w / gsz, b_ = W * (w + 1) / gsz;
        for (int64_t q = a_; q < b_; q++) {
            const int t = (int) (q % NT); const int64_t tl = q / NT; v_f32 acc = svdup_n_f32(0.0f);
            int w0 = (int) std::min<int64_t>(nth - 1, (tl * nbd) * nth / U); while (w0 > 0 && ustart(w0) > tl * nbd) w0--;
            for (int v = w0; v < nth; v++) {
                const int64_t a = ustart(v), b = ustart(v + 1);
                if (a >= (tl + 1) * nbd) break;
                if (b <= tl * nbd) continue;
                if (a <= tl * nbd && b >= (tl + 1) * nbd) { acc = svld1_f32(p32, c->hfullt[t][tl]); break; }
                for (int k = 0; k < 3; k++) if (c->hpt[v].t[k] == (int) tl) acc = svadd_f32_x(p32, acc, svld1_f32(p32, c->hpt[v].v[t][k]));
            }
            if (tl * 16 + 16 <= n_lo) svst1_f32(p32, B->lov[t] + tl * 16, ggml_v_silu(p32, svmul_n_f32_x(p32, acc, 1.0f / (float) hc)));
            else {
                alignas(64) float v[16]; svst1_f32(p32, v, acc);
                for (int r = 0; r < 16; r++) { const int64_t row = tl * 16 + r;
                    if (row < n_lo) { const float z = v[r] / (float) hc; B->lov[t][row] = z / (1.0f + expf(-z)); }
                    else if (row < n_lo + hc && g == 0) inj[t][row - n_lo] = v[r]; }
            }
        }
        wait(c->cbar[g], gsz);
        const int64_t np = nbu / 2, P = np * NT, pa = P * w / gsz, pb = P * (w + 1) / gsz;
        for (int64_t q = pa; q < pb; q++) { const int t = (int) (q / np); const int b0 = (int) (2 * (q % np)); quant_range(g64, B->lov[t], B->lr + (size_t) t * nbu * 64, b0, b0 + 2); }
        wait(c->cbar[g], gsz);
    }
    HP(13);
    // 4. up, sigmoid, mean of the gated streams
    {
        const float ih = 1.0f / (float) hc; alignas(256) float acc[64][NT][16]; GGML_ASSERT(gb - ga <= 64); memset(acc, 0, sizeof(float) * 16 * NT * (size_t) (gb - ga));
        for (int64_t s = 0; s < hc; s++) for (int64_t j = ga; j < gb; j++) {
            v_f32 y[NT]; kern_kt<PFD, MD, NT>(mu.wq, mu.ws, (int) (s * TS + j), B->lr, nbu, 0, nbu, y); const int64_t i = s * E + j * 16;
            for (int t = 0; t < NT; t++) { const v_f32 xnv = svmul_f32_x(p32, svmul_n_f32_x(p32, svld1_f32(p32, xf[t] + i), inv[t][s]), svld1_f32(p32, gw + i)); float * a = acc[j - ga][t]; svst1_f32(p32, a, svmla_f32_x(p32, svld1_f32(p32, a), xnv, ggml_v_sigmoid(p32, y[t]))); }
        }
        for (int64_t j = ga; j < gb; j++) for (int t = 0; t < NT; t++) svst1_f32(p32, mix[t] + j * 16, svmul_n_f32_x(p32, svld1_f32(p32, acc[j - ga][t]), ih));
    }
    HP(14);
}
// hc_mix_core for NT = 2..4 tokens (verify passes): one pass over the down/inject and up weights for all tokens (kern_kt), one sync
// instead of NT. Per token the same arithmetic as hc_mix_core (kern_kt = kern_k per token): bit-identical. x: [E, hc, NT] (tokens
// x->nb[2] apart); mix[t]: E gated stream means, inj[t]: hc raw inject logits (thread 0). No end sync.
template <int MD, int PFD, int NT>
static void hc_mix_core_nt(ggml_sdot_moe_ctx * c, const ggml_tensor * x, const ggml_tensor * wn, const ggml_tensor * wd, const ggml_tensor * wu,
                           int32_t n_lo, float eps, float * const * mix, float * const * inj, int ith, int nth) {
    using namespace moe_engine;
    const int64_t E = x->ne[0], hc = x->ne[1], KD = hc * E, nbd = KD / 32;
    const float * gw = (const float *) wn->data;
    const svbool_t p32 = svptrue_b32();
    const bool g64 = MD == 2;
    const float * xf[NT];
    for (int t = 0; t < NT; t++) xf[t] = (const float *) ((const char *) x->data + t * x->nb[2]);

    float inv[NT][8];
    for (int t = 0; t < NT; t++) for (int64_t s = 0; s < hc; s++) {
        const float * r = xf[t] + s * E;
        v_f32 a0 = svdup_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
        for (int64_t i = 0; i < E; i += 64) {
            const v_f32 v0 = svld1_f32(p32, r + i), v1 = svld1_f32(p32, r + i + 16), v2 = svld1_f32(p32, r + i + 32), v3 = svld1_f32(p32, r + i + 48);
            a0 = svmla_f32_x(p32, a0, v0, v0); a1 = svmla_f32_x(p32, a1, v1, v1); a2 = svmla_f32_x(p32, a2, v2, v2); a3 = svmla_f32_x(p32, a3, v3, v3);
        }
        const float ss = svaddv_f32(p32, svadd_f32_x(p32, svadd_f32_x(p32, a0, a1), svadd_f32_x(p32, a2, a3)));
        inv[t][s] = 1.0f / sqrtf(ss / (float) E + eps);
    }

    const int64_t ND = (n_lo + hc + 15) / 16, U = ND * nbd;
    auto ustart = [&](int w) { const int64_t v = U * w / nth; return g64 ? v & ~(int64_t) 1 : v; };
    const int64_t u0 = ustart(ith), u1 = ustart(ith + 1);
    {
        alignas(256) float xn[16384];
        static thread_local uint8_t * const xr = (uint8_t *) aligned_alloc(256, 8 * (16384 / 32) * 64);   // (on the heap: a thread's static storage comes out of its stack, once per instance of this template)
        auto prep = [&](int64_t b0, int64_t b1) {
            for (int t = 0; t < NT; t++) {
                for (int64_t b = b0; b < b1; b++) {
                    const int64_t s = b * 32 / E; const float sc = inv[t][s];
                    for (int64_t i = b * 32; i < b * 32 + 32; i += 16)
                        svst1_f32(p32, xn + i, svmul_f32_x(p32, svmul_n_f32_x(p32, svld1_f32(p32, xf[t] + i), sc), svld1_f32(p32, gw + i)));
                }
                quant_range(g64, xn, xr + (size_t) t * nbd * 64, b0, b1);
            }
        };
        const int64_t len = u1 - u0, q0 = len > 0 ? u0 % nbd : 0;
        if (len >= nbd) prep(0, nbd);
        else if (len > 0 && q0 + len <= nbd) prep(q0, q0 + len);
        else if (len > 0) { prep(q0, nbd); prep(0, q0 + len - nbd); }
        const wmat md = mat(wd, 0);
        int k = 0;
        for (int64_t u = u0; u < u1;) {
            const int64_t tl = u / nbd, bs = u % nbd, be = std::min<int64_t>(nbd, bs + (u1 - u));
            v_f32 r[NT];
            kern_kt<PFD, MD, NT>(md.wq, md.ws, (int) tl, xr, (int) nbd, (int) bs, (int) be, r);
            if (bs == 0 && be == nbd) { for (int t = 0; t < NT; t++) svst1_f32(p32, c->hfullt[t][tl], r[t]); }
            else { GGML_ASSERT(k < 3); for (int t = 0; t < NT; t++) svst1_f32(p32, c->hpt[ith].v[t][k], r[t]); c->hpt[ith].t[k] = (int) tl; k++; }
            u += be - bs;
        }
        for (; k < 3; k++) c->hpt[ith].t[k] = -1;
    }
    wait_all(c, ith);

    alignas(256) float lov[NT][1024];
    for (int64_t tl = 0; tl < ND; tl++) {
        v_f32 acc[NT];
        for (int t = 0; t < NT; t++) acc[t] = svdup_n_f32(0.0f);
        int w0 = (int) std::min<int64_t>(nth - 1, (tl * nbd) * nth / U);
        while (w0 > 0 && ustart(w0) > tl * nbd) w0--;
        for (int w = w0; w < nth; w++) {
            const int64_t a = ustart(w), b = ustart(w + 1);
            if (a >= (tl + 1) * nbd) break;
            if (b <= tl * nbd) continue;
            if (a <= tl * nbd && b >= (tl + 1) * nbd) { for (int t = 0; t < NT; t++) acc[t] = svld1_f32(p32, c->hfullt[t][tl]); break; }
            for (int k = 0; k < 3; k++) if (c->hpt[w].t[k] == (int) tl) for (int t = 0; t < NT; t++) acc[t] = svadd_f32_x(p32, acc[t], svld1_f32(p32, c->hpt[w].v[t][k]));
        }
        for (int t = 0; t < NT; t++) {
            if (tl * 16 + 16 <= n_lo) {
                svst1_f32(p32, lov[t] + tl * 16, ggml_v_silu(p32, svmul_n_f32_x(p32, acc[t], 1.0f / (float) hc)));
            } else {
                alignas(64) float v[16]; svst1_f32(p32, v, acc[t]);
                for (int r = 0; r < 16; r++) {
                    const int64_t row = tl * 16 + r;
                    if (row < n_lo) { const float z = v[r] / (float) hc; lov[t][row] = z / (1.0f + expf(-z)); }
                    else if (row < n_lo + hc && ith == 0) inj[t][row - n_lo] = v[r];
                }
            }
        }
    }

    {
        const int nbu = n_lo / 32;
        alignas(256) uint8_t lr[8][1024 / 32 * 64];   // NT records, contiguous (nbu * 64 B apart)
        uint8_t * lrp = &lr[0][0];
        for (int t = 0; t < NT; t++) quant_range(g64, lov[t], lrp + (size_t) t * nbu * 64, 0, nbu);
        const wmat mu = mat(wu, 0);
        const int64_t NG = E / 16, ga = NG * ith / nth, gb = NG * (ith + 1) / nth, TS = E / 16;
        const float ih = 1.0f / (float) hc;
        for (int64_t j = ga; j < gb; j++) {
            v_f32 acc[NT];
            for (int t = 0; t < NT; t++) acc[t] = svdup_n_f32(0.0f);
            for (int64_t s = 0; s < hc; s++) {
                v_f32 g[NT];
                kern_kt<PFD, MD, NT>(mu.wq, mu.ws, (int) (s * TS + j), lrp, nbu, 0, nbu, g);
                const int64_t i = s * E + j * 16;
                for (int t = 0; t < NT; t++) {
                    const v_f32 xnv = svmul_f32_x(p32, svmul_n_f32_x(p32, svld1_f32(p32, xf[t] + i), inv[t][s]), svld1_f32(p32, gw + i));
                    acc[t] = svmla_f32_x(p32, acc[t], xnv, ggml_v_sigmoid(p32, g[t]));
                }
            }
            for (int t = 0; t < NT; t++) svst1_f32(p32, mix[t] + j * 16, svmul_n_f32_x(p32, acc[t], ih));
        }
    }
}
// GGML_HC_MIX_NT (default 1): the hc mixes of a 2..4-token pass at once (hc_mix_core_nt); 0: one hc_mix_core per token
static bool hc_mix_nt_on() { static const bool v = !(getenv("GGML_HC_MIX_NT") && atoi(getenv("GGML_HC_MIX_NT")) == 0); return v; }
template <int MD, int NT>
static void hc_mix_any_nt(ggml_sdot_moe_ctx * c, const ggml_tensor * x, const ggml_tensor * wn, const ggml_tensor * wd, const ggml_tensor * wu,
                          int32_t n_lo, float eps, float * const * mix, float * const * inj, int ith, int nth) {
    const int p = hc_pfd();
    static const bool share = !(getenv("GGML_HC_NT_SHARE") && atoi(getenv("GGML_HC_NT_SHARE")) == 0);
    if (share && c->G * c->gsz == nth && c->G <= 8 && c->gsz <= 64 && x->ne[0] * x->ne[1] <= 16384 && x->ne[0] * x->ne[1] % 64 == 0 && x->ne[0] % 64 == 0 && x->ne[1] * NT <= 32 && n_lo <= 1024 && n_lo % 64 == 0 && x->ne[0] / 16 / nth < 63) {
        if (p == 32) hc_mix_core_ns<MD, 32, NT>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); else if (p == 16) hc_mix_core_ns<MD, 16, NT>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); else hc_mix_core_ns<MD, 8, NT>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth);
        return;
    }
    if (p == 32)      hc_mix_core_nt<MD, 32, NT>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth);
    else if (p == 16) hc_mix_core_nt<MD, 16, NT>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth);
    else              hc_mix_core_nt<MD, 8, NT>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth);
}
// dispatch on the runtime token count (2..4) and the weight format
static void hc_mix_tokens(ggml_sdot_moe_ctx * c, const ggml_tensor * x, int nt, const ggml_tensor * wn, const ggml_tensor * wd, const ggml_tensor * wu,
                          int32_t n_lo, float eps, float * const * mix, float * const * inj, int ith, int nth) {
    const bool g = sdot_is_g64(wd), q = sdot_is_q8(wd);
    switch (nt) {
        case 2: if (g) hc_mix_any_nt<2, 2>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); else if (q) hc_mix_any_nt<1, 2>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); else hc_mix_any_nt<0, 2>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); break;
        case 3: if (g) hc_mix_any_nt<2, 3>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); else if (q) hc_mix_any_nt<1, 3>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); else hc_mix_any_nt<0, 3>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); break;
        case 4: if (g) hc_mix_any_nt<2, 4>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); else if (q) hc_mix_any_nt<1, 4>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); else hc_mix_any_nt<0, 4>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); break;
        case 5: if (g) hc_mix_any_nt<2, 5>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); else if (q) hc_mix_any_nt<1, 5>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); else hc_mix_any_nt<0, 5>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); break;
        case 6: if (g) hc_mix_any_nt<2, 6>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); else if (q) hc_mix_any_nt<1, 6>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); else hc_mix_any_nt<0, 6>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); break;
        case 7: if (g) hc_mix_any_nt<2, 7>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); else if (q) hc_mix_any_nt<1, 7>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); else hc_mix_any_nt<0, 7>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); break;
        default: if (g) hc_mix_any_nt<2, 8>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); else if (q) hc_mix_any_nt<1, 8>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); else hc_mix_any_nt<0, 8>(c, x, wn, wd, wu, n_lo, eps, mix, inj, ith, nth); break;
    }
}
template <int MD>
static void hc_mix_any(ggml_sdot_moe_ctx * c, const ggml_tensor * x, const ggml_tensor * wn, const ggml_tensor * wd, const ggml_tensor * wu,
                       int32_t n_lo, float eps, float * out, int ith, int nth) {
    const int p = hc_pfd();
    if (p == 32)      hc_mix_core<MD, 32>(c, x, wn, wd, wu, n_lo, eps, out, ith, nth);
    else if (p == 16) hc_mix_core<MD, 16>(c, x, wn, wd, wu, n_lo, eps, out, ith, nth);
    else              hc_mix_core<MD, 8>(c, x, wn, wd, wu, n_lo, eps, out, ith, nth);
}
template <int MD>
static void hc_mix_t(ggml_sdot_moe_ctx * c, const ggml_tensor * dst, int ith, int nth) {
    float eps; memcpy(&eps, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 2], sizeof(float));
    hc_mix_any<MD>(c, dst->src[0], dst->src[1], dst->src[2], dst->src[3], dst->op_params[GGML_INTERNAL_OP_PARAMS + 1], eps, (float *) dst->data, ith, nth);
}


// ---- the hc mix of a prefill ubatch (T > 1 tokens) as one node: GGML_SDOT_HC_MIX_PP (default on) ----
// dsUS pp512 op table, per 512-token pass: per-stream RMS_NORM 11.7 ms, hc_*_down_inject 24.3 ms (+10 ms wait), hc_*_up 34.9 ms
// (K = 256, M = hc*E: writes hc*E floats per token, 16 MB per call), DSV4_HC_PRE (sigmoid gate, stream mean) 11.8 ms, ~79 mixes per
// pass. Here: rms + xn records per token, the down/inject GEMM (kern_p, tile pairs x token groups), silu(lo / hc) records + the raw
// inject, the up GEMM with the gate and the stream mean in its epilogue (the hc*E-wide gate is never written). Same math as
// hc_mix_core (the decode node), the same records as the graph's matmuls. dst: [E x T] mixed, then [hc x T] raw inject.
namespace hcpp {
struct bufs { uint8_t * xr = nullptr; uint8_t * lr = nullptr; float * od = nullptr; float * inv = nullptr; int64_t cap = 0; };
static bufs g_b;
static void ensure(int64_t T, int64_t nbd, int64_t nbu, int64_t ODW, int64_t hc) {
    if (T <= g_b.cap) return;
    free(g_b.xr); free(g_b.lr); free(g_b.od); free(g_b.inv);
    g_b.xr  = (uint8_t *) aligned_alloc(256, (size_t) T * nbd * 64 + 256);
    g_b.lr  = (uint8_t *) aligned_alloc(256, (size_t) T * GGML_PAD(nbu * 64, 1024) + 256);
    g_b.od  = (float *) aligned_alloc(256, (size_t) T * ODW * sizeof(float) + 256);
    g_b.inv = (float *) aligned_alloc(256, (size_t) T * hc * sizeof(float) + 256);
    g_b.cap = T;
}
}  // namespace hcpp
// GGML_HC_PP_PROF=1: per phase, the mean and the slowest thread's busy time per call (rms+records, down, silu, up+gate), printed at exit
namespace hcpp {
static std::atomic<uint64_t> g_busy[4], g_max[4], g_calls, g_tok;
static uint64_t g_per[4][256];
static bool prof() { static const bool v = getenv("GGML_HC_PP_PROF") && atoi(getenv("GGML_HC_PP_PROF")); return v; }
static void dump() {
    const uint64_t n = g_calls.load(); if (!n) return;
    uint64_t f; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    const double us = 1e6 / (double) f;
    static const char * nm[4] = { "rms+records", "down/inject", "silu+inject", "up+gate+mean" };
    fprintf(stderr, "GGML_HC_PP_PROF: %lu calls, %.0f tokens per call; per call, mean / slowest thread busy (us):\n", (unsigned long) n, (double) g_tok.load() / n);
    for (int k = 0; k < 4; k++) fprintf(stderr, "   %-14s %9.1f %9.1f\n", nm[k], (double) g_busy[k].load() * us / n, (double) g_max[k].load() * us / n);
}
static void add_phase(int k, int nth) {   // thread 0, after the phase's barrier
    uint64_t m = 0, sum = 0; for (int i = 0; i < nth; i++) { m = std::max(m, g_per[k][i]); sum += g_per[k][i]; }
    g_max[k] += m; g_busy[k] += sum / nth;
}
}  // namespace hcpp
// GGML_HC_PP_KC: K chunk (32-blocks) of the down/inject GEMM (K = hc*E = 8192 is 256 blocks; a 12-token group's records are 196 KB,
// past L1). dsUV: no gain (KC 0 747.9, 64 747.6, 32 743.3 tok/s; the down GEMM runs at ~9.4 TOPS either way). Default 0 = whole K
static int hc_pp_kc() { static const int v = getenv("GGML_HC_PP_KC") ? std::max(0, atoi(getenv("GGML_HC_PP_KC"))) : 0; return v; }
static bool hc_mix_pp_on() {
    static const bool v = !(getenv("GGML_SDOT_HC_MIX_PP") && atoi(getenv("GGML_SDOT_HC_MIX_PP")) == 0);
    return v;
}
template <int MD>
static void hc_mix_pp(ggml_sdot_moe_ctx * c, const ggml_tensor * dst, int ith, int nth) {
    using namespace moe_engine;
    const ggml_tensor * x = dst->src[0], * wn = dst->src[1], * wd = dst->src[2], * wu = dst->src[3];
    const int64_t E = x->ne[0], hc = x->ne[1], T = x->ne[2], KD = hc * E, nbd = KD / 32;
    const int32_t n_lo = dst->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    float eps; memcpy(&eps, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 2], sizeof(float));
    const int64_t nbu = n_lo / 32, ND = (n_lo + hc + 15) / 16, ODW = (ND + 1) / 2 * 32, TS = E / 16;
    const bool g64 = MD == 2;
    const int tg = pk_tg() < 12 ? pk_tg() : 12;
    // byte weights with one scale for 128 values (x8.inc): both products, the same steps around them
    const bool x8 = MD == 1 && x8_dense(wd) && x8_dense(wu) && TS % 2 == 0; const size_t xs8 = x8_stride(KD), ls8 = x8_stride(n_lo); const int64_t nc8 = x8_nc(KD), nl8 = x8_nc(n_lo);
    auto w8 = [](const ggml_tensor * t, int64_t pair, int64_t nc, const float *& s) { const int8_t * b = (const int8_t *) t->data + x8_dense_off(t); s = (const float *) (b + (size_t) ((t->ne[1] + 31) / 32) * nc * 4096) + (size_t) pair * nc * 32; return b + (size_t) pair * nc * 4096; };
    const int64_t ng = pk_ng(T, tg);
    const svbool_t p32 = svptrue_b32();
    const float * gw = (const float *) wn->data;
    float * outm = (float *) dst->data, * outi = outm + E * T;
    if (ith == 0) hcpp::ensure(T, nbd, nbu, ODW, hc);
    wait_all(c, ith);
    uint8_t * xr = hcpp::g_b.xr, * lr = hcpp::g_b.lr; float * od = hcpp::g_b.od, * inv = hcpp::g_b.inv;
    auto xrow = [&](int64_t t) { return (const float *) ((const char *) x->data + t * x->nb[2]); };
    const bool pr = hcpp::prof() && nth <= 256;
    uint64_t tp = pr ? tick() : 0;
    auto mark = [&](int k) { if (pr) hcpp::g_per[k][ith] = tick() - tp; };
    auto settle = [&](int k) { if (pr) { if (ith == 0) hcpp::add_phase(k, nth); tp = tick(); } };
    if (pr && ith == 0) { static const bool reg = [] { atexit(hcpp::dump); return true; }(); (void) reg; hcpp::g_calls++; hcpp::g_tok += T; }

    // 1. per token: 1/rms per stream, xn = x * inv * gw, its records in kern_p's balanced token groups.
    // GGML_HC_PP_REC (default 1): 1/rms by token ranges, then the records by (token group, 32-block chunk) units: a group's records
    // are [block][token][64 B], so splitting by tokens had up to 4 threads writing each 256 B line (dsUV: 330 us per 1024-token call
    // for 32 MB of reads and 16 MB of writes)
    // dsUW: slower (382 vs 336 us per call, pp2048 745.4 vs 748.0): the units re-read each token's x in 4 KB pieces. Default 0
    static const bool rec2 = getenv("GGML_HC_PP_REC") && atoi(getenv("GGML_HC_PP_REC")) != 0;
    if (rec2 && !x8) {
        {
            const int64_t t0 = T * ith / nth, t1 = T * (ith + 1) / nth;
            for (int64_t t = t0; t < t1; t++) {
                const float * xf = xrow(t);
                for (int64_t sidx = 0; sidx < hc; sidx++) {
                    const float * r = xf + sidx * E;
                    v_f32 a0 = svdup_n_f32(0.0f), a1 = a0;
                    for (int64_t i = 0; i < E; i += 32) {
                        const v_f32 v0 = svld1_f32(p32, r + i), v1 = svld1_f32(p32, r + i + 16);
                        a0 = svmla_f32_x(p32, a0, v0, v0); a1 = svmla_f32_x(p32, a1, v1, v1);
                    }
                    inv[t * hc + sidx] = 1.0f / sqrtf(svaddv_f32(p32, svadd_f32_x(p32, a0, a1)) / (float) E + eps);
                }
            }
        }
        wait_all(c, ith);
        constexpr int64_t BC = 32;   // blocks per unit (1024 values per token: 4 KB of x, 2 KB of records)
        const int64_t nbc = (nbd + BC - 1) / BC, U = ng * nbc, u0 = U * ith / nth, u1 = U * (ith + 1) / nth;
        alignas(256) float xn[BC * 32];
        for (int64_t u = u0; u < u1; u++) {
            const int64_t k = u / nbc, b0 = (u % nbc) * BC, b1 = std::min(nbd, b0 + BC);
            const int64_t s0 = pk_s(T, ng, k), wk = pk_s(T, ng, k + 1) - s0;
            uint8_t * gb = xr + (size_t) s0 * nbd * 64;   // group base: [block][wk][64 B]
            for (int64_t j = 0; j < wk; j++) {
                const int64_t t = s0 + j;
                const float * xf = xrow(t);
                for (int64_t b = b0; b < b1; b++) {
                    const int64_t e0 = b * 32, sidx = e0 / E; const float sc = inv[t * hc + sidx];
                    float * o = xn + (b - b0) * 32;
                    svst1_f32(p32, o,      svmul_f32_x(p32, svmul_n_f32_x(p32, svld1_f32(p32, xf + e0),      sc), svld1_f32(p32, gw + e0)));
                    svst1_f32(p32, o + 16, svmul_f32_x(p32, svmul_n_f32_x(p32, svld1_f32(p32, xf + e0 + 16), sc), svld1_f32(p32, gw + e0 + 16)));
                }
                uint8_t * rb = gb + j * 64;
                const size_t bst = (size_t) wk * 64;
                if (g64) for (int64_t b = b0; b < b1; b += 2) quant_rec_g2(xn + (b - b0) * 32, rb + b * bst, rb + (b + 1) * bst);
                else     for (int64_t b = b0; b < b1; b++) quant_rec_m(false, xn + (b - b0) * 32, rb + b * bst, b);
            }
        }
    } else {

        const int64_t t0 = T * ith / nth, t1 = T * (ith + 1) / nth;
        alignas(256) float xn[16384];
        for (int64_t t = t0; t < t1; t++) {
            const float * xf = xrow(t);
            for (int64_t s = 0; s < hc; s++) {
                const float * r = xf + s * E;
                v_f32 a0 = svdup_n_f32(0.0f), a1 = a0;
                for (int64_t i = 0; i < E; i += 32) {
                    const v_f32 v0 = svld1_f32(p32, r + i), v1 = svld1_f32(p32, r + i + 16);
                    a0 = svmla_f32_x(p32, a0, v0, v0); a1 = svmla_f32_x(p32, a1, v1, v1);
                }
                const float iv = 1.0f / sqrtf(svaddv_f32(p32, svadd_f32_x(p32, a0, a1)) / (float) E + eps);
                inv[t * hc + s] = iv;
                for (int64_t i = 0; i < E; i += 16)
                    svst1_f32(p32, xn + s * E + i, svmul_f32_x(p32, svmul_n_f32_x(p32, svld1_f32(p32, r + i), iv), svld1_f32(p32, gw + s * E + i)));
            }
            if (x8) { x8_quant_row(xn, KD, (int8_t *) xr + (size_t) t * xs8); continue; }
            size_t bst; const size_t base = rec_base(t, T, nbd, tg, bst);
            uint8_t * rb = xr + base;
            if (g64) for (int64_t b = 0; b < nbd; b += 2) quant_rec_g2(xn + b * 32, rb + b * bst, rb + (b + 1) * bst);
            else     for (int64_t b = 0; b < nbd; b++) quant_rec_m(false, xn + b * 32, rb + b * bst, b);
        }
    }
    mark(0); wait_all(c, ith); settle(0);

    // 2. down / inject GEMM [T x KD] x [KD -> ND*16]: tile pairs x token groups over all threads
    const int md = MD == 1 ? 6 : MD, pf = pk_pf(false);   // kern_p: 6 = signed bytes (int8 tiles)
    {
        const wmat mdw = mat(wd, 0);
        const int64_t npair = (ND + 1) / 2;
        const int sp = pick_split(npair, ng, nth), ti = ith % sp, gi = ith / sp, tgs = nth / sp;
        int64_t pa, pb; thread_range(0, npair, gi, tgs, pa, pb);
        const int64_t k0 = ng * ti / sp, k1 = ng * (ti + 1) / sp;
        const int64_t kc = hc_pp_kc() > 0 ? std::min<int64_t>(nbd, (hc_pp_kc() + 1) & ~1) : nbd;   // even (q4_g64 pairs)
        float * outs[12];
        for (int64_t k = k0; k < k1; k++) {
            const int64_t s0 = pk_s(T, ng, k), wk = pk_s(T, ng, k + 1) - s0;
            for (int i = 0; i < wk; i++) outs[i] = od + (s0 + i) * ODW;
            // K chunks outer: the group's records of a chunk stay in L1 across this thread's tile pairs
            for (int64_t c0 = 0; c0 < nbd; c0 += kc) {
                const int64_t c1 = std::min(nbd, c0 + kc);
                if (x8) {
                    const int8_t * xp[12]; for (int i = 0; i < wk; i++) xp[i] = (const int8_t *) xr + (size_t) (s0 + i) * xs8;
                    for (int64_t p = pa; p < pb; p++) {
                        alignas(256) float res[12 * 32]; for (int i = 0; i < 2 * wk; i++) svst1_f32(p32, res + 16 * i, svdup_n_f32(0.0f));
                        const float * s; const int8_t * w = w8(wd, p, nc8, s); g_k128[wk - 1](w, s, xp, res, nc8, x8_pf());
                        for (int i = 0; i < wk; i++) { svst1_f32(p32, outs[i] + 32 * p, svld1_f32(p32, res + 32 * i)); svst1_f32(p32, outs[i] + 32 * p + 16, svld1_f32(p32, res + 32 * i + 16)); }
                    }
                    break;
                }
                for (int64_t p = pa; p < pb; p++) {
                    const int rt = (int) (2 * p), rc = (int) std::min<int64_t>(2, ND - rt);
                    kp_get_md(md, rc, (int) wk)(mdw.wq, mdw.ws, rt, xr + (size_t) s0 * nbd * 64, outs, (int) c0, (int) c1, (int) nbd, 16, c0 > 0, pf);
                }
            }
        }
    }
    mark(1); wait_all(c, ith); settle(1);

    // 3. per token: silu(lo / hc) records for the up GEMM, the raw inject logits
    {
        const int64_t t0 = T * ith / nth, t1 = T * (ith + 1) / nth;
        alignas(256) float lov[1024];
        for (int64_t t = t0; t < t1; t++) {
            const float * o = od + t * ODW;
            for (int64_t i = 0; i < n_lo; i += 16) svst1_f32(p32, lov + i, ggml_v_silu(p32, svmul_n_f32_x(p32, svld1_f32(p32, o + i), 1.0f / (float) hc)));
            for (int64_t q = 0; q < hc; q++) outi[t * hc + q] = o[n_lo + q];
            if (x8) { x8_quant_row(lov, n_lo, (int8_t *) lr + (size_t) t * ls8); continue; }
            size_t bst; const size_t base = rec_base(t, T, nbu, tg, bst);
            uint8_t * rb = lr + base;
            if (g64) for (int64_t b = 0; b < nbu; b += 2) quant_rec_g2(lov + b * 32, rb + b * bst, rb + (b + 1) * bst);
            else     for (int64_t b = 0; b < nbu; b++) quant_rec_m(false, lov + b * 32, rb + b * bst, b);
        }
    }
    mark(2); wait_all(c, ith); settle(2);

    // 4. up GEMM + gate + stream mean: units (pair of 16-column groups j, j+1) x token groups; the hc gate tiles of a group
    // (s*TS + j) computed into an L1 scratch, then mixed[t] = 1/hc sum_s xn[t, s] * sigmoid(gate[t, s])
    {
        const wmat mu = mat(wu, 0);
        const int64_t npair = TS / 2;
        const int sp = pick_split(npair, ng, nth), ti = ith % sp, gi = ith / sp, tgs = nth / sp;
        int64_t pa, pb; thread_range(0, npair, gi, tgs, pa, pb);
        const int64_t k0 = ng * ti / sp, k1 = ng * (ti + 1) / sp;
        alignas(256) float gu[8][12 * 32];
        float * outs[12];
        const float ih = 1.0f / (float) hc;
        // GGML_HC_PP_NOGATE=1: timing only (wrong results): the up GEMM without the sigmoid / mean epilogue, to split phase 4
        static const bool nogate = getenv("GGML_HC_PP_NOGATE") && atoi(getenv("GGML_HC_PP_NOGATE")) != 0;
        // GGML_HC_PP_XPF (default 1): prefetch to L2 the x slices the epilogue of the NEXT token group reads (wk tokens x hc
        // streams x this thread's columns, 512 B pieces 8 KB apart), one group ahead. dsUY: the epilogue took 466 of 1005 us per
        // call (GGML_HC_PP_NOGATE: 538 us without it) for ~32 ops per vector: ~0.4 IPC, i.e. the scattered x reads miss to HBM
        // dsUZ: up phase 1006 -> 914 us, pp2048 754.2 -> 758.9. GGML_HC_PP_XPF = groups ahead (default 1, 0 = off);
        // GGML_HC_PP_XPF1=1: also the next tile pair's x pieces of this group to L1 before this pair's epilogue
        static const int xpf = getenv("GGML_HC_PP_XPF") ? std::max(0, atoi(getenv("GGML_HC_PP_XPF"))) : 1;
        static const bool xpf1 = getenv("GGML_HC_PP_XPF1") && atoi(getenv("GGML_HC_PP_XPF1")) != 0;
        auto pf_group = [&](int64_t kk) {
            if (!xpf || kk >= k1 || pb <= pa) return;
            const int64_t a0 = pk_s(T, ng, kk), a1 = pk_s(T, ng, kk + 1);
            const int64_t c0 = pa * 32, c1 = pb * 32;   // floats
            for (int64_t t = a0; t < a1; t++) {
                const char * xf = (const char *) xrow(t);
                for (int64_t s = 0; s < hc; s++) {
                    const char * r = xf + (s * E + c0) * sizeof(float), * re = xf + (s * E + c1) * sizeof(float);
                    for (const char * q = (const char *) ((uintptr_t) r & ~(uintptr_t) 255); q < re; q += 256)
                        __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(q));
                }
            }
        };
        for (int64_t d = 0; d < xpf; d++) pf_group(k0 + d);
        for (int64_t k = k0; k < k1; k++) {
            const int64_t s0 = pk_s(T, ng, k), wk = pk_s(T, ng, k + 1) - s0;
            if (xpf) pf_group(k + xpf);
            for (int64_t p = pa; p < pb; p++) {
                const int64_t j0 = 2 * p;
                if (x8) {
                    const int8_t * lp[12]; for (int i = 0; i < wk; i++) lp[i] = (const int8_t *) lr + (size_t) (s0 + i) * ls8;
                    for (int64_t s = 0; s < hc; s++) {
                        for (int i = 0; i < 2 * wk; i++) svst1_f32(p32, gu[s] + 16 * i, svdup_n_f32(0.0f));
                        const float * sc; const int8_t * w = w8(wu, (s * TS + j0) / 2, nl8, sc); g_k128[wk - 1](w, sc, lp, gu[s], nl8, x8_pf());
                    }
                } else for (int64_t s = 0; s < hc; s++) {
                    const int rt = (int) (s * TS + j0);
                    for (int i = 0; i < wk; i++) outs[i] = gu[s] + 32 * i - (ptrdiff_t) rt * 16;
                    kp_get_md(md, 2, (int) wk)(mu.wq, mu.ws, rt, lr + (size_t) s0 * nbu * 64, outs, 0, (int) nbu, (int) nbu, 16, false, pf);
                }
                if (nogate) continue;
                // GGML_HC_PP_SIGB=1: the hc gate tiles' sigmoids first, four independent vectors per step over the L1 scratch, then
                // the mix is loads and FMAs only. Inline in the mix, each sigmoid (exp + reciprocal, ~25 dependent FP ops at 9 cycles)
                // sat inside the accumulation chain. Same arithmetic per element and the same sum order: bit-identical.
                static const bool sigb = getenv("GGML_HC_PP_SIGB") && atoi(getenv("GGML_HC_PP_SIGB")) != 0;
                if (sigb) {
                    const int64_t nf = (int64_t) wk * 32;
                    for (int64_t s = 0; s < hc; s++) {
                        float * g = gu[s];
                        int64_t i = 0;
                        for (; i + 64 <= nf; i += 64) {
                            const v_f32 a0 = ggml_v_sigmoid(p32, svld1_f32(p32, g + i)),      a1 = ggml_v_sigmoid(p32, svld1_f32(p32, g + i + 16));
                            const v_f32 a2 = ggml_v_sigmoid(p32, svld1_f32(p32, g + i + 32)), a3 = ggml_v_sigmoid(p32, svld1_f32(p32, g + i + 48));
                            svst1_f32(p32, g + i, a0); svst1_f32(p32, g + i + 16, a1); svst1_f32(p32, g + i + 32, a2); svst1_f32(p32, g + i + 48, a3);
                        }
                        for (; i < nf; i += 16) svst1_f32(p32, g + i, ggml_v_sigmoid(p32, svld1_f32(p32, g + i)));
                    }
                    for (int i = 0; i < wk; i++) {
                        const int64_t t = s0 + i;
                        const float * xf = xrow(t);
                        for (int r = 0; r < 2; r++) {
                            const int64_t col = (j0 + r) * 16;
                            v_f32 acc = svdup_n_f32(0.0f);
                            for (int64_t s = 0; s < hc; s++) {
                                const v_f32 xnv = svmul_f32_x(p32, svmul_n_f32_x(p32, svld1_f32(p32, xf + s * E + col), inv[t * hc + s]), svld1_f32(p32, gw + s * E + col));
                                acc = svmla_f32_x(p32, acc, xnv, svld1_f32(p32, gu[s] + 32 * i + 16 * r));
                            }
                            svst1_f32(p32, outm + t * E + col, svmul_n_f32_x(p32, acc, ih));
                        }
                    }
                    continue;
                }
                if (xpf1 && p + 1 < pb)
                    for (int i = 0; i < wk; i++) {
                        const char * xf = (const char *) xrow(s0 + i);
                        for (int64_t s = 0; s < hc; s++) {
                            const char * q = xf + (s * E + (j0 + 2) * 16) * sizeof(float);
                            __asm__ volatile("prfm pldl1keep, [%0]" :: "r"(q));
                        }
                    }
                for (int i = 0; i < wk; i++) {
                    const int64_t t = s0 + i;
                    const float * xf = xrow(t);
                    for (int r = 0; r < 2; r++) {
                        const int64_t col = (j0 + r) * 16;
                        v_f32 acc = svdup_n_f32(0.0f);
                        for (int64_t s = 0; s < hc; s++) {
                            const v_f32 xnv = svmul_f32_x(p32, svmul_n_f32_x(p32, svld1_f32(p32, xf + s * E + col), inv[t * hc + s]), svld1_f32(p32, gw + s * E + col));
                            acc = svmla_f32_x(p32, acc, xnv, ggml_v_sigmoid(p32, svld1_f32(p32, gu[s] + 32 * i + 16 * r)));
                        }
                        svst1_f32(p32, outm + t * E + col, svmul_n_f32_x(p32, acc, ih));
                    }
                }
            }
        }
    }
    if (pr) { mark(3); wait_all(c, ith); if (ith == 0) hcpp::add_phase(3, nth); }
    // no end sync: the node's barrier follows
}
extern "C" void ggml_sdot_hc_mix_op_compute(struct ggml_tensor * dst, int ith, int nth) {
    ggml_sdot_moe_ctx * c = engine_ctx(nth);
    const int64_t T = dst->src[0]->ne[2];
    if (T >= 2 && T <= 4 && hc_mix_nt_on()) {   // a verify pass: decode-style mix of the T tokens at once
        const ggml_tensor * x = dst->src[0];
        float eps; memcpy(&eps, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 2], sizeof(float));
        const int64_t E = x->ne[0], hc = x->ne[1];
        float * outm = (float *) dst->data, * outi = outm + E * T;
        float * mx[4], * ij[4];
        for (int64_t t = 0; t < T; t++) { mx[t] = outm + t * E; ij[t] = outi + t * hc; }
        hc_mix_tokens(c, x, (int) T, dst->src[1], dst->src[2], dst->src[3], dst->op_params[GGML_INTERNAL_OP_PARAMS + 1], eps, mx, ij, ith, nth);
        return;
    }
    if (dst->src[0]->ne[2] > 1) {   // a prefill ubatch (hc_mix_pp)
        if (sdot_is_g64(dst->src[2])) hc_mix_pp<2>(c, dst, ith, nth);
        else if (sdot_is_q8(dst->src[2])) hc_mix_pp<1>(c, dst, ith, nth);
        else                          hc_mix_pp<0>(c, dst, ith, nth);
        return;
    }
    if (sdot_is_g64(dst->src[2])) hc_mix_t<2>(c, dst, ith, nth);
    else if (sdot_is_q8(dst->src[2])) hc_mix_t<1>(c, dst, ith, nth);
    else                          hc_mix_t<0>(c, dst, ith, nth);
}

// ---- stage 3: the FFN half of a layer as one node (hc mix -> MoE -> hc combine), internal op GGML_SDOT_FFN_HALF_OP_ID ----
// The graph ran it as three nodes (hc mix, MoE, DSV4_HC_POST_X) with their barriers and executor steps (dsSH: 905 executed nodes and
// 2.2 ms outside any op per token). Here one wait_all between the mix and the MoE; the combine runs on the MoE's last-phase tiles.
static const ggml_sdot_ffn_half_extra * ffn_half_x(const ggml_tensor * op) {
    uintptr_t v = 0; memcpy(&v, &op->op_params[GGML_INTERNAL_OP_PARAMS + 3], sizeof(v));
    return (const ggml_sdot_ffn_half_extra *) v;
}
extern "C" bool ggml_sdot_ffn_half_op_supported(const struct ggml_tensor * op) {
    static const bool on = !(getenv("GGML_SDOT_FFN_HALF_OP") && atoi(getenv("GGML_SDOT_FFN_HALF_OP")) == 0);
    if (!on || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) return false;
    for (int i = 0; i < GGML_MAX_SRC; i++) if (op->src[i] && sdot_is_x8(op->src[i])) return false;
    const ggml_tensor * x0 = op->src[0];
    // 1..4 tokens (MTP / speculative verify passes run the one-token engine once per token inside the node)
    if (!x0 || x0->type != GGML_TYPE_F32 || !ggml_is_contiguous(x0) || x0->ne[2] < 1 || x0->ne[2] > 64 || x0->ne[3] != 1) return false;
    const int64_t E = x0->ne[0], hc = x0->ne[1], T = x0->ne[2];
    if (op->ne[0] != E || op->ne[1] != hc || op->ne[2] != T || ggml_nelements(op) != E * hc * T || hc < 1 || hc > 8 || E > moe_engine::KMAX) return false;
    ggml_tensor x1 = *x0; x1.ne[2] = 1; x1.nb[3] = x1.nb[2];   // the checks below see one token
    const ggml_tensor * x = &x1;
    ggml_tensor op1 = *op; op1.ne[2] = 1; op1.nb[3] = op1.nb[2]; op1.src[0] = &x1; op = &op1;
    const ggml_sdot_ffn_half_extra * ex = ffn_half_x(op);
    const ggml_tensor * wd = op->src[1], * wn = ex ? ex->hc_norm : nullptr;
    if (!wd || !wn) return false;
    // the hc mix part, checked as its own op
    ggml_tensor hm = *op;
    hm.ne[0] = E + hc; hm.ne[1] = 1; hm.nb[1] = hm.nb[2] = hm.nb[3] = (E + hc) * sizeof(float);
    for (int i = 0; i < GGML_MAX_SRC; i++) hm.src[i] = nullptr;
    hm.src[0] = op->src[0]; hm.src[1] = const_cast<ggml_tensor *>(wn); hm.src[2] = op->src[1]; hm.src[3] = op->src[2];
    hm.op_params[GGML_INTERNAL_OP_PARAMS] = (int32_t) hc;
    hm.op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) (wd->ne[1] - hc);
    hm.op_params[GGML_INTERNAL_OP_PARAMS + 2] = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    if (!ggml_sdot_hc_mix_op_supported(&hm)) return false;
    // the MoE part, checked as its own op (x stands in for the mixed vector: same E)
    ggml_tensor mo = *op;
    mo.ne[0] = E; mo.ne[1] = 1; mo.nb[1] = mo.nb[2] = mo.nb[3] = E * sizeof(float);
    ggml_tensor xv = *x; xv.ne[1] = 1; xv.nb[2] = xv.nb[3] = xv.nb[1];
    for (int i = 0; i < GGML_MAX_SRC; i++) mo.src[i] = nullptr;
    mo.src[0] = &xv; mo.src[1] = op->src[3]; mo.src[2] = op->src[4]; mo.src[3] = op->src[5];
    mo.src[4] = op->src[6]; mo.src[5] = op->src[7]; mo.src[6] = op->src[8]; mo.src[7] = const_cast<ggml_tensor *>(ex->sh_gate_inp);
    mo.src[8] = const_cast<ggml_tensor *>(ex->up);
    mo.op_params[GGML_INTERNAL_OP_PARAMS] = op->op_params[GGML_INTERNAL_OP_PARAMS];
    mo.op_params[GGML_INTERNAL_OP_PARAMS + 1] = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    return sdot_moe_ok(&mo, ex->s_gate, ex->s_up, ex->s_down);
}
extern "C" void ggml_sdot_engine_prof(int nth, int reset) {   // the shared engine context's phase profile (GGML_MOE_PROF=1)
    ggml_sdot_moe_ctx * c = engine_ctx(nth);
    if (reset) { for (int i = 0; i < 256; i++) { memset(c->pt[i].t, 0, sizeof(c->pt[i].t)); memset(c->mpt[i].t, 0, sizeof(c->mpt[i].t)); } c->ncalls = 0; c->mcalls = 0; return; }
    ggml_sdot_moe_prof_print(c);
}

// ---- the FFN half for 2..4 tokens in one pass (MTP / speculative verification) ----
// dsUK: a verify pass ran the one-token FFN half once per token (40 layers x ~190 us at 3 tokens). Here: the tokens' hc mixes,
// router rows read once for all tokens, the shared expert's tiles read once (kern_kt), then the union of the tokens' experts: each
// expert's gate/up and down tiles read once for the tokens routed to it (kern_kp), outputs summed per token, hc combine per token.
// GGML_FFN_HALF_BATCH=0: the one-token node per token as before.
namespace moe_engine {
// kern_kt with one record pointer per token (the tokens routed to an expert are not adjacent)
template <int PFD, int MD, int NT>
static inline __attribute__((always_inline)) void kern_kp(const uint8_t * wq, const uint16_t * ws, int rt, const uint8_t * const * xps, int nb, int b0, int b1, v_f32 * out) {
    constexpr bool G = MD == 2, NV = MD == 7;
    constexpr int WB = 256, NACC = 2, BS = G ? 2 : 1;
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const v_u8 lut = nib_lut<MD>(p8); (void) lut;
    const uint8_t * wp = wq + ((size_t) rt * nb + b0) * WB; const uint16_t * sp = ws + ((size_t) rt * nb + b0) * 16;
    const uint8_t * xp[NT];
    UNR for (int t = 0; t < NT; t++) xp[t] = xps[t] + (size_t) b0 * 64;
    v_f32 res[NT];
    UNR for (int t = 0; t < NT; t++) res[t] = svdup_n_f32(0.0f);
    if (PFD) {
        for (int j = 0; j < PFD && b0 + j < b1; j++) { PF2(wp + (size_t) WB * j); if (!(j & 7)) PF2(sp + 16 * j); }
    }
    for (int b = b0; b < b1; b += BS) {
        v_f32 dw, mw;
        v_s32 acc[NT][NACC];
        UNR for (int t = 0; t < NT; t++) {
            acc[t][0] = (G || NV) ? svdup_n_s32(0) : svdup_n_s32(*(const int32_t *) (xp[t] + 32));
            UNR for (int a = 1; a < NACC; a++) acc[t][a] = svdup_n_s32(0);
        }
        UNR for (int h = 0; h < BS; h++) {
            v_u8 lo[4], hi[4];
            if (PFD && b + h + PFD < b1) { PF2(wp + (size_t) WB * PFD); if (!((b + h) & 7)) PF2(sp + 16 * PFD); }
            UNR for (int j = 0; j < 4; j++) {
                v_u8 v = svld1_u8(p8, wp + 64 * j);
                lo[j] = nib_lo<MD>(p8, v, lut);
                hi[j] = nib_hi<MD>(p8, v, lut);
            }
            if constexpr (NV) { dw = nv_scale(p32, sp, 0); mw = nv_scale(p32, sp, 1); } else
            if (h == 0) dw = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, sp)));
            else        mw = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, sp)));
            wp += WB; sp += 16;
            UNR for (int g = 0; g < 8; g++) {
                const v_s8 w = svreinterpret_s8_u8(g < 4 ? lo[g & 3] : hi[g & 3]);
                UNR for (int t = 0; t < NT; t++) {
                    const v_s8 xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xp[t] + 64 * h + 4 * g)));
                    acc[t][NV ? g >> 2 : g % NACC] = svdot_s32(acc[t][NV ? g >> 2 : g % NACC], w, xv);
                }
            }
        }
        UNR for (int t = 0; t < NT; t++) {
            if constexpr (NV) {
                res[t] = svmla_n_f32_x(p32, res[t], svmla_f32_x(p32, svmul_f32_x(p32, svcvt_f32_s32_x(p32, acc[t][0]), dw), svcvt_f32_s32_x(p32, acc[t][1]), mw), *(const float *) (xp[t] + 36));
                xp[t] += 64;
                continue;
            }
            const v_s32 sm = svadd_s32_x(p32, acc[t][0], acc[t][1]);
            res[t] = svmla_f32_x(p32, res[t], svcvt_f32_s32_x(p32, sm), svmul_n_f32_x(p32, dw, *(const float *) (xp[t] + 36)));
            if constexpr (G) res[t] = svmla_n_f32_x(p32, res[t], mw, *(const float *) (xp[t] + 40));
            xp[t] += 64 * BS;
        }
    }
    UNR for (int t = 0; t < NT; t++) out[t] = res[t];
}
template <int PFD, int MD>
static inline void kern_kp_n(int n, const uint8_t * wq, const uint16_t * ws, int rt, const uint8_t * const * xps, int nb, int b0, int b1, v_f32 * out) {
    switch (n) {
        case 1:  kern_kp<PFD, MD, 1>(wq, ws, rt, xps, nb, b0, b1, out); break;
        case 2:  kern_kp<PFD, MD, 2>(wq, ws, rt, xps, nb, b0, b1, out); break;
        case 3:  kern_kp<PFD, MD, 3>(wq, ws, rt, xps, nb, b0, b1, out); break;
        case 4:  kern_kp<PFD, MD, 4>(wq, ws, rt, xps, nb, b0, b1, out); break;
        default: kern_kp<PFD, MD, 4>(wq, ws, rt, xps, nb, b0, b1, out); kern_kp_n<0, MD>(n - 4, wq, ws, rt, xps + 4, nb, b0, b1, out + 4); break;   // the weights are in the cache now
    }
}
constexpr int UMAX = 8 * NUSED;   // experts in the union of 8 tokens' selections
struct ffnt_bufs {
    alignas(256) float fmix[8][KMAX + 64];
    alignas(256) uint8_t xq[GMAX][8][KMAX / 32 * 64];
    alignas(256) float xf[GMAX][8][KMAX];
    alignas(256) float logits[8][EMAX];
    alignas(256) float shg[8][16];
    alignas(256) float hs[8][FMAX];
    alignas(256) float he[UMAX][8][FMAX];                       // union expert u, its j-th token
    alignas(256) uint8_t hq[GMAX][UMAX][8][FMAX / 32 * 64];
    alignas(256) uint8_t hsq[GMAX][8][FMAX / 32 * 64];
};
static ffnt_bufs * ffnt_get() {
    static ffnt_bufs * b = (ffnt_bufs *) aligned_alloc(256, (sizeof(ffnt_bufs) + 255) & ~(size_t) 255);
    return b;
}

template <int MD, int PFD, int NT, int MS = MD>
static void ffn_half_t(ggml_sdot_moe_ctx * c, ggml_tensor * dst, int ith) {
    ffnt_bufs * B = ffnt_get();
    const int nth = c->nth, G = c->G, gsz = c->gsz, g = ith / gsz, w = ith % gsz;
    const ggml_tensor * x0 = dst->src[0];
    const int64_t K = x0->ne[0], hcn = x0->ne[1];
    float eps; memcpy(&eps, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 2], sizeof(float));
    const ggml_sdot_ffn_half_extra * ex = ffn_half_x(dst);
    const ggml_tensor * wd = dst->src[1], * wu = dst->src[2];
    ggml_sdot_moe_layer Ls = {}; ggml_sdot_moe_layer * L = &Ls;
    L->router = dst->src[3]; L->gate = dst->src[4]; L->down = dst->src[5];
    L->sh_gate = dst->src[6]; L->sh_up = dst->src[7]; L->sh_down = dst->src[8]; L->sh_gate_inp = ex->sh_gate_inp; L->up = ex->up;
    L->s_gate = ex->s_gate; L->s_up = ex->s_up; L->s_down = ex->s_down;
    L->n_used = dst->op_params[GGML_INTERNAL_OP_PARAMS];
    memcpy(&L->w_scale, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 1], sizeof(float));
    const int64_t E = L->router->ne[1], F = L->up ? L->gate->ne[1] : L->gate->ne[1] / 2, Fs = L->sh_gate ? L->sh_gate->ne[1] : 0;
    const int nbx = (int) (K / 32), nbf = (int) (F / 32), nbs = (int) (Fs / 32);
    const svbool_t p32 = svptrue_b32();
    const uint64_t xround = ex->tp ? ggml_xg_next() : 0; float * const xtx = ex->tp ? (float *) ggml_xg_send_buf(xround) : nullptr;   // read before the syncs that the post follows
    const bool pr = c->prof && moe_prof_tok(NT); uint64_t t_last = pr ? tick() : 0;
    #define FP(k) do { if (pr) { const uint64_t t_ = tick(); c->pt[ith].t[k] += t_ - t_last; t_last = t_; } } while (0)
    if (pr && ith == 0 && moe_prof_at() && c->ncalls == moe_prof_at()) { ggml_sdot_moe_prof_print(c); fflush(stdout); }
    if (pr && ith == 0) c->ncalls++;

    // 1. hc mix: all NT tokens in one pass (GGML_HC_MIX_NT), else per token (a sync after each: the mix reuses the engine scratch)
    if (NT > 1 && hc_mix_nt_on()) {
        float * mx[8], * ij[8];
        for (int t = 0; t < NT; t++) { mx[t] = B->fmix[t]; ij[t] = B->fmix[t] + K; }
        hc_mix_tokens(c, x0, NT, ex->hc_norm, wd, wu, (int32_t) (wd->ne[1] - hcn), eps, mx, ij, ith, nth);
        wait_all(c, ith);
    } else for (int t = 0; t < NT; t++) {
        ggml_tensor xt = *x0; xt.data = (char *) x0->data + t * x0->nb[2]; xt.ne[2] = 1; xt.nb[3] = xt.nb[2];
        if (sdot_is_g64(wd)) hc_mix_any<2>(c, &xt, ex->hc_norm, wd, wu, (int32_t) (wd->ne[1] - hcn), eps, B->fmix[t], ith, nth);
        else if (sdot_is_q8(wd)) hc_mix_any<1>(c, &xt, ex->hc_norm, wd, wu, (int32_t) (wd->ne[1] - hcn), eps, B->fmix[t], ith, nth);
        else                 hc_mix_any<0>(c, &xt, ex->hc_norm, wd, wu, (int32_t) (wd->ne[1] - hcn), eps, B->fmix[t], ith, nth);
        wait_all(c, ith);
    }
    if (pr) t_last = tick();   // its phases are counted inside
    // 2. tokens quantized once per CMG (records nb * 64 B apart) + float copies for the router
    uint8_t * xr = B->xq[g][0];
    {
        const int np = nbx / 2, pa = np * w / gsz, pb = np * (w + 1) / gsz;
        if (pb > pa) for (int t = 0; t < NT; t++) {
            quant_range(MD == 2, B->fmix[t], xr + (size_t) t * nbx * 64, 2 * pa, 2 * pb);
            memcpy(B->xf[g][t] + 2 * pa * 32, B->fmix[t] + 2 * pa * 32, (size_t) (pb - pa) * 64 * sizeof(float));
        }
        wait(c->cbar[g], gsz);
    }
    FP(0);
    // 3. phase A: shared expert gate/up tiles (all tokens per tile) and router rows (all tokens per row), split by bytes read
    {
        const wmat * rq = router_q8_on() ? router_q8_get(L->router) : nullptr;
        const uint16_t * const rbf = rq ? nullptr : router_bf_get(L->router);
        // GGML_MOE_A_RW=w (default 1): an f32 router row counts w times its bytes in the split. The rows stream at ~3-5 GB/s per thread
        // through dot_f32 against 15+ GB/s for the SDOT tile pairs, so a split by bytes left the ~30 router threads at ~25 us while
        // the shared-tile threads finished in ~2 us (dsXL: A2 min 0.76 / max 25.9 us, A: wait_all mean 21.6 us per FFN half)
        static const int64_t a_rw = [] { const char * e = getenv("GGML_MOE_A_RW"); const int v = e ? atoi(e) : 1; return (int64_t) (v < 1 ? 1 : v > 16 ? 16 : v); }();
        const int64_t rb = rq ? (int64_t) nbx * (512 + 32) : K * (rbf ? 2 : 4) * a_rw, sb = (int64_t) nbx * 2 * ((MS == 1 ? 512 : 256) + 32);
        const int64_t NR = rq ? E / 16 : E;
        const int64_t Ns = Fs / 16, total = Ns * sb + NR * rb + (L->sh_gate_inp ? K * 4 * a_rw : 0);
        const int64_t lo = total * ith / nth, hi = total * (ith + 1) / nth;
        for (int64_t i = 0, off = 0; i < Ns; i++, off += sb) {
            if (off < lo || off >= hi) continue;
            const wmat mg = mat(L->sh_gate, 0), mu = mat(L->sh_up, 0);
            v_f32 ag[NT], au[NT];
            kern_kt<PFD, MS, NT>(mg.wq, mg.ws, (int) i, xr, nbx, 0, nbx, ag);
            kern_kt<PFD, MS, NT>(mu.wq, mu.ws, (int) i, xr, nbx, 0, nbx, au);
            for (int t = 0; t < NT; t++) svst1_f32(p32, B->hs[t] + i * 16, swiglu_v(ag[t], au[t]));
        }
        FP(15);
        const int64_t r0 = Ns * sb;
        static const bool rplace = !(getenv("GGML_MOE_ROUTER_PLACE") && atoi(getenv("GGML_MOE_ROUTER_PLACE")) == 0);
        bool place = rplace && sdot_numa_move_on();
        for (int i = 0; place && i < c->nplaced; i++) if (c->placed[i] == L->router->data) place = false;
        if (rq) {
            for (int64_t rt = 0; rt < NR; rt++) {
                const int64_t off = r0 + rt * rb;
                if (off < lo || off >= hi) continue;
                v_f32 lg[NT];
                kern_kt<PFD, 1, NT>(rq->wq, rq->ws, (int) rt, xr, nbx, 0, nbx, lg);
                for (int t = 0; t < NT; t++) svst1_f32(p32, B->logits[t] + rt * 16, lg[t]);
            }
        }
        // GGML_MOE_ROUTER_COPY=1 (test): this thread's router rows (contiguous, the same every call) copied once into memory it
        // first-touches, so they sit on its CMG's node. dsXM: phase A reads 2 MB in ~25 us whatever the split (A2 mean 14.8 us at
        // every GGML_MOE_A_RW): ~85 GB/s aggregate, the bench-numa rate of a matrix on one node (93.7 GB/s), not of local quarters
        static const bool rcopy = getenv("GGML_MOE_ROUTER_COPY") && atoi(getenv("GGML_MOE_ROUTER_COPY")) != 0;
        const float * myrows = nullptr; int64_t e_first = 0;
        if (rcopy && !rq && !rbf) {
            static thread_local std::unordered_map<const void *, std::pair<float *, int64_t>> tlm;
            auto it = tlm.find(L->router->data);
            if (it == tlm.end()) {
                int64_t e0 = -1, e1 = -1;
                for (int64_t e = 0; e < E; e++) { const int64_t off = r0 + e * rb; if (off >= lo && off < hi) { if (e0 < 0) e0 = e; e1 = e + 1; } }
                float * buf = nullptr;
                if (e0 >= 0) {
                    buf = (float *) aligned_alloc(256, (size_t) (((e1 - e0) * K * 4 + 255) & ~(int64_t) 255));
                    for (int64_t e = e0; e < e1; e++) memcpy(buf + (e - e0) * K, (const char *) L->router->data + e * L->router->nb[1], (size_t) K * 4);
                }
                it = tlm.emplace(L->router->data, std::make_pair(buf, e0)).first;
            }
            myrows = it->second.first; e_first = it->second.second;
            if (myrows) place = false;
        }
        for (int64_t e = 0; e < (rq ? 0 : E); e++) {
            const int64_t off = r0 + e * rb;
            if (off < lo || off >= hi) continue;
            const char * row = rbf ? (const char *) (rbf + e * K) : myrows ? (const char *) (myrows + (e - e_first) * K) : (const char *) L->router->data + e * L->router->nb[1];
            if (place) sdot_move_to_own_node(row, rbf ? (size_t) K * 2 : L->router->nb[1], ith, nth);
            if (rbf) {
                const float * xs[8]; float v[8]; for (int t = 0; t < NT; t++) xs[t] = B->xf[g][t];
                if constexpr (NT <= 4) dot_bf<NT>((const uint16_t *) row, xs, K, v); else { dot_bf<4>((const uint16_t *) row, xs, K, v); dot_bf<NT - 4>((const uint16_t *) row, xs + 4, K, v + 4); }
                for (int t = 0; t < NT; t++) B->logits[t][e] = v[t];
            } else for (int t = 0; t < NT; t++) B->logits[t][e] = dot_f32((const float *) row, B->xf[g][t], K);
        }
        if (L->sh_gate_inp) {
            const int64_t off = r0 + NR * rb;
            if (off >= lo && off < hi) for (int t = 0; t < NT; t++) B->shg[t][0] = dot_f32((const float *) L->sh_gate_inp->data, B->xf[g][t], K);
        }
    }
    FP(1);
    wait_all(c, ith);
    if (ith == 0 && sdot_numa_move_on() && !(getenv("GGML_MOE_ROUTER_PLACE") && atoi(getenv("GGML_MOE_ROUTER_PLACE")) == 0)) {
        bool seen = false;
        for (int i = 0; i < c->nplaced; i++) if (c->placed[i] == L->router->data) seen = true;
        if (!seen && c->nplaced < 512) c->placed[c->nplaced++] = L->router->data;
    }
    FP(2);
    // 4. routing per token (every thread, same result), then the union of the selected experts: expert, its tokens, their weights
    const int nu = L->n_used;
    int ue[UMAX], un[UMAX], utk[UMAX][8]; float uw[UMAX][8]; int nU = 0;
    float shw[8];
    for (int t = 0; t < NT; t++) {
        int32_t sel[NUSED]; float sw[NUSED], tv[NUSED]; int n = 0;
        n = top_logits(B->logits[t], E, nu, sel, tv); (void) n;
        float ws = 0;
        for (int q = 0; q < nu; q++) { sw[q] = expf(tv[q] - tv[0]); ws += sw[q]; }
        for (int q = 0; q < nu; q++) {
            const float wgt = sw[q] / ws * L->w_scale * wscale(L->s_down, sel[q]);
            int u = 0; while (u < nU && ue[u] != sel[q]) u++;
            if (u == nU) { ue[u] = sel[q]; un[u] = 0; nU++; }
            utk[u][un[u]] = t; uw[u][un[u]] = wgt; un[u]++;
        }
        shw[t] = L->sh_gate_inp ? 1.0f / (1.0f + expf(-B->shg[t][0])) : 1.0f;
    }
    FP(3);
    // 5. phase B: the CMG's quarter of every union expert's gate/up tiles, for that expert's tokens only
    static const bool kpf = !(getenv("GGML_FFN_HALF_PF") && atoi(getenv("GGML_FFN_HALF_PF")) == 0);
    const int64_t Nf = F / 16, NKt = K / 16;
    {
        int64_t glo, ghi; group_range(Nf, G, g, glo, ghi);
        const int64_t qn = ghi - glo, W = (int64_t) nU * qn, a = W * w / gsz, b = W * (w + 1) / gsz;
        for (int64_t i = a; i < b; i++) {
            const int u = (int) (i / qn); const int64_t rt = glo + i % qn;
            wmat mg, mu; gate_up_of(L, ue[u], mg, mu, rt);
            if (kpf && i + 1 < b && ((i + 1) / qn != u)) {   // the next tiles belong to another expert: their first lines, which no stream asks for early
                wmat g2, u2; gate_up_of(L, ue[u + 1], g2, u2, glo); const size_t o2 = (size_t) glo * nbx;
                for (int o = 0; o < 16; o++) { __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(g2.wq + o2 * 256 + o * 256)); __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(u2.wq + o2 * 256 + o * 256)); }
                for (int o = 0; o < nbx * 16; o += 256) { __asm__ volatile("prfm pldl2keep, [%0]" :: "r"((const char *) (g2.ws + o2 * 16) + o * 2)); __asm__ volatile("prfm pldl2keep, [%0]" :: "r"((const char *) (u2.ws + o2 * 16) + o * 2)); if (o >= 512) break; }
            }
            const uint8_t * xps[8]; for (int j = 0; j < un[u]; j++) xps[j] = xr + (size_t) utk[u][j] * nbx * 64;
            v_f32 ag[8], au[8];
            kern_kp_n<PFD, MD>(un[u], mg.wq, mg.ws, (int) rt, xps, nbx, 0, nbx, ag);
            kern_kp_n<PFD, MD>(un[u], mu.wq, mu.ws, (int) rt, xps, nbx, 0, nbx, au);
            if (L->s_gate) for (int j = 0; j < un[u]; j++) { ag[j] = svmul_f32_x(p32, ag[j], wscale_v(L->s_gate, ue[u], rt)); au[j] = svmul_f32_x(p32, au[j], wscale_v(L->s_up, ue[u], rt)); }
            for (int j = 0; j < un[u]; j++) svst1_f32(p32, B->he[u][j] + rt * 16, swiglu_v(ag[j], au[j]));
        }
    }
    FP(4);
    int64_t olo, ohi; group_range(NKt, G, g, olo, ohi);
    const int64_t ta = olo + (ohi - olo) * w / gsz, tb = olo + (ohi - olo) * (w + 1) / gsz;
    if (kpf) for (int u = 0; u < nU; u++) {   // this thread's down tiles of every expert: short streams, all asked for while the others finish
        const wmat md = mat(L->down, ue[u], ta); const size_t n = (size_t) (tb - ta) * nbf * 256, n2 = (size_t) (tb - ta) * nbf * 32; const char * a = (const char *) (md.wq + (size_t) ta * nbf * 256), * a2 = (const char *) (md.ws + (size_t) ta * nbf * 16);
        for (size_t o = 0; o < n; o += 256) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(a + o));
        for (size_t o = 0; o < n2; o += 256) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(a2 + o));
    }
    FP(5);
    wait_all(c, ith);
    FP(6);
    // 6. the SwiGLU outputs quantized once per CMG (64-block pairs split over its threads), CMG sync
    {
        int64_t nunits = 0; for (int u = 0; u < nU; u++) nunits += un[u];
        const int64_t pe = (int64_t) nbf / 2, ps = (int64_t) nbs / 2, NP = nunits * pe + (int64_t) NT * ps, pa = NP * w / gsz, pb = NP * (w + 1) / gsz;
        for (int64_t pi = pa; pi < pb; pi++) {
            if (pi < nunits * pe) {
                int64_t k = pi / pe; const int64_t bb = 2 * (pi % pe);
                int u = 0; while (k >= un[u]) { k -= un[u]; u++; }
                quant_range(MD == 2, B->he[u][k], B->hq[g][u][k], bb, bb + 2);
            } else {
                const int64_t q = pi - nunits * pe; const int t = (int) (q / ps); const int64_t bb = 2 * (q % ps);
                quant_range(MD == 2, B->hs[t], B->hsq[g][0] + (size_t) t * nbs * 64, bb, bb + 2);   // records nbs * 64 B apart, as kern_kt reads them
            }
        }
        wait(c->cbar[g], gsz);
    }
    FP(7);
    // 7. phase C: the CMG's quarter of the output rows: each union expert's down tiles for its tokens, the shared expert's for all, summed per token, then the hc combine per token on these rows.
    // The expert is the outer loop: this thread's tiles of one expert are neighbours in memory
    {
        float pv[8][8]; GGML_ASSERT(tb - ta <= 64);
        for (int t = 0; t < NT; t++) for (int64_t q = 0; q < hcn; q++) pv[t][q] = 2.0f / (1.0f + expf(-B->fmix[t][K + q] / (float) hcn));
        alignas(256) float acc[64][NT][16]; memset(acc, 0, sizeof(float) * 16 * NT * (size_t) (tb - ta));
        for (int u = 0; u < nU; u++) {
            wmat md = mat(L->down, ue[u], ta); const bool rowf = L->s_down && L->s_down->ne[1] > 1;
            const uint8_t * hps[8]; for (int j = 0; j < un[u]; j++) hps[j] = B->hq[g][u][j];
            for (int64_t rt = ta; rt < tb; rt++) {
                if (G != 4) md = mat(L->down, ue[u], rt);
                v_f32 y[8];
                kern_kp_n<PFD, MD>(un[u], md.wq, md.ws, (int) rt, hps, nbf, 0, nbf, y);
                if (rowf) { const v_f32 f = wscale_v(L->s_down, ue[u], rt); for (int j = 0; j < un[u]; j++) y[j] = svmul_f32_x(p32, y[j], f); }
                for (int j = 0; j < un[u]; j++) { float * a = acc[rt - ta][utk[u][j]]; svst1_f32(p32, a, svmla_n_f32_x(p32, svld1_f32(p32, a), y[j], uw[u][j])); }
            }
        }
        for (int64_t rt = ta; rt < tb; rt++) {
            v_f32 ac[NT]; for (int t = 0; t < NT; t++) ac[t] = svld1_f32(p32, acc[rt - ta][t]);
            if (Fs) {
                const wmat md = mat(L->sh_down, 0);
                v_f32 y[NT];
                kern_kt<PFD, MS, NT>(md.wq, md.ws, (int) rt, B->hsq[g][0], nbs, 0, nbs, y);
                for (int t = 0; t < NT; t++) ac[t] = svmla_n_f32_x(p32, ac[t], y[t], shw[t]);
            }
            if (xtx) { for (int t = 0; t < NT; t++) tp_put(xtx, t * K + rt * 16, ac[t]); continue; }
            for (int t = 0; t < NT; t++) {
                const float * res = (const float *) ((const char *) x0->data + t * x0->nb[2]);
                float * out = (float *) ((char *) dst->data + t * dst->nb[2]);
                for (int64_t q = 0; q < hcn; q++)
                    svst1_f32(p32, out + q * K + rt * 16, svmla_n_f32_x(p32, svld1_f32(p32, res + q * K + rt * 16), ac[t], pv[t][q]));
            }
        }
    }
    FP(8);
    if (xtx) {
        uint64_t ts = 0; const tp_parts tp = tp_exchange(c, xround, (size_t) (NT * K), ith, pr ? &ts : nullptr);
        if (pr) { c->pt[ith].t[16] += ts - t_last; t_last = ts; } FP(17);
        for (int t = 0; t < NT; t++) {
            float pv[8]; for (int64_t q = 0; q < hcn; q++) pv[q] = 2.0f / (1.0f + expf(-B->fmix[t][K + q] / (float) hcn));
            const float * res = (const float *) ((const char *) x0->data + t * x0->nb[2]);
            float * out = (float *) ((char *) dst->data + t * dst->nb[2]);
            for (int64_t rt = ta; rt < tb; rt++) { const v_f32 y = tp.sum(t * K + rt * 16);
                for (int64_t q = 0; q < hcn; q++) svst1_f32(p32, out + q * K + rt * 16, svmla_n_f32_x(p32, svld1_f32(p32, res + q * K + rt * 16), y, pv[q])); }
        }
    }
    FP(9);
    #undef FP
    // no end sync: the node's barrier follows
}
}  // namespace moe_engine
static bool ffn_half_batch_on() {
    static const bool v = !(getenv("GGML_FFN_HALF_BATCH") && atoi(getenv("GGML_FFN_HALF_BATCH")) == 0);
    return v;
}
static void ffn_half_multi(ggml_sdot_moe_ctx * c, ggml_tensor * dst, int ith) {
    static const bool p16 = [] { const char * e = getenv("GGML_MOE_PFD"); return !e || atoi(e) >= 16; }();   // as the one-token engine
    const bool g = sdot_is_g64(dst->src[4]);
    const int T = (int) dst->src[0]->ne[2];
    if (dst->src[4]->type == GGML_TYPE_NVFP4) {
        const bool q8 = dst->src[6] && sdot_is_q8(dst->src[6]);
        #define FN(NT) do { if (q8) moe_engine::ffn_half_t<7, 16, NT, 1>(c, dst, ith); else moe_engine::ffn_half_t<7, 16, NT>(c, dst, ith); } while (0)
        switch (T) { case 2: FN(2); break; case 3: FN(3); break; case 4: FN(4); break; case 5: FN(5); break; case 6: FN(6); break; case 7: FN(7); break; default: FN(8); break; }
        #undef FN
        return;
    }
    #define FT(NT) do { if (p16) { if (g) moe_engine::ffn_half_t<2, 16, NT>(c, dst, ith); else moe_engine::ffn_half_t<0, 16, NT>(c, dst, ith); } \
                        else     { if (g) moe_engine::ffn_half_t<2, 8, NT>(c, dst, ith);  else moe_engine::ffn_half_t<0, 8, NT>(c, dst, ith); } } while (0)
    switch (T) { case 2: FT(2); break; case 3: FT(3); break; default: FT(4); break; }
    #undef FT
}
static void ffn_half_one(ggml_sdot_moe_ctx * c, struct ggml_tensor * dst, const ggml_tensor * x, float * out, int ith, int nth);
extern "C" void ggml_sdot_ffn_half_op_compute(struct ggml_tensor * dst, int ith, int nth) {
    ggml_sdot_moe_ctx * c = engine_ctx(nth);
    const ggml_tensor * x0 = dst->src[0];
    const int64_t T = x0->ne[2];
    if (T == 1) { ffn_half_one(c, dst, x0, (float *) dst->data, ith, nth); return; }
    // GGML_FFN_HALF_BATCH=4: 5 - 8 tokens in two groups of at most 4 (formats other than NVFP4 always)
    static const int once = getenv("GGML_FFN_HALF_BATCH") && atoi(getenv("GGML_FFN_HALF_BATCH")) == 4 ? 4 : 8;
    if (ffn_half_batch_on() && T <= (dst->src[4]->type == GGML_TYPE_NVFP4 ? once : 4) && dst->src[3]->ne[1] <= moe_engine::EMAX) { ffn_half_multi(c, dst, ith); return; }
    if (ffn_half_batch_on() && dst->src[3]->ne[1] <= moe_engine::EMAX) {   // 5 .. 8 tokens (DFlash-2 blocks): two groups
        const int64_t mx = dst->src[4]->type == GGML_TYPE_NVFP4 ? once : 4, ng = (T + mx - 1) / mx;
        for (int64_t k = 0; k < ng; k++) { const int64_t t0 = T * k / ng, n = T * (k + 1) / ng - t0;
            ggml_tensor d = *dst, x = *x0; d.data = (char *) d.data + t0 * d.nb[2]; x.data = (char *) x.data + t0 * x.nb[2]; d.ne[2] = x.ne[2] = n; d.nb[3] = d.nb[2] * n; x.nb[3] = x.nb[2] * n; d.src[0] = &x;
            if (t0) moe_engine::wait_all(c, ith);   // the engine's buffers are reused
            ffn_half_multi(c, &d, ith);
        }
        return;
    }
    // several tokens (verify passes): the one-token node once per token; a sync between them, since the next token's hc mix
    // rewrites the mix and the inject logits the last one's phase C still reads
    for (int64_t t = 0; t < T; t++) {
        ggml_tensor xt = *x0; xt.data = (char *) x0->data + t * x0->nb[2]; xt.ne[2] = 1; xt.nb[3] = xt.nb[2];
        if (t > 0) moe_engine::wait_all(c, ith);
        ffn_half_one(c, dst, &xt, (float *) ((char *) dst->data + t * dst->nb[2]), ith, nth);
    }
}
static void ffn_half_one(ggml_sdot_moe_ctx * c, struct ggml_tensor * dst, const ggml_tensor * x, float * out, int ith, int nth) {
    const int64_t E = x->ne[0], hc = x->ne[1];
    float eps; memcpy(&eps, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 2], sizeof(float));
    const ggml_sdot_ffn_half_extra * ex = ffn_half_x(dst);
    const ggml_tensor * wd = dst->src[1], * wu = dst->src[2], * wn = ex->hc_norm;
    const int32_t n_lo = (int32_t) (wd->ne[1] - hc);
    float * mix = c->fmix;
    ggml_sdot_moe_layer L = {};
    L.router = moe_engine::oracle(dst->src[3]); L.gate = dst->src[4]; L.down = dst->src[5];
    L.sh_gate = dst->src[6]; L.sh_up = dst->src[7]; L.sh_down = dst->src[8]; L.sh_gate_inp = ex->sh_gate_inp; L.up = ex->up;
    L.s_gate = ex->s_gate; L.s_up = ex->s_up; L.s_down = ex->s_down; L.tp = (int) ex->tp;
    static const bool apf = getenv("GGML_MOE_APF") && atoi(getenv("GGML_MOE_APF")) != 0;   // phase A prefetch during the mix: off, dsSS A 13.4 -> 11.8 us only
    if (apf) moe_engine::prefetch_phase_a(&L, ith, nth);
    if (sdot_is_g64(wd)) hc_mix_any<2>(c, x, wn, wd, wu, n_lo, eps, mix, ith, nth);
    else if (sdot_is_q8(wd)) hc_mix_any<1>(c, x, wn, wd, wu, n_lo, eps, mix, ith, nth);
    else                 hc_mix_any<0>(c, x, wn, wd, wu, n_lo, eps, mix, ith, nth);
    moe_engine::wait_all(c, ith);
    L.n_used = dst->op_params[GGML_INTERNAL_OP_PARAMS];
    memcpy(&L.w_scale, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 1], sizeof(float));
    L.comb_res = (const float *) x->data; L.comb_dst = out; L.comb_inj = mix + E; L.comb_hc = (int) hc;
    ggml_sdot_moe_decode(c, &L, mix, nullptr, ith);
    if (hc_next_pf_on()) hc_mix_prefetch(ex->next_wd, ex->next_wu, E, hc, ith, nth);
}

// ---- stage 3: the mixer half of a gated delta-net layer as one node (internal op GGML_SDOT_MIXER_OP_ID) ----
// The graph ran it as ~16 nodes per layer (hc mix, qkvz and beta/alpha matmuls, gates, conv-state gather/concat/store, conv, SiLU,
// q/k L2, state gather, GDN, state store, gated norm, ssm_out, hc combine), each with a barrier and an executor step. Here: hc mix,
// global sync, x quantized per CMG (CMG sync), in_proj on the CMG's own row tiles (NUMA-placed quarters), global sync, conv + SiLU
// + L2 per head, global sync, delta rule on the CMG's own state rows, global sync, gated norm + quantization per CMG (CMG sync),
// ssm_out K-chunks on the CMG's own tiles (CMG sync), reduce + hc combine. 4 global and 3 CMG syncs.
static const ggml_sdot_mixer_extra * mixer_x(const ggml_tensor * op) {
    uintptr_t v = 0; memcpy(&v, &op->op_params[GGML_INTERNAL_OP_PARAMS + 4], sizeof(v));
    return (const ggml_sdot_mixer_extra *) v;
}
static bool mixer_mat_ok(const ggml_tensor * t, int64_t K, int64_t M, int md, int64_t part = 16) {   // part: rows that the last tile may hold
    static const ggml_backend_buffer_type_t bt = ggml_backend_cpu_sdot_buffer_type();
    if (!t || !t->extra || !t->buffer || t->buffer->buft != bt || !sdot_eligible(t)) return false;
    // int8 tiles (md 1: Q8_0, BF16, Q6_K): in the 4-bit files the hyper-connections and the delta-net projections cost most of the accuracy (a027, s051)
    if (md == 1 ? !hc_q8_on() || !sdot_is_q8(t) : t->type != (md == 2 ? GGML_TYPE_Q4_G64 : GGML_TYPE_Q4_0)) return false;   // IQ4_NL read as Q4_0 gave NaN, s025 dpE
    return t->ne[0] == K && t->ne[1] == M && t->ne[2] == 1 && M % part == 0 && K % 64 == 0;
}
static bool f32_host_ok(const ggml_tensor * t, int64_t n) {
    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_nelements(t) == n && t->data &&
           (!t->buffer || ggml_backend_buft_is_host(t->buffer->buft));
}
extern "C" bool ggml_sdot_mixer_op_supported(const struct ggml_tensor * op) {
    static const bool on = !(getenv("GGML_SDOT_MIXER_OP") && atoi(getenv("GGML_SDOT_MIXER_OP")) == 0);
    if (!on || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) return false;
    const ggml_tensor * x = op->src[0], * wd = op->src[1], * wu = op->src[2], * wq = op->src[3], * wba = op->src[4], * wo = op->src[5];
    const ggml_tensor * cs = op->src[6], * ss = op->src[7];
    const ggml_sdot_mixer_extra * ex = mixer_x(op);
    if (!x || !wd || !wu || !wq || !wba || !wo || !cs || !ss || !ex || !ex->hc_norm) return false;
    const int64_t NS = x->ne[2];   // sequences, one token each (> 1: groups of up to 4, mixer_rp_t with MS)
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || NS < 1 || NS > 64 || x->ne[3] != 1) return false;
    const int64_t E = x->ne[0], hc = x->ne[1];
    if (op->ne[0] != E || op->ne[1] != hc || op->ne[2] != NS || ggml_nelements(op) != E * hc * NS || hc < 1 || hc > 8 || E > moe_engine::KMAX || E % 64) return false;
    const int64_t Hk = op->op_params[GGML_INTERNAL_OP_PARAMS], Hv = op->op_params[GGML_INTERNAL_OP_PARAMS + 1], S = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    if (Hk < 1 || Hv < 1 || Hv % Hk || S != 128 || 2 * Hv > 256) return false;
    const int64_t n_qkv = (2 * Hk + Hv) * S, n_z = Hv * S, Kd = Hv * S;
    if (n_qkv > moe_engine::MX_CONV || n_qkv + n_z > moe_engine::MX_QKVZ || Kd > moe_engine::MX_O) return false;
    // the hc mix part, checked as its own op
    ggml_tensor hm = *op;
    hm.ne[0] = E + hc; hm.ne[1] = 1; hm.nb[1] = hm.nb[2] = hm.nb[3] = (E + hc) * sizeof(float);
    for (int i = 0; i < GGML_MAX_SRC; i++) hm.src[i] = nullptr;
    ggml_tensor x1 = *x; x1.ne[2] = 1; x1.nb[3] = x1.nb[2];
    hm.ne[2] = hm.ne[3] = 1;
    hm.src[0] = &x1; hm.src[1] = const_cast<ggml_tensor *>(ex->hc_norm); hm.src[2] = op->src[1]; hm.src[3] = op->src[2];
    hm.op_params[GGML_INTERNAL_OP_PARAMS] = (int32_t) hc;
    hm.op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) (wd->ne[1] - hc);
    hm.op_params[GGML_INTERNAL_OP_PARAMS + 2] = op->op_params[GGML_INTERNAL_OP_PARAMS + 3];
    if (!ggml_sdot_hc_mix_op_supported(&hm)) return false;
    const int md = hc_md(wq);
    if (!mixer_mat_ok(wq, E, n_qkv + n_z, md) || !mixer_mat_ok(wo, Kd, E, md) || (Kd / 32) % (2 * moe_engine::MX_KC)) return false;
    if (!mixer_mat_ok(wba, E, 2 * Hv, md, 4) && !f32_host_ok(wba, E * 2 * Hv)) return false;
    if (wba->type == GGML_TYPE_F32 && wba->ne[0] != E) return false;
    if (!f32_host_ok(ex->dt, Hv) || !f32_host_ok(ex->a, Hv) || !f32_host_ok(ex->norm_w, S) || !ex->conv_w || ex->conv_w->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(ex->conv_w) || ex->conv_w->ne[1] != n_qkv || ex->conv_w->ne[0] < 2 || ex->conv_w->ne[0] > 8) return false;
    const int64_t dc = ex->conv_w->ne[0];
    if (cs->type != GGML_TYPE_F32 || ggml_nelements(cs) != (dc - 1) * n_qkv * NS || !ggml_is_contiguous(cs)) return false;
    if (ss->type != GGML_TYPE_F32 || ggml_nelements(ss) != S * S * Hv * NS || !ggml_is_contiguous(ss)) return false;
    return true;
}

namespace moe_engine {
template <int MD, int PFD>
static void mixer_t(ggml_sdot_moe_ctx * c, ggml_tensor * dst, int ith) {
    const int nth = c->nth, G = c->G, gsz = c->gsz, g = ith / gsz, w = ith % gsz;
    const ggml_tensor * x = dst->src[0], * wq = dst->src[3], * wba = dst->src[4], * wo = dst->src[5];
    const ggml_sdot_mixer_extra * ex = mixer_x(dst);
    const int64_t E = x->ne[0], hc = x->ne[1];
    const int64_t Hk = dst->op_params[GGML_INTERNAL_OP_PARAMS], Hv = dst->op_params[GGML_INTERNAL_OP_PARAMS + 1], S = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    float eps; memcpy(&eps, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 3], sizeof(float));
    const int64_t n_qkv = (2 * Hk + Hv) * S, Kd = Hv * S, dc = ex->conv_w->ne[0];
    const svbool_t p32 = svptrue_b32();
    const uint64_t xround = ex->tp ? ggml_xg_next() : 0; float * const xtx = ex->tp ? (float *) ggml_xg_send_buf(xround) : nullptr;
    const bool pr = c->prof && moe_prof_tok(1); uint64_t t_last = pr ? tick() : 0;
    #define MP(k) do { if (pr) { const uint64_t t_ = tick(); c->mpt[ith].t[k] += t_ - t_last; t_last = t_; } } while (0)
    if (pr && ith == 0) c->mcalls++;

    // 0. GGML_MIXER_PF=1 (default 0): this thread's in_proj tiles (and beta/alpha tiles) requested into L2 now, so they stream in while
    // the hc mix runs (its matmuls are small and latency-bound); the ssm_out tiles are requested the same way at step 4
    // dsTG: off by default. tg128 87.4-87.7 tok/s with it vs 92.6-92.7 without: the requests compete with the hc mix (44 vs 25 us)
    static const bool mpf = getenv("GGML_MIXER_PF") && atoi(getenv("GGML_MIXER_PF")) != 0;
    auto pf_l2 = [](const void * p, size_t n) {
        const char * a = (const char *) p;
        for (size_t o = 0; o < n; o += 256) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(a + o));
    };
    const int nbx = (int) (E / 32);
    if (mpf) {
        const wmat mq = mat(wq, 0);
        int64_t lo, hi, a, b; group_range(mq.N, G, g, lo, hi); thread_range(lo, hi, w, gsz, a, b);
        if (b > a) { pf_l2(mq.wq + (size_t) a * nbx * (MD == 1 ? 512 : 256), (size_t) (b - a) * nbx * (MD == 1 ? 512 : 256)); pf_l2(mq.ws + (size_t) a * nbx * 16, (size_t) (b - a) * nbx * 32); }
    }

    // 1. hc mix -> c->fmix: the mixed vector [E], then the inject logits [hc]
    const ggml_tensor * wd = dst->src[1], * wu = dst->src[2];
    if (sdot_is_g64(wd)) hc_mix_any<2>(c, x, ex->hc_norm, wd, wu, (int32_t) (wd->ne[1] - hc), eps, c->fmix, ith, nth);
    else if (sdot_is_q8(wd)) hc_mix_any<1>(c, x, ex->hc_norm, wd, wu, (int32_t) (wd->ne[1] - hc), eps, c->fmix, ith, nth);
    else                 hc_mix_any<0>(c, x, ex->hc_norm, wd, wu, (int32_t) (wd->ne[1] - hc), eps, c->fmix, ith, nth);
    wait_all(c, ith);
    MP(0);
    const float * xm = c->fmix;

    // 2. x quantized once per CMG (block pairs split over its threads) and a float copy for an F32 beta/alpha
    {
        const int np = nbx / 2, pa = np * w / gsz, pb = np * (w + 1) / gsz;
        if (pb > pa) quant_range(MD == 2, xm, c->xq[g], 2 * pa, 2 * pb);
        if (pb > pa && wba->type == GGML_TYPE_F32) memcpy(c->xf[g] + 2 * pa * 32, xm + 2 * pa * 32, (size_t) (pb - pa) * 64 * sizeof(float));
        wait(c->cbar[g], gsz);
    }
    const uint8_t * xr = c->xq[g];
    MP(1);

    // 3. in_proj: the CMG's quarter of the row tiles (where GGML_SDOT_NUMA_MOVE put them), split over its threads; beta/alpha tiles
    // (or F32 rows) handed out from the other end of the CMG so the thread with the most in_proj tiles gets none
    {
        const wmat mq = mat(wq, 0);
        int64_t lo, hi, a, b; group_range(mq.N, G, g, lo, hi); thread_range(lo, hi, w, gsz, a, b);
        for (int64_t rt = a; rt < b; rt++) svst1_f32(p32, c->mqkvz + rt * 16, kern_k<PFD, MD>(mq.wq, mq.ws, (int) rt, xr, nbx, 0, nbx));
        if (wba->type != GGML_TYPE_F32) {
            const wmat mb = mat(wba, 0);
            int64_t blo, bhi, ba_, bb_; group_range(mb.N, G, g, blo, bhi); thread_range(blo, bhi, gsz - 1 - w, gsz, ba_, bb_);
            for (int64_t rt = ba_; rt < bb_; rt++) svst1_f32(p32, c->mba + rt * 16, kern_k<PFD, MD>(mb.wq, mb.ws, (int) rt, xr, nbx, 0, nbx));
        } else {
            const int64_t R = 2 * Hv, r0 = R * (nth - 1 - ith) / nth, r1 = R * (nth - ith) / nth;
            for (int64_t r = r0; r < r1; r++) c->mba[r] = dot_f32((const float *) wba->data + r * E, c->xf[g], E);
        }
    }
    MP(2);
    wait_all(c, ith);
    MP(3);

    // 4. causal conv over the conv state (updated in place) + SiLU, channels split evenly over all threads in groups of 16 (dsTC: per
    // head of 128 channels, 64 heads over 48 threads, scalar expf: 13.5 us mean, 19 us for the slowest thread). The q/k L2 moved to 5.
    {
        if (mpf) {   // this thread's ssm_out K-chunk units of step 7 (same split)
            const wmat mo = mat(wo, 0);
            const int nbo = (int) (Kd / 32), cb = nbo / MX_KC;
            int64_t lo, hi; group_range(mo.N, G, g, lo, hi);
            int64_t ua, ub; thread_range(0, (hi - lo) * MX_KC, w, gsz, ua, ub);
            for (int64_t u = ua; u < ub; u++) {
                const int64_t rt = lo + u / MX_KC; const int ch = (int) (u % MX_KC);
                pf_l2(mo.wq + ((size_t) rt * nbo + ch * cb) * (MD == 1 ? 512 : 256), (size_t) cb * (MD == 1 ? 512 : 256)); pf_l2(mo.ws + ((size_t) rt * nbo + ch * cb) * 16, (size_t) cb * 32);
            }
        }
        // GGML_MIXER_SPF=1 (default 0): this thread's recurrent-state rows of step 5 (43 KB, contiguous) requested into L2 here, during
        // the light conv step. dsTG: the delta rule streamed them at ~5 GB/s per thread (18 us mean, 26.5 us slowest, 21 us of wait)
        static const bool spf = getenv("GGML_MIXER_SPF") && atoi(getenv("GGML_MIXER_SPF")) != 0;   // dsTH: no gain, default off
        if (spf) {
            const int64_t RB = 16, items = Hv * (S / RB), i0 = items * ith / nth, i1 = items * (ith + 1) / nth;
            const char * a0 = (const char *) dst->src[7]->data + (size_t) i0 * RB * S * sizeof(float);
            const size_t n = (size_t) (i1 - i0) * RB * S * sizeof(float);
            for (size_t o = 0; o < n; o += 256) __asm__ volatile("prfm pstl2keep, [%0]" :: "r"(a0 + o));
        }
        float * cst = (float *) dst->src[6]->data;
        const float * cw = (const float *) ex->conv_w->data;
        const int64_t NG = n_qkv / 16, g0 = NG * ith / nth, g1 = NG * (ith + 1) / nth;
        if (dc == 4) {
            for (int64_t gi = g0; gi < g1; gi++) {
                const int64_t ch = gi * 16;
                const svfloat32x3_t st = svld3_f32(p32, cst + ch * 3);
                const svfloat32x4_t wv = svld4_f32(p32, cw + ch * 4);
                const v_f32 xin = svld1_f32(p32, c->mqkvz + ch);
                const v_f32 s0 = svget3_f32(st, 0), s1 = svget3_f32(st, 1), s2 = svget3_f32(st, 2);
                v_f32 acc = svmul_f32_x(p32, s0, svget4_f32(wv, 0));
                acc = svmla_f32_x(p32, acc, s1, svget4_f32(wv, 1));
                acc = svmla_f32_x(p32, acc, s2, svget4_f32(wv, 2));
                acc = svmla_f32_x(p32, acc, xin, svget4_f32(wv, 3));
                svst3_f32(p32, cst + ch * 3, svcreate3_f32(s1, s2, xin));
                svst1_f32(p32, c->mcv + ch, ggml_v_silu(p32, acc));
            }
        } else {
            for (int64_t ch = g0 * 16; ch < g1 * 16; ch++) {
                float * st = cst + ch * (dc - 1);
                const float * wc = cw + ch * dc;
                const float xin = c->mqkvz[ch];
                float acc = 0;
                for (int64_t j = 0; j < dc - 1; j++) acc += st[j] * wc[j];
                acc += xin * wc[dc - 1];
                for (int64_t j = 0; j + 1 < dc - 1; j++) st[j] = st[j + 1];
                st[dc - 2] = xin;
                c->mcv[ch] = acc / (1.0f + expf(-acc));
            }
        }
    }
    MP(4);
    wait_all(c, ith);
    MP(5);

    // 5. gated delta rule on 16-row items of the state, contiguous per thread (so per CMG): S_new = g S + delta k^T,
    // o = (g qS + delta kq) / sqrt(S), with q, k L2-normalized here (per head, when a thread's items enter it). Two rows at a time.
    {
        float * st_all = (float *) dst->src[7]->data;
        const int64_t RB = 16, per = S / RB, items = Hv * per, i0 = items * ith / nth, i1 = items * (ith + 1) / nth;
        // first call with this state: move the pages that start in this thread's rows to its CMG's node (GGML_SDOT_NUMA_MOVE)
        if (sdot_numa_move_on() && i1 > i0) {
            bool seen = false;
            for (int i = 0; i < c->nmplaced; i++) if (c->mplaced[i] == st_all) { seen = true; break; }
            if (!seen) sdot_move_to_own_node(st_all + i0 * RB * S, (size_t) (i1 - i0) * RB * S * sizeof(float), ith, nth);
        }
        const float scale = 1.0f / sqrtf((float) S);
        const int NV = (int) (S / 16);
        // GGML_GDN_PFD: paced L2 prefetch distance in row pairs (1 KB each), 0 = off (dsTJ: L1 prefetch did nothing). dsTH: the bulk L2 request at the conv step changed nothing
        static const int64_t gpfd = [] { const char * e = getenv("GGML_GDN_PFD"); return (int64_t) (e ? atoi(e) : 0); }();
        alignas(256) float qn[512], kn[512];
        int64_t hprev = -1; float gq = 0, beta = 0, kq = 0; const float * v = nullptr;
        auto dot = [&](const float * a, const float * b) {
            v_f32 x0 = svdup_n_f32(0.0f), x1 = x0;
            for (int vv = 0; vv < NV; vv += 2) { x0 = svmla_f32_x(p32, x0, svld1_f32(p32, a + vv * 16), svld1_f32(p32, b + vv * 16));
                                                 x1 = svmla_f32_x(p32, x1, svld1_f32(p32, a + vv * 16 + 16), svld1_f32(p32, b + vv * 16 + 16)); }
            return svaddv_f32(p32, svadd_f32_x(p32, x0, x1));
        };
        for (int64_t it = i0; it < i1; it++) {
            const int64_t h = it / per, j0 = (it % per) * RB;
            if (h != hprev) {
                hprev = h;
                const int64_t kh = h % Hk;
                const float * q = c->mcv + kh * S, * k = c->mcv + (Hk + kh) * S;
                v = c->mcv + 2 * Hk * S + h * S;
                const float sq = 1.0f / sqrtf(dot(q, q) + eps), sk = 1.0f / sqrtf(dot(k, k) + eps);
                for (int vv = 0; vv < NV; vv++) {
                    svst1_f32(p32, qn + vv * 16, svmul_n_f32_x(p32, svld1_f32(p32, q + vv * 16), sq));
                    svst1_f32(p32, kn + vv * 16, svmul_n_f32_x(p32, svld1_f32(p32, k + vv * 16), sk));
                }
                beta = 1.0f / (1.0f + expf(-c->mba[h]));
                const float xa = c->mba[Hv + h] + ((const float *) ex->dt->data)[h];
                gq = expf(((xa > 20.0f) ? xa : log1pf(expf(xa))) * ((const float *) ex->a->data)[h]);
                kq = dot(kn, qn);
            }
            float * srow = st_all + h * S * S + j0 * S;
            float * o = c->mo + h * S + j0;
            const v_f32 gv = svdup_n_f32(gq);
            for (int64_t r = 0; r < RB; r += 2, srow += 2 * S) {
                float * sa = srow, * sb = srow + S;
                if (gpfd > 0) {   // the row pair gpfd pairs ahead (same thread's range, contiguous): 4 lines, for store
                    const char * pa = (const char *) (srow + gpfd * 2 * S);
                    __asm__ volatile("prfm pstl2keep, [%0]\n prfm pstl2keep, [%0, #256]\n prfm pstl2keep, [%0, #512]\n prfm pstl2keep, [%0, #768]" :: "r"(pa));
                }
                v_f32 ka = svdup_n_f32(0.0f), kb = ka, qa = ka, qb = ka;
                for (int vv = 0; vv < NV; vv++) {
                    const v_f32 kk = svld1_f32(p32, kn + vv * 16), qq = svld1_f32(p32, qn + vv * 16);
                    const v_f32 a = svld1_f32(p32, sa + vv * 16), b = svld1_f32(p32, sb + vv * 16);
                    ka = svmla_f32_x(p32, ka, a, kk); kb = svmla_f32_x(p32, kb, b, kk);
                    qa = svmla_f32_x(p32, qa, a, qq); qb = svmla_f32_x(p32, qb, b, qq);
                }
                const float kSa = svaddv_f32(p32, ka), kSb = svaddv_f32(p32, kb), qSa = svaddv_f32(p32, qa), qSb = svaddv_f32(p32, qb);
                const float da = (v[j0 + r] - gq * kSa) * beta, db = (v[j0 + r + 1] - gq * kSb) * beta;
                o[r] = (gq * qSa + da * kq) * scale; o[r + 1] = (gq * qSb + db * kq) * scale;
                const v_f32 dva = svdup_n_f32(da), dvb = svdup_n_f32(db);
                for (int vv = 0; vv < NV; vv++) {
                    const v_f32 kk = svld1_f32(p32, kn + vv * 16);
                    svst1_f32(p32, sa + vv * 16, svmla_f32_x(p32, svmul_f32_x(p32, gv, svld1_f32(p32, sa + vv * 16)), dva, kk));
                    svst1_f32(p32, sb + vv * 16, svmla_f32_x(p32, svmul_f32_x(p32, gv, svld1_f32(p32, sb + vv * 16)), dvb, kk));
                }
            }
        }
    }
    MP(6);
    wait_all(c, ith);
    if (ith == 0 && sdot_numa_move_on()) {   // the state recorded as placed (between this sync and the next call's step 5)
        const void * sp = dst->src[7]->data; bool seen = false;
        for (int i = 0; i < c->nmplaced; i++) if (c->mplaced[i] == sp) seen = true;
        if (!seen && c->nmplaced < 1024) c->mplaced[c->nmplaced++] = sp;
    }
    MP(7);

    // 6. gated RMS norm per head (rms(o) * w * sigmoid(z)), quantized once per CMG: heads split over the CMG's threads, CMG sync
    {
        const float * nw = (const float *) ex->norm_w->data;
        const float * z = c->mqkvz + n_qkv;
        int64_t h0, h1; thread_range(0, Hv, w, gsz, h0, h1);
        alignas(256) float tmp[512];
        const int NV = (int) (S / 16);
        for (int64_t h = h0; h < h1; h++) {
            const float * o = c->mo + h * S; const float * zz = z + h * S;
            v_f32 a0 = svdup_n_f32(0.0f);
            for (int vv = 0; vv < NV; vv++) { const v_f32 x = svld1_f32(p32, o + vv * 16); a0 = svmla_f32_x(p32, a0, x, x); }
            const float sc = 1.0f / sqrtf(svaddv_f32(p32, a0) / (float) S + eps);
            for (int vv = 0; vv < NV; vv++)
                svst1_f32(p32, tmp + vv * 16, svmul_f32_x(p32, svmul_f32_x(p32, svmul_n_f32_x(p32, svld1_f32(p32, o + vv * 16), sc), svld1_f32(p32, nw + vv * 16)),
                                                          ggml_v_sigmoid(p32, svld1_f32(p32, zz + vv * 16))));
            quant_range(MD == 2, tmp, c->moq[g] + (size_t) h * (S / 32) * 64, 0, S / 32);
        }
        wait(c->cbar[g], gsz);
    }
    MP(1);

    // 7. ssm_out: the CMG's own row tiles in MX_KC K-chunks each (units split over its threads), CMG sync, then each thread sums the
    // chunks of its tiles and writes the hc combine: dst[q] = x[q] + y * 2 sigmoid(inject[q] / hc)
    {
        const wmat mo = mat(wo, 0);
        const int nbo = (int) (Kd / 32), cb = nbo / MX_KC;
        int64_t lo, hi; group_range(mo.N, G, g, lo, hi);
        int64_t ua, ub; thread_range(0, (hi - lo) * MX_KC, w, gsz, ua, ub);
        for (int64_t u = ua; u < ub; u++) {
            const int64_t rt = lo + u / MX_KC; const int ch = (int) (u % MX_KC);
            svst1_f32(p32, c->mpart[rt][ch], kern_k<PFD, MD>(mo.wq, mo.ws, (int) rt, c->moq[g], nbo, ch * cb, (ch + 1) * cb));
        }
        MP(2);
        wait(c->cbar[g], gsz);
        MP(3);
        float pv[8];
        for (int64_t q = 0; q < hc; q++) pv[q] = 2.0f / (1.0f + expf(-xm[E + q] / (float) hc));
        const float * res = (const float *) x->data; float * out = (float *) dst->data;
        int64_t ta, tb; thread_range(lo, hi, w, gsz, ta, tb);
        tp_parts tp;
        if (xtx) {
            for (int64_t rt = ta; rt < tb; rt++) {
                v_f32 y = svld1_f32(p32, c->mpart[rt][0]);
                for (int ch = 1; ch < MX_KC; ch++) y = svadd_f32_x(p32, y, svld1_f32(p32, c->mpart[rt][ch]));
                tp_put(xtx, rt * 16, y);
            }
            tp = tp_exchange(c, xround, (size_t) E, ith);
        }
        for (int64_t rt = ta; rt < tb; rt++) {
            v_f32 y; if (xtx) y = tp.sum(rt * 16); else y = svld1_f32(p32, c->mpart[rt][0]);
            if (!xtx) for (int ch = 1; ch < MX_KC; ch++) y = svadd_f32_x(p32, y, svld1_f32(p32, c->mpart[rt][ch]));
            for (int64_t q = 0; q < hc; q++)
                svst1_f32(p32, out + q * E + rt * 16, svmla_n_f32_x(p32, svld1_f32(p32, res + q * E + rt * 16), y, pv[q]));
        }
    }
    MP(4);
    #undef MP
    if (hc_next_pf_on()) hc_mix_prefetch(ex->next_wd, ex->next_wu, E, hc, ith, nth);
    // no end sync: the node's barrier follows
}
}  // namespace moe_engine


// ---- the mixer half for 1..4 tokens with delta-net rollback by replay (internal op GGML_SDOT_MIXER_RP_OP_ID) ----
// MTP / speculative verification (dsUI): with rs_replay the one-token node was refused, so a verify pass ran each delta-net layer as
// ~20 separate nodes (hc mix, matmuls, gates, history gather/concat/transpose/store, conv, SiLU, L2, pending gathers and stores,
// GDN, norm, ssm_out, combine), each with its barrier and executor step: about 4500 nodes per pass, 25 ms for 2 tokens against
// 10.7 for one. Here the one-token node's phases, for NT tokens at once: each weight tile is read once for all tokens (kern_kt),
// the state rows are read and written once (replay, then the new tokens, in registers), and the syncs are the same in number.
static const ggml_sdot_mixer_rp_extra * mixer_rp_x(const ggml_tensor * op) {
    uintptr_t v = 0; memcpy(&v, &op->op_params[GGML_INTERNAL_OP_PARAMS + 4], sizeof(v));
    return (const ggml_sdot_mixer_rp_extra *) v;
}
extern "C" bool ggml_sdot_mixer_rp_op_supported(const struct ggml_tensor * op) {
    static const bool on = !(getenv("GGML_SDOT_MIXER_RP") && atoi(getenv("GGML_SDOT_MIXER_RP")) == 0);
    if (!on || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) return false;
    const ggml_tensor * x = op->src[0], * cs = op->src[6], * ss = op->src[7], * rn = op->src[8];
    const ggml_sdot_mixer_rp_extra * ex = mixer_rp_x(op);
    if (!x || !cs || !ss || !rn || !ex || !ex->conv_w || !ex->spk || !ex->spv || !ex->spgb) return false;
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[2] < 1 || x->ne[2] > 64 || x->ne[3] != 1) return false;
    const int64_t E = x->ne[0], hc = x->ne[1], T = x->ne[2];
    if (op->ne[0] != E || op->ne[1] != hc || op->ne[2] != T || ggml_nelements(op) != E * hc * T) return false;
    const int64_t Hk = op->op_params[GGML_INTERNAL_OP_PARAMS], Hv = op->op_params[GGML_INTERNAL_OP_PARAMS + 1], S = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const int64_t n_pend = op->op_params[GGML_INTERNAL_OP_PARAMS + 6], head = op->op_params[GGML_INTERNAL_OP_PARAMS + 7];
    const int64_t n_qkv = (2 * Hk + Hv) * S, dc = ex->conv_w->ne[0];
    if (n_pend < 1 || n_pend > 8 || head < 0 || dc < 2 || dc > 8) return false;
    if (cs->type != GGML_TYPE_F32 || !ggml_is_contiguous(cs) || ggml_nelements(cs) % (n_qkv * (dc - 1 + n_pend)) != 0) return false;
    const int64_t NQ = ggml_nelements(cs) / (n_qkv * (dc - 1 + n_pend));   // sequences, each with T / NQ <= 8 tokens
    if (NQ < 1 || T % NQ != 0 || T / NQ > 8 || ggml_nelements(ss) != NQ * S * S * Hv || !ggml_is_contiguous(ss)) return false;
    if (rn->type != GGML_TYPE_I32 || ggml_nelements(rn) < NQ) return false;
    const ggml_tensor * pk = ex->spk, * pv = ex->spv, * pg = ex->spgb;
    if (pk->type != GGML_TYPE_F32 || pk->ne[0] != S * Hk * n_pend || head + NQ > pk->ne[1] || !pk->data || pk->nb[0] != sizeof(float)) return false;
    if (pv->type != GGML_TYPE_F32 || pv->ne[0] != S * Hv * n_pend || head + NQ > pv->ne[1] || !pv->data || pv->nb[0] != sizeof(float)) return false;
    if (pg->type != GGML_TYPE_F32 || pg->ne[0] != Hv * 2 * n_pend || head + NQ > pg->ne[1] || !pg->data || pg->nb[0] != sizeof(float)) return false;
    if ((pk->buffer && !ggml_backend_buft_is_host(pk->buffer->buft)) || (pv->buffer && !ggml_backend_buft_is_host(pv->buffer->buft)) || (pg->buffer && !ggml_backend_buft_is_host(pg->buffer->buft))) return false;
    // the rest as the one-token node: one token, a window-sized conv history
    ggml_tensor x1 = *x; x1.ne[2] = 1; x1.nb[3] = x1.nb[2];
    ggml_tensor c1 = *cs; c1.ne[0] = (dc - 1) * n_qkv; c1.ne[1] = c1.ne[2] = c1.ne[3] = 1; c1.nb[1] = c1.nb[2] = c1.nb[3] = c1.ne[0] * sizeof(float);
    ggml_tensor o1 = *op; o1.ne[2] = 1; o1.nb[3] = o1.nb[2]; ggml_tensor s1 = *ss; s1.ne[0] = S * S * Hv; s1.ne[1] = s1.ne[2] = s1.ne[3] = 1; s1.nb[1] = s1.nb[2] = s1.nb[3] = s1.ne[0] * sizeof(float);
    o1.src[0] = &x1; o1.src[6] = &c1; o1.src[7] = &s1; o1.src[8] = nullptr;
    return ggml_sdot_mixer_op_supported(&o1);
}

namespace moe_engine {
struct mixrp_bufs {   // NT-token copies of the engine context's one-token mixer buffers
    alignas(256) float fmix[8][KMAX + 64];
    alignas(256) uint8_t xq[GMAX][8][KMAX / 32 * 64];   // per CMG: the tokens' records nb * 64 B apart, as kern_kt reads them
    alignas(256) float xf[GMAX][8][KMAX];
    alignas(256) float qkvz[8][MX_QKVZ];
    alignas(256) float ba[8][256];
    alignas(256) float cv[8][MX_CONV];
    alignas(256) float o[8][MX_O];
    alignas(256) uint8_t oq[GMAX][8][MX_O / 32 * 64];
    alignas(256) float part[MX_T][MX_KC][8][16];
};
static mixrp_bufs * mixrp_get() {
    static mixrp_bufs * b = (mixrp_bufs *) aligned_alloc(256, (sizeof(mixrp_bufs) + 255) & ~(size_t) 255);
    return b;
}

// MS: NT sequences with one token each instead of NT tokens of one sequence: the weight passes (hc mix, in_proj, beta/alpha, ssm_out)
// are shared as for the replay, the conv and recurrent states are each sequence's own (src 6 / 7: [state, NT]), updated in place as in
// mixer_t, no replay. p033: a decode batch of 2 sequences fell back to ~21 separate nodes per delta-net layer (298 nodes per 10 layers
// against 130, ~2.5 of its 5.8 ms), as the one-token engine took a single sequence. Per sequence the same arithmetic as mixer_t
// one weight tile for NT <= 8 tokens (records nb * 64 B apart): groups of up to 4
template <int PFD, int MD, int NT>
static inline __attribute__((always_inline)) void kern_kn(const uint8_t * wq, const uint16_t * ws, int rt, const uint8_t * xr, int nb, int bs, int be, v_f32 * y) {
    if constexpr (NT == 1) y[0] = kern_k<PFD, MD>(wq, ws, rt, xr, nb, bs, be);
    else if constexpr (NT <= 4) kern_kt<PFD, MD, NT>(wq, ws, rt, xr, nb, bs, be, y);
    else { kern_kt<PFD, MD, 4>(wq, ws, rt, xr, nb, bs, be, y); kern_kn<PFD, MD, NT - 4>(wq, ws, rt, xr + (size_t) 4 * nb * 64, nb, bs, be, y + 4); }
}
template <int MD, int PFD, int NT, bool MS = false>
static void mixer_rp_t(ggml_sdot_moe_ctx * c, ggml_tensor * dst, int ith) {
    mixrp_bufs * B = mixrp_get();
    const int nth = c->nth, G = c->G, gsz = c->gsz, g = ith / gsz, w = ith % gsz;
    const ggml_tensor * x = dst->src[0], * wq = dst->src[3], * wba = dst->src[4], * wo = dst->src[5];
    static_assert(offsetof(ggml_sdot_mixer_extra, norm_w) == offsetof(ggml_sdot_mixer_rp_extra, norm_w), "MS reads the common first fields");
    const ggml_sdot_mixer_rp_extra * ex = mixer_rp_x(dst);   // MS: a ggml_sdot_mixer_extra, whose first five fields are the same
    const int64_t E = x->ne[0], hc = x->ne[1];
    const int64_t Hk = dst->op_params[GGML_INTERNAL_OP_PARAMS], Hv = dst->op_params[GGML_INTERNAL_OP_PARAMS + 1], S = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    float eps; memcpy(&eps, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 3], sizeof(float));
    const int64_t n_pend = dst->op_params[GGML_INTERNAL_OP_PARAMS + 6], head = dst->op_params[GGML_INTERNAL_OP_PARAMS + 7];
    const int64_t n_qkv = (2 * Hk + Hv) * S, Kd = Hv * S, dc = ex->conv_w->ne[0], ncv = dc - 1;
    // the replay path: NQ sequences of L tokens each, one sequence's tokens after the other; each has its own history, state, pending tokens and number of them to replay (rows of src 6, 7, the caches, src 8)
    const int NQ = MS ? NT : (int) (ggml_nelements(dst->src[6]) / (n_qkv * (ncv + n_pend))), L = NT / std::max(1, NQ);
    const bool keep = !MS && L >= (!MS && ex->keep_min == 1 ? 1 : 2) && L <= n_pend;   // rs_replay_keep: the new tokens stay pending behind the state after the replay
    const svbool_t p32 = svptrue_b32();
    bool tpn; if constexpr (MS) tpn = mixer_x(dst)->tp != 0; else tpn = ex->tp != 0;
    const uint64_t xround = tpn ? ggml_xg_next() : 0; float * const xtx = tpn ? (float *) ggml_xg_send_buf(xround) : nullptr;
    const bool pr = c->prof && moe_prof_tok(NT); uint64_t t_last = pr ? tick() : 0;
    #define MP(k) do { if (pr) { const uint64_t t_ = tick(); c->mpt[ith].t[k] += t_ - t_last; t_last = t_; } } while (0)
    if (pr && ith == 0) c->mcalls++;
    const int nbx = (int) (E / 32);

    // 1. hc mix of each token -> B->fmix[t] (a sync after each: the mix reuses the engine context's scratch)
    const ggml_tensor * wd = dst->src[1], * wu = dst->src[2];
    if (NT > 1 && hc_mix_nt_on()) {
        float * mx[8], * ij[8];
        for (int t = 0; t < NT; t++) { mx[t] = B->fmix[t]; ij[t] = B->fmix[t] + E; }
        for (int t0 = 0, n = NT; t0 < NT; t0 += n, n = NT - n) {   // all 2 .. 8 at once
            ggml_tensor xt = *x; xt.data = (char *) x->data + t0 * x->nb[2]; xt.ne[2] = n; xt.nb[3] = xt.nb[2] * xt.ne[2];
            hc_mix_tokens(c, &xt, (int) xt.ne[2], ex->hc_norm, wd, wu, (int32_t) (wd->ne[1] - hc), eps, mx + t0, ij + t0, ith, nth);
            wait_all(c, ith);
        }
    } else for (int t = 0; t < NT; t++) {
        ggml_tensor xt = *x; xt.data = (char *) x->data + t * x->nb[2]; xt.ne[2] = 1; xt.nb[3] = xt.nb[2];
        if (sdot_is_g64(wd)) hc_mix_any<2>(c, &xt, ex->hc_norm, wd, wu, (int32_t) (wd->ne[1] - hc), eps, B->fmix[t], ith, nth);
        else if (sdot_is_q8(wd)) hc_mix_any<1>(c, &xt, ex->hc_norm, wd, wu, (int32_t) (wd->ne[1] - hc), eps, B->fmix[t], ith, nth);
        else                 hc_mix_any<0>(c, &xt, ex->hc_norm, wd, wu, (int32_t) (wd->ne[1] - hc), eps, B->fmix[t], ith, nth);
        wait_all(c, ith);
    }
    MP(0);

    // 2. the tokens quantized once per CMG (records nb * 64 B apart), float copies for an F32 beta/alpha
    uint8_t * xr = B->xq[g][0];
    {
        const int np = nbx / 2, pa = np * w / gsz, pb = np * (w + 1) / gsz;
        if (pb > pa) for (int t = 0; t < NT; t++) {
            quant_range(MD == 2, B->fmix[t], xr + (size_t) t * nbx * 64, 2 * pa, 2 * pb);
            if (wba->type == GGML_TYPE_F32) memcpy(B->xf[g][t] + 2 * pa * 32, B->fmix[t] + 2 * pa * 32, (size_t) (pb - pa) * 64 * sizeof(float));
        }
        wait(c->cbar[g], gsz);
    }
    MP(1);

    // 3. in_proj and beta/alpha: one pass over each weight tile for all tokens
    {
        auto tiles = [&](const wmat & m, int64_t a, int64_t b, float * const * out) {
            for (int64_t rt = a; rt < b; rt++) {
                v_f32 y[NT];
                kern_kn<PFD, MD, NT>(m.wq, m.ws, (int) rt, xr, nbx, 0, nbx, y);
                for (int t = 0; t < NT; t++) svst1_f32(p32, out[t] + rt * 16, y[t]);
            }
        };
        float * oq_[8], * ob_[8]; for (int t = 0; t < 8; t++) { oq_[t] = B->qkvz[t]; ob_[t] = B->ba[t]; }
        const wmat mq = mat(wq, 0);
        int64_t lo, hi, a, b; group_range(mq.N, G, g, lo, hi); thread_range(lo, hi, w, gsz, a, b);
        tiles(mq, a, b, oq_);
        if (wba->type != GGML_TYPE_F32) {
            const wmat mb = mat(wba, 0);
            int64_t blo, bhi, ba_, bb_; group_range(mb.N, G, g, blo, bhi); thread_range(blo, bhi, gsz - 1 - w, gsz, ba_, bb_);
            tiles(mb, ba_, bb_, ob_);
        } else {
            const int64_t R = 2 * Hv, r0 = R * (nth - 1 - ith) / nth, r1 = R * (nth - ith) / nth;
            for (int64_t r = r0; r < r1; r++) for (int t = 0; t < NT; t++) B->ba[t][r] = dot_f32((const float *) wba->data + r * E, B->xf[g][t], E);
        }
    }
    MP(2);
    wait_all(c, ith);
    MP(3);

    // 4. causal conv over [the window after the kept tokens | the new tokens] + SiLU; the history written back as the replay path's
    // store does: keep -> [window | new tokens], else the last d_conv-1 columns. Channels in groups of 16 over all threads.
    if constexpr (MS) {   // as step 4 of mixer_t, per sequence
        const float * cw = (const float *) ex->conv_w->data;
        const int64_t NG = n_qkv / 16, g0 = NG * ith / nth, g1 = NG * (ith + 1) / nth;
        for (int t = 0; t < NT; t++) {
            float * cst = (float *) dst->src[6]->data + (size_t) t * ncv * n_qkv;
            if (dc == 4) {
                for (int64_t gi = g0; gi < g1; gi++) {
                    const int64_t ch = gi * 16;
                    const svfloat32x3_t st = svld3_f32(p32, cst + ch * 3);
                    const svfloat32x4_t wv = svld4_f32(p32, cw + ch * 4);
                    const v_f32 xin = svld1_f32(p32, B->qkvz[t] + ch);
                    const v_f32 s0 = svget3_f32(st, 0), s1 = svget3_f32(st, 1), s2 = svget3_f32(st, 2);
                    v_f32 acc = svmul_f32_x(p32, s0, svget4_f32(wv, 0));
                    acc = svmla_f32_x(p32, acc, s1, svget4_f32(wv, 1));
                    acc = svmla_f32_x(p32, acc, s2, svget4_f32(wv, 2));
                    acc = svmla_f32_x(p32, acc, xin, svget4_f32(wv, 3));
                    svst3_f32(p32, cst + ch * 3, svcreate3_f32(s1, s2, xin));
                    svst1_f32(p32, B->cv[t] + ch, ggml_v_silu(p32, acc));
                }
            } else {
                for (int64_t ch = g0 * 16; ch < g1 * 16; ch++) {
                    float * st = cst + ch * (dc - 1);
                    const float * wc = cw + ch * dc;
                    const float xin = B->qkvz[t][ch];
                    float acc = 0;
                    for (int64_t j = 0; j < dc - 1; j++) acc += st[j] * wc[j];
                    acc += xin * wc[dc - 1];
                    for (int64_t j = 0; j + 1 < dc - 1; j++) st[j] = st[j + 1];
                    st[dc - 2] = xin;
                    B->cv[t][ch] = acc / (1.0f + expf(-acc));
                }
            }
        }
    } else for (int sq_i = 0; sq_i < NQ; sq_i++) {
        const int T0 = sq_i * L; const int64_t rep = std::min<int64_t>(std::max(0, ((const int32_t *) dst->src[8]->data)[sq_i]), n_pend);
        float * hist = (float *) dst->src[6]->data + (size_t) sq_i * (ncv + n_pend) * n_qkv;   // column j: hist + j * n_qkv
        const float * cw = (const float *) ex->conv_w->data;
        const int64_t NG = n_qkv / 16, g0 = NG * ith / nth, g1 = NG * (ith + 1) / nth;
        const int64_t n_dst = keep ? ncv + L : ncv, s0 = ncv + L - n_dst;
        for (int64_t gi = g0; gi < g1; gi++) {
            const int64_t ch = gi * 16;
            v_f32 sq[7 + 8];
            for (int64_t j = 0; j < ncv; j++) sq[j] = svld1_f32(p32, hist + (rep + j) * n_qkv + ch);
            for (int t = 0; t < L; t++) sq[ncv + t] = svld1_f32(p32, B->qkvz[T0 + t] + ch);
            if (dc == 4) {
                const svfloat32x4_t wv = svld4_f32(p32, cw + ch * 4);
                for (int t = 0; t < L; t++) {
                    v_f32 acc = svmul_f32_x(p32, sq[t], svget4_f32(wv, 0));
                    acc = svmla_f32_x(p32, acc, sq[t + 1], svget4_f32(wv, 1));
                    acc = svmla_f32_x(p32, acc, sq[t + 2], svget4_f32(wv, 2));
                    acc = svmla_f32_x(p32, acc, sq[t + 3], svget4_f32(wv, 3));
                    svst1_f32(p32, B->cv[T0 + t] + ch, ggml_v_silu(p32, acc));
                }
            } else {
                alignas(64) float sf[7 + 8][16];
                for (int64_t j = 0; j < ncv + L; j++) svst1_f32(p32, sf[j], sq[j]);
                for (int t = 0; t < L; t++) for (int i = 0; i < 16; i++) {
                    float acc = 0;
                    for (int64_t j = 0; j < dc; j++) acc += sf[t + j][i] * cw[(ch + i) * dc + j];
                    B->cv[T0 + t][ch + i] = acc / (1.0f + expf(-acc));
                }
            }
            for (int64_t j = 0; j < n_dst; j++) svst1_f32(p32, hist + j * n_qkv + ch, sq[s0 + j]);
        }
    }
    MP(4);
    wait_all(c, ith);
    MP(5);

    // 5. delta rule on 16-row items of the state (rows are independent): each row pair read once, the kept pending tokens replayed
    // (state only), the state after the replay stored when keep, then the new tokens (outputs); else the final state stored
    auto pk_of = [&](int q) { return MS ? nullptr : (float *) ((char *) ex->spk->data  + (size_t) (head + q) * ex->spk->nb[1]); };    // [S, Hk, n_pend]
    auto pv_of = [&](int q) { return MS ? nullptr : (float *) ((char *) ex->spv->data  + (size_t) (head + q) * ex->spv->nb[1]); };    // [S, Hv, n_pend]
    auto pg_of = [&](int q) { return MS ? nullptr : (float *) ((char *) ex->spgb->data + (size_t) (head + q) * ex->spgb->nb[1]); };   // [Hv, 2 n_pend]
    if constexpr (MS) for (int t = 0; t < NT; t++) {   // as step 5 of mixer_t, one sequence's state after the other (each thread its own rows)
        float * st_all = (float *) dst->src[7]->data + (size_t) t * S * S * Hv;
        const int64_t RB = 16, per = S / RB, items = Hv * per, i0 = items * ith / nth, i1 = items * (ith + 1) / nth;
        // first call with this state: move the pages that start in this thread's rows to its CMG's node (GGML_SDOT_NUMA_MOVE)
        if (sdot_numa_move_on() && i1 > i0) {
            bool seen = false;
            for (int i = 0; i < c->nmplaced; i++) if (c->mplaced[i] == st_all) { seen = true; break; }
            if (!seen) sdot_move_to_own_node(st_all + i0 * RB * S, (size_t) (i1 - i0) * RB * S * sizeof(float), ith, nth);
        }
        const float scale = 1.0f / sqrtf((float) S);
        const int NV = (int) (S / 16);
        // GGML_GDN_PFD: paced L2 prefetch distance in row pairs (1 KB each), 0 = off (dsTJ: L1 prefetch did nothing). dsTH: the bulk L2 request at the conv step changed nothing
        static const int64_t gpfd = [] { const char * e = getenv("GGML_GDN_PFD"); return (int64_t) (e ? atoi(e) : 0); }();
        alignas(256) float qn[512], kn[512];
        int64_t hprev = -1; float gq = 0, beta = 0, kq = 0; const float * v = nullptr;
        auto dot = [&](const float * a, const float * b) {
            v_f32 x0 = svdup_n_f32(0.0f), x1 = x0;
            for (int vv = 0; vv < NV; vv += 2) { x0 = svmla_f32_x(p32, x0, svld1_f32(p32, a + vv * 16), svld1_f32(p32, b + vv * 16));
                                                 x1 = svmla_f32_x(p32, x1, svld1_f32(p32, a + vv * 16 + 16), svld1_f32(p32, b + vv * 16 + 16)); }
            return svaddv_f32(p32, svadd_f32_x(p32, x0, x1));
        };
        for (int64_t it = i0; it < i1; it++) {
            const int64_t h = it / per, j0 = (it % per) * RB;
            if (h != hprev) {
                hprev = h;
                const int64_t kh = h % Hk;
                const float * q = B->cv[t] + kh * S, * k = B->cv[t] + (Hk + kh) * S;
                v = B->cv[t] + 2 * Hk * S + h * S;
                const float sq = 1.0f / sqrtf(dot(q, q) + eps), sk = 1.0f / sqrtf(dot(k, k) + eps);
                for (int vv = 0; vv < NV; vv++) {
                    svst1_f32(p32, qn + vv * 16, svmul_n_f32_x(p32, svld1_f32(p32, q + vv * 16), sq));
                    svst1_f32(p32, kn + vv * 16, svmul_n_f32_x(p32, svld1_f32(p32, k + vv * 16), sk));
                }
                beta = 1.0f / (1.0f + expf(-B->ba[t][h]));
                const float xa = B->ba[t][Hv + h] + ((const float *) ex->dt->data)[h];
                gq = expf(((xa > 20.0f) ? xa : log1pf(expf(xa))) * ((const float *) ex->a->data)[h]);
                kq = dot(kn, qn);
            }
            float * srow = st_all + h * S * S + j0 * S;
            float * o = B->o[t] + h * S + j0;
            const v_f32 gv = svdup_n_f32(gq);
            for (int64_t r = 0; r < RB; r += 2, srow += 2 * S) {
                float * sa = srow, * sb = srow + S;
                if (gpfd > 0) {   // the row pair gpfd pairs ahead (same thread's range, contiguous): 4 lines, for store
                    const char * pa = (const char *) (srow + gpfd * 2 * S);
                    __asm__ volatile("prfm pstl2keep, [%0]\n prfm pstl2keep, [%0, #256]\n prfm pstl2keep, [%0, #512]\n prfm pstl2keep, [%0, #768]" :: "r"(pa));
                }
                v_f32 ka = svdup_n_f32(0.0f), kb = ka, qa = ka, qb = ka;
                for (int vv = 0; vv < NV; vv++) {
                    const v_f32 kk = svld1_f32(p32, kn + vv * 16), qq = svld1_f32(p32, qn + vv * 16);
                    const v_f32 a = svld1_f32(p32, sa + vv * 16), b = svld1_f32(p32, sb + vv * 16);
                    ka = svmla_f32_x(p32, ka, a, kk); kb = svmla_f32_x(p32, kb, b, kk);
                    qa = svmla_f32_x(p32, qa, a, qq); qb = svmla_f32_x(p32, qb, b, qq);
                }
                const float kSa = svaddv_f32(p32, ka), kSb = svaddv_f32(p32, kb), qSa = svaddv_f32(p32, qa), qSb = svaddv_f32(p32, qb);
                const float da = (v[j0 + r] - gq * kSa) * beta, db = (v[j0 + r + 1] - gq * kSb) * beta;
                o[r] = (gq * qSa + da * kq) * scale; o[r + 1] = (gq * qSb + db * kq) * scale;
                const v_f32 dva = svdup_n_f32(da), dvb = svdup_n_f32(db);
                for (int vv = 0; vv < NV; vv++) {
                    const v_f32 kk = svld1_f32(p32, kn + vv * 16);
                    svst1_f32(p32, sa + vv * 16, svmla_f32_x(p32, svmul_f32_x(p32, gv, svld1_f32(p32, sa + vv * 16)), dva, kk));
                    svst1_f32(p32, sb + vv * 16, svmla_f32_x(p32, svmul_f32_x(p32, gv, svld1_f32(p32, sb + vv * 16)), dvb, kk));
                }
            }
        }
    }
    else for (int sq_i = 0; sq_i < NQ; sq_i++) {
        const int T0 = sq_i * L; const int64_t rep = std::min<int64_t>(std::max(0, ((const int32_t *) dst->src[8]->data)[sq_i]), n_pend);
        const float * pk = pk_of(sq_i), * pv = pv_of(sq_i), * pg = pg_of(sq_i);
        float * st_all = (float *) dst->src[7]->data + (size_t) sq_i * S * S * Hv;
        const int64_t RB = 16, per = S / RB, items = Hv * per, i0 = items * ith / nth, i1 = items * (ith + 1) / nth;
        if (sdot_numa_move_on() && i1 > i0) {
            bool seen = false;
            for (int i = 0; i < c->nmplaced; i++) if (c->mplaced[i] == st_all) { seen = true; break; }
            if (!seen) sdot_move_to_own_node(st_all + i0 * RB * S, (size_t) (i1 - i0) * RB * S * sizeof(float), ith, nth);
        }
        const float scale = 1.0f / sqrtf((float) S);
        constexpr int NV = 8;   // S = 128
        alignas(256) float qn[8][128], kn[8][128];
        float gq[8] = {}, bt[8] = {}, kq[8] = {}, gp[8] = {}, bp[8] = {};
        const float * vt[8] = {}; const float * kp[8] = {}; const float * vp[8] = {};
        int64_t hprev = -1;
        auto dot = [&](const float * a, const float * b) {
            v_f32 x0 = svdup_n_f32(0.0f), x1 = x0;
            for (int vv = 0; vv < NV; vv += 2) { x0 = svmla_f32_x(p32, x0, svld1_f32(p32, a + vv * 16), svld1_f32(p32, b + vv * 16));
                                                 x1 = svmla_f32_x(p32, x1, svld1_f32(p32, a + vv * 16 + 16), svld1_f32(p32, b + vv * 16 + 16)); }
            return svaddv_f32(p32, svadd_f32_x(p32, x0, x1));
        };
        for (int64_t it = i0; it < i1; it++) {
            const int64_t h = it / per, j0 = (it % per) * RB;
            if (h != hprev) {
                hprev = h;
                const int64_t kh = h % Hk;
                for (int t = 0; t < L; t++) {
                    const float * q = B->cv[T0 + t] + kh * S, * k = B->cv[T0 + t] + (Hk + kh) * S;
                    vt[t] = B->cv[T0 + t] + 2 * Hk * S + h * S;
                    const float sq_ = 1.0f / sqrtf(dot(q, q) + eps), sk = 1.0f / sqrtf(dot(k, k) + eps);
                    for (int vv = 0; vv < NV; vv++) {
                        svst1_f32(p32, qn[t] + vv * 16, svmul_n_f32_x(p32, svld1_f32(p32, q + vv * 16), sq_));
                        svst1_f32(p32, kn[t] + vv * 16, svmul_n_f32_x(p32, svld1_f32(p32, k + vv * 16), sk));
                    }
                    bt[t] = 1.0f / (1.0f + expf(-B->ba[T0 + t][h]));
                    const float xa = B->ba[T0 + t][Hv + h] + ((const float *) ex->dt->data)[h];
                    gq[t] = expf(((xa > 20.0f) ? xa : log1pf(expf(xa))) * ((const float *) ex->a->data)[h]);
                    kq[t] = dot(kn[t], qn[t]);
                }
                for (int64_t p = 0; p < rep; p++) {
                    kp[p] = pk + (p * Hk + kh) * S; vp[p] = pv + (p * Hv + h) * S;
                    gp[p] = expf(pg[p * Hv + h]); bp[p] = pg[(n_pend + p) * Hv + h];
                }
            }
            float * srow = st_all + h * S * S + j0 * S;
            for (int64_t r = 0; r < RB; r += 2, srow += 2 * S) {
                float * sa = srow, * sb = srow + S;
                v_f32 A[NV], Bv[NV];
                for (int vv = 0; vv < NV; vv++) { A[vv] = svld1_f32(p32, sa + vv * 16); Bv[vv] = svld1_f32(p32, sb + vv * 16); }
                for (int64_t p = 0; p < rep; p++) {   // replay: S = g S + delta k^T, delta = (v - g S k) beta
                    v_f32 ka = svdup_n_f32(0.0f), kb = ka;
                    for (int vv = 0; vv < NV; vv++) { const v_f32 kk = svld1_f32(p32, kp[p] + vv * 16); ka = svmla_f32_x(p32, ka, A[vv], kk); kb = svmla_f32_x(p32, kb, Bv[vv], kk); }
                    const float da = (vp[p][j0 + r] - gp[p] * svaddv_f32(p32, ka)) * bp[p], db = (vp[p][j0 + r + 1] - gp[p] * svaddv_f32(p32, kb)) * bp[p];
                    const v_f32 gv = svdup_n_f32(gp[p]), dva = svdup_n_f32(da), dvb = svdup_n_f32(db);
                    for (int vv = 0; vv < NV; vv++) {
                        const v_f32 kk = svld1_f32(p32, kp[p] + vv * 16);
                        A[vv] = svmla_f32_x(p32, svmul_f32_x(p32, gv, A[vv]), dva, kk); Bv[vv] = svmla_f32_x(p32, svmul_f32_x(p32, gv, Bv[vv]), dvb, kk);
                    }
                }
                if (keep && rep > 0) for (int vv = 0; vv < NV; vv++) { svst1_f32(p32, sa + vv * 16, A[vv]); svst1_f32(p32, sb + vv * 16, Bv[vv]); }
                for (int t = 0; t < L; t++) {   // o = (g qS + delta kq) / sqrt(S) with S the state before the token
                    v_f32 ka = svdup_n_f32(0.0f), kb = ka, qa = ka, qb = ka;
                    for (int vv = 0; vv < NV; vv++) {
                        const v_f32 kk = svld1_f32(p32, kn[t] + vv * 16), qq = svld1_f32(p32, qn[t] + vv * 16);
                        ka = svmla_f32_x(p32, ka, A[vv], kk); kb = svmla_f32_x(p32, kb, Bv[vv], kk);
                        qa = svmla_f32_x(p32, qa, A[vv], qq); qb = svmla_f32_x(p32, qb, Bv[vv], qq);
                    }
                    const float da = (vt[t][j0 + r] - gq[t] * svaddv_f32(p32, ka)) * bt[t], db = (vt[t][j0 + r + 1] - gq[t] * svaddv_f32(p32, kb)) * bt[t];
                    B->o[T0 + t][h * S + j0 + r]     = (gq[t] * svaddv_f32(p32, qa) + da * kq[t]) * scale;
                    B->o[T0 + t][h * S + j0 + r + 1] = (gq[t] * svaddv_f32(p32, qb) + db * kq[t]) * scale;
                    if (t + 1 < L || !keep) {
                        const v_f32 gv = svdup_n_f32(gq[t]), dva = svdup_n_f32(da), dvb = svdup_n_f32(db);
                        for (int vv = 0; vv < NV; vv++) {
                            const v_f32 kk = svld1_f32(p32, kn[t] + vv * 16);
                            A[vv] = svmla_f32_x(p32, svmul_f32_x(p32, gv, A[vv]), dva, kk); Bv[vv] = svmla_f32_x(p32, svmul_f32_x(p32, gv, Bv[vv]), dvb, kk);
                        }
                    }
                }
                if (!keep) for (int vv = 0; vv < NV; vv++) { svst1_f32(p32, sa + vv * 16, A[vv]); svst1_f32(p32, sb + vv * 16, Bv[vv]); }
            }
        }
    }
    MP(6);
    wait_all(c, ith);
    if (ith == 0 && sdot_numa_move_on()) for (int t = 0; t < NQ; t++) {
        const void * sp = (const float *) dst->src[7]->data + (size_t) t * S * S * Hv; bool seen = false;
        for (int i = 0; i < c->nmplaced; i++) if (c->mplaced[i] == sp) seen = true;
        if (!seen && c->nmplaced < 1024) c->mplaced[c->nmplaced++] = sp;
    }
    MP(7);

    // 6. the new tokens' inputs stored as pending (the replay above has read the old ones): k after L2, v, the log gate, beta;
    // rows of S over all threads. Then the gated RMS norm per head and token, quantized once per CMG.
    if constexpr (!MS) if (!ex->no_pend_store) for (int sq_i = 0; sq_i < NQ; sq_i++) {
        const int T0 = sq_i * L; float * pk = pk_of(sq_i), * pv = pv_of(sq_i), * pg = pg_of(sq_i);
        const int64_t n_st = std::min<int64_t>(L, n_pend), rows = n_st * (Hk + Hv), r0 = rows * ith / nth, r1 = rows * (ith + 1) / nth;
        float * pkw = pk;
        for (int64_t u = r0; u < r1; u++) {
            const int64_t t = u / (Hk + Hv), hh = u % (Hk + Hv);
            if (hh < Hk) {
                const float * k = B->cv[T0 + t] + (Hk + hh) * S;
                v_f32 a0 = svdup_n_f32(0.0f);
                for (int vv = 0; vv < 8; vv++) { const v_f32 kk = svld1_f32(p32, k + vv * 16); a0 = svmla_f32_x(p32, a0, kk, kk); }
                const float sk = 1.0f / sqrtf(svaddv_f32(p32, a0) + eps);
                for (int vv = 0; vv < 8; vv++) svst1_f32(p32, pkw + (t * Hk + hh) * S + vv * 16, svmul_n_f32_x(p32, svld1_f32(p32, k + vv * 16), sk));
            } else {
                const int64_t h = hh - Hk;
                memcpy(pv + (t * Hv + h) * S, B->cv[T0 + t] + 2 * Hk * S + h * S, S * sizeof(float));
            }
        }
        if (ith == nth - 1) for (int64_t t = 0; t < n_st; t++) for (int64_t h = 0; h < Hv; h++) {
            const float xa = B->ba[T0 + t][Hv + h] + ((const float *) ex->dt->data)[h];
            pg[t * Hv + h] = ((xa > 20.0f) ? xa : log1pf(expf(xa))) * ((const float *) ex->a->data)[h];
            pg[(n_pend + t) * Hv + h] = 1.0f / (1.0f + expf(-B->ba[T0 + t][h]));
        }
    }
    uint8_t * oq = B->oq[g][0];
    const int nbo = (int) (Kd / 32);
    {
        const float * nw = (const float *) ex->norm_w->data;
        int64_t h0, h1; thread_range(0, Hv, w, gsz, h0, h1);
        alignas(256) float tmp[512];
        for (int t = 0; t < NT; t++) {
            const float * z = B->qkvz[t] + n_qkv;
            for (int64_t h = h0; h < h1; h++) {
                const float * o = B->o[t] + h * S; const float * zz = z + h * S;
                v_f32 a0 = svdup_n_f32(0.0f);
                for (int vv = 0; vv < 8; vv++) { const v_f32 xv = svld1_f32(p32, o + vv * 16); a0 = svmla_f32_x(p32, a0, xv, xv); }
                const float sc = 1.0f / sqrtf(svaddv_f32(p32, a0) / (float) S + eps);
                for (int vv = 0; vv < 8; vv++)
                    svst1_f32(p32, tmp + vv * 16, svmul_f32_x(p32, svmul_f32_x(p32, svmul_n_f32_x(p32, svld1_f32(p32, o + vv * 16), sc), svld1_f32(p32, nw + vv * 16)),
                                                              ggml_v_sigmoid(p32, svld1_f32(p32, zz + vv * 16))));
                quant_range(MD == 2, tmp, oq + (size_t) t * nbo * 64 + (size_t) h * (S / 32) * 64, 0, S / 32);
            }
        }
        wait(c->cbar[g], gsz);
    }
    MP(1);

    // 7. ssm_out: the CMG's own row tiles in MX_KC K-chunks (all tokens per pass), CMG sync, then the sums and the hc combine per token
    {
        const wmat mo = mat(wo, 0);
        const int cb = nbo / MX_KC;
        int64_t lo, hi; group_range(mo.N, G, g, lo, hi);
        int64_t ua, ub; thread_range(0, (hi - lo) * MX_KC, w, gsz, ua, ub);
        for (int64_t u = ua; u < ub; u++) {
            const int64_t rt = lo + u / MX_KC; const int ch = (int) (u % MX_KC);
            v_f32 y[NT];
            kern_kn<PFD, MD, NT>(mo.wq, mo.ws, (int) rt, oq, nbo, ch * cb, (ch + 1) * cb, y);
            for (int t = 0; t < NT; t++) svst1_f32(p32, B->part[rt][ch][t], y[t]);
        }
        MP(2);
        wait(c->cbar[g], gsz);
        MP(3);
        int64_t ta, tb; thread_range(lo, hi, w, gsz, ta, tb);
        tp_parts tp;
        if (xtx) {
            for (int t = 0; t < NT; t++) for (int64_t rt = ta; rt < tb; rt++) {
                v_f32 y = svld1_f32(p32, B->part[rt][0][t]);
                for (int ch = 1; ch < MX_KC; ch++) y = svadd_f32_x(p32, y, svld1_f32(p32, B->part[rt][ch][t]));
                tp_put(xtx, t * E + rt * 16, y);
            }
            uint64_t ts = 0; MP(8); tp = tp_exchange(c, xround, (size_t) (NT * E), ith, pr ? &ts : nullptr);
            if (pr) { c->mpt[ith].t[9] += ts - t_last; t_last = ts; } MP(10);
        }
        for (int t = 0; t < NT; t++) {
            float pvq[8];
            for (int64_t q = 0; q < hc; q++) pvq[q] = 2.0f / (1.0f + expf(-B->fmix[t][E + q] / (float) hc));
            const float * res = (const float *) ((const char *) x->data + t * x->nb[2]);
            float * out = (float *) ((char *) dst->data + t * dst->nb[2]);
            for (int64_t rt = ta; rt < tb; rt++) {
                v_f32 y; if (xtx) y = tp.sum(t * E + rt * 16); else y = svld1_f32(p32, B->part[rt][0][t]);
                if (!xtx) for (int ch = 1; ch < MX_KC; ch++) y = svadd_f32_x(p32, y, svld1_f32(p32, B->part[rt][ch][t]));
                for (int64_t q = 0; q < hc; q++)
                    svst1_f32(p32, out + q * E + rt * 16, svmla_n_f32_x(p32, svld1_f32(p32, res + q * E + rt * 16), y, pvq[q]));
            }
        }
    }
    MP(4);
    #undef MP
}
}  // namespace moe_engine

extern "C" void ggml_sdot_mixer_op_compute(struct ggml_tensor * dst, int ith, int nth) {
    ggml_sdot_moe_ctx * c = engine_ctx(nth);
    const int pfd = hc_pfd();
    const bool g = sdot_is_g64(dst->src[3]), q = sdot_is_q8(dst->src[3]);
    const int64_t NS = dst->src[0]->ne[2];
    if (NS == 1) {
        if (pfd >= 16) { if (g) moe_engine::mixer_t<2, 16>(c, dst, ith); else if (q) moe_engine::mixer_t<1, 16>(c, dst, ith); else moe_engine::mixer_t<0, 16>(c, dst, ith); }
        else           { if (g) moe_engine::mixer_t<2, 8>(c, dst, ith); else if (q) moe_engine::mixer_t<1, 8>(c, dst, ith); else moe_engine::mixer_t<0, 8>(c, dst, ith); }
        return;
    }
    for (int64_t s0 = 0; s0 < NS; s0 += 4) {   // sequences in groups of up to 4 (shallow copies of the tensors, on every thread's stack)
        const int n = (int) std::min<int64_t>(4, NS - s0);
        if (s0) moe_engine::wait_all(c, ith);   // the engine's buffers are reused
        ggml_tensor d = *dst, x = *dst->src[0], cs = *dst->src[6], ss = *dst->src[7];
        d.data  = (char *) d.data  + s0 * d.nb[2];  d.ne[2] = n;
        x.data  = (char *) x.data  + s0 * x.nb[2];  x.ne[2] = n;
        cs.data = (char *) cs.data + s0 * (ggml_nelements(dst->src[6]) / NS) * sizeof(float);
        ss.data = (char *) ss.data + s0 * (ggml_nelements(dst->src[7]) / NS) * sizeof(float);
        d.src[0] = &x; d.src[6] = &cs; d.src[7] = &ss;
        #define MSC(NT) do { if (pfd >= 16) { if (g) moe_engine::mixer_rp_t<2, 16, NT, true>(c, &d, ith); else if (q) moe_engine::mixer_rp_t<1, 16, NT, true>(c, &d, ith); else moe_engine::mixer_rp_t<0, 16, NT, true>(c, &d, ith); } \
                             else           { if (g) moe_engine::mixer_rp_t<2, 8, NT, true>(c, &d, ith); else if (q) moe_engine::mixer_rp_t<1, 8, NT, true>(c, &d, ith); else moe_engine::mixer_rp_t<0, 8, NT, true>(c, &d, ith); } } while (0)
        switch (n) { case 1: MSC(1); break; case 2: MSC(2); break; case 3: MSC(3); break; default: MSC(4); break; }
        #undef MSC
    }
}

static void mixer_rp_group(ggml_sdot_moe_ctx * c, struct ggml_tensor * dst, int ith) {
    const bool p16 = hc_pfd() >= 16, g = sdot_is_g64(dst->src[3]), q = sdot_is_q8(dst->src[3]);
    const int T = (int) dst->src[0]->ne[2];
    #define RP(NT) do { if (p16) { if (g) moe_engine::mixer_rp_t<2, 16, NT>(c, dst, ith); else if (q) moe_engine::mixer_rp_t<1, 16, NT>(c, dst, ith); else moe_engine::mixer_rp_t<0, 16, NT>(c, dst, ith); } \
                        else     { if (g) moe_engine::mixer_rp_t<2, 8, NT>(c, dst, ith); else if (q) moe_engine::mixer_rp_t<1, 8, NT>(c, dst, ith); else moe_engine::mixer_rp_t<0, 8, NT>(c, dst, ith); } } while (0)
    switch (T) { case 1: RP(1); break; case 2: RP(2); break; case 3: RP(3); break; case 4: RP(4); break; case 5: RP(5); break; case 6: RP(6); break; case 7: RP(7); break; default: RP(8); break; }
    #undef RP
}
extern "C" void ggml_sdot_mixer_rp_op_compute(struct ggml_tensor * dst, int ith, int nth) {
    ggml_sdot_moe_ctx * c = engine_ctx(nth);
    const ggml_sdot_mixer_rp_extra * ex = mixer_rp_x(dst);
    const int64_t T = dst->src[0]->ne[2], Hk = dst->op_params[GGML_INTERNAL_OP_PARAMS], Hv = dst->op_params[GGML_INTERNAL_OP_PARAMS + 1], S = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const int64_t row = (2 * Hk + Hv) * S * (ex->conv_w->ne[0] - 1 + dst->op_params[GGML_INTERNAL_OP_PARAMS + 6]), NQ = ggml_nelements(dst->src[6]) / row, L = T / NQ;
    if (T <= 8) { mixer_rp_group(c, dst, ith); return; }
    for (int64_t q0 = 0, m = 8 / L; q0 < NQ; q0 += m) {   // whole sequences, at most 8 tokens at once (shallow copies of the tensors, on every thread's stack)
        const int64_t n = std::min<int64_t>(m, NQ - q0);
        if (q0) moe_engine::wait_all(c, ith);   // the engine's buffers are reused
        ggml_tensor d = *dst, x = *dst->src[0], cs = *dst->src[6], ss = *dst->src[7], rn = *dst->src[8];
        d.data = (char *) d.data + q0 * L * d.nb[2]; d.ne[2] = n * L; x.data = (char *) x.data + q0 * L * x.nb[2]; x.ne[2] = n * L;
        cs.data = (char *) cs.data + q0 * row * sizeof(float); cs.ne[0] = row; cs.ne[1] = n; cs.ne[2] = cs.ne[3] = 1;
        ss.data = (char *) ss.data + q0 * S * S * Hv * sizeof(float); rn.data = (char *) rn.data + q0 * sizeof(int32_t);
        d.op_params[GGML_INTERNAL_OP_PARAMS + 7] += (int32_t) q0; d.src[0] = &x; d.src[6] = &cs; d.src[7] = &ss; d.src[8] = &rn;
        mixer_rp_group(c, &d, ith);
    }
}
#endif  // SDOT_AVAILABLE
