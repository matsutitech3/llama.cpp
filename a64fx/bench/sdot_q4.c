// W4A8 SVE-512 SDOT GEMV/GEMM microbenchmark for A64FX (FX700 / Fugaku).
//
// Weight tile format ("T16x32", one 256 B cache line per tile):
//   16 rows x 32 K (one q4_0 block). 4 vectors of 64 B; vector j, lane r (4 bytes) holds
//   byte i = nib(r, 4j+i) | nib(r, 16+4j+i) << 4.  lo nibbles -> K-group j, hi -> K-group j+4.
//   Nibbles are unsigned 0..15 (q4_0 stores q+8); the -8 offset is folded into the
//   accumulator init:  sum (n-8)*x = sum n*x - 8*sum x.   Scales: 16 x fp16 per tile.
// Activations: q8 per 32-block: int8 q[32], float d, int32 sum.
// Kernel: plain (non-indexed) SDOT with ld1rw-broadcast activations, NACC chains per (tile,token).
//
// Build (FX700):  clang -O3 -mcpu=a64fx -msve-vector-bits=512 -pthread sdot_q4.c -o sdot_q4 -lm
// Check         :  ./sdot_q4 --check
// Barrier cost  :  ./sdot_q4 --bar 48
// Bench         :  ./sdot_q4 M K T nthreads copies iters kern(1|4|8|88|66) barrier(flat|hier|none)
//                  CSV: M,K,T,threads,copies,kern,barrier,us_per_op_min,us_per_op_med,GBps,TOPS
#define _GNU_SOURCE
#include <arm_sve.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if !defined(__ARM_FEATURE_SVE_BITS) || __ARM_FEATURE_SVE_BITS != 512
#error "compile with -msve-vector-bits=512"
#endif

#if defined(__clang__)
#define UNR _Pragma("clang loop unroll(full)")
#else
#define UNR _Pragma("GCC unroll 16")
#endif

#ifndef PFD
#define PFD 0      // prefetch distance in 256 B tiles (0 = off)
#endif
#ifndef PFL
#define PFL 2      // 1: pldl1strm, 2: pldl2strm
#endif
#if PFL == 1
#define PF(p) __asm__ volatile("prfm pldl1strm, [%0]" :: "r"(p))
#else
#define PF(p) __asm__ volatile("prfm pldl2strm, [%0]" :: "r"(p))
#endif
typedef svuint8_t   v_u8  __attribute__((arm_sve_vector_bits(512)));
typedef svint32_t   v_s32 __attribute__((arm_sve_vector_bits(512)));
typedef svfloat32_t v_f32 __attribute__((arm_sve_vector_bits(512)));
typedef svint8_t    v_s8  __attribute__((arm_sve_vector_bits(512)));

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

// ---------------------------------------------------------------- kernel
#define DEF_KERNEL(NAME, RT, TK, NACC)                                                         \
static __attribute__((noinline)) void NAME(const uint8_t * wq, const uint16_t * ws, int rt0,   \
        const uint8_t * xr, float * y, int ldy, int nb, int t0) {                              \
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();                                     \
    const uint8_t * wp[RT]; const uint16_t * sp[RT];                                           \
    const uint8_t * xp = xr + ((size_t) (t0 / TK) * nb) * TK * 64;                             \
    v_f32 res[RT][TK];                                                                         \
    UNR for (int r = 0; r < RT; r++) {                                                         \
        wp[r] = wq + (size_t) (rt0 + r) * nb * 256; sp[r] = ws + (size_t) (rt0 + r) * nb * 16; \
        UNR for (int t = 0; t < TK; t++) res[r][t] = svdup_n_f32(0.0f);                        \
    }                                                                                          \
    for (int b = 0; b < nb; b++) {                                                             \
        v_u8 lo[RT][4], hi[RT][4]; v_f32 dw[RT];                                               \
        UNR for (int r = 0; r < RT; r++) {                                                     \
            if (PFD) { PF(wp[r] + 256 * PFD); if (!(b & 7)) PF(sp[r] + 16 * 8 * PFD); }        \
            UNR for (int j = 0; j < 4; j++) {                                                  \
                v_u8 v = svld1_u8(p8, wp[r] + 64 * j);                                         \
                lo[r][j] = svand_n_u8_x(p8, v, 0x0F);                                          \
                hi[r][j] = svlsr_n_u8_x(p8, v, 4);                                             \
            }                                                                                  \
            dw[r] = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, sp[r])));      \
            wp[r] += 256; sp[r] += 16;                                                         \
        }                                                                                      \
        UNR for (int t = 0; t < TK; t++) {                                                     \
            const uint8_t * x = xp + t * 64;                                                   \
            v_s32 acc[RT][NACC];                                                               \
            UNR for (int r = 0; r < RT; r++) {                                                 \
                acc[r][0] = svdup_n_s32(*(const int32_t *) (x + 32));                          \
                UNR for (int a = 1; a < NACC; a++) acc[r][a] = svdup_n_s32(0);                 \
            }                                                                                  \
            UNR for (int g = 0; g < 8; g++) {                                                  \
                const v_s8 xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (x + 4 * g))); \
                UNR for (int r = 0; r < RT; r++) {                                             \
                    const v_s8 w = svreinterpret_s8_u8(g < 4 ? lo[r][g & 3] : hi[r][g & 3]);   \
                    acc[r][g % NACC] = svdot_s32(acc[r][g % NACC], w, xv);                     \
                }                                                                              \
            }                                                                                  \
            const v_f32 dxv = svdup_n_f32(*(const float *) (x + 36));                          \
            UNR for (int r = 0; r < RT; r++) {                                                 \
                v_s32 s = acc[r][0];                                                           \
                UNR for (int a = 1; a < NACC; a++) s = svadd_s32_x(p32, s, acc[r][a]);         \
                const v_f32 c  = svcvt_f32_s32_x(p32, s);                                      \
                const v_f32 sc = svmul_f32_x(p32, dw[r], dxv);                                 \
                res[r][t] = svmla_f32_x(p32, res[r][t], c, sc);                                \
            }                                                                                  \
        }                                                                                      \
        xp += TK * 64;                                                                         \
    }                                                                                          \
    UNR for (int r = 0; r < RT; r++) { UNR for (int t = 0; t < TK; t++)                        \
        svst1_f32(p32, y + (size_t) (t0 + t) * ldy + (size_t) r * 16, res[r][t]); }            \
}


// g-outer variant (RT=1): weight vectors are unpacked just in time so only 4 raw weight registers stay live;
// frees ~8 vector registers for the TK*NACC accumulators and removes the register-copy traffic.
#define DEF_KERNEL_G(NAME, TK, NACC)                                                           \
static __attribute__((noinline)) void NAME(const uint8_t * wq, const uint16_t * ws, int rt0,   \
        const uint8_t * xr, float * y, int ldy, int nb, int t0) {                              \
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();                                     \
    const uint8_t * wp = wq + (size_t) rt0 * nb * 256; const uint16_t * sp = ws + (size_t) rt0 * nb * 16; \
    const uint8_t * xp = xr + ((size_t) (t0 / TK) * nb) * TK * 64;                             \
    v_f32 res[TK];                                                                             \
    UNR for (int t = 0; t < TK; t++) res[t] = svdup_n_f32(0.0f);                               \
    for (int b = 0; b < nb; b++) {                                                             \
        if (PFD) { PF(wp + 256 * PFD); if (!(b & 7)) PF(sp + 16 * 8 * PFD); }                  \
        v_u8 v[4]; UNR for (int j = 0; j < 4; j++) v[j] = svld1_u8(p8, wp + 64 * j);           \
        const v_f32 dw = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, sp)));    \
        v_s32 acc[TK][NACC];                                                                   \
        UNR for (int t = 0; t < TK; t++) {                                                     \
            acc[t][0] = svdup_n_s32(*(const int32_t *) (xp + t * 64 + 32));                    \
            UNR for (int a = 1; a < NACC; a++) acc[t][a] = svdup_n_s32(0);                     \
        }                                                                                      \
        UNR for (int g = 0; g < 8; g++) {                                                      \
            const v_s8 w = svreinterpret_s8_u8(g < 4 ? svand_n_u8_x(p8, v[g & 3], 0x0F)        \
                                                     : svlsr_n_u8_x(p8, v[g & 3], 4));         \
            UNR for (int t = 0; t < TK; t++) {                                                 \
                const v_s8 xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xp + t * 64 + 4 * g))); \
                acc[t][g % NACC] = svdot_s32(acc[t][g % NACC], w, xv);                         \
            }                                                                                  \
        }                                                                                      \
        UNR for (int t = 0; t < TK; t++) {                                                     \
            v_s32 s = acc[t][0];                                                               \
            UNR for (int a = 1; a < NACC; a++) s = svadd_s32_x(p32, s, acc[t][a]);             \
            const v_f32 dxv = svdup_n_f32(*(const float *) (xp + t * 64 + 36));                \
            res[t] = svmla_f32_x(p32, res[t], svcvt_f32_s32_x(p32, s), svmul_f32_x(p32, dw, dxv)); \
        }                                                                                      \
        wp += 256; sp += 16; xp += TK * 64;                                                    \
    }                                                                                          \
    UNR for (int t = 0; t < TK; t++) svst1_f32(p32, y + (size_t) (t0 + t) * ldy, res[t]);      \
}

// g-outer over RT row tiles: each activation broadcast (ld1rw) feeds RT SDOTs instead of one. k8g (RT=1) needs one broadcast
// per SDOT and ran at 0.67 SDOT/cycle even with L1-resident weights (kpeak: 0.172 TOPS per core, 34% of peak).
// Raw weight vector j is loaded per tile and unpacked just in time into the lo (group j) and hi (group j+4) halves.
#define DEF_KERNEL_G2(NAME, RT, TK, NACC)                                                          \
static __attribute__((noinline)) void NAME(const uint8_t * wq, const uint16_t * ws, int rt0,       \
        const uint8_t * xr, float * y, int ldy, int nb, int t0) {                                  \
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();                                         \
    const uint8_t * wp[RT]; const uint16_t * sp[RT];                                               \
    const uint8_t * xp = xr + ((size_t) (t0 / TK) * nb) * TK * 64;                                 \
    v_f32 res[RT][TK];                                                                             \
    UNR for (int r = 0; r < RT; r++) {                                                             \
        wp[r] = wq + (size_t) (rt0 + r) * nb * 256; sp[r] = ws + (size_t) (rt0 + r) * nb * 16;     \
        UNR for (int t = 0; t < TK; t++) res[r][t] = svdup_n_f32(0.0f);                            \
    }                                                                                              \
    for (int b = 0; b < nb; b++) {                                                                 \
        v_s32 acc[RT][TK][NACC];                                                                   \
        UNR for (int t = 0; t < TK; t++) {                                                         \
            const v_s32 a0 = svdup_n_s32(*(const int32_t *) (xp + t * 64 + 32));                   \
            UNR for (int r = 0; r < RT; r++) {                                                     \
                acc[r][t][0] = a0;                                                                 \
                UNR for (int a = 1; a < NACC; a++) acc[r][t][a] = svdup_n_s32(0);                  \
            }                                                                                      \
        }                                                                                          \
        UNR for (int j = 0; j < 4; j++) {                                                          \
            v_u8 raw[RT];                                                                          \
            UNR for (int r = 0; r < RT; r++) raw[r] = svld1_u8(p8, wp[r] + 64 * j);                \
            UNR for (int h = 0; h < 2; h++) {                                                      \
                const int g = j + 4 * h;                                                           \
                v_s8 w[RT];                                                                        \
                UNR for (int r = 0; r < RT; r++)                                                   \
                    w[r] = svreinterpret_s8_u8(h == 0 ? svand_n_u8_x(p8, raw[r], 0x0F) : svlsr_n_u8_x(p8, raw[r], 4)); \
                UNR for (int t = 0; t < TK; t++) {                                                 \
                    const v_s8 xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xp + t * 64 + 4 * g))); \
                    UNR for (int r = 0; r < RT; r++)                                               \
                        acc[r][t][g % NACC] = svdot_s32(acc[r][t][g % NACC], w[r], xv);            \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
        UNR for (int t = 0; t < TK; t++) {                                                         \
            const v_f32 dxv = svdup_n_f32(*(const float *) (xp + t * 64 + 36));                    \
            UNR for (int r = 0; r < RT; r++) {                                                     \
                v_s32 sum = acc[r][t][0];                                                          \
                UNR for (int a = 1; a < NACC; a++) sum = svadd_s32_x(p32, sum, acc[r][t][a]);      \
                const v_f32 dw = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, sp[r]))); \
                res[r][t] = svmla_f32_x(p32, res[r][t], svcvt_f32_s32_x(p32, sum), svmul_f32_x(p32, dw, dxv)); \
            }                                                                                      \
        }                                                                                          \
        UNR for (int r = 0; r < RT; r++) { wp[r] += 256; sp[r] += 16; }                            \
        xp += TK * 64;                                                                             \
    }                                                                                              \
    UNR for (int r = 0; r < RT; r++) { UNR for (int t = 0; t < TK; t++)                            \
        svst1_f32(p32, y + (size_t) (t0 + t) * ldy + (size_t) r * 16, res[r][t]); }                \
}

// Ablations of the g-outer kernel (timing only, results NOT correct): which part keeps one core at ~0.73 SDOT/cycle when the
// pipes sustain 1.9 (peak.c)? EPI=0: no per-block float epilogue (int accumulators summed into an int result instead);
// UNP=0: weights treated as already-unpacked int8 (8 raw loads, no and/lsr); BC=0: activations from registers (no ld1rw);
// INIT=0: accumulators start at zero (no -8*sum load).
#define DEF_ABL(NAME, RT, TK, NACC, EPI, UNP, BC, INIT)                                            \
static __attribute__((noinline)) void NAME(const uint8_t * wq, const uint16_t * ws, int rt0,       \
        const uint8_t * xr, float * y, int ldy, int nb, int t0) {                                  \
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();                                         \
    const uint8_t * wp[RT]; const uint16_t * sp[RT];                                               \
    const uint8_t * xp = xr + ((size_t) (t0 / TK) * nb) * TK * 64;                                 \
    v_f32 res[RT][TK]; v_s32 resi[RT][TK];                                                         \
    v_s8 xreg[4];                                                                                  \
    UNR for (int g = 0; g < 4; g++) xreg[g] = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xp + 4 * g))); \
    UNR for (int r = 0; r < RT; r++) {                                                             \
        wp[r] = wq + (size_t) (rt0 + r) * nb * 256; sp[r] = ws + (size_t) (rt0 + r) * nb * 16;     \
        UNR for (int t = 0; t < TK; t++) { res[r][t] = svdup_n_f32(0.0f); resi[r][t] = svdup_n_s32(0); } \
    }                                                                                              \
    for (int b = 0; b < nb; b++) {                                                                 \
        v_s32 acc[RT][TK][NACC];                                                                   \
        UNR for (int t = 0; t < TK; t++) {                                                         \
            const v_s32 a0 = INIT ? svdup_n_s32(*(const int32_t *) (xp + t * 64 + 32)) : svdup_n_s32(0); \
            UNR for (int r = 0; r < RT; r++) {                                                     \
                acc[r][t][0] = a0;                                                                 \
                UNR for (int a = 1; a < NACC; a++) acc[r][t][a] = svdup_n_s32(0);                  \
            }                                                                                      \
        }                                                                                          \
        UNR for (int j = 0; j < 4; j++) {                                                          \
            v_u8 raw[RT], raw2[RT];                                                                \
            UNR for (int r = 0; r < RT; r++) { raw[r] = svld1_u8(p8, wp[r] + 64 * j); if (!UNP) raw2[r] = svld1_u8(p8, wp[r] + 64 * j + 32); } \
            UNR for (int h = 0; h < 2; h++) {                                                      \
                const int g = j + 4 * h;                                                           \
                v_s8 w[RT];                                                                        \
                UNR for (int r = 0; r < RT; r++) {                                                 \
                    v_u8 u;                                                                        \
                    if (!UNP) u = h == 0 ? raw[r] : raw2[r];                                       \
                    else if (h == 0) u = svand_n_u8_x(p8, raw[r], 0x0F);                           \
                    else u = svlsr_n_u8_x(p8, raw[r], 4);                                          \
                    w[r] = svreinterpret_s8_u8(u);                                                 \
                }                                                                                  \
                UNR for (int t = 0; t < TK; t++) {                                                 \
                    v_s8 xv;                                                                       \
                    if (BC) xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xp + t * 64 + 4 * g))); \
                    else xv = xreg[t & 3];                                                   \
                    UNR for (int r = 0; r < RT; r++)                                               \
                        acc[r][t][g % NACC] = svdot_s32(acc[r][t][g % NACC], w[r], xv);            \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
        UNR for (int t = 0; t < TK; t++) {                                                         \
            const v_f32 dxv = svdup_n_f32(*(const float *) (xp + t * 64 + 36));                    \
            UNR for (int r = 0; r < RT; r++) {                                                     \
                v_s32 sum = acc[r][t][0];                                                          \
                UNR for (int a = 1; a < NACC; a++) sum = svadd_s32_x(p32, sum, acc[r][t][a]);      \
                if (EPI) {                                                                         \
                    const v_f32 dw = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, sp[r]))); \
                    res[r][t] = svmla_f32_x(p32, res[r][t], svcvt_f32_s32_x(p32, sum), svmul_f32_x(p32, dw, dxv)); \
                } else resi[r][t] = svadd_s32_x(p32, resi[r][t], sum);                             \
            }                                                                                      \
        }                                                                                          \
        UNR for (int r = 0; r < RT; r++) { wp[r] += 256; sp[r] += 16; }                            \
        xp += TK * 64;                                                                             \
    }                                                                                              \
    UNR for (int r = 0; r < RT; r++) { UNR for (int t = 0; t < TK; t++)                            \
        { v_f32 o; if (EPI) o = res[r][t]; else o = svreinterpret_f32_s32(resi[r][t]);             \
          svst1_f32(p32, y + (size_t) (t0 + t) * ldy + (size_t) r * 16, o); } } \
}
DEF_ABL(a_full,  2, 4, 2, 1, 1, 1, 1)
DEF_ABL(a_noepi, 2, 4, 2, 0, 1, 1, 1)
DEF_ABL(a_nounp, 2, 4, 2, 1, 0, 1, 1)
DEF_ABL(a_nobc,  2, 4, 2, 1, 1, 0, 1)
DEF_ABL(a_noini, 2, 4, 2, 1, 1, 1, 0)
DEF_ABL(a_sdot,  2, 4, 2, 0, 0, 0, 0)
DEF_ABL(a_full1, 1, 4, 2, 1, 1, 1, 1)

// RT x TK int32 accumulators (NACC = 1) with the float results in L1 (a stack buffer), not registers: 24 independent SDOT chains
// fit in 32 vector registers, so an accumulator's next SDOT comes 24 SDOTs later (12.6 cycles at 1.9/cycle, SDOT latency 8.3).
// The 2x4x2 kernels reuse an accumulator every ~16 SDOTs, right at the latency: skeleton-only ran at 1.12 SDOT/cycle (kabl).
// Weights: raw vector loaded per (tile, g) and unpacked in place (lo for g < 4, hi for g >= 4: the raw vector is re-loaded).
#define DEF_KERNEL_M(NAME, RT, TK)                                                                 \
static __attribute__((noinline)) void NAME(const uint8_t * wq, const uint16_t * ws, int rt0,       \
        const uint8_t * xr, float * y, int ldy, int nb, int t0) {                                  \
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();                                         \
    const uint8_t * wp[RT]; const uint16_t * sp[RT];                                               \
    const uint8_t * xp = xr + ((size_t) (t0 / TK) * nb) * TK * 64;                                 \
    float resm[RT * TK * 16] __attribute__((aligned(256)));                                        \
    UNR for (int i = 0; i < RT * TK; i++) svst1_f32(p32, resm + 16 * i, svdup_n_f32(0.0f));        \
    UNR for (int r = 0; r < RT; r++) { wp[r] = wq + (size_t) (rt0 + r) * nb * 256; sp[r] = ws + (size_t) (rt0 + r) * nb * 16; } \
    for (int b = 0; b < nb; b++) {                                                                 \
        v_s32 acc[RT][TK];                                                                         \
        UNR for (int t = 0; t < TK; t++) {                                                         \
            const v_s32 a0 = svdup_n_s32(*(const int32_t *) (xp + t * 64 + 32));                   \
            UNR for (int r = 0; r < RT; r++) acc[r][t] = a0;                                       \
        }                                                                                          \
        UNR for (int g = 0; g < 8; g++) {                                                          \
            v_s8 w[RT];                                                                            \
            UNR for (int r = 0; r < RT; r++) {                                                     \
                const v_u8 raw = svld1_u8(p8, wp[r] + 64 * (g & 3));                               \
                v_u8 u; if (g < 4) u = svand_n_u8_x(p8, raw, 0x0F); else u = svlsr_n_u8_x(p8, raw, 4); \
                w[r] = svreinterpret_s8_u8(u);                                                     \
            }                                                                                      \
            UNR for (int t = 0; t < TK; t++) {                                                     \
                const v_s8 xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xp + t * 64 + 4 * g))); \
                UNR for (int r = 0; r < RT; r++) acc[r][t] = svdot_s32(acc[r][t], w[r], xv);       \
            }                                                                                      \
        }                                                                                          \
        UNR for (int r = 0; r < RT; r++) {                                                         \
            const v_f32 dw = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, sp[r])));  \
            UNR for (int t = 0; t < TK; t++) {                                                     \
                const v_f32 dxv = svdup_n_f32(*(const float *) (xp + t * 64 + 36));                \
                float * rp = resm + 16 * (r * TK + t);                                             \
                svst1_f32(p32, rp, svmla_f32_x(p32, svld1_f32(p32, rp), svcvt_f32_s32_x(p32, acc[r][t]), svmul_f32_x(p32, dw, dxv))); \
            }                                                                                      \
        }                                                                                          \
        UNR for (int r = 0; r < RT; r++) { wp[r] += 256; sp[r] += 16; }                            \
        xp += TK * 64;                                                                             \
    }                                                                                              \
    UNR for (int r = 0; r < RT; r++) { UNR for (int t = 0; t < TK; t++)                            \
        svst1_f32(p32, y + (size_t) (t0 + t) * ldy + (size_t) r * 16, svld1_f32(p32, resm + 16 * (r * TK + t))); } \
}
DEF_KERNEL_M(m38, 3, 8)
DEF_KERNEL_M(m18, 1, 8)
DEF_KERNEL_M(m28, 2, 8)
DEF_KERNEL_M(m46, 4, 6)
DEF_KERNEL_M(m16, 1, 6)

// Hand-scheduled 3-tile x 8-token kernel: the per-block body is generated inline asm (gen_k38.py -> k38_asm.h, 24 accumulators,
// next group's weights in a second register set, float results in L1). The C loop only advances the pointers.
#include "k38_asm.h"
#define DEF_K38(NAME, BODY)                                                                        \
static __attribute__((noinline)) void NAME(const uint8_t * wq, const uint16_t * ws, int rt0,       \
        const uint8_t * xr, float * y, int ldy, int nb, int t0) {                                  \
    const uint8_t * w0 = wq + (size_t) rt0 * nb * 256, * w1 = w0 + (size_t) nb * 256, * w2 = w1 + (size_t) nb * 256; \
    const uint16_t * s0 = ws + (size_t) rt0 * nb * 16, * s1 = s0 + (size_t) nb * 16, * s2 = s1 + (size_t) nb * 16; \
    const uint8_t * xp = xr + ((size_t) (t0 / 8) * nb) * 8 * 64;                                   \
    float resm[24 * 16] __attribute__((aligned(256)));                                             \
    memset(resm, 0, sizeof resm);                                                                  \
    for (int b = 0; b < nb; b++) {                                                                 \
        __asm__ volatile(BODY                                                                      \
            :                                                                                      \
            : [w0] "r"(w0), [w1] "r"(w1), [w2] "r"(w2), [s0] "r"(s0), [s1] "r"(s1), [s2] "r"(s2), [xp] "r"(xp), [res] "r"(resm) \
            : "x9", "x10", "x11", "p0", "p1", "memory",                                            \
              "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8", "z9", "z10", "z11", "z12", "z13", "z14", "z15", \
              "z16", "z17", "z18", "z19", "z20", "z21", "z22", "z23", "z24", "z25", "z26", "z27", "z28", "z29", "z30", "z31"); \
        w0 += 256; w1 += 256; w2 += 256; s0 += 16; s1 += 16; s2 += 16; xp += 8 * 64;               \
    }                                                                                              \
    for (int r = 0; r < 3; r++) for (int t = 0; t < 8; t++)                                        \
        memcpy(y + (size_t) (t0 + t) * ldy + (size_t) r * 16, resm + 16 * (8 * r + t), 64);       \
}
DEF_K38(k38a, K38_BLOCK_ASM)
DEF_K38(k38_nores, K38_NORES_ASM)
DEF_K38(k38_noinit, K38_NOINIT_ASM)
DEF_K38(k38_nounp, K38_NOUNP_ASM)
DEF_K38(k38_nobc, K38_NOBC_ASM)
DEF_K38(k38_skel, K38_SKEL_ASM)
DEF_K38(k38_noepi, K38_NOEPI_ASM)
DEF_K38(k38_sdot, K38_SDOT_ASM)


DEF_KERNEL(k1_rt4, 4, 1, 4)
DEF_KERNEL(k1_rt1, 1, 1, 4)
DEF_KERNEL(k4_rt2, 2, 4, 2)
DEF_KERNEL(k4_rt1, 1, 4, 2)
DEF_KERNEL(k8_rt1, 1, 8, 2)
DEF_KERNEL_G(k8g, 8, 2)
DEF_KERNEL_G(k6g, 6, 3)
DEF_KERNEL_G2(g241, 2, 4, 1)
DEF_KERNEL_G2(g242, 2, 4, 2)
DEF_KERNEL_G2(g141, 1, 4, 2)
DEF_KERNEL_G2(g421, 4, 2, 1)
DEF_KERNEL_G2(g222, 2, 2, 2)
DEF_KERNEL_G2(g122, 1, 2, 2)
DEF_KERNEL_G2(g181, 1, 8, 2)


// Prefill kernel: RT tiles x TK tokens, plain SDOT only (no lane-indexed SDOT, which is half rate on A64FX).
// One int32 accumulator per (tile, token): RT*TK independent chains cover the 9-cycle SDOT latency.
// Weights are unpacked per 4-K group just in time, so only RT weight registers are live.
// Output is accumulated in y (caller zeroes y); this lets the caller split K into L1-sized chunks [b0, b1).
#define DEF_PF(NAME, RT, TK)                                                                   \
static __attribute__((noinline)) void NAME(const uint8_t * __restrict wq, const uint16_t * __restrict ws, \
        int rt0, const uint8_t * __restrict xr, float * __restrict y, int ldy, int nb, int t0, int b0, int b1) { \
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();                                     \
    const uint8_t * wp[RT]; const uint16_t * sp[RT];                                           \
    UNR for (int r = 0; r < RT; r++) {                                                         \
        wp[r] = wq + ((size_t) (rt0 + r) * nb + b0) * 256; sp[r] = ws + ((size_t) (rt0 + r) * nb + b0) * 16; \
    }                                                                                          \
    const uint8_t * xp = xr + ((size_t) (t0 / TK) * nb + b0) * TK * 64;                        \
    /* partial sums in a private contiguous buffer: y rows are ldy apart, and with ldy*4 a multiple of 16 KiB all TK rows  \
       of y fall into one 4-way L1 set and thrash on every block */                            \
    _Alignas(256) float rb[RT * TK * 16];                                                      \
    UNR for (int i = 0; i < RT * TK; i++) svst1_f32(p32, rb + 16 * i, svdup_n_f32(0.0f));      \
    for (int b = b0; b < b1; b++) {                                                            \
        if (PFD) { UNR for (int r = 0; r < RT; r++) PF(wp[r] + 256 * PFD); }                   \
        v_s32 acc[RT][TK];                                                                     \
        /* one broadcast load per accumulator from distinct copies of the offset: loads, not vector MOVs */ \
        UNR for (int t = 0; t < TK; t++) { UNR for (int r = 0; r < RT; r++)                    \
            acc[r][t] = svdup_n_s32(*(const int32_t *) (xp + t * 64 + 32 + 8 * (r & 3))); }    \
        UNR for (int g = 0; g < 8; g++) {                                                      \
            v_s8 w[RT];                                                                        \
            UNR for (int r = 0; r < RT; r++) {                                                 \
                const v_u8 v = svld1_u8(p8, wp[r] + 64 * (g & 3));                             \
                w[r] = svreinterpret_s8_u8(g < 4 ? svand_n_u8_x(p8, v, 0x0F) : svlsr_n_u8_x(p8, v, 4)); \
            }                                                                                  \
            const int ko = g < 4 ? 4 * g : 16 + 4 * (g - 4);                                   \
            UNR for (int t = 0; t < TK; t++) {                                                 \
                const v_s8 xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xp + t * 64 + ko))); \
                UNR for (int r = 0; r < RT; r++) acc[r][t] = svdot_s32(acc[r][t], w[r], xv);   \
            }                                                                                  \
        }                                                                                      \
        v_f32 dw[RT];                                                                          \
        UNR for (int r = 0; r < RT; r++) {                                                     \
            dw[r] = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, sp[r])));      \
            wp[r] += 256; sp[r] += 16;                                                         \
        }                                                                                      \
        UNR for (int t = 0; t < TK; t++) {                                                     \
            const v_f32 dxv = svdup_n_f32(*(const float *) (xp + t * 64 + 36));                \
            UNR for (int r = 0; r < RT; r++) {                                                 \
                float * q = rb + 16 * (t * RT + r);                                            \
                const v_f32 c = svcvt_f32_s32_x(p32, acc[r][t]);                               \
                svst1_f32(p32, q, svmla_f32_x(p32, svld1_f32(p32, q), c, svmul_f32_x(p32, dw[r], dxv))); \
            }                                                                                  \
        }                                                                                      \
        xp += TK * 64;                                                                         \
    }                                                                                          \
    UNR for (int t = 0; t < TK; t++) { UNR for (int r = 0; r < RT; r++) {                      \
        float * yp = y + (size_t) (t0 + t) * ldy + 16 * r;                                     \
        svst1_f32(p32, yp, svadd_f32_x(p32, svld1_f32(p32, yp), svld1_f32(p32, rb + 16 * (t * RT + r)))); } } \
}

DEF_PF(pf3x8, 3, 8)
DEF_PF(pf1x8, 1, 8)
DEF_PF(pf2x12, 2, 12)
DEF_PF(pf1x12, 1, 12)
DEF_PF(pf1x16, 1, 16)
DEF_PF(pf2x8, 2, 8)
DEF_PF(pf4x6, 4, 6)
DEF_PF(pf1x6, 1, 6)

typedef void (*pfn)(const uint8_t *, const uint16_t *, int, const uint8_t *, float *, int, int, int, int, int);

// K chunk in 32-blocks (PF_KC, default 0 = whole K; chunking measured no gain on FX700).
static int pf_kc(void) {
    static int kc = -1;
    if (kc < 0) { const char * e = getenv("PF_KC"); kc = e ? atoi(e) : 0; if (kc <= 0) kc = 1 << 30; }
    return kc;
}

static int is_pf(int kern) { return kern == 308 || kern == 212 || kern == 116 || kern == 208 || kern == 406; }

static void run_slice_pf(int kern, const uint8_t * wq, const uint16_t * ws, int n_tiles,
                         const uint8_t * xr, float * y, int ldy, int nb, int T) {
    pfn big, one; int rt_big, tk;
    switch (kern) {
        case 308: big = pf3x8;  rt_big = 3; one = pf1x8;  tk = 8;  break;
        case 212: big = pf2x12; rt_big = 2; one = pf1x12; tk = 12; break;
        case 208: big = pf2x8;  rt_big = 2; one = pf1x8;  tk = 8;  break;
        case 406: big = pf4x6;  rt_big = 4; one = pf1x6;  tk = 6;  break;
        default:  big = pf1x16; rt_big = 1; one = pf1x16; tk = 16; break;
    }
    const int kc = pf_kc();
    for (int b0 = 0; b0 < nb; b0 += kc) {
        const int b1 = b0 + kc < nb ? b0 + kc : nb;
        int rt = 0;
        for (; rt + rt_big <= n_tiles; rt += rt_big)
            for (int t0 = 0; t0 < T; t0 += tk) big(wq, ws, rt, xr, y + (size_t) rt * 16, ldy, nb, t0, b0, b1);
        for (; rt < n_tiles; rt++)
            for (int t0 = 0; t0 < T; t0 += tk) one(wq, ws, rt, xr, y + (size_t) rt * 16, ldy, nb, t0, b0, b1);
    }
}

typedef void (*kfn)(const uint8_t *, const uint16_t *, int, const uint8_t *, float *, int, int, int);

// Process n row-tiles of a slice (wq/ws point at the slice start, y at the slice's first row) for T tokens.
static void run_slice(int kern, const uint8_t * wq, const uint16_t * ws, int n_tiles,
                      const uint8_t * xr, float * y, int ldy, int nb, int T) {
    if (is_pf(kern)) { run_slice_pf(kern, wq, ws, n_tiles, xr, y, ldy, nb, T); return; }
    kfn big, one; int rt_big, tk;
    switch (kern) {
        case 1:  big = k1_rt4; rt_big = 4; one = k1_rt1; tk = 1; break;
        case 4:  big = k4_rt2; rt_big = 2; one = k4_rt1; tk = 4; break;
        case 88: big = k8g;    rt_big = 1; one = k8g;    tk = 8; break;
        case 66: big = k6g;    rt_big = 1; one = k6g;    tk = 6; break;
        case 241: big = g241;  rt_big = 2; one = g141;   tk = 4; break;
        case 242: big = g242;  rt_big = 2; one = g141;   tk = 4; break;
        case 421: big = g421;  rt_big = 4; one = g122;   tk = 2; break;
        case 222: big = g222;  rt_big = 2; one = g122;   tk = 2; break;
        case 181: big = g181;  rt_big = 1; one = g181;   tk = 8; break;
        case 3800: big = m38;  rt_big = 3; one = m18;    tk = 8; break;
        case 3801: big = k38a; rt_big = 3; one = m18;    tk = 8; break;
        case 3802: big = k38_nores;  rt_big = 3; one = m18; tk = 8; break;
        case 3803: big = k38_noinit; rt_big = 3; one = m18; tk = 8; break;
        case 3804: big = k38_nounp;  rt_big = 3; one = m18; tk = 8; break;
        case 3805: big = k38_nobc;   rt_big = 3; one = m18; tk = 8; break;
        case 3806: big = k38_skel;   rt_big = 3; one = m18; tk = 8; break;
        case 3807: big = k38_noepi;  rt_big = 3; one = m18; tk = 8; break;
        case 3808: big = k38_sdot;   rt_big = 3; one = m18; tk = 8; break;
        case 2800: big = m28;  rt_big = 2; one = m18;    tk = 8; break;
        case 4600: big = m46;  rt_big = 4; one = m16;    tk = 6; break;
        case 900: big = a_full;  rt_big = 2; one = a_full1; tk = 4; break;
        case 901: big = a_noepi; rt_big = 2; one = a_full1; tk = 4; break;
        case 902: big = a_nounp; rt_big = 2; one = a_full1; tk = 4; break;
        case 903: big = a_nobc;  rt_big = 2; one = a_full1; tk = 4; break;
        case 904: big = a_noini; rt_big = 2; one = a_full1; tk = 4; break;
        case 905: big = a_sdot;  rt_big = 2; one = a_full1; tk = 4; break;
        default: big = k8_rt1; rt_big = 1; one = k8_rt1; tk = 8; break;
    }
    int rt = 0;
    for (; rt + rt_big <= n_tiles; rt += rt_big)
        for (int t0 = 0; t0 < T; t0 += tk) big(wq, ws, rt, xr, y + (size_t) rt * 16, ldy, nb, t0);
    for (; rt < n_tiles; rt++)
        for (int t0 = 0; t0 < T; t0 += tk) one(wq, ws, rt, xr, y + (size_t) rt * 16, ldy, nb, t0);
}

// ---------------------------------------------------------------- packing / reference
static uint16_t f2h(float f) { __fp16 h = (__fp16) f; uint16_t b; memcpy(&b, &h, 2); return b; }
static float    h2f(uint16_t b) { __fp16 h; memcpy(&h, &b, 2); return (float) h; }

static uint64_t rng_state = 88172645463325252ull;
static uint64_t xs64(uint64_t * s) { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; return *s; }

// nib[M][K] (0..15), dw[M][nb] (fp16 bits) -> tiles
static void pack(const uint8_t * nib, const uint16_t * dw, int M, int K, uint8_t * wq, uint16_t * ws) {
    const int nb = K / 32;
    for (int rt = 0; rt < M / 16; rt++) for (int b = 0; b < nb; b++) {
        uint8_t * w = wq + ((size_t) rt * nb + b) * 256;
        for (int j = 0; j < 4; j++) for (int r = 0; r < 16; r++) for (int i = 0; i < 4; i++) {
            const uint8_t * row = nib + (size_t) (rt * 16 + r) * K + b * 32;
            w[64 * j + r * 4 + i] = row[4 * j + i] | (row[16 + 4 * j + i] << 4);
        }
        for (int r = 0; r < 16; r++) ws[((size_t) rt * nb + b) * 16 + r] = dw[(size_t) (rt * 16 + r) * nb + b];
    }
}

// activation records: 64 B per (token, 32-block): q[32], int32 off = -8*sum(q) at +32/+40/+48/+56, float d at +36.
// Layout [token-block of TK][block][token in TK] so a kernel walks one pointer with +TK*64 per block.
static uint8_t * make_xr(const int8_t * q, const float * d, int T, int K, int TK) {
    const int nb = K / 32;
    uint8_t * xr = aligned_alloc(256, (((size_t) T * nb * 64) + 255) & ~(size_t) 255);
    memset(xr, 0, (size_t) T * nb * 64);
    for (int t = 0; t < T; t++) for (int b = 0; b < nb; b++) {
        uint8_t * r = xr + (((size_t) (t / TK) * nb + b) * TK + (t % TK)) * 64; int32_t a = 0;
        for (int k = 0; k < 32; k++) { r[k] = (uint8_t) q[(size_t) t * K + b * 32 + k]; a += q[(size_t) t * K + b * 32 + k]; }
        const int32_t off = -8 * a; for (int c = 0; c < 4; c++) memcpy(r + 32 + 8 * c, &off, 4); memcpy(r + 36, &d[(size_t) t * nb + b], 4);
    }
    return xr;
}

static int tk_of(int kern) { return (kern >= 3800 && kern <= 3808) || kern == 2800 ? 8 : kern == 4600 ? 6 : (kern >= 900 && kern <= 905) || kern == 241 || kern == 242 ? 4 : kern == 421 || kern == 222 ? 2 : kern == 181 ? 8 : kern == 88 ? 8 : kern == 66 ? 6 : kern == 308 || kern == 208 ? 8 : kern == 212 ? 12 : kern == 116 ? 16 : kern == 406 ? 6 : kern; }

static int check(void) {
    int bad = 0;
    const int Ms[] = {64, 112};
    for (int mi = 0; mi < 2; mi++) {
        const int M = Ms[mi];
        for (int ki = 0; ki < 19; ki++) {
            const int kern = (int[]){1, 4, 8, 88, 66, 308, 212, 116, 208, 406, 241, 242, 421, 222, 181, 3800, 2800, 4600, 3801}[ki];
            const int K = is_pf(kern) ? 1024 : 256, nb = K / 32;
            const int T = kern == 1 ? 3 : kern == 66 || kern == 4600 ? 12 : is_pf(kern) ? 2 * tk_of(kern) : 16;
            uint8_t * nib = malloc((size_t) M * K); uint16_t * dw = malloc((size_t) M * nb * 2);
            for (size_t i = 0; i < (size_t) M * K; i++) nib[i] = xs64(&rng_state) & 15;
            for (size_t i = 0; i < (size_t) M * nb; i++) dw[i] = f2h(0.001f + (xs64(&rng_state) % 1000) * 1e-5f);
            int8_t * xq = aligned_alloc(64, (size_t) T * K); float * xd = malloc((size_t) T * nb * 4);
            for (size_t i = 0; i < (size_t) T * K; i++) xq[i] = (int8_t) ((int) (xs64(&rng_state) % 255) - 127);
            for (size_t i = 0; i < (size_t) T * nb; i++) xd[i] = 0.01f + (xs64(&rng_state) % 100) * 1e-4f;
            uint8_t * xr = make_xr(xq, xd, T, K, tk_of(kern));
            uint8_t * wq = aligned_alloc(256, (size_t) M * K / 2); uint16_t * ws = aligned_alloc(64, (size_t) M / 16 * nb * 32);
            pack(nib, dw, M, K, wq, ws);
            float * y = calloc((size_t) T * M, 4);
            run_slice(kern, wq, ws, M / 16, xr, y, M, nb, T);
            double maxerr = 0, maxabs = 0, ss = 0;
            for (int t = 0; t < T; t++) for (int r = 0; r < M; r++) {
                double ref = 0;
                for (int b = 0; b < nb; b++) {
                    long a = 0; for (int k = 0; k < 32; k++) a += (long) (nib[(size_t) r * K + b * 32 + k] - 8) * xq[(size_t) t * K + b * 32 + k];
                    ref += (double) h2f(dw[(size_t) r * nb + b]) * xd[(size_t) t * nb + b] * a;
                }
                const double e = fabs(ref - y[(size_t) t * M + r]) / (fabs(ref) + 1e-3);
                if (e > maxerr) maxerr = e;
                if (fabs(ref - y[(size_t) t * M + r]) > maxabs) maxabs = fabs(ref - y[(size_t) t * M + r]);
                ss += ref * ref;
            }
            // pass on max error relative to the output RMS: per-element relative error blows up near zero outputs
            const double nerr = maxabs / sqrt(ss / ((double) T * M));
            printf("check M=%d K=%d kern=%d T=%d max_rel_err=%.2e max_err/rms=%.2e %s\n", M, K, kern, T, maxerr, nerr, nerr < 1e-5 ? "OK" : "FAIL");
            bad += nerr >= 1e-5;
            free(nib); free(dw); free(xq); free(xd); free(xr); free(wq); free(ws); free(y);
        }
    }
    return bad;
}

// ---------------------------------------------------------------- barriers
typedef struct { _Alignas(256) atomic_int c; } pad_t;
typedef struct {
    int n, ngroup, gsize, hier;
    pad_t grp[8]; pad_t top; _Alignas(256) atomic_int sense;
} bar_t;

static inline void cpu_relax(void) { __asm__ volatile("yield" ::: "memory"); }

static void bar_wait(bar_t * b, int tid, int * ls) {
    *ls = !*ls;
    if (!b->hier) {
        if (atomic_fetch_add(&b->top.c, 1) == b->n - 1) { atomic_store(&b->top.c, 0); atomic_store(&b->sense, *ls); }
        else while (atomic_load_explicit(&b->sense, memory_order_acquire) != *ls) cpu_relax();
        return;
    }
    const int g = tid / b->gsize;
    if (atomic_fetch_add(&b->grp[g].c, 1) == b->gsize - 1) {
        atomic_store(&b->grp[g].c, 0);
        if (atomic_fetch_add(&b->top.c, 1) == b->ngroup - 1) { atomic_store(&b->top.c, 0); atomic_store(&b->sense, *ls); }
    }
    while (atomic_load_explicit(&b->sense, memory_order_acquire) != *ls) cpu_relax();
}

// ---------------------------------------------------------------- bench driver
typedef struct {
    int tid, nt, M, K, T, copies, iters, kern, mode; // mode 0 none, 1 flat, 2 hier, 3 barrier-only
    bar_t * bar; const uint8_t * xr; float * y;
    double t_min, t_med;
} arg_t;

static int cmpd(const void * a, const void * b) { double x = *(const double *) a, y = *(const double *) b; return (x > y) - (x < y); }

static void * worker(void * p) {
    arg_t * a = p;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(a->tid, &cs); sched_setaffinity(0, sizeof cs, &cs);
    const int nb = a->K / 32, nrt = a->M / 16;
    const int t0 = (int) ((long) nrt * a->tid / a->nt), t1 = (int) ((long) nrt * (a->tid + 1) / a->nt), n = t1 - t0;
    uint8_t ** wq = calloc(a->copies, sizeof(void *)); uint16_t ** ws = calloc(a->copies, sizeof(void *));
    uint64_t seed = 0x9E3779B97F4A7C15ull * (a->tid + 1);
    for (int c = 0; c < a->copies && n > 0; c++) {            // first touch by the owner thread -> CMG-local pages
        const size_t wb = ((size_t) n * nb * 256 + 255) & ~(size_t) 255, sb = ((size_t) n * nb * 32 + 255) & ~(size_t) 255;
        wq[c] = aligned_alloc(256, wb); ws[c] = aligned_alloc(256, sb);
        for (size_t i = 0; i < wb / 8; i++) ((uint64_t *) wq[c])[i] = xs64(&seed);
        for (size_t i = 0; i < (size_t) n * nb * 16; i++) ws[c][i] = f2h(0.001f + (xs64(&seed) % 1000) * 1e-5f);
    }
    int ls = 0; double reps[9];
    for (int rep = -1; rep < 9; rep++) {                          // rep -1 = warmup
        bar_wait(a->bar, a->tid, &ls);
        const double ta = now();
        for (int it = 0; it < a->iters; it++) {
            if (a->mode != 3 && n > 0) run_slice(a->kern, wq[it % a->copies], ws[it % a->copies], n, a->xr,
                                                   a->y + (size_t) t0 * 16, a->M, nb, a->T);
            if (a->mode != 0) bar_wait(a->bar, a->tid, &ls);
        }
        const double tb = now();
        if (rep >= 0) reps[rep] = (tb - ta) / a->iters * 1e6;
        bar_wait(a->bar, a->tid, &ls);
    }
    qsort(reps, 9, sizeof(double), cmpd); a->t_min = reps[0]; a->t_med = reps[4];
    return NULL;
}

int main(int argc, char ** argv) {
    if (argc > 1 && !strcmp(argv[1], "--check")) return check() ? 1 : 0;
    int M = 4096, K = 2048, T = 1, nt = 48, copies = 16, iters = 200, kern = 1, mode = 1;
    int barmode = 0;
    if (argc > 1 && !strcmp(argv[1], "--bar")) { nt = argc > 2 ? atoi(argv[2]) : 48; barmode = 1; }
    else {
        if (argc > 1) M = atoi(argv[1]); if (argc > 2) K = atoi(argv[2]); if (argc > 3) T = atoi(argv[3]);
        if (argc > 4) nt = atoi(argv[4]); if (argc > 5) copies = atoi(argv[5]); if (argc > 6) iters = atoi(argv[6]);
        if (argc > 7) kern = atoi(argv[7]);
        if (argc > 8) mode = !strcmp(argv[8], "none") ? 0 : !strcmp(argv[8], "hier") ? 2 : 1;
    }
    if (M % 16 || K % 32 || T % tk_of(kern)) { fprintf(stderr, "M%%16, K%%32, T%%kern must be 0\n"); return 1; }
    const int nb = K / 32;
    int8_t * xq = aligned_alloc(256, ((size_t) T * K + 255) & ~(size_t) 255); float * xd = aligned_alloc(256, ((size_t) T * nb * 4 + 255) & ~(size_t) 255);
    float * y = aligned_alloc(256, ((size_t) T * M * 4 + 255) & ~(size_t) 255);
    for (size_t i = 0; i < (size_t) T * K; i++) xq[i] = (int8_t) ((int) (xs64(&rng_state) % 255) - 127);
    for (size_t i = 0; i < (size_t) T * nb; i++) xd[i] = 0.01f;
    const uint8_t * xr = make_xr(xq, xd, T, K, tk_of(kern));
    static bar_t bar; // zero-init
    bar.n = nt; bar.gsize = nt >= 4 ? nt / 4 : nt; bar.ngroup = nt / bar.gsize;
    int bm = barmode ? 1 : mode;
    bar.hier = (bm == 2); if (barmode) bar.hier = 0;
    pthread_t th[64]; arg_t args[64];
    for (int pass = 0; pass < (barmode ? 2 : 1); pass++) {
        if (barmode) { bar.hier = pass; memset(&bar.top, 0, sizeof bar.top); memset(bar.grp, 0, sizeof bar.grp); atomic_store(&bar.sense, 0); }
        for (int i = 0; i < nt; i++) {
            args[i] = (arg_t){ .tid = i, .nt = nt, .M = M, .K = K, .T = T, .copies = copies, .iters = barmode ? 2000 : iters,
                               .kern = kern, .mode = barmode ? 3 : mode, .bar = &bar, .xr = xr, .y = y };
            pthread_create(&th[i], NULL, worker, &args[i]);
        }
        for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
        if (barmode) printf("barrier,%s,threads=%d,us_min=%.3f,us_med=%.3f\n", pass ? "hier" : "flat", nt, args[0].t_min, args[0].t_med);
    }
    if (!barmode) {
        const double t = args[0].t_min, tm = args[0].t_med;
        const double bytes = (double) M * K * 0.5625, ops = 2.0 * M * K * T;
        printf("M,K,T,threads,copies,kern,barrier,us_min,us_med,GBps,TOPS\n%d,%d,%d,%d,%d,%d,%s,%.2f,%.2f,%.1f,%.3f\n",
               M, K, T, nt, copies, kern, mode == 0 ? "none" : mode == 2 ? "hier" : "flat", t, tm, bytes / (t * 1e-6) / 1e9, ops / (t * 1e-6) / 1e12);
    }
    return 0;
}
