// W4A8 SDOT microbenchmark for Q4_K-style weights on A64FX (SVE-512): 256-value super-blocks with 8 sub-blocks of 32, each
// sub-block with a 6-bit integer scale and a 6-bit integer min, and per-super-block fp16 d and dmin (ggml block_q4_K semantics:
// w = d*sc*q - dmin*m, q in 0..15). Activations Q8_K-style: int8 q[256], one float d per super-block, int32 sums per 32.
//
// Tile (16 rows x one super-block), 2560 B:
//   +0     8 sub-tiles of 256 B, same nibble layout as the q4_0 tiles of sdot_q4.c (vector j: K-group j lo, j+4 hi)
//   +2048  sc[8][16]  uint8      +2176  m[8][16]  uint8      +2304  d[16] fp16     +2336  dmin[16] fp16   (pad to 2560)
// Activation record per (token, super-block), 320 B: q[256] | float d (+256) | int32 sum[8] (+260)
// Layout [token-group of TK][super-block][token in TK], so a kernel walks one pointer with +TK*320 per super-block.
//
// Per (tile, token, sub-block): 8 SDOT into a fresh int32 accumulator, then accS += acc*sc and accM += m*sum (integer MLA);
// per super-block: res += float(accS)*(d*dx) - float(accM)*(dmin*dx).
//
// Build: clang -O3 -mcpu=a64fx -msve-vector-bits=512 -pthread sdot_q4k.c -o sdot_q4k -lm
// Check: ./sdot_q4k --check          Bench: ./sdot_q4k M K T nthreads copies iters kern   (kern 4 = TK 4, 6 = TK 6)
//                                    CSV: M,K,T,threads,copies,kern,us_per_op_min,us_per_op_med,TOPS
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
typedef svuint8_t   v_u8  __attribute__((arm_sve_vector_bits(512)));
typedef svint32_t   v_s32 __attribute__((arm_sve_vector_bits(512)));
typedef svfloat32_t v_f32 __attribute__((arm_sve_vector_bits(512)));
typedef svint8_t    v_s8  __attribute__((arm_sve_vector_bits(512)));

#define TILE_B 2560
#define REC_B  320

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

// one 16-row tile, TK tokens, all super-blocks; y[(t0 + t) * ldy + r]
#define DEF_Q4K(NAME, TK)                                                                          \
static __attribute__((noinline)) void NAME(const uint8_t * wt, const uint8_t * xr, float * y, int ldy, int nsb, int t0) { \
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();                                         \
    const uint8_t * xp = xr + (size_t) (t0 / TK) * nsb * TK * REC_B;                               \
    v_f32 res[TK];                                                                                 \
    UNR for (int t = 0; t < TK; t++) res[t] = svdup_n_f32(0.0f);                                   \
    for (int sb = 0; sb < nsb; sb++) {                                                             \
        v_s32 accS[TK], accM[TK];                                                                  \
        UNR for (int t = 0; t < TK; t++) { accS[t] = svdup_n_s32(0); accM[t] = svdup_n_s32(0); }   \
        for (int sub = 0; sub < 8; sub++) {                                                        \
            const uint8_t * wq = wt + sub * 256;                                                   \
            v_u8 raw[4]; UNR for (int j = 0; j < 4; j++) raw[j] = svld1_u8(p8, wq + 64 * j);       \
            v_s32 acc[TK][2];                                                                      \
            UNR for (int t = 0; t < TK; t++) { acc[t][0] = svdup_n_s32(0); acc[t][1] = svdup_n_s32(0); } \
            UNR for (int g = 0; g < 8; g++) {                                                      \
                v_u8 u; if (g < 4) u = svand_n_u8_x(p8, raw[g & 3], 0x0F); else u = svlsr_n_u8_x(p8, raw[g & 3], 4); \
                const v_s8 w = svreinterpret_s8_u8(u);                                             \
                UNR for (int t = 0; t < TK; t++) {                                                 \
                    const v_s8 xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xp + t * REC_B + sub * 32 + 4 * g))); \
                    acc[t][g & 1] = svdot_s32(acc[t][g & 1], w, xv);                               \
                }                                                                                  \
            }                                                                                      \
            const v_s32 scv = svreinterpret_s32_u32(svld1ub_u32(p32, wt + 2048 + sub * 16));       \
            const v_s32 mv  = svreinterpret_s32_u32(svld1ub_u32(p32, wt + 2176 + sub * 16));       \
            UNR for (int t = 0; t < TK; t++) {                                                     \
                accS[t] = svmla_s32_x(p32, accS[t], svadd_s32_x(p32, acc[t][0], acc[t][1]), scv);  \
                accM[t] = svmla_s32_x(p32, accM[t], mv, svdup_n_s32(*(const int32_t *) (xp + t * REC_B + 260 + 4 * sub))); \
            }                                                                                      \
        }                                                                                          \
        const v_f32 dv  = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, (const uint16_t *) (wt + 2304)))); \
        const v_f32 dmv = svcvt_f32_f16_x(p32, svreinterpret_f16_u32(svld1uh_u32(p32, (const uint16_t *) (wt + 2336)))); \
        UNR for (int t = 0; t < TK; t++) {                                                         \
            const float dx = *(const float *) (xp + t * REC_B + 256);                              \
            res[t] = svmla_f32_x(p32, res[t], svcvt_f32_s32_x(p32, accS[t]), svmul_n_f32_x(p32, dv, dx)); \
            res[t] = svmls_f32_x(p32, res[t], svcvt_f32_s32_x(p32, accM[t]), svmul_n_f32_x(p32, dmv, dx)); \
        }                                                                                          \
        wt += TILE_B; xp += TK * REC_B;                                                            \
    }                                                                                              \
    UNR for (int t = 0; t < TK; t++) svst1_f32(p32, y + (size_t) (t0 + t) * ldy, res[t]);          \
}
DEF_Q4K(q4k_t4, 4)
DEF_Q4K(q4k_t6, 6)
typedef void (*kfn)(const uint8_t *, const uint8_t *, float *, int, int, int);

static void run_slice(int kern, const uint8_t * wt, int n_tiles, const uint8_t * xr, float * y, int ldy, int nsb, int T) {
    const kfn f = kern == 6 ? q4k_t6 : q4k_t4; const int tk = kern == 6 ? 6 : 4;
    for (int rt = 0; rt < n_tiles; rt++)
        for (int t0 = 0; t0 < T; t0 += tk) f(wt + (size_t) rt * nsb * TILE_B, xr, y + (size_t) rt * 16, ldy, nsb, t0);
}

static uint16_t f2h(float f) { __fp16 h = (__fp16) f; uint16_t b; memcpy(&b, &h, 2); return b; }
static float    h2f(uint16_t b) { __fp16 h; memcpy(&h, &b, 2); return (float) h; }
static uint64_t rs = 88172645463325252ull;
static uint64_t xs(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }

// random Q4_K-semantics weights: nib[M][K] 0..15, sc/m [M][K/32] 0..63, d/dmin [M][K/256] fp16 -> tiles
static void pack(const uint8_t * nib, const uint8_t * sc, const uint8_t * mn, const uint16_t * d, const uint16_t * dm, int M, int K, uint8_t * wt) {
    const int nsb = K / 256;
    memset(wt, 0, (size_t) (M / 16) * nsb * TILE_B);
    for (int rt = 0; rt < M / 16; rt++) for (int sb = 0; sb < nsb; sb++) {
        uint8_t * t = wt + ((size_t) rt * nsb + sb) * TILE_B;
        for (int sub = 0; sub < 8; sub++) {
            const int b = sb * 8 + sub;
            for (int j = 0; j < 4; j++) for (int r = 0; r < 16; r++) for (int i = 0; i < 4; i++) {
                const uint8_t * row = nib + (size_t) (rt * 16 + r) * K + b * 32;
                t[sub * 256 + 64 * j + r * 4 + i] = row[4 * j + i] | (row[16 + 4 * j + i] << 4);
            }
            for (int r = 0; r < 16; r++) { t[2048 + sub * 16 + r] = sc[(size_t) (rt * 16 + r) * (K / 32) + b]; t[2176 + sub * 16 + r] = mn[(size_t) (rt * 16 + r) * (K / 32) + b]; }
        }
        for (int r = 0; r < 16; r++) { memcpy(t + 2304 + 2 * r, &d[(size_t) (rt * 16 + r) * nsb + sb], 2); memcpy(t + 2336 + 2 * r, &dm[(size_t) (rt * 16 + r) * nsb + sb], 2); }
    }
}
static uint8_t * make_xr(const int8_t * q, const float * dx, int T, int K, int TK) {
    const int nsb = K / 256;
    uint8_t * xr = aligned_alloc(256, (size_t) T * nsb * REC_B + 256); memset(xr, 0, (size_t) T * nsb * REC_B);
    for (int t = 0; t < T; t++) for (int sb = 0; sb < nsb; sb++) {
        uint8_t * r = xr + (((size_t) (t / TK) * nsb + sb) * TK + (t % TK)) * REC_B;
        memcpy(r, q + (size_t) t * K + sb * 256, 256); memcpy(r + 256, &dx[(size_t) t * nsb + sb], 4);
        for (int s = 0; s < 8; s++) { int32_t a = 0; for (int k = 0; k < 32; k++) a += q[(size_t) t * K + sb * 256 + s * 32 + k]; memcpy(r + 260 + 4 * s, &a, 4); }
    }
    return xr;
}

static int check(void) {
    int bad = 0;
    for (int ki = 0; ki < 2; ki++) for (int mi = 0; mi < 2; mi++) {
        const int kern = ki ? 6 : 4, M = mi ? 48 : 32, K = 512, T = kern == 6 ? 12 : 8, nsb = K / 256;
        uint8_t * nib = malloc((size_t) M * K), * sc = malloc((size_t) M * K / 32), * mn = malloc((size_t) M * K / 32);
        uint16_t * d = malloc((size_t) M * nsb * 2), * dm = malloc((size_t) M * nsb * 2);
        for (size_t i = 0; i < (size_t) M * K; i++) nib[i] = xs() & 15;
        for (size_t i = 0; i < (size_t) M * K / 32; i++) { sc[i] = xs() % 64; mn[i] = xs() % 64; }
        for (size_t i = 0; i < (size_t) M * nsb; i++) { d[i] = f2h(1e-3f + (xs() % 1000) * 1e-5f); dm[i] = f2h(1e-3f + (xs() % 1000) * 1e-5f); }
        int8_t * q = malloc((size_t) T * K); float * dx = malloc((size_t) T * nsb * 4);
        for (size_t i = 0; i < (size_t) T * K; i++) q[i] = (int8_t) ((int) (xs() % 255) - 127);
        for (size_t i = 0; i < (size_t) T * nsb; i++) dx[i] = 0.01f + (xs() % 100) * 1e-4f;
        uint8_t * wt = aligned_alloc(256, (size_t) (M / 16) * nsb * TILE_B); pack(nib, sc, mn, d, dm, M, K, wt);
        uint8_t * xr = make_xr(q, dx, T, K, kern == 6 ? 6 : 4);
        float * y = calloc((size_t) T * M, 4);
        run_slice(kern, wt, M / 16, xr, y, M, nsb, T);
        double maxabs = 0, ss = 0;
        for (int t = 0; t < T; t++) for (int r = 0; r < M; r++) {
            double ref = 0;
            for (int sb = 0; sb < nsb; sb++) for (int s = 0; s < 8; s++) {
                const int b = sb * 8 + s; long a = 0, sx = 0;
                for (int k = 0; k < 32; k++) { a += (long) nib[(size_t) r * K + b * 32 + k] * q[(size_t) t * K + b * 32 + k]; sx += q[(size_t) t * K + b * 32 + k]; }
                ref += (double) dx[(size_t) t * nsb + sb] * ((double) h2f(d[(size_t) r * nsb + sb]) * sc[(size_t) r * (K / 32) + b] * a
                                                         - (double) h2f(dm[(size_t) r * nsb + sb]) * mn[(size_t) r * (K / 32) + b] * sx);
            }
            const double e = fabs(ref - y[(size_t) t * M + r]); if (e > maxabs) maxabs = e; ss += ref * ref;
        }
        const double nerr = maxabs / sqrt(ss / ((double) T * M));
        printf("check q4k M=%d K=%d kern=%d T=%d max_err/rms=%.2e %s\n", M, K, kern, T, nerr, nerr < 1e-5 ? "OK" : "FAIL");
        bad += nerr >= 1e-5;
        free(nib); free(sc); free(mn); free(d); free(dm); free(q); free(dx); free(wt); free(xr); free(y);
    }
    printf(bad ? "FAILED\n" : "ALL OK\n");
    return bad;
}

// ---------------------------------------------------------------- bench (each thread: own slice of tiles, all tokens)
struct targ { int id, nth, kern, M, K, T, copies, iters; uint8_t ** wt; uint8_t * xr; float * y; double best, med; };
static atomic_int arrive; static atomic_int gen;
static void bar(int nth) { const int g = atomic_load(&gen); if (atomic_fetch_add(&arrive, 1) == nth - 1) { atomic_store(&arrive, 0); atomic_fetch_add(&gen, 1); } else while (atomic_load(&gen) == g) ; }
static int cmpd(const void * a, const void * b) { const double x = *(const double *) a, y = *(const double *) b; return x < y ? -1 : x > y; }
static void * worker(void * p) {
    struct targ * a = p;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(a->id, &cs); sched_setaffinity(0, sizeof cs, &cs);
    const int tiles = a->M / 16, t0 = tiles * a->id / a->nth, t1 = tiles * (a->id + 1) / a->nth, nsb = a->K / 256;
    double * ts = malloc(sizeof(double) * a->iters);
    for (int it = 0; it < a->iters; it++) {
        bar(a->nth); const double s = now();
        const uint8_t * w = a->wt[it % a->copies] + (size_t) t0 * nsb * TILE_B;
        run_slice(a->kern, w, t1 - t0, a->xr, a->y + (size_t) t0 * 16, a->M, nsb, a->T);
        bar(a->nth); ts[it] = now() - s;
    }
    qsort(ts, a->iters, sizeof(double), cmpd); a->best = ts[0]; a->med = ts[a->iters / 2]; free(ts);
    return NULL;
}

int main(int argc, char ** argv) {
    if (argc > 1 && !strcmp(argv[1], "--check")) return check();
    if (argc < 8) { fprintf(stderr, "usage: %s M K T nthreads copies iters kern(4|6) | --check\n", argv[0]); return 1; }
    const int M = atoi(argv[1]), K = atoi(argv[2]), T = atoi(argv[3]), nth = atoi(argv[4]), copies = atoi(argv[5]), iters = atoi(argv[6]), kern = atoi(argv[7]);
    const int tk = kern == 6 ? 6 : 4, nsb = K / 256;
    if (M % 16 || K % 256 || T % tk) { fprintf(stderr, "M%%16, K%%256, T%%%d must be 0\n", tk); return 1; }
    uint8_t ** wt = malloc(sizeof(uint8_t *) * copies);
    for (int c = 0; c < copies; c++) { wt[c] = aligned_alloc(256, (size_t) (M / 16) * nsb * TILE_B); for (size_t i = 0; i < (size_t) (M / 16) * nsb * TILE_B; i++) wt[c][i] = xs(); }
    int8_t * q = malloc((size_t) T * K); float * dx = malloc((size_t) T * nsb * 4);
    for (size_t i = 0; i < (size_t) T * K; i++) q[i] = (int8_t) (xs() % 255 - 127);
    for (size_t i = 0; i < (size_t) T * nsb; i++) dx[i] = 0.01f;
    uint8_t * xr = make_xr(q, dx, T, K, tk);
    float * y = aligned_alloc(256, (size_t) T * M * 4 + 256);
    pthread_t th[64]; struct targ a[64];
    for (int i = 0; i < nth; i++) { a[i] = (struct targ) { i, nth, kern, M, K, T, copies, iters, wt, xr, y, 0, 0 }; pthread_create(&th[i], NULL, worker, &a[i]); }
    for (int i = 0; i < nth; i++) pthread_join(th[i], NULL);
    const double ops = 2.0 * M * K * T;
    printf("%d,%d,%d,%d,%d,q4k%d,%.2f,%.2f,%.3f\n", M, K, T, nth, copies, kern, a[0].best * 1e6, a[0].med * 1e6, ops / a[0].best / 1e12);
    return 0;
}
