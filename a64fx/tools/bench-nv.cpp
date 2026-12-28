// nvfp4 prefill kernels (a scale per 16 values) on L1 / L2 data, one core: which form is worth having in sdot.cpp. Lossless ones only.
// usage: bench-nv [nb = 72] [reps = 2000]; BNV_CHECK=1: compare the results with variant A
#include <arm_sve.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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
#define AI static inline __attribute__((always_inline))
alignas(64) static const uint8_t nv_tab[64] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, (uint8_t) -1, (uint8_t) -2, (uint8_t) -3, (uint8_t) -4, (uint8_t) -6, (uint8_t) -8, (uint8_t) -12 };
AI v_f32 nv_scale(svbool_t p, const uint16_t * s, int h) { return svmul_n_f32_x(p, svcvt_f32_f16_x(p, svreinterpret_f16_u32(svlsl_n_u32_x(p, svld1ub_u32(p, (const uint8_t *) s + 16 * h), 7))), 128.0f); }
#define BAR __asm__ volatile("" ::: "memory")
// xp stride of a token group: XS tokens per block. V: 0 as in q198, 1 a compiler barrier between SDOTs and float step, 2 the float step by stages, 3 = 2 with the products d * dx made before the SDOTs
template <int RT, int TK, int V>
__attribute__((noinline)) void kern_a(const uint8_t * wq, const uint16_t * ws, const uint8_t * xp, float * res, int nb, int XS) {
    const svbool_t p8 = svptrue_b8(), p = svptrue_b32(); const v_u8 lut = svld1_u8(p8, nv_tab); const uint8_t * wp[RT]; const uint16_t * sp[RT];
    alignas(256) float dd[RT * TK * 16];
    UNR for (int r = 0; r < RT; r++) { wp[r] = wq + (size_t) r * nb * 256; sp[r] = ws + (size_t) r * nb * 16; }
    for (int b = 0; b < nb; b++) {
        UNR for (int h = 0; h < 2; h++) {
            if constexpr (V == 3) { v_f32 d[RT]; UNR for (int r = 0; r < RT; r++) d[r] = nv_scale(p, sp[r], h);
                UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) svst1_f32(p, dd + 16 * (t * RT + r), svmul_n_f32_x(p, d[r], *(const float *) (xp + t * 64 + 36))); BAR; }
            v_s32 a[TK][RT]; UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) a[t][r] = svdup_n_s32(0);
            const uint8_t * x0 = xp, * x1 = xp + 256, * x2 = xp + 512; __asm__("" : "+r"(x0), "+r"(x1), "+r"(x2));
            UNR for (int j = 0; j < 4; j++) {
                v_s8 w[RT]; UNR for (int r = 0; r < RT; r++) { const v_u8 v = svld1_u8(p8, wp[r] + 64 * j); w[r] = svreinterpret_s8_u8(svtbl_u8(lut, h ? svlsr_n_u8_x(p8, v, 4) : svand_n_u8_x(p8, v, 15))); }
                UNR for (int t = 0; t < TK; t++) { const uint8_t * xb = t < 4 ? x0 : t < 8 ? x1 : x2; const v_s8 xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xb + (t & 3) * 64 + 16 * h + 4 * j)));
                    UNR for (int r = 0; r < RT; r++) a[t][r] = svdot_s32(a[t][r], w[r], xv); }
            }
            if constexpr (V >= 1) BAR;
            if constexpr (V == 3) {
                v_f32 f[TK][RT]; UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) f[t][r] = svcvt_f32_s32_x(p, a[t][r]);
                UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) f[t][r] = svmad_f32_x(p, f[t][r], svld1_f32(p, dd + 16 * (t * RT + r)), svld1_f32(p, res + 16 * (t * RT + r)));
                UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) svst1_f32(p, res + 16 * (t * RT + r), f[t][r]);
            } else {
                v_f32 d[RT]; UNR for (int r = 0; r < RT; r++) d[r] = nv_scale(p, sp[r], h);
                if constexpr (V == 2) {
                    v_f32 f[TK][RT]; UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) f[t][r] = svcvt_f32_s32_x(p, a[t][r]);
                    UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) f[t][r] = svmul_f32_x(p, f[t][r], d[r]);
                    UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) f[t][r] = svmla_n_f32_x(p, svld1_f32(p, res + 16 * (t * RT + r)), f[t][r], *(const float *) (xp + t * 64 + 36));
                    UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) svst1_f32(p, res + 16 * (t * RT + r), f[t][r]);
                } else UNR for (int t = 0; t < TK; t++) { const v_f32 dx = svdup_n_f32(*(const float *) (xp + t * 64 + 36)); UNR for (int r = 0; r < RT; r++) { float * R = res + 16 * (t * RT + r);
                    svst1_f32(p, R, svmla_f32_x(p, svld1_f32(p, R), svcvt_f32_s32_x(p, a[t][r]), svmul_f32_x(p, d[r], dx))); } }
            }
            if constexpr (V >= 1) BAR;
        }
        UNR for (int r = 0; r < RT; r++) { wp[r] += 256; sp[r] += 16; }
        xp += (size_t) XS * 64;
    }
}
// both sums in registers (RT * TK <= 12), one float step per 32 values, by stages
template <int RT, int TK>
__attribute__((noinline)) void kern_b(const uint8_t * wq, const uint16_t * ws, const uint8_t * xp, float * res, int nb, int XS) {
    const svbool_t p8 = svptrue_b8(), p = svptrue_b32(); const v_u8 lut = svld1_u8(p8, nv_tab); const uint8_t * wp[RT]; const uint16_t * sp[RT];
    UNR for (int r = 0; r < RT; r++) { wp[r] = wq + (size_t) r * nb * 256; sp[r] = ws + (size_t) r * nb * 16; }
    for (int b = 0; b < nb; b++) {
        v_s32 a[2][TK][RT]; UNR for (int h = 0; h < 2; h++) UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) a[h][t][r] = svdup_n_s32(0);
        const uint8_t * x0 = xp, * x1 = xp + 256; __asm__("" : "+r"(x0), "+r"(x1));
        UNR for (int j = 0; j < 4; j++) {
            v_u8 v[RT]; UNR for (int r = 0; r < RT; r++) v[r] = svld1_u8(p8, wp[r] + 64 * j);
            UNR for (int h = 0; h < 2; h++) {
                v_s8 w[RT]; UNR for (int r = 0; r < RT; r++) w[r] = svreinterpret_s8_u8(svtbl_u8(lut, h ? svlsr_n_u8_x(p8, v[r], 4) : svand_n_u8_x(p8, v[r], 15)));
                UNR for (int t = 0; t < TK; t++) { const uint8_t * xb = t < 4 ? x0 : x1; const v_s8 xv = svreinterpret_s8_s32(svdup_n_s32(*(const int32_t *) (xb + (t & 3) * 64 + 16 * h + 4 * j)));
                    UNR for (int r = 0; r < RT; r++) a[h][t][r] = svdot_s32(a[h][t][r], w[r], xv); }
            }
        }
        BAR;
        v_f32 f[2][TK][RT];
        UNR for (int h = 0; h < 2; h++) UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) f[h][t][r] = svcvt_f32_s32_x(p, a[h][t][r]);
        v_f32 d[RT]; UNR for (int r = 0; r < RT; r++) d[r] = nv_scale(p, sp[r], 0);
        UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) f[0][t][r] = svmul_f32_x(p, f[0][t][r], d[r]);
        UNR for (int r = 0; r < RT; r++) d[r] = nv_scale(p, sp[r], 1);
        UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) f[0][t][r] = svmla_f32_x(p, f[0][t][r], f[1][t][r], d[r]);
        UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) f[0][t][r] = svmla_n_f32_x(p, svld1_f32(p, res + 16 * (t * RT + r)), f[0][t][r], *(const float *) (xp + t * 64 + 36));
        UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) svst1_f32(p, res + 16 * (t * RT + r), f[0][t][r]);
        BAR;
        UNR for (int r = 0; r < RT; r++) { wp[r] += 256; sp[r] += 16; }
        xp += (size_t) XS * 64;
    }
}
// the tile pair with its weights unpacked once (int8, exact values, 512 B per block; an expert's token groups share it): no table, no nibble work. 24 sums, float step by stages
template <int RT, int TK, int V>
__attribute__((noinline)) void kern_c(const int8_t * w8, const float * sf, const uint8_t * xp, float * res, int nb, int XS) {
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
            BAR;
            v_f32 d[RT]; UNR for (int r = 0; r < RT; r++) d[r] = svld1_f32(p, sf + 16 * r);
            v_f32 f[TK][RT]; UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) f[t][r] = svcvt_f32_s32_x(p, a[t][r]);
            UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) f[t][r] = svmul_f32_x(p, f[t][r], d[r]);
            UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) f[t][r] = svmla_n_f32_x(p, svld1_f32(p, res + 16 * (t * RT + r)), f[t][r], *(const float *) (xp + t * 64 + 36));
            UNR for (int t = 0; t < TK; t++) UNR for (int r = 0; r < RT; r++) svst1_f32(p, res + 16 * (t * RT + r), f[t][r]);
            BAR; wp += 64 * 4 * RT; sf += 16 * RT;
        }
        xp += (size_t) XS * 64;
    }
}
static void unpack(const uint8_t * wq, const uint16_t * ws, int nb, int RT, int8_t * w8, float * sf) {
    const svbool_t p8 = svptrue_b8(), p = svptrue_b32(); const v_u8 lut = svld1_u8(p8, nv_tab);
    for (int b = 0; b < nb; b++) for (int r = 0; r < RT; r++) { const uint8_t * w = wq + ((size_t) r * nb + b) * 256; const uint16_t * s = ws + ((size_t) r * nb + b) * 16;
        for (int j = 0; j < 4; j++) { const v_u8 v = svld1_u8(p8, w + 64 * j); svst1_s8(p8, w8 + 64 * ((size_t) (8 * b + j) * RT + r), svreinterpret_s8_u8(svtbl_u8(lut, svand_n_u8_x(p8, v, 15)))); svst1_s8(p8, w8 + 64 * ((size_t) (8 * b + 4 + j) * RT + r), svreinterpret_s8_u8(svtbl_u8(lut, svlsr_n_u8_x(p8, v, 4)))); }
        for (int h = 0; h < 2; h++) svst1_f32(p, sf + 16 * ((size_t) (2 * b + h) * RT + r), nv_scale(p, s, h)); }
}
int main(int argc, char ** argv) {
    const int nb = argc > 1 ? atoi(argv[1]) : 72, reps = argc > 2 ? atoi(argv[2]) : 2000; std::mt19937 rng(1); const bool chk = getenv("BNV_CHECK");
    auto al = [](size_t n) { void * p = aligned_alloc(256, (n + 255) & ~(size_t) 255); memset(p, 0, n); return p; };
    uint8_t * wq = (uint8_t *) al(2 * nb * 256), * x = (uint8_t *) al(nb * 12 * 64); uint16_t * ws = (uint16_t *) al(2 * nb * 32); int8_t * w8 = (int8_t *) al(2 * nb * 512); float * sf = (float *) al(2 * nb * 128), * res = (float *) al(24 * 64), * ref = (float *) al(24 * 64);
    for (int i = 0; i < 2 * nb * 256; i++) wq[i] = rng(); for (int i = 0; i < 2 * nb * 32; i++) ((uint8_t *) ws)[i] = 1 + rng() % 0x7E;
    for (int i = 0; i < nb * 12; i++) { for (int k = 0; k < 32; k++) x[i * 64 + k] = rng(); float d = 0.01f + (rng() % 100) * 1e-4f; memcpy(x + i * 64 + 36, &d, 4); }
    double hz = 0; { uint64_t f; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f)); hz = (double) f; }
    auto tick = [] { uint64_t t; __asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(t)); return t; };
    const double ops = 2.0 * 32 * 32 * nb * 12;   // 2 tiles x 12 tokens, 2 per MAC
    auto run = [&](const char * n, auto && f, double share = 1.0) {
        memset(res, 0, 24 * 64); f(); if (chk) { if (!strcmp(n, "A")) memcpy(ref, res, 24 * 64); double e = 0, s = 0; for (int i = 0; i < 24 * 16; i++) { e += (res[i] - ref[i]) * (double) (res[i] - ref[i]); s += ref[i] * (double) ref[i]; } printf("%-44s rel %.1e\n", n, std::sqrt(e / s)); return; }
        double best = 1e30; for (int k = 0; k < 5; k++) { memset(res, 0, 24 * 64); const uint64_t t = tick(); for (int i = 0; i < reps; i++) f(); best = std::min(best, (double) (tick() - t) / hz); }
        printf("%-44s %6.1f ns per 32-block, %5.1f GOPS, x 48: %5.2f TOPS\n", n, best / reps / nb * 1e9 * share, ops * reps / best * 1e-9 / share, ops * reps / best * 48e-12 / share); };
    unpack(wq, ws, nb, 2, w8, sf);
    run("A", [&] { kern_a<2, 12, 0>(wq, ws, x, res, nb, 12); });
    run("A1: compiler barriers", [&] { kern_a<2, 12, 1>(wq, ws, x, res, nb, 12); });
    run("A2: float step by stages", [&] { kern_a<2, 12, 2>(wq, ws, x, res, nb, 12); });
    run("A3: products before the SDOTs", [&] { kern_a<2, 12, 3>(wq, ws, x, res, nb, 12); });
    // token groups of 11 / 10 / 8 as an expert has them, and the results on the stack as in sdot.cpp (q200: there the same kernel makes half of its speed here)
    if (!chk) {
        run("A with 11 tokens", [&] { kern_a<2, 11, 0>(wq, ws, x, res, nb, 11); }, 12.0 / 11); run("A with 10 tokens", [&] { kern_a<2, 10, 0>(wq, ws, x, res, nb, 10); }, 1.2); run("A with 8 tokens", [&] { kern_a<2, 8, 0>(wq, ws, x, res, nb, 8); }, 1.5);
        run("A, results on the stack", [&] { alignas(256) float r[24 * 16]; memset(r, 0, sizeof(r)); kern_a<2, 12, 0>(wq, ws, x, r, nb, 12); memcpy(res, r, sizeof(r)); });
    }
    auto half = [&](auto k) { alignas(256) float r2[12 * 16]; for (int g = 0; g < 2; g++) { memcpy(r2, res + g * 12 * 16, sizeof(r2)); k(x + g * 6 * 64, r2); memcpy(res + g * 12 * 16, r2, sizeof(r2)); } };
    run("B: 2 x 6 tokens, both sums", [&] { half([&](const uint8_t * xp, float * r) { kern_b<2, 6>(wq, ws, xp, r, nb, 12); }); });
    run("C: unpacked panel", [&] { kern_c<2, 12, 0>(w8, sf, x, res, nb, 12); });
    run("C + unpacking for 5 groups", [&] { unpack(wq, ws, nb, 2, w8, sf); for (int i = 0; i < 5; i++) kern_c<2, 12, 0>(w8, sf, x, res, nb, 12); if (chk) for (int i = 0; i < 24 * 16; i++) res[i] /= 5; }, 0.2);
    return 0;
}
