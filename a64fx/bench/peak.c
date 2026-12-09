// Compute ceilings for prefill on SVE machines (A64FX, LX2): INT8 SDOT, indexed SDOT,
// UDOT, FP16 FMLA, FP32 FMLA. Sweeps the number of independent accumulator chains so
// the same run gives issue throughput (plateau) and latency (1-chain rate).
//
// Build: gcc -O3 -fopenmp -march=armv8.2-a+sve peak.c -o peak   (A64FX: -mcpu=a64fx)
// Run  : OMP_PROC_BIND=close OMP_PLACES=cores ./peak [iters_millions]
// Output CSV: instr,chains,threads,Gops_per_s,ns_per_instr_per_core
//   ops counted as 2 x MACs (SDOT 512b = 64 MACs = 128 ops; FP16 FMLA 512b = 64 flops)

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>

#define A8(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define A24(X) A8(X) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23)

// One body per instruction kind; NC is a compile-time constant at each call site.
#define DEF_KERNEL(NAME, VT, INIT, STEP, RED)                                        \
    static inline __attribute__((always_inline)) double NAME##_impl(const int NC, long iters) { \
        _Pragma("GCC diagnostic push")                                               \
        _Pragma("GCC diagnostic ignored \"-Wunused-variable\"")                      \
        INIT                                                                         \
        _Pragma("GCC diagnostic pop")                                                \
        double t0 = omp_get_wtime();                                                 \
        for (long it = 0; it < iters; it++) { STEP }                                 \
        double t1 = omp_get_wtime();                                                 \
        RED                                                                          \
        return t1 - t0;                                                              \
    }                                                                                \
    static __attribute__((noinline)) double NAME(int nc, long iters) {               \
        switch (nc) {                                                                \
            case 1: return NAME##_impl(1, iters);   case 2: return NAME##_impl(2, iters);   \
            case 4: return NAME##_impl(4, iters);   case 8: return NAME##_impl(8, iters);   \
            case 12: return NAME##_impl(12, iters); case 16: return NAME##_impl(16, iters); \
            case 20: return NAME##_impl(20, iters); default: return NAME##_impl(24, iters); \
        }                                                                            \
    }

static volatile long g_sink;

// ---- SDOT vector form
#define SD_DECL(k) svint32_t c##k = svdup_s32(k);
#define SD_STEP(k) if (NC > k) c##k = svdot_s32(c##k, a, b);
#define SD_RED(k)  if (NC > k) g_sink += svaddv_s32(svptrue_b32(), c##k);
DEF_KERNEL(k_sdot, svint32_t,
    svint8_t a = svdup_s8(3); svint8_t b = svdup_s8(5); A24(SD_DECL),
    __asm__ volatile("" : "+w"(a)); A24(SD_STEP),
    A24(SD_RED))

// ---- SDOT indexed form (by-element, the form a register-blocked GEMV/GEMM uses)
#define SI_STEP(k) if (NC > k) c##k = svdot_lane_s32(c##k, a, b, (k) & 3);
DEF_KERNEL(k_sdot_idx, svint32_t,
    svint8_t a = svdup_s8(3); svint8_t b = svdup_s8(5); A24(SD_DECL),
    __asm__ volatile("" : "+w"(a)); A24(SI_STEP),
    A24(SD_RED))

// ---- UDOT vector form (offset-weights identity: sum c*(u-8) = UDOT(c,u) - 8*sum c)
#define UD_DECL(k) svuint32_t u##k = svdup_u32(k);
#define UD_STEP(k) if (NC > k) u##k = svdot_u32(u##k, ua, ub);
#define UD_RED(k)  if (NC > k) g_sink += svaddv_u32(svptrue_b32(), u##k);
DEF_KERNEL(k_udot, svuint32_t,
    svuint8_t ua = svdup_u8(3); svuint8_t ub = svdup_u8(5); A24(UD_DECL),
    __asm__ volatile("" : "+w"(ua)); A24(UD_STEP),
    A24(UD_RED))

// ---- FP16 FMLA (accumulates in FP16 on A64FX: usable only for short, scaled chains)
#define H_DECL(k) svfloat16_t h##k = svdup_f16((float16_t) 0);
#define H_STEP(k) if (NC > k) h##k = svmla_f16_x(svptrue_b16(), h##k, ha, hb);
#define H_RED(k)  if (NC > k) g_sink += (long) svaddv_f16(svptrue_b16(), h##k);
DEF_KERNEL(k_fmla16, svfloat16_t,
    svfloat16_t ha = svdup_f16((float16_t) 1e-3); svfloat16_t hb = svdup_f16((float16_t) 1e-3); A24(H_DECL),
    __asm__ volatile("" : "+w"(ha)); A24(H_STEP),
    A24(H_RED))

// ---- FP32 FMLA
#define F_DECL(k) svfloat32_t f##k = svdup_f32(0.f);
#define F_STEP(k) if (NC > k) f##k = svmla_f32_x(svptrue_b32(), f##k, fa, fb);
#define F_RED(k)  if (NC > k) g_sink += (long) svaddv_f32(svptrue_b32(), f##k);
DEF_KERNEL(k_fmla32, svfloat32_t,
    svfloat32_t fa = svdup_f32(1e-3f); svfloat32_t fb = svdup_f32(1e-3f); A24(F_DECL),
    __asm__ volatile("" : "+w"(fa)); A24(F_STEP),
    A24(F_RED))

typedef double (*kfn)(int, long);

int main(int argc, char ** argv) {
    const double mil  = argc > 1 ? atof(argv[1]) : 20.0;
    const long   iters = (long) (mil * 1e6);
    const int    nthr  = omp_get_max_threads();
    const double vb    = (double) svcntb();          // vector bytes
    struct { const char * name; kfn f; double ops; } K[] = {
        { "sdot",     k_sdot,     2.0 * vb },        // vb int8 MACs per instruction
        { "sdot_idx", k_sdot_idx, 2.0 * vb },
        { "udot",     k_udot,     2.0 * vb },
        { "fmla_f16", k_fmla16,   2.0 * vb / 2 },
        { "fmla_f32", k_fmla32,   2.0 * vb / 4 },
    };
    const int chains[] = { 1, 2, 4, 8, 12, 16, 20, 24 };
    printf("# SVE vector length %d bits, %d threads\n", (int) vb * 8, nthr);
    printf("instr,chains,threads,Gops_per_s,ns_per_instr_per_core\n");
    for (unsigned k = 0; k < sizeof(K) / sizeof(K[0]); k++) {
        for (unsigned c = 0; c < sizeof(chains) / sizeof(chains[0]); c++) {
            const int nc = chains[c];
            // single core
            double dt = K[k].f(nc, iters / 4);  // warm
            dt = K[k].f(nc, iters);
            const double n_ins = (double) iters * nc;
            printf("%s,%d,1,%.2f,%.4f\n", K[k].name, nc, n_ins * K[k].ops / dt / 1e9, dt * 1e9 / n_ins);
            // all cores at the 16- and 24-chain points
            if (nc >= 16 && nthr > 1) {
                double tmax = 0;
#pragma omp parallel num_threads(nthr) reduction(max:tmax)
                { tmax = K[k].f(nc, iters); }
                printf("%s,%d,%d,%.2f,%.4f\n", K[k].name, nc, nthr, n_ins * nthr * K[k].ops / tmax / 1e9, tmax * 1e9 / n_ins);
            }
            fflush(stdout);
        }
    }
    return (int) (g_sink & 0);
}
#else
int main(void) { printf("# built without SVE: peak.c needs -march=...+sve\n"); return 0; }
#endif
