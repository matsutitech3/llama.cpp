// Pure instruction throughput on A64FX (SVE-512): how many SDOT / FMLA / ... per cycle can one core issue, with no loads?
// Each loop body has 16 independent accumulator chains (or one chain for the latency rows), unrolled, inline asm.
// Prints per test: instructions per cycle of the tested op (cycles from the 2.0 GHz core clock: elapsed ns * 2.0;
// pass the clock in GHz as argv[2] if different) and per-core TOPS/TFLOPS implied.
// Build: clang -O2 -mcpu=a64fx -msve-vector-bits=512 -pthread peak.c -o peak     Run: ./peak [threads] [GHz]
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

#define R16(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)
#define SDOT(i)  "sdot z" #i ".s, z28.b, z29.b\n"
#define FMLA(i)  "fmla z" #i ".s, p0/m, z28.s, z29.s\n"
#define SDOTI(i) "sdot z" #i ".s, z28.b, z5.b[1]\n"
#define AND(i)   "and z" #i ".b, z" #i ".b, #0x0f\n"
#define MLAI(i)  "mla z" #i ".s, p0/m, z28.s, z29.s\n"
#define TBL(i)   "tbl z" #i ".b, {z28.b}, z29.b\n"
#define CLOB "z0","z1","z2","z3","z4","z5","z6","z7","z8","z9","z10","z11","z12","z13","z14","z15","z16","z17","z18","z19","z20","z21","z22","z23","z24","z25","z26","z27","z28","z29","p0","memory"

static long ITERS = 2000000;
static int test_id;
static volatile int go;
static double t_thread[64];

// one test = a loop of BODY repeated ITERS times; ops counted per iteration given in the table below
static void run_test(int id, const int32_t * mem) {
    long n = ITERS;
    switch (id) {
    case 0:  // 16 independent SDOT
        __asm__ volatile("ptrue p0.s\n1:\n" R16(SDOT) "subs %0, %0, #1\n b.ne 1b\n" : "+r"(n) :: CLOB); break;
    case 1:  // 16 independent FMLA (fp32)
        __asm__ volatile("ptrue p0.s\n1:\n" R16(FMLA) "subs %0, %0, #1\n b.ne 1b\n" : "+r"(n) :: CLOB); break;
    case 2:  // 8 SDOT + 8 FMLA interleaved (do they share pipes?)
        __asm__ volatile("ptrue p0.s\n1:\n" SDOT(0) FMLA(8) SDOT(1) FMLA(9) SDOT(2) FMLA(10) SDOT(3) FMLA(11) SDOT(4) FMLA(12) SDOT(5) FMLA(13) SDOT(6) FMLA(14) SDOT(7) FMLA(15)
                         "subs %0, %0, #1\n b.ne 1b\n" : "+r"(n) :: CLOB); break;
    case 3:  // 16 SDOT + 16 ld1rw broadcasts (the kernel's activation loads), to z16..z27 round robin (not consumed)
        __asm__ volatile("ptrue p0.s\n1:\n"
            SDOT(0) "ld1rw {z16.s}, p0/z, [%1]\n" SDOT(1) "ld1rw {z17.s}, p0/z, [%1, #4]\n" SDOT(2) "ld1rw {z18.s}, p0/z, [%1, #8]\n" SDOT(3) "ld1rw {z19.s}, p0/z, [%1, #12]\n"
            SDOT(4) "ld1rw {z20.s}, p0/z, [%1, #16]\n" SDOT(5) "ld1rw {z21.s}, p0/z, [%1, #20]\n" SDOT(6) "ld1rw {z22.s}, p0/z, [%1, #24]\n" SDOT(7) "ld1rw {z23.s}, p0/z, [%1, #28]\n"
            SDOT(8) "ld1rw {z24.s}, p0/z, [%1, #32]\n" SDOT(9) "ld1rw {z25.s}, p0/z, [%1, #36]\n" SDOT(10) "ld1rw {z26.s}, p0/z, [%1, #40]\n" SDOT(11) "ld1rw {z27.s}, p0/z, [%1, #44]\n"
            SDOT(12) "ld1rw {z16.s}, p0/z, [%1, #48]\n" SDOT(13) "ld1rw {z17.s}, p0/z, [%1, #52]\n" SDOT(14) "ld1rw {z18.s}, p0/z, [%1, #56]\n" SDOT(15) "ld1rw {z19.s}, p0/z, [%1, #60]\n"
            "subs %0, %0, #1\n b.ne 1b\n" : "+r"(n) : "r"(mem) : CLOB); break;
    case 4:  // 16 indexed SDOT
        __asm__ volatile("ptrue p0.s\n1:\n" R16(SDOTI) "subs %0, %0, #1\n b.ne 1b\n" : "+r"(n) :: CLOB); break;
    case 5:  // SDOT latency: one dependent chain
        __asm__ volatile("ptrue p0.s\n1:\n" SDOT(0) SDOT(0) SDOT(0) SDOT(0) SDOT(0) SDOT(0) SDOT(0) SDOT(0)
                         SDOT(0) SDOT(0) SDOT(0) SDOT(0) SDOT(0) SDOT(0) SDOT(0) SDOT(0) "subs %0, %0, #1\n b.ne 1b\n" : "+r"(n) :: CLOB); break;
    case 6:  // 16 independent AND (the 4-bit unpack op)
        __asm__ volatile("ptrue p0.s\n1:\n" R16(AND) "subs %0, %0, #1\n b.ne 1b\n" : "+r"(n) :: CLOB); break;
    case 7:  // 12 SDOT + 4 AND (unpack share in the kernels)
        __asm__ volatile("ptrue p0.s\n1:\n" SDOT(0) SDOT(1) SDOT(2) AND(12) SDOT(3) SDOT(4) SDOT(5) AND(13) SDOT(6) SDOT(7) SDOT(8) AND(14) SDOT(9) SDOT(10) SDOT(11) AND(15)
                         "subs %0, %0, #1\n b.ne 1b\n" : "+r"(n) :: CLOB); break;
    case 9:  // 16 independent integer MLA (.s): Q4_K sub-block scale applied in the integer domain
        __asm__ volatile("ptrue p0.s\n1:\n" R16(MLAI) "subs %0, %0, #1\n b.ne 1b\n" : "+r"(n) :: CLOB); break;
    case 10: // 12 SDOT + 4 integer MLA (one scale MLA per 8 SDOT would be lighter than this mix)
        __asm__ volatile("ptrue p0.s\n1:\n" SDOT(0) SDOT(1) SDOT(2) MLAI(12) SDOT(3) SDOT(4) SDOT(5) MLAI(13) SDOT(6) SDOT(7) SDOT(8) MLAI(14) SDOT(9) SDOT(10) SDOT(11) MLAI(15)
                         "subs %0, %0, #1\n b.ne 1b\n" : "+r"(n) :: CLOB); break;
    case 11: // 16 independent TBL (.b): non-linear 4-bit grids (IQ4_NL / IQ4_XS) unpack through a 16-entry table
        __asm__ volatile("ptrue p0.s\n1:\n" R16(TBL) "subs %0, %0, #1\n b.ne 1b\n" : "+r"(n) :: CLOB); break;
    case 12: // 12 SDOT + 4 TBL
        __asm__ volatile("ptrue p0.s\n1:\n" SDOT(0) SDOT(1) SDOT(2) TBL(12) SDOT(3) SDOT(4) SDOT(5) TBL(13) SDOT(6) SDOT(7) SDOT(8) TBL(14) SDOT(9) SDOT(10) SDOT(11) TBL(15)
                         "subs %0, %0, #1\n b.ne 1b\n" : "+r"(n) :: CLOB); break;
    case 8:  // clock calibration: 16 dependent scalar adds (1-cycle latency) per iteration
        __asm__ volatile("mov x9, #0\n1:\n"
            "add x9, x9, #1\n add x9, x9, #1\n add x9, x9, #1\n add x9, x9, #1\n add x9, x9, #1\n add x9, x9, #1\n add x9, x9, #1\n add x9, x9, #1\n"
            "add x9, x9, #1\n add x9, x9, #1\n add x9, x9, #1\n add x9, x9, #1\n add x9, x9, #1\n add x9, x9, #1\n add x9, x9, #1\n add x9, x9, #1\n"
            "subs %0, %0, #1\n b.ne 1b\n" : "+r"(n) :: "x9", "memory"); break;
    }
}
static const char * names[] = {"16 SDOT", "16 FMLA fp32", "8 SDOT + 8 FMLA", "16 SDOT + 16 ld1rw", "16 SDOT indexed", "SDOT dependent chain (latency)", "16 AND", "12 SDOT + 4 AND", "", "16 MLA int32", "12 SDOT + 4 MLA int32", "16 TBL", "12 SDOT + 4 TBL"};
static const int nop[] = {16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16};   // tested ops per iteration (the latency row: 16 chained)

static int nthreads = 1;
static pthread_barrier_t bar;
static void * worker(void * a) {
    const int id = (int) (intptr_t) a;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(id, &cs); sched_setaffinity(0, sizeof cs, &cs);
    static int32_t mem[64][64] __attribute__((aligned(256)));
    for (int rep = 0; rep < 2; rep++) {
        pthread_barrier_wait(&bar);
        const double t0 = now();
        run_test(test_id, mem[id]);
        t_thread[id] = now() - t0;
    }
    return NULL;
}

int main(int argc, char ** argv) {
    nthreads = argc > 1 ? atoi(argv[1]) : 1;
    if (getenv("PEAK_ITERS")) ITERS = atol(getenv("PEAK_ITERS"));
    double ghz_m = 0;
    {   // measured clock: 16 dependent 1-cycle adds per iteration (single thread)
        const int nt = nthreads; nthreads = 1; test_id = 8;
        pthread_barrier_init(&bar, NULL, 1); pthread_t th; pthread_create(&th, NULL, worker, (void *) (intptr_t) 0); pthread_join(th, NULL);
        pthread_barrier_destroy(&bar); nthreads = nt;
        ghz_m = (double) ITERS * 16 / t_thread[0] / 1e9;
    }
    const double ghz = argc > 2 ? atof(argv[2]) : ghz_m;
    printf("threads %d, measured core clock %.3f GHz (dependent adds), using %.3f GHz, %ld iterations\n", nthreads, ghz_m, ghz, ITERS);
    printf("test,ops_per_cycle_per_core,cycles_per_op,implied_per_core\n");
    for (test_id = 0; test_id < 13; test_id++) {
        if (test_id == 8) continue;   // clock calibration, run above
        pthread_barrier_init(&bar, NULL, nthreads);
        pthread_t th[64];
        for (int t = 0; t < nthreads; t++) pthread_create(&th[t], NULL, worker, (void *) (intptr_t) t);
        for (int t = 0; t < nthreads; t++) pthread_join(th[t], NULL);
        double tmax = 0; for (int t = 0; t < nthreads; t++) if (t_thread[t] > tmax) tmax = t_thread[t];
        const double ops = (double) ITERS * nop[test_id], cyc = tmax * ghz * 1e9, ipc = ops / cyc;
        const double per = test_id == 1 ? ipc * 16 * 2 * ghz : ipc * 16 * 4 * 2 * ghz;   // fmla: 16 lanes x 2 flop; sdot: 64 MAC x 2
        printf("%s,%.3f,%.2f,%s %.3f %s\n", names[test_id], ipc, 1.0 / ipc,
               test_id == 1 ? "TFLOPS" : test_id == 0 || test_id == 4 ? "TOPS" : "", test_id == 0 || test_id == 1 || test_id == 4 ? per / 1000 : 0.0, "");
        pthread_barrier_destroy(&bar);
    }
    return 0;
}
