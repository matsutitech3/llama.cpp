// Streaming-bandwidth ceiling for LLM decode on A64FX (and any SVE/NEON/x86 host).
//
// Decode is a read-dominated stream, so the ceiling that matters is READ bandwidth.
// Kernels: read (sum), copy, triad. Page placement modes model what llama.cpp does:
//   local : each OpenMP thread first-touches the slice it later reads (ideal CMG-local)
//   one   : thread 0 touches everything (what a single loader thread produces)
//   inter : page p is touched by a thread on CMG (p % n_cmg) (numactl --interleave analog)
//
// Build: gcc -O3 -fopenmp -march=armv8.2-a+sve bw.c -o bw   (A64FX: -mcpu=a64fx)
// Run  : OMP_PROC_BIND=close OMP_PLACES=cores ./bw [GiB] [reps] [threads_per_cmg]
// Output: CSV lines  kernel,placement,threads,GiB,best_GBps,median_GBps

#define _GNU_SOURCE
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif

static double now(void) { return omp_get_wtime(); }

static int cmp_d(const void * a, const void * b) {
    double x = *(const double *) a, y = *(const double *) b;
    return (x > y) - (x < y);
}

static double * alloc_pages(size_t bytes) {
    void * p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { perror("mmap"); exit(1); }
    return (double *) p;
}

// first touch according to placement; nthr threads, tpc threads per CMG
static void place(double * a, size_t n, const char * mode, int nthr, int tpc) {
    const size_t page = (size_t) sysconf(_SC_PAGESIZE) / sizeof(double);
    const int    ncmg = (nthr + tpc - 1) / tpc;
    if (!strcmp(mode, "one")) {
        for (size_t i = 0; i < n; i += page) a[i] = 1.0;
        for (size_t i = 0; i < n; i++) a[i] = 1.0;
        return;
    }
#pragma omp parallel num_threads(nthr)
    {
        const int t = omp_get_thread_num();
        if (!strcmp(mode, "local")) {
            const size_t lo = n * t / nthr, hi = n * (t + 1) / nthr;
            for (size_t i = lo; i < hi; i++) a[i] = 1.0;
        } else { // inter: pages round-robin over CMGs, within a CMG split among its threads
            const int cmg = t / tpc, lane = t % tpc;
            size_t pg = 0;
            for (size_t i = 0; i < n; i += page, pg++) {
                if ((int) (pg % ncmg) != cmg) continue;
                if ((int) ((pg / ncmg) % tpc) != lane) continue;
                const size_t hi = i + page < n ? i + page : n;
                for (size_t j = i; j < hi; j++) a[j] = 1.0;
            }
        }
    }
}

static double k_read(const double * a, size_t lo, size_t hi) {
#if defined(__ARM_FEATURE_SVE)
    svfloat64_t s0 = svdup_f64(0), s1 = svdup_f64(0), s2 = svdup_f64(0), s3 = svdup_f64(0);
    const size_t vl = svcntd();
    size_t i = lo;
    const svbool_t pt = svptrue_b64();
    for (; i + 4 * vl <= hi; i += 4 * vl) {
        s0 = svadd_f64_x(pt, s0, svld1_f64(pt, a + i));
        s1 = svadd_f64_x(pt, s1, svld1_f64(pt, a + i + vl));
        s2 = svadd_f64_x(pt, s2, svld1_f64(pt, a + i + 2 * vl));
        s3 = svadd_f64_x(pt, s3, svld1_f64(pt, a + i + 3 * vl));
    }
    double r = svaddv_f64(pt, svadd_f64_x(pt, svadd_f64_x(pt, s0, s1), svadd_f64_x(pt, s2, s3)));
    for (; i < hi; i++) r += a[i];
    return r;
#else
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    size_t i = lo;
    for (; i + 4 <= hi; i += 4) { s0 += a[i]; s1 += a[i + 1]; s2 += a[i + 2]; s3 += a[i + 3]; }
    for (; i < hi; i++) s0 += a[i];
    return s0 + s1 + s2 + s3;
#endif
}

int main(int argc, char ** argv) {
    const double gib  = argc > 1 ? atof(argv[1]) : 4.0;
    const int    reps = argc > 2 ? atoi(argv[2]) : 10;
    const int    tpc  = argc > 3 ? atoi(argv[3]) : 12;
    const int    nmax = omp_get_max_threads();
    const size_t n    = (size_t) (gib * (1ull << 30) / sizeof(double));

    const char * modes[] = { "local", "inter", "one" };
    int thr_list[8], nt = 0;
    thr_list[nt++] = nmax;
    if (nmax > tpc) thr_list[nt++] = tpc;          // one CMG
    if (nmax > 1 && tpc != 1) thr_list[nt++] = 1; // one core

    printf("kernel,placement,threads,GiB,best_GBps,median_GBps\n");
    double * t = malloc(sizeof(double) * reps);
    volatile double sink = 0;

    for (int m = 0; m < 3; m++) {
        for (int ti = 0; ti < nt; ti++) {
            const int nthr = thr_list[ti];
            if (nthr == 1 && strcmp(modes[m], "local")) continue;
            // single core: smaller array, it is latency/LFB bound and slow
            const size_t nn = nthr == 1 ? n / 8 : n;
            double * a = alloc_pages(nn * sizeof(double));
            double * b = NULL, * c = NULL;
            place(a, nn, modes[m], nthr, tpc);

            // read
            for (int r = 0; r < reps; r++) {
                double s = 0, t0 = now();
#pragma omp parallel num_threads(nthr) reduction(+:s)
                {
                    const int tid = omp_get_thread_num();
                    s += k_read(a, nn * tid / nthr, nn * (tid + 1) / nthr);
                }
                t[r] = now() - t0; sink += s;
            }
            qsort(t, reps, sizeof(double), cmp_d);
            printf("read,%s,%d,%.2f,%.1f,%.1f\n", modes[m], nthr, nn * 8.0 / (1u << 30),
                   nn * 8.0 / t[0] / 1e9, nn * 8.0 / t[reps / 2] / 1e9);
            fflush(stdout);

            if (!strcmp(modes[m], "local") && nthr > 1) {
                b = alloc_pages(nn * sizeof(double)); c = alloc_pages(nn * sizeof(double));
                place(b, nn, "local", nthr, tpc); place(c, nn, "local", nthr, tpc);
                for (int k = 0; k < 2; k++) {
                    for (int r = 0; r < reps; r++) {
                        double t0 = now();
#pragma omp parallel for num_threads(nthr) schedule(static)
                        for (size_t i = 0; i < nn; i++) {
                            if (k == 0) c[i] = a[i]; else c[i] = a[i] + 3.0 * b[i];
                        }
                        t[r] = now() - t0;
                    }
                    qsort(t, reps, sizeof(double), cmp_d);
                    const double bytes = nn * 8.0 * (k == 0 ? 2 : 3);
                    printf("%s,local,%d,%.2f,%.1f,%.1f\n", k == 0 ? "copy" : "triad", nthr,
                           nn * 8.0 / (1u << 30), bytes / t[0] / 1e9, bytes / t[reps / 2] / 1e9);
                    fflush(stdout);
                }
                munmap(b, nn * sizeof(double)); munmap(c, nn * sizeof(double));
            }
            munmap(a, nn * sizeof(double));
        }
    }
    fprintf(stderr, "sink=%g\n", (double) sink);
    return 0;
}
