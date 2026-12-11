// Why does a tiny op cost 2-4 us on thread 0 in decode when its arithmetic takes ~0.1 us?
// Mimics one decode step: all threads stream S MB of "weights" (a matmul), barrier, then thread 0 runs a chain of L small
// elementwise ops (2048 floats each) while the others wait at a barrier. Thread 0's time per tiny op is measured for:
//   S      = MB streamed by all threads together before each chain (0 = nothing evicted)
//   layout = "pages": each op's input and output in its own 64 KiB page (as tensors in a compute buffer)
//            "packed": all buffers inside one 64 KiB page (cache lines still cold after streaming, but one TLB entry)
//   warm   = 1: thread 0 touches the chain's buffers right before the chain (data in L1/TLB; isolates instruction-side cost)
// Build: clang -O2 -mcpu=a64fx -msve-vector-bits=512 -pthread bench-tiny.c -o bench-tiny -lm      Run: ./bench-tiny [nthreads]
// The ops are scale/square+1/mul/add: their arithmetic is a few ns for 256 floats, so the time per op is overhead.
#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define N 2048
#define MAXL 64
static int NT = 48;
static inline uint64_t now(void) {
#if defined(__aarch64__)
    uint64_t v; __asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(v)); return v;
#else
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t) t.tv_sec * 1000000000ull + t.tv_nsec;
#endif
}
static double tick_ns(void) {
#if defined(__aarch64__)
    uint64_t f; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f)); return 1e9 / (double) f;
#else
    return 1.0;
#endif
}

// two-level barrier: per CMG (12 threads) then across CMGs, sense-reversing
typedef struct { _Alignas(256) atomic_int c; } pad_t;
static pad_t grp[8], top; static _Alignas(256) atomic_int sense;
static void bar(int tid, int * ls) {
    const int gs = NT >= 4 ? NT / 4 : NT, ng = NT / gs, g = tid / gs;
    *ls = !*ls;
    if (atomic_fetch_add(&grp[g].c, 1) == gs - 1) {
        atomic_store(&grp[g].c, 0);
        if (atomic_fetch_add(&top.c, 1) == ng - 1) { atomic_store(&top.c, 0); atomic_store(&sense, *ls); }
    }
    while (atomic_load_explicit(&sense, memory_order_acquire) != *ls) __asm__ volatile("" ::: "memory");
}

// the tiny ops: different functions, like different ggml op kernels
__attribute__((noinline)) static void op_scale(float * y, const float * x, int n) { for (int i = 0; i < n; i++) y[i] = x[i] * 0.25f; }
__attribute__((noinline)) static void op_sigmoid(float * y, const float * x, int n) { for (int i = 0; i < n; i++) y[i] = x[i] * x[i] + 1.0f; }   // cheap stand-in: measures overhead, not exp
__attribute__((noinline)) static void op_mul(float * y, const float * x, int n) { for (int i = 0; i < n; i++) y[i] = x[i] * y[i]; }
__attribute__((noinline)) static void op_add(float * y, const float * x, int n) { for (int i = 0; i < n; i++) y[i] = x[i] + y[i]; }
typedef void (*opf)(float *, const float *, int);
static opf ops[4] = { op_scale, op_sigmoid, op_mul, op_add };
static int NE = 256;   // elements per tiny op (decode tiny ops are 4..4096; 256 is typical)

static char * wbuf[64]; static size_t wsz;   // per-thread weight stream
static float * tb[MAXL + 1];                 // tiny buffers
static int L, WARM, ITERS = 200; static size_t S;
static int PROD, PF;   // second table: who wrote the chain's input just before (0 none, 1 thread 0, 2 CMG 0's threads, 3 all threads); PF = thread 0 prefetches it first
static double res_ns[1024]; static int nres;
static volatile float sink;

static void * worker(void * p) {
    const int tid = (int) (intptr_t) p;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(tid, &cs); sched_setaffinity(0, sizeof cs, &cs);
    int ls = 0; float acc = 0;
    for (int it = -5; it < ITERS; it++) {
        if (S) {   // stream this thread's share of the "weights"
            const size_t per = S / NT; const char * w = wbuf[tid];
            for (size_t o = 0; o < per; o += 256) acc += w[o];
        }
        if (PROD) {   // the producer (a matmul's output rows): contiguous slices of tb[0], one per writing thread
            const int np = PROD == 1 ? 1 : PROD == 2 ? (NT >= 4 ? NT / 4 : NT) : NT;
            if (tid < np) { const int a = (int) ((int64_t) NE * tid / np), b = (int) ((int64_t) NE * (tid + 1) / np); for (int i = a; i < b; i++) tb[0][i] = (float) (it + i); }
        }
        bar(tid, &ls);
        if (tid == 0) {
            if (PF) for (int i = 0; i < NE; i += 64) __builtin_prefetch(tb[0] + i, 0, 3);
            if (WARM) for (int k = 0; k <= L; k++) for (int i = 0; i < NE; i += 16) acc += tb[k][i];
            const uint64_t t0 = now();
            for (int k = 0; k < L; k++) ops[k & 3](tb[k + 1], tb[k], NE);
            const uint64_t t1 = now();
            if (it >= 0 && nres < 1024) res_ns[nres++] = (double) (t1 - t0) * tick_ns() / L;
        }
        bar(tid, &ls);
    }
    sink = acc;
    return NULL;
}

static void * touch(void * p) {   // first touch of each thread's weight slice by that thread (CMG-local pages)
    const int tid = (int) (intptr_t) p;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(tid, &cs); sched_setaffinity(0, sizeof cs, &cs);
    memset(wbuf[tid], 1, wsz / NT);
    return NULL;
}

static int cmpd(const void * a, const void * b) { double x = *(const double *) a, y = *(const double *) b; return (x > y) - (x < y); }

int main(int argc, char ** argv) {
    if (argc > 1) NT = atoi(argv[1]);
    const size_t PG = (size_t) sysconf(_SC_PAGESIZE);
    wsz = (size_t) 1024 << 20; if (getenv("BT_SMALL")) wsz = (size_t) 64 << 20;   // up to 1 GB streamed per step
    float * pages = aligned_alloc(PG, (MAXL + 1) * PG);
    float * packed = aligned_alloc(PG, PG > (MAXL + 1) * N * 4 ? PG : (size_t) (MAXL + 1) * N * 4);
    memset(pages, 0, (MAXL + 1) * PG); memset(packed, 0, PG > (MAXL + 1) * N * 4 ? PG : (size_t) (MAXL + 1) * N * 4);
    // weights: each thread's slice first touched by the thread that streams it (allocated once here, touched in a warm-up)
    for (int t = 0; t < NT; t++) wbuf[t] = aligned_alloc(PG, wsz / NT + PG);
    { pthread_t th[64]; for (int t = 0; t < NT; t++) pthread_create(&th[t], NULL, touch, (void *) (intptr_t) t); for (int t = 0; t < NT; t++) pthread_join(th[t], NULL); }
    printf("page %zu B, threads %d, tiny ops of 256 and 2048 floats, thread 0 alone, others at a barrier\n", PG, NT);
    printf("elems,streamed_MB,layout,warm,chain_len,ns_per_op_median,ns_per_op_p10,ns_per_op_p90\n");
    const size_t Ss[] = { 0, 8, 64, 512, 1024 }; const int nS = getenv("BT_SMALL") ? 3 : 5;
    const int first = !getenv("BT_PROD_ONLY");   // BT_PROD_ONLY=1: only the producer table
    for (int ni = 0; ni < 2 * first; ni++) for (int li = 0; li < 2; li++) for (int warm = 0; warm < 2; warm++) for (int si = 0; si < nS; si++) {
        NE = ni ? 2048 : 256;
        L = 8; WARM = warm; S = Ss[si] << 20;
        // in "packed" the 9 buffers (72 KB) do not fit one 64 KiB page: use 2048 floats with 8 buffers per page, overlapping is fine
        for (int k = 0; k <= L; k++) tb[k] = li == 0 ? (float *) ((char *) pages + (size_t) k * PG) : packed + (size_t) (k % 8) * N;
        nres = 0; atomic_store(&sense, 0);
        pthread_t th[64];
        for (int t = 0; t < NT; t++) pthread_create(&th[t], NULL, worker, (void *) (intptr_t) t);
        for (int t = 0; t < NT; t++) pthread_join(th[t], NULL);
        qsort(res_ns, nres, sizeof(double), cmpd);
        printf("%d,%zu,%s,%d,%d,%.0f,%.0f,%.0f\n", NE, Ss[si], li == 0 ? "pages" : "packed", warm, L, res_ns[nres / 2], res_ns[nres / 10], res_ns[9 * nres / 10]);
        fflush(stdout);
    }
    // does the input's producer matter? one op reading a buffer that 1 thread / one CMG / all 48 threads wrote just before
    // (dirty lines in the writers' L2: other CMGs' lines come over the ring), 64 MB streamed first; with and without a prefetch
    printf("elems,producer,prefetch,ns_first_op_median,p10,p90\n");
    const char * pn[4] = { "none", "thread0", "cmg0", "all48" };
    for (int ni = 0; ni < 3; ni++) for (int prod = 0; prod < 4; prod++) for (int pf = 0; pf < 2; pf++) {
        NE = ni == 0 ? 256 : ni == 1 ? 2048 : 4096;
        static float * big; if (!big) { big = aligned_alloc(PG, 2 * 65536); memset(big, 0, 2 * 65536); }   // input and output in separate 64 KiB
        tb[0] = big; tb[1] = big + 16384;
        L = 1; WARM = 0; S = (size_t) 64 << 20; PROD = prod; PF = pf;
        nres = 0; atomic_store(&sense, 0);
        pthread_t th[64];
        for (int t = 0; t < NT; t++) pthread_create(&th[t], NULL, worker, (void *) (intptr_t) t);
        for (int t = 0; t < NT; t++) pthread_join(th[t], NULL);
        qsort(res_ns, nres, sizeof(double), cmpd);
        printf("%d,%s,%d,%.0f,%.0f,%.0f\n", NE, pn[prod], pf, res_ns[nres / 2], res_ns[nres / 10], res_ns[9 * nres / 10]);
        fflush(stdout);
    }
    return 0;
}
