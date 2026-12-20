// Attainable bandwidth of one decode matmul call on A64FX: 48 threads (OMP_PLACES=cores, 4 CMGs x 12) stream one matrix of S bytes,
// CMG g reads quarter g (as the sdot kernels split tiles), thread w of a CMG reads 1/12 of that quarter, then a barrier; the matrices
// rotate over >= 512 MB so every call reads DRAM. Placement: local (quarter g first-touched by CMG g), node0 (all first-touched by
// thread 0), interleave (64 KiB pages first-touched round-robin by CMG). Prefetch: none or software (prfm pldl2strm 8 KB ahead).
// Prints us per call and GB/s per size, placement and prefetch.
#include <arm_sve.h>
#include <omp.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <chrono>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    const int nth = omp_get_max_threads(), G = 4, gsz = nth / G;
    if (nth % 4) { printf("need a multiple of 4 threads\n"); return 1; }
    if (getenv("BENCH_NUMA_QUICK")) setenv("X", "1", 1);
    // BENCH_NUMA_SIZES=400,540 (MB): other sizes (the LM head's stream: 398 MB as q6_K, ~540 MB as int8 tiles)
    std::vector<size_t> sizes = { (size_t) 1 << 20, (size_t) 2 << 20, (size_t) 4 << 20, (size_t) 9 << 20, (size_t) 14 << 20, (size_t) 64 << 20 };
    if (const char * e = getenv("BENCH_NUMA_SIZES")) { sizes.clear(); for (const char * p = e; *p; ) { sizes.push_back((size_t) atoll(p) << 20); while (*p && *p != ',') p++; if (*p) p++; } }
    const char * pl_name[] = { "local", "node0", "interleave" };
    printf("threads=%d (%d CMGs x %d)\n", nth, G, gsz);
    printf("%10s %-10s %-4s %10s %10s\n", "size_MB", "placement", "pf", "us/call", "GB/s");
    for (size_t S : sizes) {
        const size_t total = getenv("BENCH_NUMA_QUICK") ? ((size_t) 16 << 20) : ((size_t) 512 << 20);   // QUICK: smoke test only
        const size_t R = std::max<size_t>(getenv("BENCH_NUMA_QUICK") || S >= ((size_t) 256 << 20) ? 2 : 8, total / S);
        for (int pl = 0; pl < 3; pl++) {
            std::vector<uint8_t *> mats(R);
            for (auto & m : mats) m = (uint8_t *) aligned_alloc(65536, S);
            #pragma omp parallel
            {
                const int ith = omp_get_thread_num(), g = ith / gsz;
                for (size_t r = 0; r < R; r++) {
                    uint8_t * m = mats[r];
                    if (pl == 0) { const size_t lo = S * g / G, hi = S * (g + 1) / G; if (ith % gsz == 0) memset(m + lo, 1, hi - lo); }
                    else if (pl == 1) { if (ith == 0) memset(m, 1, S); }
                    else { if (ith % gsz == 0) for (size_t o = (size_t) g * 65536; o < S; o += (size_t) G * 65536) memset(m + o, 1, std::min<size_t>(65536, S - o)); }
                }
            }
            for (int pf = 0; pf < 2; pf++) {
                double best = 1e30;
                for (int pass = 0; pass < 3; pass++) {
                    double t0 = 0, t1 = 0;
                    #pragma omp parallel
                    {
                        const int ith = omp_get_thread_num(), g = ith / gsz, w = ith % gsz;
                        const size_t lo = S * g / G, hi = S * (g + 1) / G;
                        const size_t a = (lo + (hi - lo) * w / gsz) & ~(size_t) 255, b = (lo + (hi - lo) * (w + 1) / gsz) & ~(size_t) 255;
                        const svbool_t p8 = svptrue_b8();
                        svuint8_t acc = svdup_n_u8(0);
                        #pragma omp barrier
                        #pragma omp single
                        t0 = now();
                        for (size_t r = 0; r < R; r++) {
                            const uint8_t * m = mats[r];
                            for (size_t o = a; o < b; o += 256) {
                                if (pf && o + 8192 < b) __asm__ volatile("prfm pldl2strm, [%0]" :: "r"(m + o + 8192));
                                acc = sveor_u8_x(p8, acc, svld1_u8(p8, m + o));
                                acc = sveor_u8_x(p8, acc, svld1_u8(p8, m + o + 64));
                                acc = sveor_u8_x(p8, acc, svld1_u8(p8, m + o + 128));
                                acc = sveor_u8_x(p8, acc, svld1_u8(p8, m + o + 192));
                            }
                            #pragma omp barrier
                        }
                        #pragma omp single
                        t1 = now();
                        if (svmaxv_u8(p8, acc) == 255 && ith == 999) printf("x");
                    }
                    best = std::min(best, t1 - t0);
                }
                printf("%10.1f %-10s %-4s %10.2f %10.1f\n", S / 1048576.0, pl_name[pl], pf ? "sw" : "hw", best / R * 1e6, (double) S * R / best / 1e9);
            }
            for (auto & m : mats) free(m);
        }
    }
    return 0;
}
