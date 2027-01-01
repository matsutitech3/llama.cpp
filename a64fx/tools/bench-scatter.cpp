// How fast can 48 threads read short pieces of weights scattered over memory, as the experts of a mixture are? One call: every thread reads P pairs of pieces of S bytes at random places of its own
// memory node, then all wait. Against the same bytes read as one stream. With software requests D lines ahead (the next piece's first D lines asked for at the end of the one before),
// with every piece asked for at the start, and with small, 2 MB or 512 MB pages where the kernel gives them (madvise)
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <vector>
#include <arm_sve.h>
static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec * 1e-3; }
static std::atomic<int> cnt{0}, gen{0};
static inline void sync(int n) { const int g = gen.load(); if (cnt.fetch_add(1) == n - 1) { cnt = 0; gen.fetch_add(1); } else while (gen.load(std::memory_order_acquire) == g) __asm__ volatile("yield"); }
int main() {
    const int nth = omp_get_max_threads(); const size_t per = (size_t) 320 << 20; FILE * f = fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r"); char b[200] = ""; if (f) { if (!fgets(b, sizeof b, f)) b[0] = 0; fclose(f); }
    printf("page %ld, transparent huge pages: %s", sysconf(_SC_PAGESIZE), b[0] ? b : "none\n"); if (FILE * m = fopen("/proc/meminfo", "r")) { char l[200]; while (fgets(l, sizeof l, m)) if (strstr(l, "Hugepagesize") || strstr(l, "HugePages_Total")) printf("%s", l); fclose(m); }
    for (int huge = 0; huge < 2; huge++) {
        uint8_t * base = (uint8_t *) mmap(nullptr, per * nth, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); madvise(base, per * nth, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
        #pragma omp parallel
        memset(base + per * omp_get_thread_num(), 1, per);
        for (size_t S : { (size_t) 10240, (size_t) 20480, (size_t) 40960, (size_t) 61440 }) for (int P : { 1, 3, 10 }) { printf("huge %d, %d x 2 x %zu KB a thread:", huge, P, S >> 10);
            for (int mode = 0; mode < 7; mode++) {   // 0: one stream; 1: two streams, no requests; 2 - 4: 8, 16, 32 lines ahead; 5: 16 ahead and the next piece early; 6: all asked for at the start
                const int reps = 300, D = mode == 2 ? 8 : mode == 4 ? 32 : 16; double us = 0; uint64_t sink = 0;
                #pragma omp parallel reduction(+ : sink)
                {
                    const int t = omp_get_thread_num(); const uint8_t * m = base + per * t; uint64_t r = 88172645463325252ull + t * 977; svuint32_t a = svdup_n_u32(0); double t0 = 0; const svbool_t pg = svptrue_b32();
                    for (int k = 0; k < reps; k++) {
                        const uint8_t * p[20]; for (int i = 0; i < 2 * P; i++) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; p[i] = m + r % (per / 256 - S / 256 - 64) * 256; } if (mode == 0) for (int i = 1; i < 2 * P; i++) p[i] = p[0] + (i & 1) * P * S + (i >> 1) * S; if (mode == 0 && p[0] + 2 * P * S > m + per) for (int i = 0; i < 2 * P; i++) p[i] -= 2 * P * S;
                        sync(nth); if (t == 0 && k == 0) t0 = now();
                        if (mode == 6) for (int i = 0; i < 2 * P; i++) for (size_t o = 0; o < S; o += 256) __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(p[i] + o));
                        for (int i = 0; i < 2 * P; i += 2) for (size_t o = 0; o < S; o += 256) {
                            if (mode >= 2 && mode < 6) { if (o + D * 256 < S) { __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(p[i] + o + D * 256)); __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(p[i + 1] + o + D * 256)); }
                                else if (mode == 5 && i + 2 < 2 * P) { const size_t q = o + D * 256 - S; __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(p[i + 2] + q)); __asm__ volatile("prfm pldl2keep, [%0]" :: "r"(p[i + 3] + q)); } }
                            if (o + 1024 < S) { __asm__ volatile("prfm pldl1keep, [%0]" :: "r"(p[i] + o + 1024)); __asm__ volatile("prfm pldl1keep, [%0]" :: "r"(p[i + 1] + o + 1024)); }
                            for (int z = 0; z < 2; z++) for (int q = 0; q < 4; q++) a = sveor_u32_x(pg, a, svld1_u32(pg, (const uint32_t *) (p[i + z] + o + q * 64)));
                        }
                    }
                    sync(nth); if (t == 0) us = (now() - t0) / reps; sink += svaddv_u32(pg, a);
                }
                printf(" %6.1f us (%3.0f GB/s)%s", us, 2.0 * P * S * nth / us * 1e-3, sink == 12345 ? "." : "");
            }
            printf("\n"); fflush(stdout); }
        munmap(base, per * nth);
    }
}
