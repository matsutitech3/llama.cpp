// the byte kernels of k128.inc alone: against plain C on one thread, then TOPS with all threads, weights in L1, in L2 and streamed from memory. usage: bench-k128 [threads=48]
#include <arm_sve.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
#include <sched.h>
#include "../../ggml/src/ggml-cpu/sdot/k128.inc"
int main(int argc, char ** argv) {
    const int nth = argc > 1 ? atoi(argv[1]) : 48; int bad = 0;
    for (int TK = 1; TK <= 12; TK++) {
        const int n = 3; std::mt19937 g(TK); std::vector<int8_t> w(n * 4096), x(n * 132 * TK); std::vector<float> s(n * 32), r(TK * 32, 1.0f), q(TK * 32, 1.0f);
        for (auto & v : w) v = (int) (g() % 255) - 127; for (auto & v : x) v = (int) (g() % 255) - 127; for (auto & v : s) v = 1e-4f * (1 + g() % 9);
        for (int c = 0; c < n; c++) for (int t = 0; t < TK; t++) { const float f = 0.01f * (1 + g() % 9); memcpy(&x[(t * n + c) * 132 + 128], &f, 4); }
        for (int c = 0; c < n; c++) for (int t = 0; t < TK; t++) for (int i = 0; i < 32; i++) { int a = 0; for (int j = 0; j < 32; j++) for (int k = 0; k < 4; k++) a += w[c * 4096 + j * 128 + i * 4 + k] * x[(t * n + c) * 132 + j * 4 + k];
            float f; memcpy(&f, &x[(t * n + c) * 132 + 128], 4); q[t * 32 + i] += (float) a * s[c * 32 + i] * f; }
        const int8_t * xr[12]; for (int t = 0; t < TK; t++) xr[t] = &x[t * n * 132]; g_k128[TK - 1](w.data(), s.data(), xr, r.data(), n, 1024); double e = 0, m = 0; for (size_t i = 0; i < r.size(); i++) { e += (r[i] - q[i]) * (double) (r[i] - q[i]); m += q[i] * (double) q[i]; } if (!(sqrt(e / m) < 1e-5)) { bad++; printf("TK %d: rel %g\n", TK, sqrt(e / m)); }
    }
    printf(bad ? "FAILED %d\n" : "kernels OK\n", bad); if (nth <= 0) return bad != 0;
    struct { const char * nm; int n; size_t set; } md[] = { { "K 640, L1", 5, 1 }, { "K 2560, L2", 20, 1 }, { "K 640, memory", 5, 1600 }, { "K 2560, memory", 20, 400 } };
    for (auto & c : md) for (int pf : { 0, 512, 1024, 2048 }) { if (c.set == 1 && pf) continue; printf("%-16s ahead %4d B:", c.nm, pf);
        for (int TK : { 1, 2, 4, 6, 8, 9, 10, 11, 12 }) {
            std::atomic<int> rdy{0}; std::vector<double> tm(nth); std::vector<std::thread> th; const long it = (c.set == 1 ? 40000L : 3200L) * 5 / c.n;
            for (int k = 0; k < nth; k++) th.emplace_back([&, k] {
                cpu_set_t cs; CPU_ZERO(&cs); cpu_set_t all; sched_getaffinity(0, sizeof all, &all); int cn = 0, cpu = 0; for (int i = 0; i < 1024; i++) if (CPU_ISSET(i, &all)) { if (cn++ == k) cpu = i; } CPU_SET(cpu, &cs); sched_setaffinity(0, sizeof cs, &cs);
                const size_t wb = (size_t) c.n * 4096; int8_t * w = (int8_t *) aligned_alloc(65536, (wb * c.set + 65535) / 65536 * 65536 + 65536); memset(w, 3, wb * c.set); float * s = (float *) aligned_alloc(256, (size_t) c.n * 128 + 256); for (int i = 0; i < c.n * 32; i++) s[i] = 1e-6f;
                int8_t * x = (int8_t *) aligned_alloc(256, (size_t) (c.n * 132 * TK + 511) / 256 * 256); memset(x, 1, c.n * 132 * TK); alignas(256) float r[24 * 16] = {}; const int8_t * xr[12]; for (int t = 0; t < TK; t++) xr[t] = x + t * c.n * 132;
                rdy++; while (rdy.load() < nth) {} const auto t0 = std::chrono::steady_clock::now();
                for (long i = 0; i < it; i++) g_k128[TK - 1](w + (size_t) (i % c.set) * wb, s, xr, r, c.n, pf);
                tm[k] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); free(w); free(s); free(x); });
            double mx = 0; for (auto & t : th) t.join(); for (double t : tm) mx = std::max(mx, t);
            printf(" %d:%.1f", TK, 2.0 * it * c.n * 128 * 32 * TK * nth / mx * 1e-12); fflush(stdout); }
        printf("  TOPS by tokens\n"); }
    return bad != 0;
}
