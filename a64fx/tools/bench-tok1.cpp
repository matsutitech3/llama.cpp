// The one-token expert kernel (kern_pair: gate + up tiles, q4_g64, K = 2048) with its weights in L1, in L2 or in HBM, for several
// prefetch policies: cycles per 256 B line. The engine's phase B takes ~53 cycles per line even when its weights are in L2 (dsZz15).
// usage: bench-tok1 [nth=48] [HBM MB per thread=48]
#include "../../ggml/src/ggml-cpu/sdot/sdot.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <cstdio>
#include <cstdlib>
#include <pthread.h>
#include <random>
#include <sched.h>
#include <thread>
#include <vector>
#include <string>
#include <cstring>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

// BK_PMU=1: A64FX cycle accounting of the 1-thread run (raw events, A64FX PMU Events spec; a code that fails to open prints n/a)
struct pmu_ev { const char * name; uint64_t code; };
static const pmu_ev g_ev[2][6] = {
    { { "cycles", 0x11 }, { "inst", 0x08 }, { "0-commit", 0x190 }, { "LD_COMP_WAIT", 0x184 }, { "FL_COMP_WAIT", 0x189 }, { "EU_COMP_WAIT", 0x188 } },
    { { "cycles", 0x11 }, { "FLA_VAL", 0x1A4 }, { "FLB_VAL", 0x1A5 }, { "LD_WAIT_L1MISS", 0x182 }, { "ROB_EMPTY_STQ", 0x18C }, { "1-commit", 0x191 } },
};
static bool pmu_run(int grp, double * out, const std::function<void()> & fn) {
    int fds[6]; int lead = -1;
    for (int i = 0; i < 6; i++) {
        perf_event_attr a; memset(&a, 0, sizeof(a)); a.size = sizeof(a); a.type = PERF_TYPE_RAW; a.config = g_ev[grp][i].code;
        a.disabled = i == 0; a.exclude_kernel = 1; a.exclude_hv = 1; a.read_format = 0;
        fds[i] = (int) syscall(SYS_perf_event_open, &a, 0, -1, lead, 0);
        if (i == 0) { if (fds[0] < 0) return false; lead = fds[0]; }
    }
    ioctl(lead, PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP); ioctl(lead, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP);
    fn();
    ioctl(lead, PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP);
    for (int i = 0; i < 6; i++) { uint64_t v = 0; out[i] = fds[i] >= 0 && read(fds[i], &v, 8) == 8 ? (double) v : -1.0; if (fds[i] >= 0) close(fds[i]); }
    return true;
}


static void pin(int c) { cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(c, &cs); pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs); }
static double now() { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct barrier { std::atomic<int> n{0}, g{0}; int t; void wait() { const int k = g.load(); if (n.fetch_add(1) == t - 1) { n = 0; g = k + 1; } else while (g.load() == k) __asm__ volatile("" ::: "memory"); } };

int main(int argc, char ** argv) {
    const int nmax = argc > 1 ? atoi(argv[1]) : 48, mb = argc > 2 ? atoi(argv[2]) : 48, nb = 64;
    const char * mn[14] = { "engine now: L2 pf 16", "no software prefetch", "L2 pf 8", "L2 pf 32", "gate tile then up tile", "L2 16 + L1 2", "L2 16 + L1 4",
                            "L2 16 + L1 8", "L2 16 into next pair", "L2 16 + L1 4, next pair", "L2 32 + L1 4, next pair", "L1 4, next pair", "L1 8, next pair", "as 9, L2 keep" };
    const size_t PW = (size_t) nb * 256, PS = (size_t) nb * 32, PAIR = 2 * (PW + PS);   // 2 x (16 KB weights + 2 KB scales)
    const double lines = 2.0 * (nb + nb / 8);
    for (int nth : { 1, nmax }) for (int lv = getenv("BT1_HBM_ONLY") ? 2 : 0; lv < 3; lv++) {
        const int np = lv == 0 ? 1 : lv == 1 ? 12 : (int) ((size_t) mb * 1024 * 1024 / PAIR);   // L2: 12 pairs = 432 KB per thread, 5.2 MB per CMG
        const int reps = lv == 0 ? 20000 : lv == 1 ? 1000 : 3;
        printf("== %s: %d tile pairs per thread (%.1f MB), %d thread(s)\n", lv == 0 ? "L1" : lv == 1 ? "L2" : "HBM", np, np * PAIR / 1048576.0, nth); fflush(stdout);
        barrier br; br.t = nth;
        std::vector<double> ns((size_t) nth * 14); std::vector<std::thread> th; double pm[14][2][6]; bool ok[14] = {};
        for (int i = 0; i < nth; i++) th.emplace_back([&, i] {
            pin(nth == 1 ? 12 : i);
            const size_t sz = (np * PAIR + (1 << 16)) & ~(size_t) 65535;
            uint8_t * p = (uint8_t *) mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            uint64_t x = 88172645463325252ull + i;
            for (size_t o = 0; o + 8 <= np * 2 * PW; o += 8) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; memcpy(p + o, &x, 8); }   // tiles first, then scales
            uint16_t * sc = (uint16_t *) (p + np * 2 * PW); for (size_t k = 0; k < (size_t) np * PS; k++) sc[k] = 0x2000;   // 2 * PS bytes per pair
            std::vector<int> ord(np); for (int k = 0; k < np; k++) ord[k] = k;
            std::mt19937 rg(7 + i); std::shuffle(ord.begin(), ord.end(), rg);
            std::vector<const uint8_t *> wq(2 * np); std::vector<const uint16_t *> ws(2 * np);
            for (int k = 0; k < np; k++) for (int r = 0; r < 2; r++) { const size_t t = (size_t) ord[k] * 2 + r; wq[2 * k + r] = p + t * PW; ws[2 * k + r] = sc + t * PS / 2; }
            alignas(256) uint8_t xr[64 * 64]; for (int k = 0; k < 64 * 64; k++) xr[k] = (uint8_t) (k * 37 % 200);
            for (int b = 0; b < 64; b++) { const float f = 0.01f; memcpy(xr + b * 64 + 36, &f, 4); memcpy(xr + b * 64 + 40, &f, 4); }
            float out[16];
            for (int m = 0; m < 14; m++) {
                ggml_sdot_pair_bench(m, wq.data(), ws.data(), np, xr, nb, out);
                br.wait(); const double t0 = now();
                for (int r = 0; r < reps; r++) ggml_sdot_pair_bench(m, wq.data(), ws.data(), np, xr, nb, out);
                ns[(size_t) i * 14 + m] = (now() - t0) / ((double) reps * np);
                for (int gi = 0; gi < 2; gi++) { br.wait(); auto f = [&] { for (int r = 0; r < reps; r++) ggml_sdot_pair_bench(m, wq.data(), ws.data(), np, xr, nb, out); };
                    if (i == 0) ok[m] = pmu_run(gi, pm[m][gi], f); else f(); }
            }
            munmap(p, sz);
        });
        for (auto & t : th) t.join();
        for (int m = 0; m < 14; m++) {
            double mean = 0, mx = 0; for (int i = 0; i < nth; i++) { const double v = ns[(size_t) i * 14 + m]; mean += v / nth; mx = std::max(mx, v); }
            printf("   %-26s %6.1f cycles/line mean, %6.1f slowest | %6.0f GB/s", mn[m], mean * 2.0 / lines, mx * 2.0 / lines, nth * lines * 256 / mean);
            if (ok[m]) { const double n = (double) reps * np * lines; printf(" | thread 0: cyc/line %5.1f inst/line %5.1f", pm[m][0][0] / n, pm[m][0][1] / n);
                for (int gi = 0; gi < 2; gi++) for (int e = gi ? 1 : 2; e < 6; e++) if (pm[m][gi][e] >= 0) printf(" %s %.0f%%", g_ev[gi][e].name, 100 * pm[m][gi][e] / pm[m][gi][0]); }
            printf("\n");
        }
        fflush(stdout);
    }
    return 0;
}
