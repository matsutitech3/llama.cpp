// Prefill kernel issue mix on L1-resident data (ggml_sdot_kern_bench): kern_g<8,2> itself and its loop with the nibble unpack and
// the per-32-block float epilogue switched on/off, one thread and all threads (each on its own data). TOPS counts 2 ops per MAC.
// usage: bench-kern [nth=48] [nb=64] [reps=200000]
#include "../../ggml/src/ggml-cpu/sdot/sdot.h"
#include <atomic>
#include <chrono>
#include <functional>
#include <cstdio>
#include <cstdlib>
#include <pthread.h>
#include <sched.h>
#include <thread>
#include <vector>
#include <string>
#include <cstring>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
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

int main(int argc, char ** argv) {
    const int nth = argc > 1 ? atoi(argv[1]) : 48, nb = argc > 2 ? atoi(argv[2]) : 64, reps = argc > 3 ? atoi(argv[3]) : 200000;
    const char * vn[58] = { "kern_g (real)", "SDOT + loads only", "+ unpack", "+ epilogue, no unpack", "unpack + epilogue",
                            "LANE: SDOT + LD1RQ only", "LANE TK8 NACC2 full", "LANE TK8 NACC1 full", "LANE TK6 NACC2 full",
                            "2x4 NACC1: SDOT+loads", "2x4 NACC1 full", "2x4 NACC2 full", "2x3 NACC2 full",
                            "TK8 NACC3: SDOT+loads", "TK8 NACC4: SDOT+loads", "TK12 NACC2: SDOT+loads", "SUBSCALE int MLA, float/8blk",
                            "TK12 NACC2 full, res in L1", "TK8 NACC3 full, res in L1",
                            "PK 2x12 (kern_p)", "PK 2x8", "PK 1x12", "PK 1x8", "PK 1x6", "PK 3x8", "PK 4x6", "PK 3x6", "PK 4x4",
                            "PK 2x12 shared d", "PK 2x12 shared d, no min", "PK 2x12 no float step",
                            "PK 2x12 deferred float step", "PK 2x12 FSUB, no SCVTF", "PK 2x12 pipelined float step",
                            "PK 2x11 pipelined float step", "PK 2x12 FP ops, no res load", "PK 2x12 res ld/st, no FP op",
                            "PK 2x12 FP ops batched by stage", "PK 2x8 no float step", "PK 2x8 FSUB (current)",
                            "PK 2x12 staged float step", "PK 2x8 staged float step",
                            "ASM 2x12 chain", "ASM 2x12 staged", "ASM 2x10 chain", "ASM 2x10 staged",
                            "ASM 2x12 chain, pipelined unpack", "ASM 2x12 staged, pipelined unpack", "ASM 2x10 chain, pipelined unpack",
                            "ASM 2x10 staged, pipelined unpack", "ASM 2x12 chain2 + weight L1 pf", "ASM 2x12 chain2 + pf + SCVTF first" , "ASM 2x8 chain2 pf f", "ASM 2x8 ilv (epilogue in next block)", "ASM 2x10 chain2 pf f", "ASM 2x10 ilv (epilogue in next block)" , "ASM 2x12 ASM6 + zero by load", "ASM 2x12 ASM6 + zero ld + mask AND" };
    if (getenv("BK_TP")) {   // SDOT throughput: N independent accumulators, with / without ld1rw and the unpack, one core
        cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(12, &cs); pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
        printf("== SDOT issue rate (one core): cycles per SDOT, 0.5 = both FP pipes every cycle\n");
        for (int i = 0; i < ggml_sdot_tp_count(); i++) {
            int n, ld, up; const long reps = 2000000;
            double c[2][6]; double ns = 0;
            const bool ok = pmu_run(0, c[0], [&] { ns = ggml_sdot_tp_bench(i, reps, &n, &ld, &up); });
            if (!ok) ns = ggml_sdot_tp_bench(i, reps, &n, &ld, &up);
            const double cyc = ok ? c[0][0] : ns * 1.98;
            printf("   acc %2d %-14s %-8s cycles/SDOT %.3f  FL_COMP_WAIT %s\n", n, ld ? "+ld1rw/2 SDOT" : "", up ? "+unpack" : "",
                   cyc / (reps * (double) n), ok ? (std::to_string((int) (100.0 * c[0][4] / c[0][0] + 0.5)) + "%").c_str() : "n/a");
        }
        return 0;
    }
    const int v0 = getenv("BK_FROM") ? atoi(getenv("BK_FROM")) : 0;   // BK_FROM=19: kern_p variants only
    const int v1 = getenv("BK_TO") ? atoi(getenv("BK_TO")) : 58;      // BK_TO=1: kern_g only (node check)
    const bool g64_only = getenv("BK_G64") != nullptr;                // q4_g64 layouts only (packed and pre-unpacked)
    for (int md : { 0, 2, 3 }) {   // 3: q4_g64 tiles pre-unpacked to bytes (GGML_SDOT_PK_U8), kern_p variants only
        if (g64_only && md == 0) continue;
        if (md == 3 && v1 <= 19) continue;
        printf("== %s, 16-row tile(s) x tokens x K=%d, data in L1\n", md == 3 ? "q4_g64 pre-unpacked (PK_U8)" : md == 2 ? "q4_g64" : "q4_0", nb * 32);
        for (int v = md == 3 ? (v0 > 19 ? v0 : 19) : v0; v < v1; v++) {
            const double ops = 16.0 * nb * 32 * ggml_sdot_kern_bench_tokens(v) * 2;   // per call (tiles x tokens)
            const double ns1 = ggml_sdot_kern_bench(v, md, nb, reps / 4);
            std::vector<double> ns(nth);
            std::vector<std::thread> th;
            for (int i = 0; i < nth; i++) th.emplace_back([&, i] {
                cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(i, &cs); pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
                ns[i] = ggml_sdot_kern_bench(v, md, nb, reps);
            });
            for (auto & t : th) t.join();
            double mx = 0; for (double x : ns) mx = x > mx ? x : mx;
            if (getenv("BK_PMU")) {
                cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(12, &cs); pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
                const int rp = reps / 8; double c[2][6];
                bool ok = true;
                for (int gi = 0; gi < 2 && ok; gi++) ok = pmu_run(gi, c[gi], [&] { ggml_sdot_kern_bench(v, md, nb, rp); });
                if (!ok) printf("   (BK_PMU: perf_event_open failed)\n");
                else {
                    const double n = rp + 16.0, cy = c[0][0] / n;
                    printf("      pmu %-22s cyc/call %8.0f IPC %.2f |", vn[v], cy, c[0][1] / c[0][0]);
                    for (int gi = 0; gi < 2; gi++) for (int i = gi ? 1 : 2; i < 6; i++)
                        printf(" %s %s", g_ev[gi][i].name, c[gi][i] < 0 ? "n/a" : (std::to_string((int) (100.0 * c[gi][i] / c[gi][0] + 0.5)) + "%").c_str());
                    printf("\n");
                }
            }
            printf("   %-24s 1 thread %7.1f ns/call %6.3f TOPS/core (%.0f%% of 0.4608) | %d threads %8.2f TOPS\n", vn[v], ns1, ops / ns1 / 1e3,
                   100.0 * ops / ns1 / 1e3 / 0.4608, nth, ops * nth / mx / 1e3);
        }
    }
    printf("(peak per core at 1.8 GHz: 2 pipes x 16 lanes x 4 MACs x 2 = 256 ops/cycle = 0.4608 TOPS; 48 cores 22.1 TOPS)\n");
    return 0;
}
