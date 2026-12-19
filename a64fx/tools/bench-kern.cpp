// Prefill kernel issue mix on L1-resident data (ggml_sdot_kern_bench): kern_g<8,2> itself and its loop with the nibble unpack and
// the per-32-block float epilogue switched on/off, one thread and all threads (each on its own data). TOPS counts 2 ops per MAC.
// usage: bench-kern [nth=48] [nb=64] [reps=200000]
#include "../../ggml/src/ggml-cpu/sdot/sdot.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <pthread.h>
#include <sched.h>
#include <thread>
#include <vector>

int main(int argc, char ** argv) {
    const int nth = argc > 1 ? atoi(argv[1]) : 48, nb = argc > 2 ? atoi(argv[2]) : 64, reps = argc > 3 ? atoi(argv[3]) : 200000;
    const char * vn[42] = { "kern_g (real)", "SDOT + loads only", "+ unpack", "+ epilogue, no unpack", "unpack + epilogue",
                            "LANE: SDOT + LD1RQ only", "LANE TK8 NACC2 full", "LANE TK8 NACC1 full", "LANE TK6 NACC2 full",
                            "2x4 NACC1: SDOT+loads", "2x4 NACC1 full", "2x4 NACC2 full", "2x3 NACC2 full",
                            "TK8 NACC3: SDOT+loads", "TK8 NACC4: SDOT+loads", "TK12 NACC2: SDOT+loads", "SUBSCALE int MLA, float/8blk",
                            "TK12 NACC2 full, res in L1", "TK8 NACC3 full, res in L1",
                            "PK 2x12 (kern_p)", "PK 2x8", "PK 1x12", "PK 1x8", "PK 1x6", "PK 3x8", "PK 4x6", "PK 3x6", "PK 4x4",
                            "PK 2x12 shared d", "PK 2x12 shared d, no min", "PK 2x12 no float step",
                            "PK 2x12 deferred float step", "PK 2x12 FSUB, no SCVTF", "PK 2x12 pipelined float step",
                            "PK 2x11 pipelined float step", "PK 2x12 FP ops, no res load", "PK 2x12 res ld/st, no FP op",
                            "PK 2x12 FP ops batched by stage", "PK 2x8 no float step", "PK 2x8 FSUB (current)",
                            "PK 2x12 staged float step", "PK 2x8 staged float step" };
    const int v0 = getenv("BK_FROM") ? atoi(getenv("BK_FROM")) : 0;   // BK_FROM=19: kern_p variants only
    const int v1 = getenv("BK_TO") ? atoi(getenv("BK_TO")) : 42;      // BK_TO=1: kern_g only (node check)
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
            printf("   %-24s 1 thread %7.1f ns/call %6.3f TOPS/core (%.0f%% of 0.4608) | %d threads %8.2f TOPS\n", vn[v], ns1, ops / ns1 / 1e3,
                   100.0 * ops / ns1 / 1e3 / 0.4608, nth, ops * nth / mx / 1e3);
        }
    }
    printf("(peak per core at 1.8 GHz: 2 pipes x 16 lanes x 4 MACs x 2 = 256 ops/cycle = 0.4608 TOPS; 48 cores 22.1 TOPS)\n");
    return 0;
}
