// Cost of one small decode op in isolation: instructions and cycles per node on one thread, warm data, no barriers.
// Each case is a graph of 64 independent copies of one op (own inputs), computed by the CPU backend on 1 thread; perf counters
// (cycles, instructions) around 20 graph computes, divided by 20 * 64. The SCALE[1] row is the per-node floor (graph loop + dispatch).
// Answers: does a decode MUL / ADD / SCALE / SILU / SIGMOID / SOFT_MAX of these exact shapes execute ~15K instructions on its own,
// as the decode counters show on thread 0 (MUL 10.9K cycles at IPC 1.36), or does that cost appear only inside the real graph?
// Build: clang++ -O2 -mcpu=a64fx -std=c++17 -Iggml/include bench-ops.cpp libggml.a libggml-cpu.a libggml-base.a -fopenmp -ldl -lm
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <functional>
#include <random>
#include <vector>
#if defined(__linux__)
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include <chrono>

struct counters { int fd_cyc = -1, fd_ins = -1; };
static int perf_open(uint64_t cfg, int group) {
#if defined(__linux__)
    perf_event_attr a; memset(&a, 0, sizeof a);
    a.type = PERF_TYPE_HARDWARE; a.size = sizeof a; a.config = cfg; a.disabled = group < 0; a.exclude_kernel = 1; a.exclude_hv = 1;
    return (int) syscall(__NR_perf_event_open, &a, 0, -1, group, 0);
#else
    (void) cfg; (void) group; return -1;
#endif
}
static uint64_t rd(int fd) { uint64_t v = 0; if (fd >= 0 && read(fd, &v, sizeof v) != sizeof v) v = 0; return v; }

int main() {
    std::mt19937 rng(1); std::uniform_real_distribution<float> U(-2.f, 2.f);
    const int K = 64, R = 20;
    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be, 1);
    counters pc; pc.fd_cyc = perf_open(PERF_COUNT_HW_CPU_CYCLES, -1); pc.fd_ins = perf_open(PERF_COUNT_HW_INSTRUCTIONS, pc.fd_cyc);
    if (pc.fd_cyc < 0 || pc.fd_ins < 0) printf("perf_event_open failed: wall time only\n");
    using B = std::function<ggml_tensor *(ggml_context *)>;
    auto t1 = [](ggml_context * c, int64_t a, int64_t b = 1) { return ggml_new_tensor_2d(c, GGML_TYPE_F32, a, b); };
    struct C { const char * name; B f; };
    std::vector<C> cases = {
        {"SCALE[1] (per-node floor)",       [&](ggml_context * c) { return ggml_scale(c, t1(c, 1), 0.5f); }},
        {"MUL[2048] x scalar[1]",            [&](ggml_context * c) { return ggml_mul(c, t1(c, 2048), t1(c, 1)); }},
        {"MUL[4096] x [4096]",               [&](ggml_context * c) { return ggml_mul(c, t1(c, 4096), t1(c, 4096)); }},
        {"MUL[128x32] x [128x32]",           [&](ggml_context * c) { return ggml_mul(c, t1(c, 128, 32), t1(c, 128, 32)); }},
        {"MUL[128x32] x [1x32]",             [&](ggml_context * c) { return ggml_mul(c, t1(c, 128, 32), t1(c, 1, 32)); }},
        {"MUL[32] x [32]",                   [&](ggml_context * c) { return ggml_mul(c, t1(c, 32), t1(c, 32)); }},
        {"MUL[2048x4] x [2048x4]",           [&](ggml_context * c) { return ggml_mul(c, t1(c, 2048, 4), t1(c, 2048, 4)); }},
        {"ADD[2048] + [2048]",               [&](ggml_context * c) { return ggml_add(c, t1(c, 2048), t1(c, 2048)); }},
        {"ADD[32] + [32]",                   [&](ggml_context * c) { return ggml_add(c, t1(c, 32), t1(c, 32)); }},
        {"ADD[128] + [128]",                 [&](ggml_context * c) { return ggml_add(c, t1(c, 128), t1(c, 128)); }},
        {"SCALE[260]",                       [&](ggml_context * c) { return ggml_scale(c, t1(c, 260), 0.5f); }},
        {"SCALE[128x16]",                    [&](ggml_context * c) { return ggml_scale(c, t1(c, 128, 16), 0.5f); }},
        {"SCALE[4]",                         [&](ggml_context * c) { return ggml_scale(c, t1(c, 4), 0.5f); }},
        {"SILU[256]",                        [&](ggml_context * c) { return ggml_silu(c, t1(c, 256)); }},
        {"SIGMOID[4]",                       [&](ggml_context * c) { return ggml_sigmoid(c, t1(c, 4)); }},
        {"SIGMOID[1]",                       [&](ggml_context * c) { return ggml_sigmoid(c, t1(c, 1)); }},
        {"SIGMOID[1x32]",                    [&](ggml_context * c) { return ggml_sigmoid(c, t1(c, 1, 32)); }},
        {"SOFTPLUS[32]",                     [&](ggml_context * c) { return ggml_softplus(c, t1(c, 32)); }},
        {"SOFT_MAX[256]",                    [&](ggml_context * c) { return ggml_soft_max(c, t1(c, 256)); }},
        {"CONT[4096] from [128x32] transposed", [&](ggml_context * c) { return ggml_cont(c, ggml_transpose(c, t1(c, 32, 128))); }},
    };
    printf("op,instr_per_node,cycles_per_node,ns_per_node\n");
    for (auto & cs : cases) {
        ggml_init_params ip = { 256 << 20, nullptr, false };
        ggml_context * c = ggml_init(ip);
        ggml_cgraph * g = ggml_new_graph(c);
        for (int k = 0; k < K; k++) ggml_build_forward_expand(g, cs.f(c));
        for (ggml_tensor * t = ggml_get_first_tensor(c); t; t = ggml_get_next_tensor(c, t))
            if (t->op == GGML_OP_NONE && t->type == GGML_TYPE_F32 && t->data) for (int64_t i = 0; i < ggml_nelements(t); i++) ((float *) t->data)[i] = U(rng);
        ggml_backend_graph_compute(be, g);   // warm-up
        uint64_t c0 = rd(pc.fd_cyc), i0 = rd(pc.fd_ins);
        if (pc.fd_cyc >= 0) { ioctl(pc.fd_cyc, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP); c0 = rd(pc.fd_cyc); i0 = rd(pc.fd_ins); }
        auto w0 = std::chrono::steady_clock::now();
        for (int r = 0; r < R; r++) ggml_backend_graph_compute(be, g);
        auto w1 = std::chrono::steady_clock::now();
        const uint64_t c1 = rd(pc.fd_cyc), i1 = rd(pc.fd_ins);
        if (pc.fd_cyc >= 0) ioctl(pc.fd_cyc, PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP);
        const double n = (double) R * K;
        printf("%s,%.0f,%.0f,%.0f\n", cs.name, (i1 - i0) / n, (c1 - c0) / n, std::chrono::duration<double, std::nano>(w1 - w0).count() / n);
        fflush(stdout);
        ggml_free(c);
    }
    ggml_backend_free(be);
    return 0;
}
