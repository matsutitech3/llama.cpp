// bench-moe-persist: one MoE FFN sublayer at decode (one token), Qwen4-35B-A3B shape, as
//   (a) the ggml graph the model builds (router, softmax, top-k, weights, gate/up MUL_MAT_ID + SwiGLU, down, weighted sum,
//       shared expert with its sigmoid gate) on the CPU backend with SDOT weights, a 48-thread pool;
//   (b) the persistent pass ggml_sdot_moe_decode on 48 pinned threads (stage 1 of the static decode engine).
// NL layers of random Q4_G64 weights (453 MB each) and NX inputs rotate, so every call reads its experts from memory as in a
// real token. Prints us per sublayer, the bytes it must read, the effective bandwidth, and (a) vs (b) on the same layer and x.
//   bench-moe-persist [NL=8] [reps=400] [nth=48]      (BMP_SMALL=1: K 512, F 128, 32 experts, for an emulator)
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "../../ggml/src/ggml-cpu/sdot/sdot.h"
#include "ggml-backend.h"
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <sys/resource.h>
#include <vector>
#include <pthread.h>
#include <sched.h>

static int64_t K = 2048, F = 512, E = 256, NU = 8, FS = 512;
static const int64_t NX = 16;
static const ggml_type WT = GGML_TYPE_Q4_G64;
static std::mt19937 rng(5);

// random but well-formed Q4_G64 rows: per 64 values fp16 d, fp16 m (<= 0), 32 bytes of nibbles
static std::vector<uint8_t> rand_q(int64_t n_rows, int64_t ncol) {
    const size_t rb = ggml_row_size(WT, ncol);
    std::vector<uint8_t> v(rb * n_rows);
    uint64_t z = rng() | ((uint64_t) rng() << 32) | 1;   // xorshift: the mt19937-per-byte fill took 78 s for 8 layers
    auto nx = [&z] { z ^= z << 13; z ^= z >> 7; z ^= z << 17; return z; };
    ggml_fp16_t dv[8]; for (int i = 0; i < 8; i++) dv[i] = ggml_fp32_to_fp16(0.004f + 0.002f * i / 7.0f);
    const ggml_fp16_t m = ggml_fp32_to_fp16(-0.03f);
    for (int64_t r = 0; r < n_rows; r++) {
        uint8_t * row = v.data() + r * rb;
        for (int64_t blk = 0; blk < ncol / 64; blk++) {
            uint8_t * p = row + blk * 36;
            uint64_t q[4] = { nx(), nx(), nx(), nx() };
            memcpy(p, &dv[q[0] & 7], 2); memcpy(p + 2, &m, 2);
            memcpy(p + 4, q, 32);
        }
    }
    return v;
}

struct layer {
    ggml_context * cw = nullptr; ggml_backend_buffer_t bw = nullptr, bf = nullptr;
    ggml_tensor * router, * gate, * up, * down, * sg, * su, * sd, * sgi;
    ggml_tensor * gu = nullptr;   // BMP_MERGED=1: the merged gate_up [K, 2F, E] (per expert: gate rows, then up rows)
};

static layer make_layer(ggml_backend_buffer_type_t bs) {
    layer L;
    ggml_init_params ip = { 64 * ggml_tensor_overhead(), nullptr, true };
    L.cw = ggml_init(ip);
    ggml_context * cf = ggml_init(ip);
    L.gate = ggml_new_tensor_3d(L.cw, WT, K, F, E); L.up = ggml_new_tensor_3d(L.cw, WT, K, F, E); L.down = ggml_new_tensor_3d(L.cw, WT, F, K, E);
    L.sg = ggml_new_tensor_2d(L.cw, WT, K, FS); L.su = ggml_new_tensor_2d(L.cw, WT, K, FS); L.sd = ggml_new_tensor_2d(L.cw, WT, FS, K);
    L.router = ggml_new_tensor_2d(cf, GGML_TYPE_F32, K, E); L.sgi = ggml_new_tensor_2d(cf, GGML_TYPE_F32, K, 1);
    L.bw = ggml_backend_alloc_ctx_tensors_from_buft(L.cw, bs);
    L.bf = ggml_backend_alloc_ctx_tensors_from_buft(cf, ggml_backend_cpu_buffer_type());
    const bool merged = getenv("BMP_MERGED") && atoi(getenv("BMP_MERGED"));
    ggml_context * cm = nullptr;
    if (merged) { cm = ggml_init(ip); L.gu = ggml_new_tensor_3d(cm, WT, K, 2 * F, E); ggml_backend_alloc_ctx_tensors_from_buft(cm, bs); }
    std::vector<uint8_t> qg, qu;
    for (ggml_tensor * t : { L.gate, L.up, L.down, L.sg, L.su, L.sd }) {
        const int64_t rows = t->ne[1] * t->ne[2];
        // the SDOT upload drops the source pages after converting: one fresh vector per tensor
        std::vector<uint8_t> q = rand_q(rows, t->ne[0]);
        if (merged && t == L.gate) qg = q;
        if (merged && t == L.up) qu = q;
        ggml_backend_tensor_set(t, q.data(), 0, q.size());
    }
    if (merged) {
        const size_t eb = qg.size() / E;
        std::vector<uint8_t> m(2 * qg.size());
        for (int64_t e = 0; e < E; e++) { memcpy(m.data() + 2 * e * eb, qg.data() + e * eb, eb); memcpy(m.data() + (2 * e + 1) * eb, qu.data() + e * eb, eb); }
        ggml_backend_tensor_set(L.gu, m.data(), 0, m.size());
    }
    std::normal_distribution<float> nd(0.f, 0.03f);
    std::vector<float> r(K * E); for (auto & v : r) v = nd(rng);
    ggml_backend_tensor_set(L.router, r.data(), 0, r.size() * 4);
    std::vector<float> s(K); for (auto & v : s) v = nd(rng);
    ggml_backend_tensor_set(L.sgi, s.data(), 0, s.size() * 4);
    return L;
}

// the graph of build_moe_ffn (softmax gating, weights normalized over the selected) plus the gated shared expert
struct gbuilt { ggml_context * ctx; ggml_cgraph * gf; ggml_tensor * x, * out; };
static gbuilt build_graph(const layer & L, float w_scale) {
    ggml_init_params ip = { (size_t) 64 << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
    ggml_tensor * logits = ggml_mul_mat(ctx, L.router, x);
    ggml_tensor * probs = ggml_soft_max(ctx, logits);
    ggml_tensor * sel = ggml_argsort_top_k(ctx, probs, NU);
    ggml_tensor * w = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, E, 1), sel);
    w = ggml_reshape_2d(ctx, w, NU, 1);
    w = ggml_div(ctx, w, ggml_sum_rows(ctx, w));
    w = ggml_scale(ctx, w, w_scale);
    w = ggml_reshape_3d(ctx, w, 1, NU, 1);
    ggml_tensor * x3 = ggml_reshape_3d(ctx, x, K, 1, 1);
    ggml_tensor * gt = ggml_mul_mat_id(ctx, L.gate, x3, sel);
    ggml_tensor * upv = ggml_mul_mat_id(ctx, L.up, x3, sel);
    ggml_tensor * h = ggml_swiglu_split(ctx, gt, upv);
    ggml_tensor * dn = ggml_mul_mat_id(ctx, L.down, h, sel);
    dn = ggml_mul(ctx, dn, w);
    ggml_tensor * moe = ggml_view_2d(ctx, dn, K, 1, dn->nb[2], 0);
    for (int i = 1; i < NU; i++) moe = ggml_add(ctx, moe, ggml_view_2d(ctx, dn, K, 1, dn->nb[2], i * dn->nb[1]));
    ggml_tensor * sh = ggml_mul_mat(ctx, L.sd, ggml_swiglu_split(ctx, ggml_mul_mat(ctx, L.sg, x), ggml_mul_mat(ctx, L.su, x)));
    ggml_tensor * sgate = ggml_sigmoid(ctx, ggml_mul_mat(ctx, L.sgi, x));
    ggml_tensor * out = ggml_add(ctx, moe, ggml_mul(ctx, sh, sgate));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    return { ctx, gf, x, out };
}

static void pin(int cpu) {
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s);
    pthread_setaffinity_np(pthread_self(), sizeof(s), &s);
}

int main(int argc, char ** argv) {
    const int NL = argc > 1 ? atoi(argv[1]) : 8, reps = argc > 2 ? atoi(argv[2]) : 400, nth = argc > 3 ? atoi(argv[3]) : 48;
    const float w_scale = 1.0f;
    if (getenv("BMP_SMALL")) { K = 512; F = 128; E = 32; FS = 128; }   // emulator-sized check
    ggml_time_init();
    ggml_backend_buffer_type_t bs = ggml_backend_cpu_sdot_buffer_type();
    if (!bs) { printf("no SDOT buffer type\nFAILED\n"); return 1; }
    const int64_t t_load = ggml_time_us();
    std::vector<layer> Ls; for (int l = 0; l < NL; l++) Ls.push_back(make_layer(bs));
    std::vector<std::vector<float>> xs(NX, std::vector<float>(K));
    std::normal_distribution<float> nx(0.f, 1.f);
    for (auto & x : xs) for (auto & v : x) v = nx(rng);
    printf("setup: %d layers of %.0f MB in %.1f s\n", NL, (3.0 * K * F * E + 3.0 * K * FS) * 36 / 64 / 1e6, (ggml_time_us() - t_load) / 1e6);
    const double bytes = (double) K * E * 4 + K * 4 + (double) NU * 3 * K * F * 36 / 64 + 3.0 * K * FS * 36 / 64;
    printf("bytes per sublayer: %.2f MB (router F32 %.2f MB, 8 routed experts %.2f MB, shared expert %.2f MB); at 900 GB/s: %.1f us\n",
           bytes / 1e6, K * E * 4 / 1e6, NU * 3.0 * K * F * 36 / 64 / 1e6, 3.0 * K * FS * 36 / 64 / 1e6, bytes / 900e3);

    // thread i -> cpu. spread (default): the kernels' group g = i / (nth/4) sits on CMG g (cores 12g ..), so 36 threads are
    // 9 per CMG and every HBM stack is used; packed (BMP_PIN=packed): cpu i, so 36 threads fill CMGs 0-2 and the kernels'
    // group 3 runs on CMG 2 (what -t 36 without a spread cpumask does)
    const bool packed = getenv("BMP_PIN") && !strcmp(getenv("BMP_PIN"), "packed");
    const int gsz4 = nth % 4 == 0 ? nth / 4 : nth;
    auto cpu_of = [&](int i) { return (packed || nth % 4 != 0 || nth > 48) ? i : (i / gsz4) * 12 + i % gsz4; };
    printf("pinning: %s (cpus", packed || nth % 4 != 0 ? "packed" : "spread");
    for (int i = 0; i < nth; i += std::max(1, gsz4)) printf(" %d-%d", cpu_of(i), cpu_of(std::min(nth, i + gsz4) - 1));
    printf(")\n");

    // (a) graph
    std::vector<gbuilt> gs; for (auto & L : Ls) gs.push_back(build_graph(L, w_scale));
    ggml_threadpool_params tpp = ggml_threadpool_params_default(nth);
    for (int i = 0; i < nth; i++) tpp.cpumask[cpu_of(i)] = true;   // strict: thread i takes the i-th set cpu
    tpp.strict_cpu = true; tpp.poll = 100;
    ggml_threadpool * tp = ggml_threadpool_new(&tpp);
    std::vector<ggml_cplan> plans; std::vector<std::vector<uint8_t>> works;
    for (auto & g : gs) { plans.push_back(ggml_graph_plan(g.gf, nth, tp)); works.emplace_back(plans.back().work_size + 64); plans.back().work_data = works.back().data(); }
    auto run_graph = [&](int l, int xi) { memcpy(gs[l].x->data, xs[xi].data(), K * 4); ggml_graph_compute(gs[l].gf, &plans[l]); };
    for (int r = 0; r < 2 * NL; r++) run_graph(r % NL, r % NX);
    rusage ru0, ru1; getrusage(RUSAGE_SELF, &ru0);
    std::vector<double> gcall(reps);
    int64_t t0 = ggml_time_us();
    for (int r = 0; r < reps; r++) { const int64_t a = ggml_time_us(); run_graph(r % NL, r % NX); gcall[r] = (double) (ggml_time_us() - a); }
    const double us_graph = (double) (ggml_time_us() - t0) / reps;
    std::vector<float> y_graph0(K); run_graph(1 % NL, 3); memcpy(y_graph0.data(), gs[1 % NL].out->data, K * 4);

    // (a2) the engine as one graph node (internal op GGML_SDOT_MOE_OP_ID) on the same pool, as the model builds it
    {
        const bool merged = Ls[0].gu != nullptr;
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        std::vector<gbuilt> os; std::vector<ggml_cplan> op; std::vector<std::vector<uint8_t>> ow;
        bool sup = true;
        for (auto & L : Ls) {
            ggml_init_params ip = { (size_t) 1 << 20, nullptr, false };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
            ggml_tensor * args[9] = { x, L.router, merged ? L.gu : L.gate, L.down, L.sg, L.su, L.sd, L.sgi, merged ? nullptr : L.up };
            ggml_tensor * node = ggml_custom_4d(ctx, GGML_TYPE_F32, K, 1, 1, 1, args, merged ? 8 : 9, nullptr, GGML_N_TASKS_MAX, (void *) GGML_SDOT_MOE_OP_ID);
            node->op_params[GGML_INTERNAL_OP_PARAMS] = (int32_t) NU;
            memcpy(&node->op_params[GGML_INTERNAL_OP_PARAMS + 1], &w_scale, sizeof(float));
            sup = sup && ggml_backend_dev_supports_op(cpu, node);
            ggml_cgraph * gf = ggml_new_graph(ctx); ggml_build_forward_expand(gf, node);
            os.push_back({ ctx, gf, x, node });
        }
        printf("engine op (%s gate/up): CPU device supports_op %s\n", merged ? "merged" : "separate", sup ? "yes" : "NO");
        if (!sup) { printf("FAILED\n"); return 1; }
        for (auto & g : os) { op.push_back(ggml_graph_plan(g.gf, nth, tp)); ow.emplace_back(op.back().work_size + 64); op.back().work_data = ow.back().data(); }
        auto run_op = [&](int l, int xi) { memcpy(os[l].x->data, xs[xi].data(), K * 4); ggml_graph_compute(os[l].gf, &op[l]); };
        for (int r = 0; r < 2 * NL; r++) run_op(r % NL, r % NX);
        std::vector<double> d(reps);
        const int64_t t1 = ggml_time_us();
        for (int r = 0; r < reps; r++) { const int64_t a = ggml_time_us(); run_op(r % NL, r % NX); d[r] = (double) (ggml_time_us() - a); }
        const double us_op = (double) (ggml_time_us() - t1) / reps;
        run_op(1 % NL, 3);
        double se = 0, sr = 0;
        for (int64_t i = 0; i < K; i++) { const double e = ((float *) os[1 % NL].out->data)[i] - y_graph0[i]; se += e * e; sr += (double) y_graph0[i] * y_graph0[i]; }
        std::sort(d.begin(), d.end());
        printf("engine op node:                      %8.1f us per sublayer  %6.1f GB/s  (%.2fx graph); p50 %.1f p99 %.1f max %.1f us; "
               "vs graph relative RMS %.2e %s\n", us_op, bytes / us_op / 1e3, us_graph / us_op, d[reps / 2], d[std::min(reps - 1, reps * 99 / 100)],
               d[reps - 1], std::sqrt(se / sr), std::sqrt(se / sr) < 1e-3 ? "OK" : "FAIL");
        if (!(std::sqrt(se / sr) < 1e-3)) { printf("FAILED\n"); return 1; }
    }
    getrusage(RUSAGE_SELF, &ru1);
    const long g_inv = ru1.ru_nivcsw - ru0.ru_nivcsw, g_vol = ru1.ru_nvcsw - ru0.ru_nvcsw, g_flt = ru1.ru_minflt - ru0.ru_minflt + ru1.ru_majflt - ru0.ru_majflt;
    {
        std::vector<double> d = gcall; std::sort(d.begin(), d.end()); const int n = (int) d.size();
        auto q = [&](double p) { return d[std::min(n - 1, (int) (p * n))]; };
        double sum = 0, over = 0; int nover = 0;
        for (double v : d) { sum += v; if (v > 2 * q(0.5)) { over += v - q(0.5); nover++; } }
        printf("graph per call (%d calls): min %.1f  p10 %.1f  p50 %.1f  p90 %.1f  p99 %.1f  max %.1f  mean %.1f us; "
               "calls over 2x median %d, excess %.1f%% of time\n", n, d[0], q(0.10), q(0.50), q(0.90), q(0.99), d[n - 1], sum / n,
               nover, 100.0 * over / sum);
    }
    std::vector<float> y_graph(K); run_graph(1 % NL, 3); memcpy(y_graph.data(), gs[1 % NL].out->data, K * 4);
    ggml_threadpool_free(tp);

    // (b) persistent pass on pinned threads
    ggml_sdot_moe_ctx * c = ggml_sdot_moe_ctx_new(nth);
    std::vector<ggml_sdot_moe_layer> ml(NL);
    for (int l = 0; l < NL; l++) ml[l] = { Ls[l].router, Ls[l].gate, Ls[l].up, Ls[l].down, Ls[l].sg, Ls[l].su, Ls[l].sd, Ls[l].sgi, (int) NU, w_scale };
    std::vector<float> y(K), y_pers(K);
    std::atomic<int64_t> t_start{0}, t_end{0};
    std::vector<long> inv(nth), vol(nth), mig(nth), flt(nth);
    auto body = [&](int i) {
        pin(cpu_of(i));
        for (int r = 0; r < 2 * NL; r++) ggml_sdot_moe_decode(c, &ml[r % NL], xs[r % NX].data(), y.data(), i);
        ggml_sdot_moe_barrier(c, i);
        if (i == 0) t_start = ggml_time_us();
        rusage a, b; getrusage(RUSAGE_THREAD, &a); const int cpu0 = sched_getcpu();
        for (int r = 0; r < reps; r++) ggml_sdot_moe_decode(c, &ml[r % NL], xs[r % NX].data(), y.data(), i);
        getrusage(RUSAGE_THREAD, &b);
        inv[i] = b.ru_nivcsw - a.ru_nivcsw; vol[i] = b.ru_nvcsw - a.ru_nvcsw; mig[i] = sched_getcpu() != cpu0;
        flt[i] = b.ru_minflt - a.ru_minflt + b.ru_majflt - a.ru_majflt;
        ggml_sdot_moe_barrier(c, i);
        if (i == 0) t_end = ggml_time_us();
        ggml_sdot_moe_decode(c, &ml[1 % NL], xs[3].data(), y_pers.data(), i);
        ggml_sdot_moe_barrier(c, i);
    };
    // The persistent pass runs on the OpenMP team that ran the graph, as it will inside the model. dsAA: extra std::threads
    // (BMP_STD_THREADS=1) share cores 1..n-1 with the OpenMP workers, which spin forever under OMP_WAIT_POLICY=active; the
    // scheduler then time-slices them at 10 ms (HZ=100): the 18-60 ms calls, and the switches that grow with sched_yield
    const bool std_threads = getenv("BMP_STD_THREADS") && atoi(getenv("BMP_STD_THREADS"));
#ifdef _OPENMP
    if (!std_threads) {
        int got = 0;
        #pragma omp parallel num_threads(nth)
        {
            #pragma omp single
            got = omp_get_num_threads();
        }
        if (got != nth) { printf("OpenMP team of %d, not %d\nFAILED\n", got, nth); return 1; }
        #pragma omp parallel num_threads(nth)
        body(omp_get_thread_num());
        printf("persistent pass on the OpenMP team (OMP_WAIT_POLICY=%s)\n", getenv("OMP_WAIT_POLICY") ? getenv("OMP_WAIT_POLICY") : "unset");
    } else
#endif
    {
        std::vector<std::thread> th;
        for (int i = 0; i < nth; i++) th.emplace_back(body, i);
        for (auto & t : th) t.join();
        printf("persistent pass on %d new std::threads\n", nth);
    }
    const double us_pers = (double) (t_end - t_start) / reps;
    ggml_sdot_moe_prof_print(c);
    ggml_sdot_moe_ctx_free(c);

    double md = 0, mr = 0, se = 0, sr = 0;
    for (int64_t i = 0; i < K; i++) {
        const double d = y_pers[i] - y_graph[i];
        md = std::max(md, std::fabs(d)); mr = std::max(mr, (double) std::fabs(y_graph[i])); se += d * d; sr += (double) y_graph[i] * y_graph[i];
    }
    const double rel = std::sqrt(se / sr);
    {
        long si = 0, sv = 0, mx = 0, nm = 0, sf = 0, mf = 0; int am = 0, nz = 0, af = 0;
        for (int i = 0; i < nth; i++) { si += inv[i]; sv += vol[i]; nm += mig[i]; nz += inv[i] > 0; if (inv[i] > mx) { mx = inv[i]; am = i; }
                                        sf += flt[i]; if (flt[i] > mf) { mf = flt[i]; af = i; } }
        printf("page faults in the timed loops (weights are resident: any here are NUMA-balancing hinting faults or THP work): "
               "graph process %ld; persistent threads %ld (max %ld on thread %d)\n", g_flt, sf, mf, af);
        printf("context switches in the timed loops (%d calls): graph process involuntary %ld voluntary %ld; persistent threads "
               "involuntary %ld (on %d of %d threads, max %ld on thread %d = cpu %d) voluntary %ld, moved cpu %ld\n",
               reps, g_inv, g_vol, si, nz, nth, mx, am, cpu_of(am), sv, nm);
    }
    printf("graph (ggml ops, %d-thread pool):    %8.1f us per sublayer  %6.1f GB/s\n", nth, us_graph, bytes / us_graph / 1e3);
    printf("persistent (ggml_sdot_moe_decode):   %8.1f us per sublayer  %6.1f GB/s  (%.2fx)\n", us_pers, bytes / us_pers / 1e3, us_graph / us_pers);
    printf("persistent vs graph, same layer and x: relative RMS %.2e, max |diff| %.3g of max |y| %.3g  %s\n", rel, md, mr, rel < 1e-3 ? "OK" : "FAIL");
    printf(rel < 1e-3 ? "ALL OK\n" : "FAILED\n");
    return rel < 1e-3 ? 0 : 1;
}
