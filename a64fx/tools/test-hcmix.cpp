// The stage-2 hc mix op (internal op ggml_internal_sdot_hc_mix) against the graph it replaces (qwen4exp build_hc_mix, decode, raw
// inject): RMS_NORM, MUL, MUL_MAT [hc*E -> n_lo+hc], SCALE, SILU, MUL_MAT [n_lo -> hc*E], DSV4_HC_PRE gated. Correctness at several
// thread counts; with HCMIX_BENCH=reps also the time per call of both (one-node graph vs the op graph, same pool).
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "../../ggml/src/ggml-cpu/sdot/sdot.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static std::mt19937 rng(7);
static ggml_type env_type(const char * n) {   // weights of the node: 0 q4_g64 (default), 8 q8_0, 16 bf16
    return getenv(n) && atoi(getenv(n)) == 8 ? GGML_TYPE_Q8_0 : getenv(n) && atoi(getenv(n)) == 16 ? GGML_TYPE_BF16 : GGML_TYPE_Q4_G64;
}

static std::vector<uint8_t> rand_q(ggml_type t, int64_t rows, int64_t ncol) {
    std::vector<float> f(ncol);
    std::normal_distribution<float> nd(0.f, 0.05f);
    const size_t rb = ggml_row_size(t, ncol);
    std::vector<uint8_t> v(rb * rows);
    for (int64_t r = 0; r < rows; r++) { for (auto & x : f) x = nd(rng); ggml_quantize_chunk(t, f.data(), v.data() + r * rb, 0, 1, ncol, nullptr); }
    return v;
}

static int run(int64_t E, int64_t hc, int64_t n_lo, int nth, int reps, int64_t T = 1) {
    ggml_backend_buffer_type_t bs = ggml_backend_cpu_sdot_buffer_type();
    const ggml_type WT = env_type("HCMIX_WT");
    ggml_init_params ipw = { 16 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * cw = ggml_init(ipw), * cf = ggml_init(ipw);
    ggml_tensor * wd = ggml_new_tensor_2d(cw, WT, hc * E, n_lo + hc), * wu = ggml_new_tensor_2d(cw, WT, n_lo, hc * E);
    ggml_tensor * wn = ggml_new_tensor_2d(cf, GGML_TYPE_F32, E, hc);
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, bs), bf = ggml_backend_alloc_ctx_tensors_from_buft(cf, ggml_backend_cpu_buffer_type());
    { auto q = rand_q(WT, n_lo + hc, hc * E); ggml_backend_tensor_set(wd, q.data(), 0, q.size()); }
    { auto q = rand_q(WT, hc * E, n_lo); ggml_backend_tensor_set(wu, q.data(), 0, q.size()); }
    std::normal_distribution<float> nd(1.f, 0.1f), nx(0.f, 1.f);
    std::vector<float> g(E * hc); for (auto & v : g) v = nd(rng); ggml_backend_tensor_set(wn, g.data(), 0, g.size() * 4);
    std::vector<float> xv(E * hc * T); for (auto & v : xv) v = nx(rng);
    const float eps = 1e-6f;

    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    // reference graph
    ggml_init_params ip = { (size_t) (64 + T * 200 / 1024) << 20, nullptr, false };   // T > 1: the graph path holds T x (hc*E) gates and xn
    ggml_context * c = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_3d(c, GGML_TYPE_F32, E, hc, T);
    memcpy(x->data, xv.data(), xv.size() * 4);
    ggml_tensor * xn = ggml_mul(c, ggml_rms_norm(c, x, eps), wn);
    xn = ggml_reshape_2d(c, xn, hc * E, T);
    ggml_tensor * li = ggml_mul_mat(c, wd, xn);
    ggml_tensor * lo = ggml_silu(c, ggml_scale(c, ggml_view_2d(c, li, n_lo, T, li->nb[1], 0), 1.0f / (float) hc));
    ggml_tensor * inj = ggml_cont(c, ggml_view_2d(c, li, hc, T, li->nb[1], ggml_row_size(li->type, n_lo)));
    ggml_tensor * gate = ggml_mul_mat(c, wu, lo);
    ggml_tensor * mixed = ggml_dsv4_hc_pre_gated(c, ggml_reshape_3d(c, xn, E, hc, T), ggml_reshape_3d(c, gate, E, hc, T), 1.0f / (float) hc);
    ggml_cgraph * gr = ggml_new_graph(c); ggml_build_forward_expand(gr, mixed); ggml_build_forward_expand(gr, inj);
    // the op
    ggml_tensor * args[4] = { x, wn, wd, wu };
    ggml_tensor * op = ggml_custom_4d(c, GGML_TYPE_F32, E + hc, T, 1, 1, args, 4, nullptr, GGML_N_TASKS_MAX, (void *) GGML_SDOT_HC_MIX_OP_ID);
    op->op_params[GGML_INTERNAL_OP_PARAMS] = (int32_t) hc; op->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) n_lo;
    memcpy(&op->op_params[GGML_INTERNAL_OP_PARAMS + 2], &eps, 4);
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!ggml_backend_dev_supports_op(cpu, op)) { printf("hc mix E=%lld hc=%lld n_lo=%lld: supports_op NO\nFAILED\n", (long long) E, (long long) hc, (long long) n_lo); return 1; }
    ggml_cgraph * go = ggml_new_graph(c); ggml_build_forward_expand(go, op);
    ggml_backend_graph_compute(be, gr);
    ggml_backend_graph_compute(be, go);
    const float * o = (const float *) op->data, * m = (const float *) mixed->data, * ij = (const float *) inj->data;
    double se = 0, sr = 0, si = 0, sri = 0;
    // T = 1: [E + hc]; T > 1: [E x T] mixed, then [hc x T] inject (the same for T = 1)
    for (int64_t e = 0; e < E * T; e++) { const double d = o[e] - m[e]; se += d * d; sr += (double) m[e] * m[e]; }
    for (int64_t s = 0; s < hc * T; s++) { const double d = o[E * T + s] - ij[s]; si += d * d; sri += (double) ij[s] * ij[s]; }
    const double rm = std::sqrt(se / sr), ri = std::sqrt(si / (sri + 1e-30));
    // T > 1: the down sums run in another order than the graph's matmul, so an int8 rounding tie of a silu record can flip (one in
    // ~10^5 values; emulator T=25 nth=1: 8.7e-5 against ~1e-7 elsewhere)
    {   // HASH: FNV-1a of the op's output bytes, to compare two builds or switches bit for bit
        uint64_t h = 1469598103934665603ull; const uint8_t * b = (const uint8_t *) op->data;
        for (size_t i = 0; i < (size_t) (E + hc) * T * sizeof(float); i++) { h ^= b[i]; h *= 1099511628211ull; }
        printf("HASH T=%lld nth=%d %016llx\n", (long long) T, nth, (unsigned long long) h);
    }
    const double tol = T > 1 ? 5e-4 : 1e-4;
    const bool ok = rm < tol && ri < tol;
    printf("hc mix T=%lld E=%lld hc=%lld n_lo=%lld nth=%d: mixed rel_rms %.2e inject rel_rms %.2e %s\n", (long long) T, (long long) E, (long long) hc, (long long) n_lo, nth, rm, ri, ok ? "OK" : "FAIL"); (void) 0;
    if (reps > 0) {
        for (int r = 0; r < 50; r++) { ggml_backend_graph_compute(be, gr); ggml_backend_graph_compute(be, go); }
        int64_t t0 = ggml_time_us(); for (int r = 0; r < reps; r++) ggml_backend_graph_compute(be, gr); const double tg = (double) (ggml_time_us() - t0) / reps;
        t0 = ggml_time_us(); for (int r = 0; r < reps; r++) ggml_backend_graph_compute(be, go); const double to = (double) (ggml_time_us() - t0) / reps;
        printf("HCMIX_BENCH T=%lld E=%lld hc=%lld n_lo=%lld nth=%d: graph %.1f us, op %.1f us per call (both include one graph launch)\n", (long long) T, (long long) E, (long long) hc, (long long) n_lo, nth, tg, to);
    }
    ggml_free(c); ggml_backend_free(be); ggml_backend_buffer_free(bw); ggml_backend_buffer_free(bf); ggml_free(cw); ggml_free(cf);
    return ok ? 0 : 1;
}

int main() {
    ggml_time_init();
    const int reps = getenv("HCMIX_BENCH") ? atoi(getenv("HCMIX_BENCH")) : 0;
    int bad = 0;
    if (const char * sh = getenv("HCMIX_SHAPE")) {   // E,hc,n_lo,nth,T
        long long v[5] = { 2560, 4, 320, 8, 1 }; sscanf(sh, "%lld,%lld,%lld,%lld,%lld", v, v + 1, v + 2, v + 3, v + 4);
        bad = run(v[0], v[1], v[2], (int) v[3], reps, v[4]); printf(bad ? "FAILED\n" : "ALL OK\n"); return bad;
    }
    if (getenv("HCMIX_T")) {   // prefill ubatches: HCMIX_T=t1,t2,... (the node's hc_mix_pp path)
        std::vector<int64_t> ts; for (const char * p = getenv("HCMIX_T"); *p;) { ts.push_back(atoll(p)); while (*p && *p != ',') p++; if (*p) p++; }
        const bool sm = getenv("HCMIX_SMALL") != nullptr;
        for (int64_t T : ts) for (int nth : (sm ? std::vector<int>{1, 3, 8} : std::vector<int>{1, 12, 48}))
            bad += sm ? run(256, 4, 64, nth, 0, T) : run(2048, 4, 256, nth, nth == 48 ? reps : 0, T);
        printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
        return bad != 0;
    }
    if (getenv("HCMIX_SMALL")) {
        for (int nth : {1, 3, 8}) { bad += run(256, 4, 64, nth, 0); bad += run(512, 4, 128, nth, 0); bad += run(256, 2, 64, nth, 0); }
    } else {
        for (int nth : {1, 12, 47, 48}) bad += run(2048, 4, 256, nth, nth == 48 ? reps : 0);
        bad += run(1024, 4, 128, 48, 0);
    }
    printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
    return bad != 0;
}
