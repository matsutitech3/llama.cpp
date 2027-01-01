// Stage 3 FFN half node (internal op ggml_internal_sdot_ffn_half: hc mix -> MoE + gated shared expert -> hc combine) against the
// three nodes it replaces (hc mix op, MoE op, DSV4_HC_POST_X). Correctness at several thread counts; FFNHALF_BENCH=reps also times
// both (one launch each, same pool). FFNHALF_SMALL=1: sizes for the emulator. FFNHALF_NV=1: Qwen3.8-Flash-Next's formats (NVFP4 experts
// with a factor per expert, BF16 shared expert; FFNHALF_NV=2: one factor in all, 3: one per row and expert) against the graph's matmuls.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "../../ggml/src/ggml-cpu/sdot/sdot.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static std::mt19937 rng(11);
static uint64_t xs = 88172645463325252ull;
static inline float frand(float sd) {   // fast: the full-size weights are ~0.8 G values (std::normal_distribution took minutes on A64FX)
    xs ^= xs << 13; xs ^= xs >> 7; xs ^= xs << 17;
    return sd * 3.4641f * ((float) (xs >> 40) / 16777216.0f - 0.5f);   // uniform, standard deviation sd
}
static ggml_type env_type(const char * n) {   // weights of the node: q4_g64 (default) or 8: q8_0
    return getenv(n) && atoi(getenv(n)) == 8 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_G64;
}
static std::vector<uint8_t> rand_q(ggml_type t, int64_t rows, int64_t ncol, float sd) {
    std::vector<float> f(ncol);
    const size_t rb = ggml_row_size(t, ncol);
    std::vector<uint8_t> v(rb * rows);
    for (int64_t r = 0; r < rows; r++) { for (auto & x : f) x = frand(sd); ggml_quantize_chunk(t, f.data(), v.data() + r * rb, 0, 1, ncol, nullptr); }
    return v;
}

static int run(int64_t E, int64_t hc, int64_t n_lo, int64_t NE, int n_used, int64_t F, int64_t Fs, bool merged, std::vector<int> nths, int reps) {
    ggml_backend_buffer_type_t bs = ggml_backend_cpu_sdot_buffer_type();
    const int nv = getenv("FFNHALF_NV") ? atoi(getenv("FFNHALF_NV")) : 0;
    const ggml_type WT = nv ? GGML_TYPE_NVFP4 : GGML_TYPE_Q4_G64, WS = nv ? GGML_TYPE_BF16 : GGML_TYPE_Q4_G64;
    ggml_init_params ipw = { 32 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * cw = ggml_init(ipw), * cf = ggml_init(ipw);
    ggml_tensor * wd = ggml_new_tensor_2d(cw, env_type("FFNHALF_HC_WT"), hc * E, n_lo + hc), * wu = ggml_new_tensor_2d(cw, wd->type, n_lo, hc * E);
    ggml_tensor * gu = ggml_new_tensor_3d(cw, WT, E, (merged ? 2 : 1) * F, NE), * up = merged ? nullptr : ggml_new_tensor_3d(cw, WT, E, F, NE), * dn = ggml_new_tensor_3d(cw, WT, F, E, NE);
    ggml_tensor * sg = ggml_new_tensor_2d(cw, WS, E, Fs), * su = ggml_new_tensor_2d(cw, WS, E, Fs), * sd = ggml_new_tensor_2d(cw, WS, Fs, E);
    ggml_tensor * wn = ggml_new_tensor_2d(cf, GGML_TYPE_F32, E, hc), * rt = ggml_new_tensor_2d(cf, GGML_TYPE_F32, E, NE);
    ggml_tensor * sgi = ggml_new_tensor_1d(cf, GGML_TYPE_F32, E);
    ggml_tensor * sc[3] = {}; if (nv) for (int i = 0; i < 3; i++) sc[i] = nv == 3 ? ggml_new_tensor_2d(cw /* as the loader does */, GGML_TYPE_F32, i == 2 ? E : F, NE) : ggml_new_tensor_1d(cf, GGML_TYPE_F32, nv == 2 ? 1 : NE);
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, bs), bf = ggml_backend_alloc_ctx_tensors_from_buft(cf, ggml_backend_cpu_buffer_type());
    auto setq = [&](ggml_tensor * t, float s) { auto q = rand_q(t->type, ggml_nrows(t), t->ne[0], s); ggml_backend_tensor_set(t, q.data(), 0, q.size()); };
    setq(wd, 0.05f); setq(wu, 0.05f); setq(gu, 0.05f); if (up) setq(up, 0.05f); setq(dn, 0.05f); setq(sg, 0.05f); setq(su, 0.05f); setq(sd, 0.05f);
    std::normal_distribution<float> n1(1.f, 0.1f), n0(0.f, 1.f), nr(0.f, 0.1f);
    auto setf = [&](ggml_tensor * t, std::normal_distribution<float> & d) { std::vector<float> v(ggml_nelements(t)); for (auto & x : v) x = d(rng); ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4); };
    setf(wn, n1); setf(rt, nr); setf(sgi, nr); if (nv) for (auto & t : sc) setf(t, n1);
    std::vector<float> xv(E * hc); for (auto & v : xv) v = n0(rng);
    const float eps = 1e-6f, w_scale = 1.0f;
    int bad = 0;
    for (int nth : nths) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_init_params ip = { (size_t) 64 << 20, nullptr, false };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_3d(c, GGML_TYPE_F32, E, hc, 1);
    memcpy(x->data, xv.data(), xv.size() * 4);
    // reference: three nodes
    ggml_tensor * a4[4] = { x, wn, wd, wu };
    ggml_tensor * hm = ggml_custom_4d(c, GGML_TYPE_F32, E + hc, 1, 1, 1, a4, 4, nullptr, GGML_N_TASKS_MAX, (void *) GGML_SDOT_HC_MIX_OP_ID);
    hm->op_params[GGML_INTERNAL_OP_PARAMS] = (int32_t) hc; hm->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) n_lo;
    memcpy(&hm->op_params[GGML_INTERNAL_OP_PARAMS + 2], &eps, 4);
    ggml_tensor * mixed = ggml_view_2d(c, hm, E, 1, hm->nb[1], 0), * inj = ggml_view_2d(c, hm, hc, 1, hm->nb[1], E * sizeof(float));
    ggml_tensor * mo;
    if (!nv) {
        ggml_tensor * a9r[9] = { mixed, rt, gu, dn, sg, su, sd, sgi, up };
        mo = ggml_custom_4d(c, GGML_TYPE_F32, E, 1, 1, 1, a9r, up ? 9 : 8, nullptr, GGML_N_TASKS_MAX, (void *) GGML_SDOT_MOE_OP_ID);
        mo->op_params[GGML_INTERNAL_OP_PARAMS] = n_used; memcpy(&mo->op_params[GGML_INTERNAL_OP_PARAMS + 1], &w_scale, 4);
    } else {   // as the model's graph without the node
        ggml_tensor * lg = ggml_mul_mat(c, rt, mixed), * ids = ggml_argsort_top_k(c, lg, n_used);
        ggml_tensor * w = ggml_soft_max(c, ggml_reshape_2d(c, ggml_get_rows(c, ggml_reshape_3d(c, lg, 1, NE, 1), ids), n_used, 1));
        ggml_tensor * m3 = ggml_reshape_3d(c, mixed, E, 1, 1);
        ggml_tensor * h = ggml_mul(c, ggml_silu(c, ggml_mul_mat_id_ext(c, gu, m3, ids, sc[0], nullptr)), ggml_mul_mat_id_ext(c, up, m3, ids, sc[1], nullptr));
        ggml_tensor * o = ggml_mul(c, ggml_mul_mat_id_ext(c, dn, h, ids, sc[2], nullptr), ggml_reshape_3d(c, w, 1, n_used, 1));
        ggml_tensor * sum = ggml_cont(c, ggml_transpose(c, ggml_reshape_2d(c, o, E, n_used)));
        sum = ggml_reshape_2d(c, ggml_sum_rows(c, sum), E, 1);
        ggml_tensor * sh = ggml_mul_mat(c, sd, ggml_mul(c, ggml_silu(c, ggml_mul_mat(c, sg, mixed)), ggml_mul_mat(c, su, mixed)));
        mo = ggml_add(c, sum, ggml_mul(c, sh, ggml_sigmoid(c, ggml_mul_mat(c, ggml_reshape_2d(c, sgi, E, 1), mixed))));
    }
    ggml_tensor * ref = ggml_dsv4_hc_post_x(c, mo, x, inj, 2.0f, 1.0f / (float) hc, nullptr, nullptr);
    if (!ggml_backend_dev_supports_op(cpu, hm) || (!nv && !ggml_backend_dev_supports_op(cpu, mo))) { printf("reference ops not supported\nFAILED\n"); return 1; }
    ggml_cgraph * gr = ggml_new_graph(c); ggml_build_forward_expand(gr, ref);
    // the FFN half node
    ggml_tensor * a9[9] = { x, wd, wu, rt, gu, dn, sg, su, sd };
    ggml_tensor * fh = ggml_custom_4d(c, GGML_TYPE_F32, E, hc, 1, 1, a9, 9, nullptr, GGML_N_TASKS_MAX, (void *) GGML_SDOT_FFN_HALF_OP_ID);
    fh->op_params[GGML_INTERNAL_OP_PARAMS] = n_used; memcpy(&fh->op_params[GGML_INTERNAL_OP_PARAMS + 1], &w_scale, 4);
    memcpy(&fh->op_params[GGML_INTERNAL_OP_PARAMS + 2], &eps, 4);
    static ggml_sdot_ffn_half_extra ex; ex = { sgi, wn, up, nullptr, nullptr, sc[0], sc[1], sc[2] };
    const uintptr_t ep = (uintptr_t) &ex; memcpy(&fh->op_params[GGML_INTERNAL_OP_PARAMS + 3], &ep, sizeof(ep));
    if (!ggml_backend_dev_supports_op(cpu, fh)) { printf("ffn half E=%lld: supports_op NO\nFAILED\n", (long long) E); return 1; }
    ggml_cgraph * go = ggml_new_graph(c); ggml_build_forward_expand(go, fh);
    ggml_backend_graph_compute(be, gr);
    ggml_backend_graph_compute(be, go);
    const float * o = (const float *) fh->data, * r = (const float *) ref->data;
    double se = 0, sr = 0;
    for (int64_t i = 0; i < E * hc; i++) { const double d = o[i] - r[i]; se += d * d; sr += (double) r[i] * r[i]; }
    const double rel = std::sqrt(se / (sr + 1e-30));
    const bool ok = rel < 1e-5;   // of the new streams; exchanged gate and up factors give 8e-5
    printf("ffn half E=%lld hc=%lld n_lo=%lld experts=%lld used=%d F=%lld Fs=%lld gate/up %s nth=%d: rel_rms %.2e %s\n", (long long) E, (long long) hc,
           (long long) n_lo, (long long) NE, n_used, (long long) F, (long long) Fs, merged ? "merged" : "separate", nth, rel, ok ? "OK" : "FAIL");
    fflush(stdout);
    bad += !ok;
    // several tokens in one node (verify passes): T = 2..4 against the one-token node on each token
    for (int64_t T = 2; T <= 8; T++) {
        ggml_tensor * xT = ggml_new_tensor_3d(c, GGML_TYPE_F32, E, hc, T);
        for (int64_t i = 0; i < E * hc * T; i++) ((float *) xT->data)[i] = frand(1.0f);
        ggml_tensor * aT[9] = { xT, wd, wu, rt, gu, dn, sg, su, sd };
        ggml_tensor * fT = ggml_custom_4d(c, GGML_TYPE_F32, E, hc, T, 1, aT, 9, nullptr, GGML_N_TASKS_MAX, (void *) GGML_SDOT_FFN_HALF_OP_ID);
        memcpy(fT->op_params, fh->op_params, sizeof(fT->op_params));
        if (!ggml_backend_dev_supports_op(cpu, fT)) { printf("ffn half T=%lld: supports_op NO\n", (long long) T); bad++; continue; }
        ggml_cgraph * gT = ggml_new_graph(c); ggml_build_forward_expand(gT, fT);
        ggml_backend_graph_compute(be, gT);
        double worst = 0;
        for (int64_t t = 0; t < T; t++) {
            memcpy(x->data, (const float *) xT->data + t * E * hc, E * hc * 4);
            ggml_backend_graph_compute(be, go);
            const float * a1 = (const float *) fh->data, * aT2 = (const float *) fT->data + t * E * hc;
            // block output (new streams minus the residual): the residual would hide differences
            const float * xr0 = (const float *) xT->data + t * E * hc;
            double se = 0, sr = 0;
            for (int64_t i = 0; i < E * hc; i++) { const double d = (double) aT2[i] - a1[i], r = (double) a1[i] - xr0[i]; se += d * d; sr += r * r; }
            worst = std::max(worst, std::sqrt(se / (sr + 1e-30)));
        }
        // batched (GGML_FFN_HALF_BATCH, default): other summation order (union of experts), ~1e-7, an isolated int8 rounding flip
        // up to ~2e-3; per token (GGML_FFN_HALF_BATCH=0): bit-exact
        static const bool batched = !(getenv("GGML_FFN_HALF_BATCH") && atoi(getenv("GGML_FFN_HALF_BATCH")) == 0);
        const bool okT = batched ? worst < 3e-3 : worst == 0.0;
        printf("ffn half T=%lld tokens nth=%d vs the one-token node per token (%s): worst block-output rel_rms %.2e %s\n", (long long) T, nth,
               batched ? "batched" : "per token", worst, okT ? (worst == 0.0 ? "OK (bit-exact)" : "OK") : "FAIL");
        bad += !okT;
        memcpy(x->data, xv.data(), xv.size() * 4);
    }
    if (reps > 0 && nth == nths.back()) {
        // FFNHALF_ROTATE=1: a new input every call (16 fixed random ones), so routing picks other experts and the weights come
        // from HBM as in the model; otherwise the same 8 experts stay in L2 (hot)
        const bool rot = getenv("FFNHALF_ROTATE") && atoi(getenv("FFNHALF_ROTATE"));
        std::vector<std::vector<float>> xs(16, std::vector<float>(E * hc));
        for (auto & v : xs) for (auto & f : v) f = frand(1.0f);
        auto nextx = [&](int i) { if (rot) memcpy(x->data, xs[i & 15].data(), E * hc * 4); };
        for (int i = 0; i < 50; i++) { nextx(i); ggml_backend_graph_compute(be, gr); nextx(i); ggml_backend_graph_compute(be, go); }
        int64_t tc = 0;   // input copies, timed and subtracted
        { const int64_t a0 = ggml_time_us(); for (int i = 0; i < reps; i++) nextx(i); tc = ggml_time_us() - a0; }
        int64_t t0 = ggml_time_us(); for (int i = 0; i < reps; i++) { nextx(i); ggml_backend_graph_compute(be, gr); } const double tr = (double) (ggml_time_us() - t0 - tc) / reps;
        ggml_sdot_engine_prof(nth, 1);   // GGML_MOE_PROF=1: phases of the one-node calls only
        t0 = ggml_time_us(); for (int i = 0; i < reps; i++) { nextx(i); ggml_backend_graph_compute(be, go); } const double tf = (double) (ggml_time_us() - t0 - tc) / reps;
        printf("FFNHALF_BENCH nth=%d: three nodes %.1f us, one node %.1f us per call (one graph launch each, %s)\n", nth, tr, tf, rot ? "a new input every call: weights from HBM" : "same input every call: weights hot in L2");
        fflush(stdout);
        ggml_sdot_engine_prof(nth, 0); fflush(stdout);
    }
    ggml_free(c); ggml_backend_free(be);
    }
    ggml_backend_buffer_free(bw); ggml_backend_buffer_free(bf); ggml_free(cw); ggml_free(cf);
    return bad;
}

int main() {
    ggml_time_init();
    const int reps = getenv("FFNHALF_BENCH") ? atoi(getenv("FFNHALF_BENCH")) : 0;
    int bad = 0;
    if (getenv("FFNHALF_NV")) {   // Qwen3.8-Flash-Next's shapes, 64 of its 512 experts; small ones for the emulator
        if (getenv("FFNHALF_SMALL")) bad += run(256, 4, 64, 16, 4, 128, 128, false, {1, 4, 8}, 0) + run(2560, 4, 128, 16, 10, 640, 640, false, {8}, 0);
        else                         bad += run(2560, 4, 128, 64, 10, 640, 640, false, {1, 12, 48}, reps);
    } else if (getenv("FFNHALF_SMALL")) {
        bad += run(256, 4, 64, 16, 4, 128, 128, true, {1, 4, 8}, 0);
        bad += run(512, 2, 128, 8, 2, 64, 64, false, {8}, 0);
    } else {   // the model's shapes, 64 of its 256 experts
        bad += run(2048, 4, 256, 64, 8, 512, 512, false, {1, 12, 48}, reps);
        bad += run(2048, 4, 256, 64, 8, 512, 512, true, {48}, 0);
    }
    printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
    return bad != 0;
}
