// Correctness test: SVE-512 flash attention (GGML_SDOT_FA) vs a double-precision reference. f32 Q, f16 K/V, optional causal f16 mask.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void hint(ggml_tensor * m, int N, int NK) {   // FA_HINT=1: the cells of each query's user as the cache writes them into the mask
    if (!getenv("FA_HINT") || N > 14) return;
    std::vector<ggml_fp16_t> x((size_t) N * NK); ggml_backend_tensor_get(m, x.data(), 0, x.size() * 2); m->op_params[0] = 0x4b565247; m->op_params[1] = N;
    for (int i = 0; i < N; i++) { int a = 0, b = NK; while (a < b && x[(size_t) i * NK + a] == 0xFC00) a++; while (b > a && x[(size_t) i * NK + b - 1] == 0xFC00) b--; m->op_params[2 + i] = (a / 256) << 16 | (b + 255) / 256; }
}
static std::mt19937 rng(77);
static float frand() { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); }

static bool g_sink = false; static int g_streams = 0; static bool g_kv_same = false, g_rows = false;   // g_rows: the key heads of a row side by side, as in the cache
//   // attention sinks; streams (0: FA_STREAMS); K and V one tensor (DeepSeek V4.x)
static int run(int D, int H, int Hkv, int N, int Nkv, bool masked, int nth) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_init_params ip = { 16 << 20, nullptr, true };
    ggml_context * c = ggml_init(ip);
    const int NP = (N + 63) / 64 * 64;
    // FA_STREAMS=S: S independent KV streams (non-unified cache, one per sequence): q / k / v / mask ne[3] = S
    static const int S0 = getenv("FA_STREAMS") ? std::max(1, atoi(getenv("FA_STREAMS"))) : 1; const int S = g_streams ? g_streams : S0;
    ggml_tensor * q = ggml_new_tensor_4d(c, GGML_TYPE_F32, D, N, H, S);
    ggml_tensor * k0 = g_rows ? ggml_new_tensor_4d(c, GGML_TYPE_F16, D, Hkv, Nkv, S) : ggml_new_tensor_4d(c, GGML_TYPE_F16, D, Nkv, Hkv, S), * v0 = g_kv_same ? k0 : ggml_dup_tensor(c, k0);
    ggml_tensor * k = g_rows ? ggml_permute(c, k0, 0, 2, 1, 3) : k0, * v = g_kv_same ? k : g_rows ? ggml_permute(c, v0, 0, 2, 1, 3) : v0;
    ggml_tensor * m = masked ? ggml_new_tensor_4d(c, GGML_TYPE_F16, Nkv, NP, 1, S) : nullptr;
    const float scale = 1.0f / std::sqrt((float) D);
    ggml_tensor * o = ggml_flash_attn_ext(c, q, k, v, m, scale, 0.0f, 0.0f);
    ggml_tensor * sk = g_sink ? ggml_new_tensor_1d(c, GGML_TYPE_F32, H) : nullptr; if (sk) ggml_flash_attn_ext_set_sinks(o, sk);
    std::vector<float> skf(H); for (auto & x : skf) x = frand() * 6.f;
    ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, o);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);

    std::vector<float> qf((size_t) D * N * H * S), kf((size_t) D * Nkv * Hkv * S), vf(kf.size());
    for (auto & x : qf) x = frand() * 2.f;
    for (auto & x : kf) x = ggml_fp16_to_fp32(ggml_fp32_to_fp16(frand() * 2.f));
    for (auto & x : vf) x = ggml_fp16_to_fp32(ggml_fp32_to_fp16(frand()));
    if (g_kv_same) vf = kf;
    std::vector<ggml_fp16_t> k16(kf.size()), v16(vf.size());
    for (size_t i = 0; i < kf.size(); i++) { k16[i] = ggml_fp32_to_fp16(kf[i]); v16[i] = ggml_fp32_to_fp16(vf[i]); }
    std::vector<ggml_fp16_t> mk;
    // FA_SPARSE=1: the mask also drops ~3/4 of the keys (pseudo-random, as the indexer's top-k mask does); the last key is kept
    // FA_SPARSE=2: clustered instead (half of the kept quarter in the newest eighth of the keys), as top-k picks tend to be
    const int sparse = getenv("FA_SPARSE") ? atoi(getenv("FA_SPARSE")) : 0;
    auto drop = [&](int j) {
        if (!sparse || sparse == 3 || j == Nkv - 1) return false;
        if (sparse == 2) return !(j >= Nkv - Nkv / 8 || (((uint32_t) j * 2654435761u) >> 9) % 7 == 0);
        return (((uint32_t) j * 2654435761u) >> 9) % 4 != 0;
    };
    // FA_USERS=U: the queries belong to U users, each with its own part of the keys
    static const int U = getenv("FA_USERS") ? atoi(getenv("FA_USERS")) : 0; // FA_SPARSE=3: a top-k selection in blocks of 4 keys: about 2048 visible keys for each query, 60% of them the same for all queries, the rest its own
    const double ps = 2048.0 / Nkv; auto sel = [&](int i, int j) { const uint32_t b = (uint32_t) j / 4, x = (b * 2654435761u) >> 8, y = ((b * 1000003u + (uint32_t) i * 7919u) * 2246822519u) >> 8; return x % 65536 < ps * 0.6 * 65536 || y % 65536 < ps * 0.4 * 65536; };
    auto other = [&](int i, int j) { if (sparse == 3) return !sel(i, j) && j != Nkv - 1; const int u = std::min(U, N); return u > 1 && Nkv > 8 * N && (int64_t) j * u / Nkv != (int64_t) i * u / N; };
    if (masked) {
        mk.resize((size_t) Nkv * NP * S);
        for (int st = 0; st < S; st++) for (int i = 0; i < NP; i++) for (int j = 0; j < Nkv; j++)
            mk[((size_t) st * NP + i) * Nkv + j] = ggml_fp32_to_fp16((i < N && (j > Nkv - N + i || drop(j) || other(i, j))) ? -INFINITY : 0.0f);
    }
    ggml_backend_tensor_set(q, qf.data(), 0, qf.size() * 4);
    if (g_rows) for (auto * a : { &k16, &v16 }) { auto b = *a; for (int st = 0; st < S; st++) for (int h = 0; h < Hkv; h++) for (int j = 0; j < Nkv; j++) memcpy(a->data() + (((size_t) st * Nkv + j) * Hkv + h) * D, b.data() + (((size_t) st * Hkv + h) * Nkv + j) * D, 2 * D); }
    ggml_backend_tensor_set(k0, k16.data(), 0, k16.size() * 2);
    ggml_backend_tensor_set(v0, v16.data(), 0, v16.size() * 2); if (sk) ggml_backend_tensor_set(sk, skf.data(), 0, skf.size() * 4);
    if (m) ggml_backend_tensor_set(m, mk.data(), 0, mk.size() * 2);
    if (m && S == 1 && m->type == GGML_TYPE_F16) hint(m, N, Nkv);
    ggml_backend_graph_compute(be, g);
    if (const char * e = getenv("FA_BENCH_REPS")) {   // time the node (one-node graph: includes the graph launch)
        const int reps = atoi(e);
        for (int r = 0; r < 20; r++) ggml_backend_graph_compute(be, g);
        const int64_t t0 = ggml_time_us();
        for (int r = 0; r < reps; r++) ggml_backend_graph_compute(be, g);
        printf("FA_BENCH D=%d H=%d Hkv=%d N=%d Nkv=%d nth=%d: %.1f us per call\n", D, H, Hkv, N, Nkv, nth, (double) (ggml_time_us() - t0) / reps);
    }
    if (getenv("FA_NO_CHECK")) { ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be); return 0; }
    std::vector<float> out(ggml_nelements(o)); ggml_backend_tensor_get(o, out.data(), 0, out.size() * 4);

    double se = 0, sr = 0, mx = 0;
    const int G = H / Hkv;
    std::vector<double> lg(Nkv);
    for (int st = 0; st < S; st++)
    for (int h = 0; h < H; h++) for (int n = 0; n < N; n++) {
        const int kh = h / G; double mxl = -1e300;
        const size_t qo = (size_t) st * D * N * H, ko = (size_t) st * D * Nkv * Hkv;
        for (int j = 0; j < Nkv; j++) {
            double s = 0; for (int d = 0; d < D; d++) s += (double) qf[qo + ((size_t) h * N + n) * D + d] * kf[ko + ((size_t) kh * Nkv + j) * D + d];
            s *= scale; if (masked && (j > Nkv - N + n || drop(j) || other(n, j))) s = -1e300; lg[j] = s; mxl = std::max(mxl, s);
        }
        double L = 0; if (g_sink) { mxl = std::max(mxl, (double) skf[h]); L = std::exp(skf[h] - mxl); }
        for (int j = 0; j < Nkv; j++) { lg[j] = lg[j] <= -1e299 ? 0 : std::exp(lg[j] - mxl); L += lg[j]; }
        for (int d = 0; d < D; d++) {
            double a = 0; for (int j = 0; j < Nkv; j++) a += lg[j] * vf[ko + ((size_t) kh * Nkv + j) * D + d];
            a /= L;
            const double y = out[(((size_t) st * N + n) * H + h) * D + d], df = y - a;
            se += df * df; sr += a * a; mx = std::max(mx, std::fabs(df));
        }
    }
    const double rel = std::sqrt(se / (sr + 1e-30));
    printf("FA %s%sS=%d D=%d H=%d Hkv=%d N=%d Nkv=%d mask=%d nth=%d rel_rms=%.2e max_abs=%.3g %s\n", g_sink ? "sinks " : "", g_kv_same ? "K=V " : "", S, D, H, Hkv, N, Nkv, (int) masked, nth, rel, mx, rel < (!(getenv("GGML_FA_F16") && atoi(getenv("GGML_FA_F16")) == 0) ? 5e-3 : 2e-4) ? "OK" : "FAIL");
    ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    return rel < (!(getenv("GGML_FA_F16") && atoi(getenv("GGML_FA_F16")) == 0) ? 5e-3 : 2e-4) ? 0 : 1;
}

static int run_rms(int D, int R, int T, int nth) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_init_params ip = { 16 << 20, nullptr, true };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_3d(c, GGML_TYPE_F32, D, R, T);
    ggml_tensor * o = ggml_rms_norm(c, x, 1e-6f);
    ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, o);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
    std::vector<float> xf((size_t) D * R * T); for (auto & v : xf) v = frand() * 3.f;
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);
    ggml_backend_graph_compute(be, g);
    std::vector<float> out(xf.size()); ggml_backend_tensor_get(o, out.data(), 0, out.size() * 4);
    double se = 0, sr = 0;
    for (int r = 0; r < R * T; r++) {
        double s = 0; for (int d = 0; d < D; d++) s += (double) xf[(size_t) r * D + d] * xf[(size_t) r * D + d];
        const double sc = 1.0 / std::sqrt(s / D + 1e-6);
        for (int d = 0; d < D; d++) { const double a = xf[(size_t) r * D + d] * sc, df = out[(size_t) r * D + d] - a; se += df * df; sr += a * a; }
    }
    const double rel = std::sqrt(se / sr);
    printf("RMS_NORM D=%d R=%d T=%d nth=%d rel_rms=%.2e %s\n", D, R, T, nth, rel, rel < 1e-5 ? "OK" : "FAIL");
    ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    return rel < 1e-5 ? 0 : 1;
}

static int run_unary(int op, int n, int nth) {   // op 0 = silu, 1 = sigmoid
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_init_params ip = { 16 << 20, nullptr, true };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * x = ggml_new_tensor_1d(c, GGML_TYPE_F32, n);
    ggml_tensor * o = op == 0 ? ggml_silu(c, x) : ggml_sigmoid(c, x);
    ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, o);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
    std::vector<float> xf(n); for (auto & v : xf) v = frand() * 12.f;
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);
    ggml_backend_graph_compute(be, g);
    std::vector<float> out(n); ggml_backend_tensor_get(o, out.data(), 0, out.size() * 4);
    double mx = 0;
    for (int i = 0; i < n; i++) {
        const double xv = xf[i], r = op == 0 ? xv / (1.0 + std::exp(-xv)) : 1.0 / (1.0 + std::exp(-xv));
        mx = std::max(mx, std::fabs(out[i] - r) / (std::fabs(r) + 1e-6));
    }
    printf("%s n=%d nth=%d max_rel=%.2e %s\n", op == 0 ? "SILU" : "SIGMOID", n, nth, mx, mx < 1e-5 ? "OK" : "FAIL");
    ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    return mx < 1e-5 ? 0 : 1;
}

static int run_unary_perm(int op, int n0, int n1, int n2, int nth) {   // permuted (non-contiguous, row-contiguous) input
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_init_params ip = { 16 << 20, nullptr, true };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * base = ggml_new_tensor_3d(c, GGML_TYPE_F32, n0, n2, n1);
    ggml_tensor * x = ggml_permute(c, base, 0, 2, 1, 3);
    ggml_tensor * o = op == 0 ? ggml_silu(c, x) : ggml_sigmoid(c, x);
    ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, o);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
    std::vector<float> v((size_t) n0 * n1 * n2); for (auto & e : v) e = frand() * 12.f;
    ggml_backend_tensor_set(base, v.data(), 0, v.size() * 4);
    ggml_backend_graph_compute(be, g);
    std::vector<float> out(v.size()); ggml_backend_tensor_get(o, out.data(), 0, out.size() * 4);
    double mx = 0;
    for (int i2 = 0; i2 < n2; i2++) for (int i1 = 0; i1 < n1; i1++) for (int i0 = 0; i0 < n0; i0++) {
        const double xv = v[((size_t) i1 * n2 + i2) * n0 + i0];                 // x[i0][i1][i2] lives at base[i0][i2][i1]
        const double r = op == 0 ? xv / (1.0 + std::exp(-xv)) : 1.0 / (1.0 + std::exp(-xv));
        const double y = out[((size_t) i2 * n1 + i1) * n0 + i0];
        mx = std::max(mx, std::fabs(y - r) / (std::fabs(r) + 1e-6));
    }
    printf("%s permuted %dx%dx%d nth=%d max_rel=%.2e %s\n", op == 0 ? "SILU" : "SIGMOID", n0, n1, n2, nth, mx, mx < 1e-5 ? "OK" : "FAIL");
    ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    return mx < 1e-5 ? 0 : 1;
}

static int run_hc(int E, int hc, int T, bool gated, bool comb, int nth) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_init_params ip = { 32 << 20, nullptr, true };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * x3 = ggml_new_tensor_3d(c, GGML_TYPE_F32, E, hc, T);
    ggml_tensor * w  = gated ? ggml_new_tensor_3d(c, GGML_TYPE_F32, E, hc, T) : ggml_new_tensor_2d(c, GGML_TYPE_F32, hc, T);
    ggml_tensor * x2 = ggml_new_tensor_2d(c, GGML_TYPE_F32, E, T);
    ggml_tensor * po = ggml_new_tensor_2d(c, GGML_TYPE_F32, hc, T);
    ggml_tensor * cb = comb ? ggml_new_tensor_3d(c, GGML_TYPE_F32, hc, hc, T) : nullptr;
    ggml_tensor * o1 = gated ? ggml_dsv4_hc_pre_gated(c, x3, w, 0.5f) : ggml_dsv4_hc_pre(c, x3, w);
    ggml_tensor * o2 = ggml_dsv4_hc_post(c, x2, x3, po, cb);
    ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, o1); ggml_build_forward_expand(g, o2);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
    auto fill = [&](ggml_tensor * t, float s, std::vector<float> & v) { v.resize(ggml_nelements(t)); for (auto & e : v) e = frand() * s; ggml_backend_tensor_set(t, v.data(), 0, v.size() * 4); };
    std::vector<float> vx3, vw, vx2, vpo, vcb;
    fill(x3, 2.f, vx3); fill(w, gated ? 4.f : 1.f, vw); fill(x2, 2.f, vx2); fill(po, 1.f, vpo); if (cb) fill(cb, 1.f, vcb);
    ggml_backend_graph_compute(be, g);
    std::vector<float> r1(ggml_nelements(o1)), r2(ggml_nelements(o2));
    ggml_backend_tensor_get(o1, r1.data(), 0, r1.size() * 4); ggml_backend_tensor_get(o2, r2.data(), 0, r2.size() * 4);
    double se = 0, sr = 0;
    for (int t = 0; t < T; t++) for (int i = 0; i < E; i++) {
        double s = 0;
        for (int h = 0; h < hc; h++) { double wv = gated ? 1.0 / (1.0 + std::exp(-(double) vw[((size_t) t * hc + h) * E + i])) : vw[(size_t) t * hc + h]; s += (double) vx3[((size_t) t * hc + h) * E + i] * wv; }
        if (gated) s *= 0.5;
        double d = r1[(size_t) t * E + i] - s; se += d * d; sr += s * s;
        for (int ds = 0; ds < hc; ds++) {
            double a = (double) vx2[(size_t) t * E + i] * vpo[(size_t) t * hc + ds];
            if (cb) for (int sr_ = 0; sr_ < hc; sr_++) a += (double) vx3[((size_t) t * hc + sr_) * E + i] * vcb[((size_t) t * hc + sr_) * hc + ds];
            else a += vx3[((size_t) t * hc + ds) * E + i];
            d = r2[((size_t) t * hc + ds) * E + i] - a; se += d * d; sr += a * a;
        }
    }
    const double rel = std::sqrt(se / sr);
    printf("HC E=%d hc=%d T=%d gated=%d comb=%d nth=%d rel_rms=%.2e %s\n", E, hc, T, (int) gated, (int) comb, nth, rel, rel < 1e-5 ? "OK" : "FAIL");
    ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    return rel < 1e-5 ? 0 : 1;
}

static int run_im2col(int KW, int OW, int IC, int N, int nth) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_init_params ip = { 32 << 20, nullptr, true };
    ggml_context * c = ggml_init(ip);
    const int IW = OW + KW - 1;
    ggml_tensor * a = ggml_new_tensor_3d(c, GGML_TYPE_F32, KW, IC, 1);
    ggml_tensor * b = ggml_new_tensor_3d(c, GGML_TYPE_F32, IW, IC, N);
    ggml_tensor * o = ggml_im2col(c, a, b, 1, 0, 0, 0, 1, 0, false, GGML_TYPE_F32);
    ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, o);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
    std::vector<float> vb((size_t) IW * IC * N); for (auto & e : vb) e = frand();
    ggml_backend_tensor_set(b, vb.data(), 0, vb.size() * 4);
    ggml_backend_graph_compute(be, g);
    std::vector<float> r(ggml_nelements(o)); ggml_backend_tensor_get(o, r.data(), 0, r.size() * 4);
    double bad = 0;
    for (int n = 0; n < N; n++) for (int ow = 0; ow < OW; ow++) for (int ic = 0; ic < IC; ic++) for (int k = 0; k < KW; k++)
        bad += std::fabs(r[((size_t) n * OW + ow) * IC * KW + ic * KW + k] - vb[((size_t) n * IC + ic) * IW + ow + k]);
    printf("IM2COL KW=%d OW=%d IC=%d N=%d nth=%d abs_err=%.3g %s\n", KW, OW, IC, N, nth, bad, bad == 0 ? "OK" : "FAIL");
    ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    return bad != 0;
}

// FA_BENCH_LAYERS=L with FA_BENCH_SHAPE: one graph of L calls with K and V of their own, as in a model: the caches are cold when a call starts. Time per call
static int run_layers(int D, int H, int Hkv, int N, int Nkv, int nth, int L) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_init_params ip = { 16 << 20, nullptr, true }; ggml_context * c = ggml_init(ip);
    ggml_tensor * q = ggml_new_tensor_4d(c, GGML_TYPE_F32, D, N, H, 1), * m = ggml_new_tensor_4d(c, GGML_TYPE_F16, Nkv, (N + 63) / 64 * 64, 1, 1);
    ggml_cgraph * g = ggml_new_graph(c); std::vector<ggml_tensor *> kv;
    for (int l = 0; l < L; l++) {
        ggml_tensor * k = ggml_new_tensor_4d(c, GGML_TYPE_F16, D, Nkv, Hkv, 1), * v = ggml_new_tensor_4d(c, GGML_TYPE_F16, D, Nkv, Hkv, 1); kv.push_back(k); kv.push_back(v);
        ggml_build_forward_expand(g, ggml_flash_attn_ext(c, q, k, v, m, 1.0f / std::sqrt((float) D), 0.0f, 0.0f));
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
    std::vector<float> qf(ggml_nelements(q)); for (auto & x : qf) x = frand() * 2.f; ggml_backend_tensor_set(q, qf.data(), 0, qf.size() * 4);
    std::vector<ggml_fp16_t> r((size_t) D * Nkv * Hkv); for (auto & x : r) x = ggml_fp32_to_fp16(frand() * 2.f);
    for (auto * t : kv) ggml_backend_tensor_set(t, r.data(), 0, r.size() * 2);
    std::vector<ggml_fp16_t> z(ggml_nelements(m), 0); ggml_backend_tensor_set(m, z.data(), 0, z.size() * 2);
    for (int i = 0; i < 5; i++) ggml_backend_graph_compute(be, g);
    const int64_t t0 = ggml_time_us(); for (int i = 0; i < 20; i++) ggml_backend_graph_compute(be, g);
    printf("FA_BENCH D=%d H=%d Hkv=%d N=%d Nkv=%d nth=%d, %d layers: %.1f us per call\n", D, H, Hkv, N, Nkv, nth, L, (double) (ggml_time_us() - t0) / 20 / L);
    ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be); return 0;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    int bad = 0;
    // FA_BENCH_SHAPE="D,H,Hkv,N,Nkv[,nth]": one causal case (the last N of Nkv keys), timed with FA_BENCH_REPS (default 5);
    // FA_NO_CHECK=1 skips the double-precision reference (slow at long Nkv)
    if (const char * sh = getenv("FA_BENCH_SHAPE")) {
        g_rows = getenv("FA_ROWS") != nullptr;
        int D = 256, H = 16, Hkv = 2, N = 1024, Nkv = 1024, nth = 48;
        sscanf(sh, "%d,%d,%d,%d,%d,%d", &D, &H, &Hkv, &N, &Nkv, &nth);
        if (!getenv("FA_BENCH_REPS")) setenv("FA_BENCH_REPS", "5", 1);
        if (const char * l = getenv("FA_BENCH_LAYERS")) return run_layers(D, H, Hkv, N, Nkv, nth, atoi(l));
        return run(D, H, Hkv, N, Nkv, true, nth);
    }
    if (getenv("FA_FEW")) {   // few query heads on a key head: Qwen3.8-Flash-Next (24 on 2) and its shares on 4 and 8 nodes (6 on 1, 3 on 1)
        for (int nth : getenv("FA_ONLY_SMALL") ? std::vector<int>{1, 3, 8} : std::vector<int>{1, 12, 48}) for (const char * sp : {"0", "1", "2"}) for (int N : {1, 2, 3, 5, 8}) { setenv("FA_SPARSE", sp, 1);
            bad += run(256, 6, 1, N, 40, true, nth); bad += run(256, 6, 1, N, 1100, true, nth); bad += run(256, 3, 1, N, 611, true, nth); bad += run(256, 24, 2, N, 700, true, nth); }
        printf(bad ? "FAILED %d\n" : "ALL OK\n", bad); return bad != 0;
    }
    if (getenv("FA_SP")) {   // prompts with few visible keys (namespace fa_sp): 12, 6, 3, 8, 4 query heads on a key head
        const bool sm = getenv("FA_ONLY_SMALL") != nullptr; for (int nth : sm ? std::vector<int>{1, 4} : std::vector<int>{1, 12, 48}) for (const char * sp : {"3", "0", "2"}) { setenv("FA_SPARSE", sp, 1); const int N = sm ? 17 : 100;
            bad += run(256, 24, 2, N, sm ? 1100 : 20000, true, nth); bad += run(256, 6, 1, N, sm ? 1300 : 9000, true, nth); bad += run(256, 3, 1, N, 1500, true, nth); bad += run(128, 16, 2, N, 1061, true, nth); bad += run(64, 8, 2, N, 1040, true, nth); }
        printf(bad ? "FAILED %d\n" : "ALL OK\n", bad); return bad != 0;
    }
    if (getenv("FA_PAGES")) {   // dense, behind long caches, units by page (GGML_FA_PG=256 set here)
        setenv("GGML_FA_PG", "256", 1); g_rows = true;
        for (int nth : {1, 3, 16, 48}) for (int sink = 0; sink < 2; sink++) for (int N : {1, 2, 3, 8}) { g_sink = sink; bad += run(128, 32, 2, N, 300, true, nth); bad += run(64, 32, 2, N, 1100, true, nth); bad += run(64, 32, 1, N, 700, true, nth); if (N < 3) { bad += run(128, 8, 1, N, 300, true, nth); bad += run(128, 16, 2, N, 611, true, nth); } }
        printf(bad ? "FAILED %d\n" : "ALL OK\n", bad); return bad != 0;
    }
    g_rows = getenv("FA_ROWS") != nullptr;
    if (getenv("FA_MQA")) {   // one shared key head, 64 query heads (DeepSeek V4.1), every path of namespace mqa
        for (int nth : getenv("FA_ONLY_SMALL") ? std::vector<int>{1, 2} : std::vector<int>{1, 4, 12, 48}) for (const char * sp : {"0", "1", "2"}) {
            setenv("FA_SPARSE", sp, 1);
            g_sink = false; bad += run(64, 64, 1, 1, 200, true, nth); bad += run(128, 64, 1, 7, 700, true, nth);
            g_sink = true;  bad += run(64, 64, 1, 3, 70, true, nth); bad += getenv("FA_ONLY_SMALL") ? run(64, 64, 1, 4, 611, true, nth) : run(64, 64, 1, 60, 611, true, nth);
            g_kv_same = true; g_streams = 5; bad += run(96, 64, 1, 1, 130, true, nth); bad += run(64, 64, 1, 13, 90, true, nth);
            if (!getenv("FA_ONLY_SMALL")) { g_streams = 1; bad += run(512, 64, 1, 1, 640, true, nth); bad += run(512, 64, 1, 2, 3000, true, nth); bad += run(512, 64, 1, 100, 900, true, nth); }
            g_kv_same = false; g_streams = 0;
        }
        printf(bad ? "FAILED %d\n" : "ALL OK\n", bad); return bad != 0;
    }
    if (getenv("FA_ONLY_PREFILL")) goto prefill;
    // decode and short verification passes (N < 16): the SVE kernel with the KV range split over threads
    {
        std::vector<int> nths = {1, 3, 12}; if (!getenv("FA_ONLY_SMALL")) nths.push_back(48);
        for (int nth : nths) {
            bad += run(256, 16, 2, 1, 256, true, nth); bad += run(256, 16, 2, 1, 70, true, nth); bad += run(256, 16, 2, 4, 300, true, nth);
            bad += run(256, 16, 2, 5, 1000, true, nth); bad += run(256, 16, 2, 1, 2000, false, nth); bad += run(128, 8, 8, 2, 129, true, nth);
            bad += run(64, 4, 1, 1, 64, true, nth);
            // 16 query heads on a key head (Muse Glimmer 1.5): the lane kernel with one and two vectors of rows
            for (int N : {1, 2, 5, 8}) { bad += run(128, 32, 2, N, 300, true, nth); bad += run(128, 8, 1, N, 1100, true, nth); bad += run(128, 16, 2, N, 90, true, nth); bad += run(128, 32, 2, N, 1031, false, nth); }
            g_sink = true; bad += run(128, 32, 2, 1, 97, true, nth); bad += run(128, 32, 2, 3, 97, true, nth); g_sink = false;
        }
        if (getenv("FA_ONLY_SMALL")) { printf(bad ? "FAILED %d\n" : "ALL OK\n", bad); return bad != 0; }
    }
    for (int nth : {1, 8, 48}) {
        bad += run_hc(2048, 4, 37, true, true, nth); bad += run_hc(100, 4, 5, false, false, nth); bad += run_hc(257, 4, 9, false, true, nth); bad += run_hc(512, 4, 3, true, false, nth);
        bad += run_im2col(4, 512, 1, 64, nth); bad += run_im2col(4, 50, 3, 7, nth);
    }
    for (int nth : {1, 8, 48}) for (int op : {0, 1}) for (int n : {1, 15, 256, 4096, 8192, 1000003}) bad += run_unary(op, n, nth);
    for (int nth : {1, 8, 48}) for (int op : {0, 1}) { bad += run_unary_perm(op, 128, 32, 40, nth); bad += run_unary_perm(op, 33, 5, 7, nth); }
    for (int nth : {1, 8, 48}) { bad += run_rms(2048, 1, 37, nth); bad += run_rms(8192, 5, 3, nth); bad += run_rms(256, 16, 33, nth); bad += run_rms(100, 1, 1, nth); }
    if (argc > 1) { printf(bad ? "FAILED %d\n" : "ALL OK\n", bad); return bad != 0; }
prefill:
    for (int nth : {1, 8, 48}) {
        bad += run(256, 16, 2, 40, 70, true, nth);
        bad += run(256, 16, 2, 64, 64, true, nth);
        bad += run(256, 16, 2, 131, 131, true, nth);
        bad += run(256, 16, 2, 100, 300, true, nth);
        bad += run(128, 8, 2, 33, 97, true, nth);
        bad += run(128, 8, 8, 50, 50, false, nth);
        bad += run(64, 4, 1, 47, 130, true, nth);
    }
    printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
    return bad != 0;
}
