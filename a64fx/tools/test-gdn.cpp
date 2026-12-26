// Correctness test: gated delta net (SVE-512 register-resident kernel, or the stock one with GGML_GDN_SVE=0) vs a double-precision reference.
// Covers plain decode/prefill (K=1), K>1 snapshots (speculative checkpoints) and the replay/keep op (ggml_gated_delta_net_ext).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static std::mt19937 rng(5);
static float frand() { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); }

// mode 0: K snapshots, mode 1: replay (n_pend=4), keep as given
static int run(int S, int H, int Hk, int T, int B, int K, int mode, bool keep, int nth) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_init_params ip = { 64 << 20, nullptr, true };
    ggml_context * c = ggml_init(ip);
    const int NP = 4;
    ggml_tensor * q = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, Hk, T, B);
    ggml_tensor * k = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, Hk, T, B);
    ggml_tensor * v = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, H, T, B);
    ggml_tensor * g = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, H, T, B);
    ggml_tensor * bt = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, H, T, B);
    ggml_tensor * st = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, S, H, B);
    ggml_tensor *pk = nullptr, *pv = nullptr, *pgb = nullptr, *nr = nullptr, * o;
    if (mode == 1) {
        pk = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, Hk, NP, B);
        pv = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, H, NP, B);
        pgb = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, H, 2 * NP, B);
        nr = ggml_new_tensor_1d(c, GGML_TYPE_I32, B);
        o = ggml_gated_delta_net_ext(c, q, k, v, g, bt, st, pk, pv, pgb, nr, keep);
    } else {
        o = ggml_gated_delta_net(c, q, k, v, g, bt, st, K);
    }
    ggml_cgraph * gr = ggml_new_graph(c); ggml_build_forward_expand(gr, o);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);

    const float ks = 1.0f / std::sqrt((float) S);
    auto fill = [&](ggml_tensor * t, float a, float b0) { std::vector<float> d(ggml_nelements(t)); for (auto & x : d) x = b0 + a * frand(); ggml_backend_tensor_set(t, d.data(), 0, d.size() * 4); return d; };
    auto qf = fill(q, 1.f, 0); auto kf = fill(k, ks, 0); auto vf = fill(v, 1.f, 0);
    auto gf = fill(g, 0.25f, -0.25f); auto bf = fill(bt, 0.4f, 0.5f); auto sf = fill(st, 0.5f, 0);
    std::vector<float> pkf, pvf, pgf; std::vector<int> nrf(B, 0);
    if (mode == 1) {
        pkf = fill(pk, ks, 0); pvf = fill(pv, 1.f, 0); pgf.resize(ggml_nelements(pgb));
        for (size_t i = 0; i < pgf.size(); i++) pgf[i] = 0;
        { auto tmp = fill(pgb, 0.25f, 0.0f); pgf = tmp; }
        // gates in the first NP rows are log-decays (negative), betas in the last NP rows are in (0,1)
        for (int b = 0; b < B; b++) for (int t = 0; t < 2 * NP; t++) for (int h = 0; h < H; h++) {
            float & x = pgf[(((size_t) b * 2 * NP + t) * H + h)]; x = t < NP ? -std::fabs(x) : 0.5f + 0.4f * x;
        }
        ggml_backend_tensor_set(pgb, pgf.data(), 0, pgf.size() * 4);
        for (int b = 0; b < B; b++) nrf[b] = (b % 3 == 0) ? NP : (b % 3 == 1 ? 2 : 0);
        ggml_backend_tensor_set(nr, nrf.data(), 0, B * 4);
    }
    ggml_backend_graph_compute(be, gr);
    std::vector<float> out(ggml_nelements(o)); ggml_backend_tensor_get(o, out.data(), 0, out.size() * 4);

    const size_t attn_n = (size_t) S * H * T * B, snap_n = (size_t) S * S * H * B;
    const double scale = 1.0 / std::sqrt((double) S);
    double se = 0, sr = 0, mx = 0, sse = 0, ssr = 0;
    std::vector<double> M((size_t) S * S);
    for (int b = 0; b < B; b++) for (int h = 0; h < H; h++) {
        const int hq = h % Hk;
        for (int j = 0; j < S; j++) for (int i = 0; i < S; i++) M[(size_t) j * S + i] = sf[(((size_t) b * H + h) * S + j) * S + i];
        const int n_r = mode == 1 ? nrf[b] : 0;
        auto step = [&](const float * kk, const float * vv, const float * qq, double gg, double beta, float * attn) {
            for (auto & x : M) x *= gg;
            for (int j = 0; j < S; j++) {
                double s = 0; for (int i = 0; i < S; i++) s += M[(size_t) j * S + i] * kk[i];
                const double d = (vv[j] - s) * beta;
                for (int i = 0; i < S; i++) M[(size_t) j * S + i] += d * kk[i];
            }
            if (attn) for (int j = 0; j < S; j++) { double s = 0; for (int i = 0; i < S; i++) s += M[(size_t) j * S + i] * qq[i]; attn[j] = (float) (s * scale); }
        };
        std::vector<float> ref_attn((size_t) T * S);
        std::vector<std::vector<double>> snaps;
        std::vector<double> committed;
        for (int t = 0; t < n_r; t++) {
            step(&pkf[(((size_t) b * NP + t) * Hk + hq) * S], &pvf[(((size_t) b * NP + t) * H + h) * S], nullptr,
                 std::exp((double) pgf[((size_t) b * 2 * NP + t) * H + h]), pgf[((size_t) b * 2 * NP + NP + t) * H + h], nullptr);
        }
        committed = M;
        for (int t = 0; t < T; t++) {
            const size_t ib = ((size_t) b * T + t);
            step(&kf[(ib * Hk + hq) * S], &vf[(ib * H + h) * S], &qf[(ib * Hk + hq) * S], std::exp((double) gf[ib * H + h]), bf[ib * H + h], &ref_attn[(size_t) t * S]);
            snaps.push_back(M);
        }
        for (int t = 0; t < T; t++) for (int j = 0; j < S; j++) {
            const double r = ref_attn[(size_t) t * S + j], y = out[((size_t) b * T * H + (size_t) t * H + h) * S + j];
            se += (y - r) * (y - r); sr += r * r; mx = std::max(mx, std::fabs(y - r));
        }
        // states: slot s (0 = newest) holds the state after token T-1-s; keep: slot 0 holds the committed (post-replay) state; K=1: final state
        const int slots = mode == 1 ? 1 : K;
        for (int s = 0; s < slots && s < T; s++) {
            const std::vector<double> & R = (mode == 1 && keep) ? committed : snaps[T - 1 - s];
            const float * y = &out[attn_n + (size_t) s * snap_n + ((size_t) b * H + h) * S * S];
            for (size_t i = 0; i < (size_t) S * S; i++) { sse += (y[i] - R[i]) * (y[i] - R[i]); ssr += R[i] * R[i]; }
        }
    }
    const double rel = std::sqrt(se / (sr + 1e-30)), rels = std::sqrt(sse / (ssr + 1e-30));
    const bool ok = rel < 3e-5 && rels < 3e-5;
    printf("GDN S=%d H=%d Hk=%d T=%d B=%d K=%d %s%s nth=%d attn_rel=%.2e state_rel=%.2e max_abs=%.2g %s\n", S, H, Hk, T, B, K, mode ? "replay" : "snap", mode ? (keep ? "+keep" : "") : "", nth, rel, rels, mx, ok ? "OK" : "FAIL");
    ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    return ok ? 0 : 1;
}

// GDN_BENCH=1: timing of the prefill delta rule (K=1, column form), plain op. Shapes: one thread on 2 heads (16 row blocks; all
// data in L2), one CMG (12 threads, 8 heads), the model's (48 threads, 32 heads, 16 key heads). Prints us per call and cycles per
// token per row block at 2.0 GHz. Variants via GGML_GDN_PAIR / GGML_GDN_BC / GGML_GDN_NOOUT / GGML_GDN_PFW in the environment.
static void bench(int H, int Hk, int T, int nth, int reps) {
    const int S = 128;
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_init_params ip = { 64 << 20, nullptr, true };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * q = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, Hk, T, 1), * k = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, Hk, T, 1);
    ggml_tensor * v = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, H, T, 1), * g = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, H, T, 1);
    ggml_tensor * bt = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, H, T, 1), * st = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, S, H, 1);
    ggml_tensor * o = ggml_gated_delta_net(c, q, k, v, g, bt, st, 1);
    ggml_cgraph * gr = ggml_new_graph(c); ggml_build_forward_expand(gr, o);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
    const float ks = 1.0f / std::sqrt((float) S);
    auto fill = [&](ggml_tensor * t, float a, float b0) { std::vector<float> d(ggml_nelements(t)); for (auto & x : d) x = b0 + a * frand(); ggml_backend_tensor_set(t, d.data(), 0, d.size() * 4); };
    fill(q, 1.f, 0); fill(k, ks, 0); fill(v, 1.f, 0); fill(g, 0.25f, -0.25f); fill(bt, 0.4f, 0.5f); fill(st, 0.5f, 0);
    ggml_backend_graph_compute(be, gr); ggml_backend_graph_compute(be, gr);
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; r++) ggml_backend_graph_compute(be, gr);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
    const double items = H * (S / 16.0) / nth;
    printf("GDN bench H=%d Hk=%d T=%d nth=%d: %.1f us per call, %.0f cycles per token per row block (2.0 GHz, %.2f blocks per thread)\n",
           H, Hk, T, nth, us, us * 2000.0 / (T * items), items);
    ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
}

// v padded with zeros from dv to S entries (NemoChonk): the PAD node against a plain tensor with the same zeros, bit for bit
static int run_pad(int S, int dv, int H, int T, int mode, bool keep, bool dirty, int nth) {
    std::vector<float> res[2];
    for (int way = 0; way < 2; way++) {
        std::mt19937 r2(11); auto fr = [&] { return std::uniform_real_distribution<float>(-1.f, 1.f)(r2); };
        ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
        ggml_init_params ip = { 16 << 20, nullptr, true }; ggml_context * c = ggml_init(ip);
        const int B = 1, NP = 4;
        ggml_tensor * q = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, H, T, B), * k = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, H, T, B);
        ggml_tensor * vs = ggml_new_tensor_4d(c, GGML_TYPE_F32, way ? S : dv, H, T, B);
        ggml_tensor * v = way ? vs : ggml_reshape_4d(c, ggml_pad(c, ggml_reshape_3d(c, vs, dv, H, T), S - dv, 0, 0, 0), S, H, T, B);
        ggml_tensor * g = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, H, T, B), * bt = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, H, T, B);
        ggml_tensor * st = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, S, H, B), * pk = nullptr, * pv = nullptr, * pgb = nullptr, * nr = nullptr, * o;
        if (mode) {
            pk = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, H, NP, B); pv = ggml_new_tensor_4d(c, GGML_TYPE_F32, S, H, NP, B);
            pgb = ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, H, 2 * NP, B); nr = ggml_new_tensor_1d(c, GGML_TYPE_I32, B);
            o = ggml_gated_delta_net_ext(c, q, k, v, g, bt, st, pk, pv, pgb, nr, keep);
        } else o = ggml_gated_delta_net(c, q, k, v, g, bt, st, 1);
        ggml_cgraph * gr = ggml_new_graph(c); ggml_build_forward_expand(gr, o);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
        auto put = [&](ggml_tensor * t, float a, float b0) { std::vector<float> d(ggml_nelements(t)); for (auto & x : d) x = b0 + a * fr(); ggml_backend_tensor_set(t, d.data(), 0, d.size() * 4); };
        auto putv = [&](ggml_tensor * t, int w) { std::vector<float> d(ggml_nelements(t), 0.0f); const size_t n = ggml_nelements(t) / t->ne[0]; for (size_t i = 0; i < n; i++) for (int j = 0; j < w; j++) d[i * t->ne[0] + j] = fr(); ggml_backend_tensor_set(t, d.data(), 0, d.size() * 4); };
        put(q, 1.f, 0); put(k, 0.09f, 0); putv(vs, dv); put(g, 0.02f, -0.02f); put(bt, 0.4f, 0.5f);
        { std::vector<float> d((size_t) S * S * H, 0.0f); for (int h = 0; h < H; h++) for (int j = 0; j < S; j++) for (int i = 0; i < S; i++) if (j < dv || (dirty && h == 1)) d[((size_t) h * S + j) * S + i] = fr(); ggml_backend_tensor_set(st, d.data(), 0, d.size() * 4); }
        if (mode) { put(pk, 0.09f, 0); putv(pv, dv); std::vector<float> d(ggml_nelements(pgb)); for (size_t i = 0; i < d.size(); i++) d[i] = i < d.size() / 2 ? -0.02f : 0.6f; ggml_backend_tensor_set(pgb, d.data(), 0, d.size() * 4); const int32_t n = 2; ggml_backend_tensor_set(nr, &n, 0, 4); }
        ggml_backend_graph_compute(be, gr);
        res[way].resize(ggml_nelements(o)); ggml_backend_tensor_get(o, res[way].data(), 0, res[way].size() * 4);
        ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    }
    size_t bad = 0, nz = 0; for (size_t i = 0; i < res[0].size(); i++) { bad += !(res[0][i] == res[1][i]); nz += res[0][i] != 0.0f; }
    printf("PAD S=%d v=%d H=%d T=%d replay=%d keep=%d dirty=%d nth=%d: %zu of %zu differ (%zu non-zero) %s\n", S, dv, H, T, mode, keep, dirty, nth, bad, res[0].size(), nz, bad || !nz ? "FAIL" : "OK");
    return bad || !nz;
}

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (getenv("GDN_BENCH")) {
        bench(2, 1, 512, 1, 20); bench(8, 4, 512, 12, 20); bench(32, 16, 512, 48, 20);
        return 0;
    }
    int bad = 0;
    for (int nth : {1, 5, 8}) for (int T : {3, 48}) for (int dirty = 0; dirty < 2; dirty++) {
        bad += run_pad(128, 64, 24, T, 0, false, dirty, nth); bad += run_pad(128, 64, 24, T, 1, false, dirty, nth); bad += run_pad(128, 64, 24, T, 1, true, dirty, nth);
    }
    bad += run_pad(128, 40, 6, 20, 0, false, false, 4);
    if (getenv("GDN_TEST_PAD")) { printf("%s\n", bad ? "SOME FAILED" : "ALL OK"); return bad; }
    const char * q = getenv("GDN_TEST_QUICK");   // emulator: only the column-form cases at 8 threads
    if (q) {
        for (int T : {16, 33}) bad += run(128, 32, 16, T, 1, 1, 0, false, 8);
        bad += run(64, 8, 4, 20, 2, 1, 0, false, 3);
        bad += run(128, 32, 16, 17, 2, 1, 0, false, 5);
        for (int T : {64, 130, 200}) for (int nth : {8, 5}) bad += run(128, 32, 16, T, 1, 1, 0, false, nth);   // chunked form
        bad += run(64, 8, 4, 100, 1, 1, 0, false, 3);
        for (int T : {16, 33, 200}) for (int nth : {8, 5}) bad += run(128, 32, 16, T, 3, 1, 1, false, nth);   // replay, column form
        bad += run(64, 8, 4, 40, 3, 1, 1, false, 3);
        printf("%s\n", bad ? "SOME FAILED" : "ALL OK");
        return bad;
    }
    for (int nth : {1, 8, 48}) {
        for (int T : {1, 2, 3, 4, 8, 16, 17, 40}) bad += run(128, 32, 16, T, 1, 1, 0, false, nth);
        for (int T : {64, 130, 512, 700}) bad += run(128, 32, 16, T, 1, 1, 0, false, nth);   // chunked form (many tokens)
        bad += run(128, 32, 16, 33, 2, 1, 0, false, nth);
        bad += run(64, 8, 4, 20, 2, 1, 0, false, nth);
        bad += run(128, 32, 16, 5, 3, 1, 0, false, nth);
        bad += run(128, 16, 16, 4, 2, 1, 0, false, nth);
        bad += run(64, 8, 4, 3, 2, 1, 0, false, nth);
        for (int T : {1, 2, 4, 5}) bad += run(128, 32, 16, T, 2, 3, 0, false, nth);
        for (int T : {1, 3, 5}) for (int keep = 0; keep < 2; keep++) bad += run(128, 32, 16, T, 3, 1, 1, keep, nth);
        for (int T : {16, 33, 200}) bad += run(128, 32, 16, T, 3, 1, 1, false, nth);   // replay, column form
    }
    printf("%s\n", bad ? "SOME FAILED" : "ALL OK");
    return bad;
}
