// Correctness test: SVE-512 flash attention (GGML_SDOT_FA) vs a double-precision reference. f32 Q, f16 K/V, optional causal f16 mask.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static std::mt19937 rng(77);
static float frand() { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); }

static int run(int D, int H, int Hkv, int N, int Nkv, bool masked, int nth) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_init_params ip = { 16 << 20, nullptr, true };
    ggml_context * c = ggml_init(ip);
    const int NP = (N + 63) / 64 * 64;
    ggml_tensor * q = ggml_new_tensor_3d(c, GGML_TYPE_F32, D, N, H);
    ggml_tensor * k = ggml_new_tensor_3d(c, GGML_TYPE_F16, D, Nkv, Hkv);
    ggml_tensor * v = ggml_new_tensor_3d(c, GGML_TYPE_F16, D, Nkv, Hkv);
    ggml_tensor * m = masked ? ggml_new_tensor_2d(c, GGML_TYPE_F16, Nkv, NP) : nullptr;
    const float scale = 1.0f / std::sqrt((float) D);
    ggml_tensor * o = ggml_flash_attn_ext(c, q, k, v, m, scale, 0.0f, 0.0f);
    ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, o);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);

    std::vector<float> qf((size_t) D * N * H), kf((size_t) D * Nkv * Hkv), vf(kf.size());
    for (auto & x : qf) x = frand() * 2.f;
    for (auto & x : kf) x = ggml_fp16_to_fp32(ggml_fp32_to_fp16(frand() * 2.f));
    for (auto & x : vf) x = ggml_fp16_to_fp32(ggml_fp32_to_fp16(frand()));
    std::vector<ggml_fp16_t> k16(kf.size()), v16(vf.size());
    for (size_t i = 0; i < kf.size(); i++) { k16[i] = ggml_fp32_to_fp16(kf[i]); v16[i] = ggml_fp32_to_fp16(vf[i]); }
    std::vector<ggml_fp16_t> mk;
    if (masked) {
        mk.resize((size_t) Nkv * NP);
        for (int i = 0; i < NP; i++) for (int j = 0; j < Nkv; j++)
            mk[(size_t) i * Nkv + j] = ggml_fp32_to_fp16((i < N && j > Nkv - N + i) ? -INFINITY : 0.0f);
    }
    ggml_backend_tensor_set(q, qf.data(), 0, qf.size() * 4);
    ggml_backend_tensor_set(k, k16.data(), 0, k16.size() * 2);
    ggml_backend_tensor_set(v, v16.data(), 0, v16.size() * 2);
    if (m) ggml_backend_tensor_set(m, mk.data(), 0, mk.size() * 2);
    ggml_backend_graph_compute(be, g);
    std::vector<float> out(ggml_nelements(o)); ggml_backend_tensor_get(o, out.data(), 0, out.size() * 4);

    double se = 0, sr = 0, mx = 0;
    const int G = H / Hkv;
    std::vector<double> lg(Nkv);
    for (int h = 0; h < H; h++) for (int n = 0; n < N; n++) {
        const int kh = h / G; double mxl = -1e300;
        for (int j = 0; j < Nkv; j++) {
            double s = 0; for (int d = 0; d < D; d++) s += (double) qf[((size_t) h * N + n) * D + d] * kf[((size_t) kh * Nkv + j) * D + d];
            s *= scale; if (masked && j > Nkv - N + n) s = -1e300; lg[j] = s; mxl = std::max(mxl, s);
        }
        double L = 0; for (int j = 0; j < Nkv; j++) { lg[j] = lg[j] <= -1e299 ? 0 : std::exp(lg[j] - mxl); L += lg[j]; }
        for (int d = 0; d < D; d++) {
            double a = 0; for (int j = 0; j < Nkv; j++) a += lg[j] * vf[((size_t) kh * Nkv + j) * D + d];
            a /= L;
            const double y = out[((size_t) n * H + h) * D + d], df = y - a;
            se += df * df; sr += a * a; mx = std::max(mx, std::fabs(df));
        }
    }
    const double rel = std::sqrt(se / (sr + 1e-30));
    printf("FA D=%d H=%d Hkv=%d N=%d Nkv=%d mask=%d nth=%d rel_rms=%.2e max_abs=%.3g %s\n", D, H, Hkv, N, Nkv, (int) masked, nth, rel, mx, rel < 2e-4 ? "OK" : "FAIL");
    ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    return rel < 2e-4 ? 0 : 1;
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

int main(int argc, char ** argv) {
    int bad = 0;
    for (int nth : {1, 8, 48}) { bad += run_rms(2048, 1, 37, nth); bad += run_rms(8192, 5, 3, nth); bad += run_rms(256, 16, 33, nth); bad += run_rms(100, 1, 1, nth); }
    if (argc > 1) { printf(bad ? "FAILED %d\n" : "ALL OK\n", bad); return bad != 0; }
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
