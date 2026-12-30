// flash attention with an indexed position bias and sinks (Inkling 2) against ggml's reference path; RBA_BENCH=1: time of 1024 queries, 2048 keys with 48 threads
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include <sys/syscall.h>
#include <unistd.h>
static void hint(ggml_tensor * m, int N, int NK) {   // FA_HINT=1: the cells of each query's user as the cache writes them into the mask
    if (!getenv("FA_HINT") || N > 14) return;
    std::vector<ggml_fp16_t> x((size_t) N * NK); ggml_backend_tensor_get(m, x.data(), 0, x.size() * 2); m->op_params[0] = 0x4b565247; m->op_params[1] = N;
    for (int i = 0; i < N; i++) { int a = 0, b = NK; while (a < b && x[(size_t) i * NK + a] == 0xFC00) a++; while (b > a && x[(size_t) i * NK + b - 1] == 0xFC00) b--; m->op_params[2 + i] = (a / 256) << 16 | (b + 255) / 256; }
}
static std::mt19937 rng(5); static float fr(float s) { return std::uniform_real_distribution<float>(-s, s)(rng); }
static int run(int D, int H, int Hk, int N, int NK, int bins, int swa, bool sink, int nth, bool bench) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth); ggml_init_params ip = { 4 << 20, nullptr, true }; ggml_context * c = ggml_init(ip);
    ggml_tensor * q = ggml_new_tensor_3d(c, GGML_TYPE_F32, D, N, H), * k0 = ggml_new_tensor_3d(c, GGML_TYPE_F16, D, Hk, NK), * v0 = ggml_new_tensor_3d(c, GGML_TYPE_F16, D, Hk, NK), * k = ggml_permute(c, k0, 0, 2, 1, 3), * v = ggml_permute(c, v0, 0, 2, 1, 3),   // as in the cache: the key heads of a row side by side
                 * m = ggml_new_tensor_2d(c, GGML_TYPE_F16, NK, N);
    ggml_tensor * b = ggml_new_tensor_3d(c, GGML_TYPE_F32, bins, H, N), * ix = ggml_new_tensor_2d(c, GGML_TYPE_I32, NK, N), * sk = ggml_new_tensor_1d(c, GGML_TYPE_F32, H), * o = ggml_flash_attn_ext(c, q, k, v, m, 1.0f / std::sqrt((float) D), 0, 0);
    if (sink) ggml_flash_attn_ext_set_sinks(o, sk); ggml_flash_attn_ext_set_bias(o, b, ix);
    ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, sk); ggml_build_forward_expand(g, o); ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
    auto f32 = [&](ggml_tensor * t, float s) { std::vector<float> x(ggml_nelements(t)); for (auto & y : x) y = fr(s); ggml_backend_tensor_set(t, x.data(), 0, ggml_nbytes(t)); };
    auto f16 = [&](ggml_tensor * t, float s) { std::vector<ggml_fp16_t> x(ggml_nelements(t)); for (auto & y : x) y = ggml_fp32_to_fp16(fr(s)); ggml_backend_tensor_set(t, x.data(), 0, ggml_nbytes(t)); };
    f32(q, 2); f16(k0, 2); f16(v0, 1); f32(b, 3); f32(sk, 2);
    std::vector<ggml_fp16_t> mk((size_t) NK * N); std::vector<int32_t> id((size_t) NK * N);
    static const int U = getenv("FA_USERS") ? atoi(getenv("FA_USERS")) : 0; auto other = [&](int i, int j) { const int u = std::min(U, N); return u > 1 && NK > 8 * N && (int64_t) j * u / NK != (int64_t) i * u / N; };   // as in test-fa
    for (int i = 0; i < N; i++) for (int j = 0; j < NK; j++) { const int d = NK - N + i - j; mk[(size_t) i * NK + j] = ggml_fp32_to_fp16(d < 0 || d >= swa || other(i, j) ? -INFINITY : 0.0f); id[(size_t) i * NK + j] = d < 0 || d >= bins ? bins - 1 : d; }
    ggml_backend_tensor_set(m, mk.data(), 0, ggml_nbytes(m)); ggml_backend_tensor_set(ix, id.data(), 0, ggml_nbytes(ix)); hint(m, N, NK);
    std::vector<float> r[2]; double ms = 0;
    for (int u = 0; u < 2; u++) {
        ggml_backend_cpu_set_use_ref(be, u == 0); if (bench && u == 0) { r[0].assign(ggml_nelements(o), 0); continue; }
        for (int z = 0; z < (bench ? 6 : 1); z++) { const auto t0 = std::chrono::steady_clock::now(); ggml_backend_graph_compute(be, g); ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }
        r[u].resize(ggml_nelements(o)); ggml_backend_tensor_get(o, r[u].data(), 0, ggml_nbytes(o));
    }
#if defined(__linux__)
    if (getenv("RBA_PAGES")) { size_t n[8] = {}, own = 0, all = 0; const size_t pg = sysconf(_SC_PAGESIZE); for (ggml_tensor * t : { k0, v0 }) for (uintptr_t a = ((uintptr_t) t->data + pg - 1) / pg; a < ((uintptr_t) t->data + ggml_nbytes(t)) / pg; a++) {
        void * x = (void *) (a * pg); int st = -1; if (syscall(SYS_move_pages, 0, 1ul, &x, nullptr, &st, 0) == 0 && st >= 0 && st < 8) { n[st]++; own += st % 4 == (int) (a * pg / 65536 % 4); } all++; }
        printf("node of the pages: %zu %zu %zu %zu %zu %zu %zu %zu; on the node expected from their address: %zu of %zu\n", n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7], own, all); }
#endif
    double se = 0, sr = 0, mx = 0; for (size_t i = 0; i < r[0].size(); i++) { const double d = r[0][i] - r[1][i]; se += d * d; sr += (double) r[0][i] * r[0][i]; mx = std::max(mx, std::isnan(d) ? 1e9 : std::fabs(d)); }
    const double rel = std::sqrt(se / (sr + 1e-30)); const bool bad = !bench && !(rel < (!(getenv("GGML_FA_F16") && atoi(getenv("GGML_FA_F16")) == 0) ? 5e-3 : 2e-5));
    if (bench) printf("D %d heads %d / %d, %d queries, %d keys, window %d: %.2f ms\n", D, H, Hk, N, NK, swa, ms); else printf("D %d H %d/%d N %d NK %d bins %d window %d sinks %d nth %d: rel %.1e max %.1e %s\n", D, H, Hk, N, NK, bins, swa, sink, nth, rel, mx, bad ? "FAIL" : "OK");
    ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be); return bad;
}
int main() {
    if (!getenv("RBA_BENCH") && !getenv("RBA_DEEP") && !getenv("RBA_SHAPE")) setenv("GGML_FA_BIAS_PG", "64", 0);
    if (const char * e = getenv("RBA_SHAPE")) { int nk = 0, nth = 0; sscanf(e, "%d,%d", &nk, &nth); run(128, 24, 8, 1, nk, 1025, 1 << 20, true, nth, true); return 0; }
    int bad = 0; const bool quick = getenv("RBA_QUICK");
    if (getenv("FA_HINT")) { for (int N : {1, 2, 3, 4}) for (int w : {1 << 20, 200}) bad += run(32, 6, 2, N, 1300, 129, w, true, 3, false); printf(bad ? "FAILED %d\n" : "ALL OK\n", bad); return bad != 0; }   // the ranges of set_input_attn_mask, with FA_USERS
    for (int nth : quick ? std::vector<int>{1, 3} : std::vector<int>{1, 4, 48}) for (int N : {1, 2, 3, 4, 7, 16, 33}) for (int NK : {N, N + 37, 300}) for (int s = 0; s < 2; s++) { if (NK < N) continue; bad += run(128, 24, 8, N, NK, 65, s ? 40 : 1 << 20, true, nth, false); bad += run(32, 10, 2, N, NK, 1025, 1 << 20, s, nth, false); }
    if (!getenv("RBA_BENCH")) { for (int nth : quick ? std::vector<int>{1, 3} : std::vector<int>{1, 3, 16, 48}) for (int N : {1, 2, 3, 4, 5, 8}) for (int NK : {65, 700}) for (int w : {1 << 20, 200}) bad += run(128, 24, 8, N, NK, 129, w, true, nth, false); }   // units by page
    if (getenv("RBA_DEEP")) { for (int nk : {16384, 65536, 131072, 245760}) run(128, 24, 8, 1, nk, 1025, 1 << 20, true, 48, true); return bad != 0; }
    if (getenv("RBA_BENCH")) { for (int nk : {256, 2048, 16384, 131072}) run(128, 24, 8, 1, nk, 1025, 1 << 20, true, 48, true);
        run(128, 24, 8, 1024, 1024, 1025, 1 << 20, true, 48, true); run(128, 24, 8, 1024, 2048, 1025, 1 << 20, true, 48, true); run(128, 24, 8, 1024, 2048, 1025, 512, true, 48, true); run(128, 24, 8, 1024, 16384, 1025, 1 << 20, true, 48, true); }
    printf(bad ? "FAILED %d\n" : "ALL OK\n", bad); return bad != 0;
}
