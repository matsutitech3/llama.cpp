// Correctness test: SDOT q4_0 buffer path vs stock q4_0 path (MUL_MAT and MUL_MAT_ID). Run with GGML_SDOT_Q4=1.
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
extern "C" ggml_backend_buffer_type_t ggml_backend_cpu_sdot_buffer_type(void);

static std::mt19937 rng(1234);
static float frand() { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); }

static bool g_bf16 = false, g_q6 = false, g_bcast = false;   // g_bcast: MUL_MAT_ID input has one row per token (ne11 = 1), as gate/up do
static int run(bool moe, int K, int M, int E, int n_used, int T, int nth) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_backend_buffer_type_t bs = ggml_backend_cpu_sdot_buffer_type();
    if (!bs) { printf("sdot buffer type unavailable\n"); return 1; }
    const size_t mem = 1 << 20;
    std::vector<float> wf((size_t) K * M * (moe ? E : 1)); for (auto & v : wf) v = frand();
    const ggml_type WT = g_bf16 ? GGML_TYPE_BF16 : g_q6 ? GGML_TYPE_Q6_K : GGML_TYPE_Q4_0;
    std::vector<uint8_t> wq(ggml_row_size(WT, K) * M * (moe ? E : 1));
    if (g_bf16) ggml_fp32_to_bf16_row(wf.data(), (ggml_bf16_t *) wq.data(), (int64_t) wf.size());
    else ggml_quantize_chunk(WT, wf.data(), wq.data(), 0, (int64_t) M * (moe ? E : 1), K, nullptr);
    const int ne11 = moe ? (g_bcast ? 1 : n_used) : 1;
    std::vector<float> xf((size_t) K * ne11 * T); for (auto & v : xf) v = frand() * 3.f;
    std::vector<int32_t> ids((size_t) n_used * T);
    for (int t = 0; t < T; t++) { // distinct experts per token
        std::vector<int> p(E); for (int i = 0; i < E; i++) p[i] = i; std::shuffle(p.begin(), p.end(), rng);
        for (int s = 0; s < n_used; s++) ids[(size_t) t * n_used + s] = p[s];
    }
    std::vector<float> out[2];
    for (int variant = 0; variant < 2; variant++) {
        ggml_init_params ip = { mem, nullptr, true };
        ggml_context * cw = ggml_init(ip), * ca = ggml_init(ip);
        ggml_tensor * w = moe ? ggml_new_tensor_3d(cw, WT, K, M, E) : ggml_new_tensor_2d(cw, WT, K, M);
        ggml_backend_buffer_t bw = variant ? ggml_backend_alloc_ctx_tensors_from_buft(cw, bs)
                                           : ggml_backend_alloc_ctx_tensors_from_buft(cw, ggml_backend_cpu_buffer_type());
        ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
        ggml_tensor * x = moe ? ggml_new_tensor_3d(ca, GGML_TYPE_F32, K, ne11, T) : ggml_new_tensor_2d(ca, GGML_TYPE_F32, K, T);
        ggml_tensor * id = moe ? ggml_new_tensor_2d(ca, GGML_TYPE_I32, n_used, T) : nullptr;
        ggml_tensor * o = moe ? ggml_mul_mat_id(ca, w, x, id) : ggml_mul_mat(ca, w, x);
        ggml_cgraph * g = ggml_new_graph(ca); ggml_build_forward_expand(g, o);
        ggml_backend_buffer_t ba = ggml_backend_alloc_ctx_tensors(ca, be);
        ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);
        if (id) ggml_backend_tensor_set(id, ids.data(), 0, ids.size() * 4);
        ggml_backend_graph_compute(be, g);
        out[variant].resize(ggml_nelements(o)); ggml_backend_tensor_get(o, out[variant].data(), 0, out[variant].size() * 4);
        ggml_backend_buffer_free(ba); ggml_backend_buffer_free(bw); ggml_free(cw); ggml_free(ca);
    }
    double se = 0, sr = 0, mx = 0;
    for (size_t i = 0; i < out[0].size(); i++) { double d = out[0][i] - out[1][i]; se += d * d; sr += (double) out[0][i] * out[0][i]; mx = std::max(mx, std::fabs(d)); }
    const double rel = std::sqrt(se / (sr + 1e-30));
    printf("%s%s%s K=%d M=%d E=%d used=%d T=%d nth=%d  rel_rms_err=%.2e max_abs=%.3g  %s\n", g_bf16 ? "[bf16] " : g_q6 ? "[q6_K] " : "", g_bcast ? "[ne11=1] " : "", moe ? "MUL_MAT_ID" : "MUL_MAT   ", K, M, E, n_used, T, nth, rel, mx, rel < ((g_bf16 || g_q6) ? 3e-2 : 1e-2) ? "OK" : "FAIL");
    ggml_backend_free(be);
    return rel < ((g_bf16 || g_q6) ? 3e-2 : 1e-2) ? 0 : 1;
}

// gate + up + SwiGLU graph (decode): stock path on plain weights vs sdot weights with GGML_FUSE_GLU=1 (one fused node)
static int run_glu(bool moe, int K, int M, int E, int n_used, int nth) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_backend_buffer_type_t bs = ggml_backend_cpu_sdot_buffer_type();
    const int ne11 = moe ? (g_bcast ? 1 : n_used) : 1;
    const size_t rows = (size_t) M * (moe ? E : 1);
    std::vector<float> wf((size_t) K * rows);
    std::vector<uint8_t> wq[2];
    for (int v = 0; v < 2; v++) { for (auto & x : wf) x = frand(); wq[v].resize(ggml_row_size(GGML_TYPE_Q4_0, K) * rows); ggml_quantize_chunk(GGML_TYPE_Q4_0, wf.data(), wq[v].data(), 0, rows, K, nullptr); }
    std::vector<float> xf((size_t) K * ne11); for (auto & v : xf) v = frand() * 3.f;
    std::vector<int32_t> ids(n_used); { std::vector<int> p(E ? E : 1); for (int i = 0; i < E; i++) p[i] = i; std::shuffle(p.begin(), p.end(), rng); for (int s = 0; s < n_used; s++) ids[s] = p[s]; }
    std::vector<float> out[2];
    for (int variant = 0; variant < 2; variant++) {
        ggml_init_params ip = { 1 << 20, nullptr, true };
        ggml_context * cw = ggml_init(ip), * ca = ggml_init(ip);
        ggml_tensor * wg = moe ? ggml_new_tensor_3d(cw, GGML_TYPE_Q4_0, K, M, E) : ggml_new_tensor_2d(cw, GGML_TYPE_Q4_0, K, M);
        ggml_tensor * wu = moe ? ggml_new_tensor_3d(cw, GGML_TYPE_Q4_0, K, M, E) : ggml_new_tensor_2d(cw, GGML_TYPE_Q4_0, K, M);
        ggml_backend_buffer_t bw = variant ? ggml_backend_alloc_ctx_tensors_from_buft(cw, bs) : ggml_backend_alloc_ctx_tensors_from_buft(cw, ggml_backend_cpu_buffer_type());
        ggml_backend_tensor_set(wg, wq[0].data(), 0, wq[0].size()); ggml_backend_tensor_set(wu, wq[1].data(), 0, wq[1].size());
        ggml_tensor * x = moe ? ggml_new_tensor_3d(ca, GGML_TYPE_F32, K, ne11, 1) : ggml_new_tensor_2d(ca, GGML_TYPE_F32, K, 1);
        ggml_tensor * id = moe ? ggml_new_tensor_2d(ca, GGML_TYPE_I32, n_used, 1) : nullptr;
        ggml_tensor * gt = moe ? ggml_mul_mat_id(ca, wg, x, id) : ggml_mul_mat(ca, wg, x);
        ggml_tensor * up = moe ? ggml_mul_mat_id(ca, wu, x, id) : ggml_mul_mat(ca, wu, x);
        ggml_tensor * o = ggml_swiglu_split(ca, gt, up);
        ggml_cgraph * g = ggml_new_graph(ca); ggml_build_forward_expand(g, o);
        ggml_backend_buffer_t ba = ggml_backend_alloc_ctx_tensors(ca, be);
        ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);
        if (id) ggml_backend_tensor_set(id, ids.data(), 0, ids.size() * 4);
        ggml_backend_graph_compute(be, g);
        out[variant].resize(ggml_nelements(o)); ggml_backend_tensor_get(o, out[variant].data(), 0, out[variant].size() * 4);
        ggml_backend_buffer_free(ba); ggml_backend_buffer_free(bw); ggml_free(cw); ggml_free(ca);
    }
    double se = 0, sr = 0;
    for (size_t i = 0; i < out[0].size(); i++) { double d = out[0][i] - out[1][i]; se += d * d; sr += (double) out[0][i] * out[0][i]; }
    const double rel = std::sqrt(se / (sr + 1e-30));
    printf("%s%s GLU K=%d M=%d E=%d used=%d nth=%d  rel_rms_err=%.2e  %s\n", g_bcast ? "[ne11=1] " : "", moe ? "MUL_MAT_ID" : "MUL_MAT   ", K, M, E, n_used, nth, rel, rel < 1e-2 ? "OK" : "FAIL");
    ggml_backend_free(be);
    return rel < 1e-2 ? 0 : 1;
}

int main() {
    int bad = 0;
    const bool sk_only = getenv("SDOT_TEST_SK_ONLY") != nullptr;   // only the stream-K shapes (the full suite takes 15+ min in qemu)
    if (getenv("SDOT_TEST_GLU_ONLY")) {   // fused gate/up/SwiGLU nodes (run with GGML_FUSE_GLU=1 GGML_FUSE_DEBUG=1)
        for (int nth : {4, 8, 12, 24}) {
            for (auto km : {std::pair<int, int>{2048, 512}, {512, 2048}, {1024, 64}, {4096, 256}}) bad += run_glu(false, km.first, km.second, 0, 0, nth);
            for (int bc = 0; bc < 2; bc++) { g_bcast = bc; bad += run_glu(true, 1024, 256, 16, 8, nth); bad += run_glu(true, 512, 512, 16, 4, nth); bad += run_glu(true, 2048, 32, 8, 3, nth); }
            g_bcast = false;
        }
        printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
        return bad != 0;
    }
    if (getenv("SDOT_TEST_MOE_ONLY")) {   // MoE decode / verification shapes only (GGML_SDOT_MOEPF check)
        for (int nth : {4, 12})
            for (int bc = 0; bc < 2; bc++) {
                g_bcast = bc;
                for (int T : {1, 2}) { bad += run(true, 1024, 256, 16, 8, T, nth); bad += run(true, 512, 512, 16, 4, T, nth); }
            }
        printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
        return bad != 0;
    }
    if (!sk_only)
    for (int nth : {1, 8}) {
        for (int T : {1, 3, 8, 19, 40}) bad += run(false, 512, 96, 0, 0, T, nth);
        for (int T : {1, 2, 3, 9}) bad += run(false, 512, 260, 0, 0, T, nth);
        for (int T : {1, 5, 37}) bad += run(true, 256, 64, 8, 2, T, nth);
    }
    if (sk_only) goto sk_section;
    // few-token paths (decode and speculative verification, barrier-free): dense T up to 8, MoE up to 8 tokens
    for (int nth : {1, 8, 48}) {
        for (int T : {2, 3, 4, 5, 6, 7, 8, 9}) { bad += run(false, 2048, 512, 0, 0, T, nth); bad += run(false, 512, 260, 0, 0, T, nth); }
        for (int T : {3, 5}) bad += run(false, 4096, 128, 0, 0, T, nth);   // T*nb > 512: shared path
        for (int bc = 0; bc < 2; bc++) {
            g_bcast = bc;
            for (int T : {1, 2, 3, 4, 5, 6, 8, 9}) { bad += run(true, 512, 256, 16, 8, T, nth); bad += run(true, 256, 64, 8, 4, T, nth); }
        }
        g_bcast = false;
    }
    for (int nth : {8, 24, 48})
        for (int M : {32, 48, 96, 512, 100, 260})
            for (int T : {19, 64, 131}) bad += run(false, 512, M, 0, 0, T, nth);
    g_bf16 = true;
    for (int nth : {1, 8, 48}) {
        for (int T : {1, 2, 3, 8, 19, 131}) { bad += run(false, 2048, 512, 0, 0, T, nth); bad += run(false, 2048, 128, 0, 0, T, nth); }
        for (int T : {1, 9, 40}) bad += run(false, 256, 260, 0, 0, T, nth);
    }
    g_bf16 = false; g_q6 = true;
    for (int nth : {1, 8, 48})
        for (int T : {1, 2, 9}) { bad += run(false, 2048, 512, 0, 0, T, nth); bad += run(false, 256, 260, 0, 0, T, nth); }
    g_q6 = false;
sk_section:
    // single-token (decode) shapes for stream-K (GGML_SPLITK=1): tile counts that do not divide by the 12 threads of a CMG, tiles
    // fewer than threads, ragged M, K up to 8192 (private records with nb = 256), bf16 / q6_K row streams (512 B per block)
    for (int nth : {4, 12, 24, 48}) {
        for (auto km : {std::pair<int, int>{2048, 512}, {8192, 260}, {2048, 64}, {4096, 2048}, {2048, 100}, {4096, 260}, {1024, 48 * 16}, {512, 2048}, {8192, 64}})
            bad += run(false, km.first, km.second, 0, 0, 1, nth);
        g_bf16 = true;
        for (auto km : {std::pair<int, int>{2048, 128}, {2048, 512}, {4096, 260}}) bad += run(false, km.first, km.second, 0, 0, 1, nth);
        g_bf16 = false; g_q6 = true;
        for (auto km : {std::pair<int, int>{2048, 512}, {4096, 260}}) bad += run(false, km.first, km.second, 0, 0, 1, nth);
        g_q6 = false;
    }
    printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
    return bad != 0;
}
