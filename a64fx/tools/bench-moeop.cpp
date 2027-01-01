// one MUL_MAT_ID (experts, prefill size) by weight type, with and without the outer scale of nvfp4: time per call with 48 threads
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
int main(int argc, char ** argv) {
    const int T = argc > 1 ? atoi(argv[1]) : 1024, K = argc > 3 ? atoi(argv[3]) : 2304, M = argc > 4 ? atoi(argv[4]) : 2304, E = argc > 5 ? atoi(argv[5]) : 128, U = argc > 6 ? atoi(argv[6]) : 8, nth = argc > 2 ? atoi(argv[2]) : 48; std::mt19937 rng(1);
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_backend_buffer_type_t bs = nullptr; { ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU); auto f = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
        if (f) for (auto b = f(dev); b && *b; b++) if (strstr(ggml_backend_buft_name(*b), "SDOT")) bs = *b; }
    if (!bs) { printf("no SDOT buffer type\n"); return 1; }
    struct { const char * n; ggml_type t; int scale; } c[] = { { "iq4_nl", GGML_TYPE_IQ4_NL, 0 }, { "iq4_nl + scale", GGML_TYPE_IQ4_NL, 1 }, { "nvfp4, one scale", GGML_TYPE_NVFP4, 1 }, { "nvfp4, scale per expert", GGML_TYPE_NVFP4, 2 }, { "nvfp4, scale per row and expert", GGML_TYPE_NVFP4, 3 }, { "nvfp4, no subnormal scales", GGML_TYPE_NVFP4, 1 }, { "nvfp4, all subnormal", GGML_TYPE_NVFP4, 1 } };
    const bool per_slot = getenv("MOEOP_SLOT") != nullptr;   // one input row per token and expert (down)
    const int only = getenv("MOEOP_ONLY") ? atoi(getenv("MOEOP_ONLY")) : -1;
    for (int k = 0; k < 7; k++) {
        if (only >= 0 && k != only) continue;
        ggml_init_params ip = { 1 << 20, nullptr, true }; ggml_context * cw = ggml_init(ip), * ca = ggml_init(ip); ggml_tensor * w = ggml_new_tensor_3d(cw, c[k].t, K, M, E); ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, bs);
        { std::vector<uint8_t> q(ggml_nbytes(w)); for (size_t i = 0; i + 4 <= q.size(); i += 4) { const uint32_t r = rng(); memcpy(&q[i], &r, 4); }
          if (c[k].t == GGML_TYPE_NVFP4) for (size_t i = 0; i < q.size(); i += 36) for (int j = 0; j < 4; j++) q[i + j] = k == 5 ? 0x20 + q[i + j] % 0x40 : k == 6 ? 1 + q[i + j] % 7 : 1 + q[i + j] % 0x7E;
          else for (size_t i = 0; i < q.size(); i += 18) { q[i] = 0x12; q[i + 1] = 0x2C; } ggml_backend_tensor_set(w, q.data(), 0, q.size()); }
        ggml_tensor * x = ggml_new_tensor_3d(ca, GGML_TYPE_F32, K, per_slot ? U : 1, T), * id = ggml_new_tensor_2d(ca, GGML_TYPE_I32, U, T), * s = c[k].scale == 1 ? ggml_new_tensor_1d(ca, GGML_TYPE_F32, 1) : c[k].scale == 2 ? ggml_new_tensor_1d(ca, GGML_TYPE_F32, E) : c[k].scale == 3 ? ggml_new_tensor_2d(ca, GGML_TYPE_F32, M, E) : nullptr;
        ggml_tensor * o = ggml_mul_mat_id_ext(ca, w, x, id, s, nullptr); ggml_cgraph * g = ggml_new_graph(ca); ggml_build_forward_expand(g, o); ggml_backend_buffer_t ba = ggml_backend_alloc_ctx_tensors(ca, be);
        std::vector<float> xf((size_t) ggml_nelements(x)); for (auto & v : xf) v = (rng() % 2001) * 1e-3f - 1.0f; ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * 4);
        std::vector<int32_t> ids((size_t) U * T); std::vector<int> p(E); for (int i = 0; i < E; i++) p[i] = i; for (int t = 0; t < T; t++) { std::shuffle(p.begin(), p.end(), rng); for (int u = 0; u < U; u++) ids[t * U + u] = p[u]; } ggml_backend_tensor_set(id, ids.data(), 0, ids.size() * 4);
        if (s) { std::vector<float> v(ggml_nelements(s), 0.8f); ggml_backend_tensor_set(s, v.data(), 0, v.size() * 4); }
        double b = 1e30; for (int r = 0; r < 12; r++) { const auto t0 = std::chrono::steady_clock::now(); ggml_backend_graph_compute(be, g); b = std::min(b, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); }
        printf("%-34s T %d: %8.2f ms, %5.2f TOPS\n", c[k].n, T, b * 1e3, 2.0 * K * M * U * T / b * 1e-12); fflush(stdout);
        ggml_backend_buffer_free(ba); ggml_backend_buffer_free(bw); ggml_free(ca); ggml_free(cw);
    }
}
