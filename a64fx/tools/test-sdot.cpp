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

static int run(bool moe, int K, int M, int E, int n_used, int T, int nth) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_backend_buffer_type_t bs = ggml_backend_cpu_sdot_buffer_type();
    if (!bs) { printf("sdot buffer type unavailable\n"); return 1; }
    const size_t mem = 1 << 20;
    std::vector<float> wf((size_t) K * M * (moe ? E : 1)); for (auto & v : wf) v = frand();
    std::vector<uint8_t> wq(ggml_row_size(GGML_TYPE_Q4_0, K) * M * (moe ? E : 1));
    ggml_quantize_chunk(GGML_TYPE_Q4_0, wf.data(), wq.data(), 0, (int64_t) M * (moe ? E : 1), K, nullptr);
    std::vector<float> xf((size_t) K * (moe ? n_used : 1) * T); for (auto & v : xf) v = frand() * 3.f;
    std::vector<int32_t> ids((size_t) n_used * T);
    for (int t = 0; t < T; t++) { // distinct experts per token
        std::vector<int> p(E); for (int i = 0; i < E; i++) p[i] = i; std::shuffle(p.begin(), p.end(), rng);
        for (int s = 0; s < n_used; s++) ids[(size_t) t * n_used + s] = p[s];
    }
    std::vector<float> out[2];
    for (int variant = 0; variant < 2; variant++) {
        ggml_init_params ip = { mem, nullptr, true };
        ggml_context * cw = ggml_init(ip), * ca = ggml_init(ip);
        ggml_tensor * w = moe ? ggml_new_tensor_3d(cw, GGML_TYPE_Q4_0, K, M, E) : ggml_new_tensor_2d(cw, GGML_TYPE_Q4_0, K, M);
        ggml_backend_buffer_t bw = variant ? ggml_backend_alloc_ctx_tensors_from_buft(cw, bs)
                                           : ggml_backend_alloc_ctx_tensors_from_buft(cw, ggml_backend_cpu_buffer_type());
        ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
        ggml_tensor * x = moe ? ggml_new_tensor_3d(ca, GGML_TYPE_F32, K, n_used, T) : ggml_new_tensor_2d(ca, GGML_TYPE_F32, K, T);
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
    printf("%s K=%d M=%d E=%d used=%d T=%d nth=%d  rel_rms_err=%.2e max_abs=%.3g  %s\n", moe ? "MUL_MAT_ID" : "MUL_MAT   ", K, M, E, n_used, T, nth, rel, mx, rel < 1e-2 ? "OK" : "FAIL");
    ggml_backend_free(be);
    return rel < 1e-2 ? 0 : 1;
}

int main() {
    int bad = 0;
    for (int nth : {1, 8}) {
        for (int T : {1, 3, 8, 19, 40}) bad += run(false, 512, 96, 0, 0, T, nth);
        for (int T : {1, 2, 3, 9}) bad += run(false, 512, 260, 0, 0, T, nth);
        for (int T : {1, 5, 37}) bad += run(true, 256, 64, 8, 2, T, nth);
    }
    for (int nth : {8, 24, 48})
        for (int M : {32, 48, 96, 512, 100, 260})
            for (int T : {19, 64, 131}) bad += run(false, 512, M, 0, 0, T, nth);
    printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
    return bad != 0;
}
