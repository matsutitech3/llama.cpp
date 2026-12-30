// few-token matvecs (streamk_t): shared records and 4 accumulators against the old path; prints a hash per shape
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0); ggml_backend_t be = ggml_backend_cpu_init(); 
    for (auto [K, M] : std::vector<std::pair<int,int>>{ {6656, 488}, {19968, 320}, {2048, 128} }) for (int T : { 1, 2, 3, 4 }) for (int nt : { 16 }) {
        ggml_init_params ip = { 1u << 20, nullptr, true }; ggml_context * c = ggml_init(ip), * cw = ggml_init(ip); srand(K + M);
        ggml_tensor * w = ggml_new_tensor_2d(cw, GGML_TYPE_Q4_G64, K, M), * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, K, T);
        ggml_backend_dev_t dev = ggml_backend_get_device(be); auto get = (ggml_backend_buffer_type_t * (*)(ggml_backend_dev_t)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
        ggml_backend_buffer_type_t bt = nullptr; for (auto p = get(dev); p && *p; p++) if (strstr(ggml_backend_buft_name(*p), "SDOT")) bt = *p; if (!bt) { printf("no SDOT buffer\n"); return 1; }
        ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, bt);
        std::vector<float> f((size_t) K * M); for (auto & v : f) v = rand() / (float) RAND_MAX - 0.5f; std::vector<char> q(ggml_nbytes(w)); ggml_quantize_chunk(GGML_TYPE_Q4_G64, f.data(), q.data(), 0, M, K, nullptr); ggml_backend_tensor_set(w, q.data(), 0, q.size());
        ggml_tensor * y = ggml_mul_mat(c, w, x); ggml_cgraph * gf = ggml_new_graph(c); ggml_build_forward_expand(gf, y); ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c, be);
        for (int i = 0; i < K * T; i++) ((float *) x->data)[i] = rand() / (float) RAND_MAX - 0.5f;
        ggml_backend_cpu_set_n_threads(be, nt); ggml_backend_graph_compute(be, gf);
        double a = 0; for (int i = 0; i < M * T; i++) a += ((float *) y->data)[i] * (i % 13 - 6); uint64_t h = 1469598103934665603ull; for (size_t i = 0; i < ggml_nbytes(y); i++) h = (h ^ ((uint8_t *) y->data)[i]) * 1099511628211ull;
        printf("%5d x %4d, %d tokens, %2d threads: %.6f %016lx\n", K, M, T, nt, a, (unsigned long) h);
        ggml_backend_buffer_free(b); ggml_backend_buffer_free(bw); ggml_free(c); ggml_free(cw);
    }
}
