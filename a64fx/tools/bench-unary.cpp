// Time SILU / SIGMOID graphs on the real thread pool: contiguous vs permuted view, prefill and decode shapes.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
static double bench(int op, bool permuted, int64_t n0, int64_t n1, int64_t n2, int nth, int reps) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_init_params ip = { 64 << 20, nullptr, true };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * base = permuted ? ggml_new_tensor_3d(c, GGML_TYPE_F32, n0, n2, n1) : ggml_new_tensor_3d(c, GGML_TYPE_F32, n0, n1, n2);
    ggml_tensor * x = permuted ? ggml_permute(c, base, 0, 2, 1, 3) : base;   // ne = n0 x n1 x n2 either way
    ggml_tensor * o = op == 0 ? ggml_silu(c, x) : ggml_sigmoid(c, x);
    ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, o);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
    std::vector<float> v(ggml_nelements(base), 0.5f); ggml_backend_tensor_set(base, v.data(), 0, v.size() * 4);
    for (int i = 0; i < 3; i++) ggml_backend_graph_compute(be, g);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; i++) ggml_backend_graph_compute(be, g);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
    ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    return us;
}
int main(int argc, char ** argv) {
    const int nth = argc > 1 ? atoi(argv[1]) : 48, reps = argc > 2 ? atoi(argv[2]) : 200;
    const char * fl = getenv("GGML_UNARY_FLAT");
    printf("GGML_UNARY_FLAT=%s nth=%d (us per graph incl. dispatch)\n", fl ? fl : "(unset)", nth);
    printf("tiny sigmoid 4x1x1          contiguous: %8.1f\n", bench(1, false, 4, 1, 1, nth, reps));
    printf("sigmoid 4096x1x1 (decode)   contiguous: %8.1f\n", bench(1, false, 4096, 1, 1, nth, reps));
    printf("silu    8192x1x1 (decode)   contiguous: %8.1f\n", bench(0, false, 8192, 1, 1, nth, reps));
    printf("sigmoid 128x32x512 (prefill) contiguous: %8.1f   permuted view: %8.1f\n", bench(1, false, 128, 32, 512, nth, reps / 4), bench(1, true, 128, 32, 512, nth, reps / 4));
    printf("silu    8192x512x1 (prefill) contiguous: %8.1f\n", bench(0, false, 8192, 512, 1, nth, reps / 4));
    return 0;
}
