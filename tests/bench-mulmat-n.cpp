// per-op cost of a CPU mul_mat as a function of the number of activation columns n (1..8):
// the shapes that decide the cost of a k-token speculative verify pass.
//   bench-mulmat-n [-t threads] [-C cpumask] [--repack 0|1] [-r reps] [--case name]
// Weights are cycled over a pool of distinct tensors so every op starts with cold weights, like a decode step.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct bcase {
    const char * name;
    ggml_type    type;
    int64_t      K, M;
    int          pool; // distinct weight tensors per graph
};

static ggml_backend_buffer_type_t get_repack_buft(ggml_backend_dev_t dev) {
    auto * reg = ggml_backend_dev_backend_reg(dev);
    auto fn = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    if (!fn) return nullptr;
    auto * b = fn(dev);
    for (int i = 0; b && b[i]; i++) {
        if (strstr(ggml_backend_buft_name(b[i]), "REPACK")) return b[i];
    }
    return nullptr;
}

int main(int argc, char ** argv) {
    int         nthreads = 12;
    uint64_t    mask     = 0;
    bool        repack   = false;
    int         reps     = 40;
    std::string only;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "-t" && i + 1 < argc) nthreads = atoi(argv[++i]);
        else if (a == "-C" && i + 1 < argc) mask = strtoull(argv[++i], nullptr, 0);
        else if (a == "--repack" && i + 1 < argc) repack = atoi(argv[++i]) != 0;
        else if (a == "-r" && i + 1 < argc) reps = atoi(argv[++i]);
        else if (a == "--case" && i + 1 < argc) only = argv[++i];
    }

    const bcase cases[] = {
        { "hcmix  iq4_nl K=8192 M=260",  GGML_TYPE_IQ4_NL, 8192,    260,  32 },
        { "qkvz   iq4_nl K=2048 M=8192", GGML_TYPE_IQ4_NL, 2048,   8192,   8 },
        { "proj   iq4_nl K=4096 M=2048", GGML_TYPE_IQ4_NL, 4096,   2048,  16 },
        { "q8_0   q8_0   K=2048 M=2048", GGML_TYPE_Q8_0,   2048,   2048,  16 },
        { "lmhead q6_K   K=2048 M=248320", GGML_TYPE_Q6_K, 2048, 248320,   2 },
    };

    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t     be  = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_buffer_type_t rbuft = repack ? get_repack_buft(dev) : nullptr;
    if (repack && !rbuft) { printf("no repack buffer type\n"); return 2; }

    ggml_threadpool_params tpp = ggml_threadpool_params_default(nthreads);
    if (mask) {
        for (int b = 0; b < 64 && b < GGML_MAX_N_THREADS; b++) tpp.cpumask[b] = (mask >> b) & 1;
        tpp.strict_cpu     = true;
    }
    ggml_threadpool_t tp = ggml_threadpool_new(&tpp);
    ggml_backend_cpu_set_threadpool(be, tp);
    ggml_backend_cpu_set_n_threads(be, nthreads);

    printf("bench-mulmat-n: threads=%d mask=0x%llx repack=%d reps=%d\n", nthreads, (unsigned long long) mask, (int) repack, reps);
    printf("us per op (median of %d graph runs / pool); x = ratio vs n=1; us/tok = per activation column\n", reps);

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);

    for (const bcase & c : cases) {
        if (!only.empty() && only != std::string(c.name).substr(0, only.size())) continue;

        // one quantized tile of 64 rows, tiled over M
        const int64_t TR = 64;
        std::vector<float> tf(TR * c.K);
        for (auto & v : tf) v = nd(rng);
        const size_t rs = ggml_row_size(c.type, c.K);
        std::vector<uint8_t> tile(rs * TR);
        ggml_quantize_chunk(c.type, tf.data(), tile.data(), 0, TR, c.K, nullptr);
        std::vector<uint8_t> wq(rs * c.M);
        for (int64_t r = 0; r < c.M; r++) memcpy(wq.data() + r * rs, tile.data() + (r % TR) * rs, rs);

        double us[9] = {0};
        for (int n = 1; n <= 8; n++) {
            ggml_init_params ip = { (size_t) 1 << 22, nullptr, true };
            ggml_context * cw  = ggml_init(ip);
            ggml_context * cx  = ggml_init(ip);
            std::vector<ggml_tensor *> ws;
            for (int p = 0; p < c.pool; p++) ws.push_back(ggml_new_tensor_2d(cw, c.type, c.K, c.M));
            ggml_backend_buffer_t wb = rbuft ? ggml_backend_alloc_ctx_tensors_from_buft(cw, rbuft)
                                             : ggml_backend_alloc_ctx_tensors_from_buft(cw, ggml_backend_dev_buffer_type(dev));
            if (!wb) { printf("alloc failed\n"); return 3; }
            for (auto * w : ws) ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
            ggml_tensor * a = ggml_new_tensor_2d(cx, GGML_TYPE_F32, c.K, n);
            ggml_cgraph * g = ggml_new_graph(cx);
            for (auto * w : ws) ggml_build_forward_expand(g, ggml_mul_mat(cx, w, a));
            ggml_backend_buffer_t xb = ggml_backend_alloc_ctx_tensors(cx, be);
            std::vector<float> af(c.K * n);
            for (auto & v : af) v = nd(rng);
            ggml_backend_tensor_set(a, af.data(), 0, af.size() * sizeof(float));

            for (int i = 0; i < 3; i++) ggml_backend_graph_compute(be, g);
            std::vector<double> t;
            for (int i = 0; i < reps; i++) {
                const int64_t t0 = ggml_time_us();
                ggml_backend_graph_compute(be, g);
                t.push_back((double) (ggml_time_us() - t0) / c.pool);
            }
            std::sort(t.begin(), t.end());
            us[n] = t[t.size() / 2];

            ggml_backend_buffer_free(xb);
            ggml_backend_buffer_free(wb);
            ggml_free(cx);
            ggml_free(cw);
        }
        // numerics: 4 columns in one op versus each column on its own (n=1 kernel)
        {
            ggml_init_params ip = { (size_t) 1 << 22, nullptr, true };
            ggml_context * cw = ggml_init(ip);
            ggml_context * cx = ggml_init(ip);
            ggml_tensor * w = ggml_new_tensor_2d(cw, c.type, c.K, c.M);
            ggml_backend_buffer_t wb = rbuft ? ggml_backend_alloc_ctx_tensors_from_buft(cw, rbuft)
                                             : ggml_backend_alloc_ctx_tensors_from_buft(cw, ggml_backend_dev_buffer_type(dev));
            ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
            std::vector<float> af(c.K * 4), y4(c.M * 4), y1(c.M), worst(1, 0.f);
            for (auto & v : af) v = nd(rng);
            double maxd = 0, maxv = 0;
            for (int mode = 0; mode < 5; mode++) {
                const int ncol = mode == 0 ? 4 : 1;
                ggml_tensor * a = ggml_new_tensor_2d(cx, GGML_TYPE_F32, c.K, ncol);
                ggml_tensor * y = ggml_mul_mat(cx, w, a);
                ggml_cgraph * g = ggml_new_graph(cx);
                ggml_build_forward_expand(g, y);
                ggml_backend_buffer_t xb = ggml_backend_alloc_ctx_tensors(cx, be);
                ggml_backend_tensor_set(a, af.data() + (mode == 0 ? 0 : (mode - 1) * c.K), 0, c.K * ncol * sizeof(float));
                ggml_backend_graph_compute(be, g);
                if (mode == 0) {
                    ggml_backend_tensor_get(y, y4.data(), 0, y4.size() * sizeof(float));
                } else {
                    ggml_backend_tensor_get(y, y1.data(), 0, y1.size() * sizeof(float));
                    for (int64_t i = 0; i < c.M; i++) {
                        maxd = std::max(maxd, (double) fabsf(y1[i] - y4[(mode - 1) * c.M + i]));
                        maxv = std::max(maxv, (double) fabsf(y1[i]));
                    }
                }
                ggml_backend_buffer_free(xb);
                ggml_reset(cx);
            }
            printf("\n%s numerics (n=4 vs 4x n=1): max|diff|/max|y| = %.2e\n", c.name, maxv > 0 ? maxd / maxv : 0.0);
            ggml_backend_buffer_free(wb);
            ggml_free(cx);
            ggml_free(cw);
        }
        printf("\n%s  (pool %d)\n  n      ", c.name, c.pool);
        for (int n = 1; n <= 8; n++) printf("%9d", n);
        printf("\n  us/op  ");
        for (int n = 1; n <= 8; n++) printf("%9.1f", us[n]);
        printf("\n  x n=1  ");
        for (int n = 1; n <= 8; n++) printf("%9.2f", us[n] / us[1]);
        printf("\n  us/tok ");
        for (int n = 1; n <= 8; n++) printf("%9.1f", us[n] / n);
        printf("\n");
        fflush(stdout);
    }
    ggml_threadpool_free(tp);
    return 0;
}
