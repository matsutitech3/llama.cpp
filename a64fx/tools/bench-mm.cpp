// Decode matvec (T = 1) cost in isolation, weights cold: the model's dense shapes on the SDOT buffer, R copies of each weight
// rotated so every call reads from HBM (R x bytes >= 256 MB). Prints us per call (median of reps) and GB/s, to compare with
// bench-numa's per-call floor for the same bytes and with the op profile in the model.
// Usage: bench-mm [nth] [reps]   (GGML_SDOT_NUMA_MOVE=1 places the tiles as in the model)
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "../../ggml/src/ggml-cpu/sdot/sdot.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint64_t xs = 88172645463325252ull;
static inline float frand(float sd) { xs ^= xs << 13; xs ^= xs >> 7; xs ^= xs << 17; return sd * 3.4641f * ((float) (xs >> 40) / 16777216.0f - 0.5f); }

struct cs { const char * name; ggml_type t; int64_t K, M; };

int main(int argc, char ** argv) {
    ggml_time_init();
    const int nth = argc > 1 ? atoi(argv[1]) : 48, reps = argc > 2 ? atoi(argv[2]) : 400;
    const cs cases[] = {
        { "attn_qkv_gate (in_proj)", GGML_TYPE_Q4_G64, 2048, 12288 },
        { "ssm_out / attn_output",   GGML_TYPE_Q4_G64, 4096, 2048 },
        { "indexer.k_proj",          GGML_TYPE_BF16,   2048, 128 },
        { "indexer.q_proj",          GGML_TYPE_BF16,   2048, 512 },
        { "attn_v",                  GGML_TYPE_Q4_G64, 2048, 512 },
        { "output (lm_head)",        GGML_TYPE_Q6_K,   2048, 248320 },
    };
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    printf("bench-mm: %d threads, %d reps, weights cold (rotated copies)\n", nth, reps);
    printf("  %-26s %-7s %6s %7s %8s %9s %8s\n", "weight", "type", "K", "M", "MB", "us/call", "GB/s");
    for (const cs & c : cases) {
        const size_t rb = ggml_row_size(c.t, c.K), bytes = rb * c.M;
        const int R = (int) std::max<size_t>(1, std::min<size_t>(64, (256u << 20) / bytes + 1));
        ggml_init_params ipw = { (size_t) (R + 2) * ggml_tensor_overhead(), nullptr, true };
        ggml_context * cw = ggml_init(ipw);
        std::vector<ggml_tensor *> W(R);
        for (int r = 0; r < R; r++) W[r] = ggml_new_tensor_2d(cw, c.t, c.K, c.M);
        ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors_from_buft(cw, ggml_backend_cpu_sdot_buffer_type());
        if (!bw) { printf("  %-26s alloc failed\n", c.name); ggml_free(cw); continue; }
        std::vector<float> f(c.K); std::vector<uint8_t> q(bytes);
        for (int64_t m = 0; m < c.M; m++) {
            for (auto & v : f) v = frand(0.05f);
            if (c.t == GGML_TYPE_BF16) ggml_fp32_to_bf16_row(f.data(), (ggml_bf16_t *) (q.data() + m * rb), c.K);
            else ggml_quantize_chunk(c.t, f.data(), q.data() + m * rb, 0, 1, c.K, nullptr);
        }
        for (int r = 0; r < R; r++) ggml_backend_tensor_set(W[r], q.data(), 0, bytes);
        ggml_init_params ip = { (size_t) 64 << 20, nullptr, false };
        ggml_context * cc = ggml_init(ip);
        ggml_tensor * x = ggml_new_tensor_2d(cc, GGML_TYPE_F32, c.K, 1);
        for (int64_t i = 0; i < c.K; i++) ((float *) x->data)[i] = frand(1.0f);
        std::vector<ggml_cgraph *> g(R);
        bool ok = true;
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        for (int r = 0; r < R; r++) {
            ggml_tensor * y = ggml_mul_mat(cc, W[r], x);
            if (r == 0 && !ggml_backend_dev_supports_op(cpu, y)) ok = false;
            g[r] = ggml_new_graph(cc); ggml_build_forward_expand(g[r], y);
        }
        if (!ok) { printf("  %-26s not supported on the SDOT buffer\n", c.name); }
        else {
            for (int i = 0; i < 2 * R; i++) ggml_backend_graph_compute(be, g[i % R]);
            std::vector<double> t(reps);
            for (int i = 0; i < reps; i++) {
                const int64_t t0 = ggml_time_us(); ggml_backend_graph_compute(be, g[i % R]); t[i] = (double) (ggml_time_us() - t0);
            }
            std::sort(t.begin(), t.end());
            const double med = t[reps / 2];
            printf("  %-26s %-7s %6lld %7lld %8.2f %9.1f %8.0f   (p10 %.1f, p90 %.1f; %d copies)\n", c.name, ggml_type_name(c.t), (long long) c.K,
                   (long long) c.M, bytes / 1048576.0, med, bytes / med / 1e3, t[reps / 10], t[(reps * 9) / 10], R);
        }
        fflush(stdout);
        ggml_free(cc); ggml_backend_buffer_free(bw); ggml_free(cw);
    }
    ggml_backend_free(be);
    return 0;
}
