// test-rmsnorm: RMS_NORM and RMS_NORM+MUL (fused by the CPU backend) on short rows (head norms: 128 x heads x tokens, also
// strided views) against a double reference, with an FNV hash of the output bytes so GGML_RMS_SHORT=1 / 0 can be compared
// bit for bit. RMSNORM_BENCH=n: time the model shapes (128 x 32 x 1024, 128 x 16 x 1024) n times on all threads.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
static std::mt19937 rng(11);
static uint64_t hsh = 1469598103934665603ull;
static int run(int64_t D, int64_t H, int64_t T, int64_t pad, bool mul, int nth, int bench) {
    ggml_backend_t be = ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(be, nth);
    ggml_init_params ip = { 16 << 20, nullptr, true };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * xb = ggml_new_tensor_2d(c, GGML_TYPE_F32, D * H + pad, T);
    ggml_tensor * x  = ggml_view_3d(c, xb, D, H, T, D * sizeof(float), xb->nb[1], 0);   // heads of a wider row (pad > 0: strided)
    ggml_tensor * w  = ggml_new_tensor_1d(c, GGML_TYPE_F32, D);
    ggml_tensor * y  = ggml_rms_norm(c, x, 1e-6f);
    if (mul) y = ggml_mul(c, y, w);
    ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
    std::vector<float> xf((size_t) (D * H + pad) * T), wf(D);
    std::uniform_real_distribution<float> u(-2, 2);
    for (auto & v : xf) v = u(rng); for (auto & v : wf) v = u(rng);
    ggml_backend_tensor_set(xb, xf.data(), 0, xf.size() * 4); ggml_backend_tensor_set(w, wf.data(), 0, wf.size() * 4);
    ggml_backend_graph_compute(be, g);
    if (bench) {
        const int64_t t0 = ggml_time_us();
        for (int r = 0; r < bench; r++) ggml_backend_graph_compute(be, g);
        const double us = (double) (ggml_time_us() - t0) / bench;
        printf("BENCH D=%lld H=%lld T=%lld mul=%d nth=%d: %.1f us (%.0f GB/s)\n", (long long) D, (long long) H, (long long) T, mul, nth, us, 2.0 * D * H * T * 4 / us * 1e-3);
    }
    std::vector<float> out((size_t) D * H * T); ggml_backend_tensor_get(y, out.data(), 0, out.size() * 4);
    for (float f : out) { uint32_t b; memcpy(&b, &f, 4); for (int k = 0; k < 4; k++) { hsh ^= (b >> (8 * k)) & 0xff; hsh *= 1099511628211ull; } }
    double md = 0;
    for (int64_t t = 0; t < T; t++) for (int64_t h = 0; h < H; h++) {
        const float * xr = xf.data() + t * (D * H + pad) + h * D;
        double ss = 0; for (int64_t i = 0; i < D; i++) ss += (double) xr[i] * xr[i];
        const double sc = 1.0 / std::sqrt(ss / D + 1e-6);
        for (int64_t i = 0; i < D; i++) {
            const double r = xr[i] * sc * (mul ? wf[i] : 1.0);
            md = std::max(md, std::fabs(r - out[(t * H + h) * D + i]) / (std::fabs(r) + 1e-3));
        }
    }
    const bool ok = md < 1e-5;
    if (!bench) printf("RMSNORM D=%lld H=%lld T=%lld pad=%lld mul=%d nth=%d max rel err %.2e %s\n", (long long) D, (long long) H, (long long) T, (long long) pad, mul, nth, md, ok ? "OK" : "FAIL");
    ggml_backend_buffer_free(buf); ggml_free(c); ggml_backend_free(be);
    return ok ? 0 : 1;
}
int main() {
    ggml_time_init();
    int bad = 0;
    for (int nth : {1, 5, 48}) for (int mul : {0, 1}) {
        bad += run(128, 32, 37, 0, mul, nth, 0);
        bad += run(128, 16, 9, 24, mul, nth, 0);    // strided rows
        bad += run(256, 4, 13, 0, mul, nth, 0);
        bad += run(96, 8, 7, 0, mul, nth, 0);       // not a multiple of 8 vectors: the old loop
        bad += run(2048, 1, 11, 0, mul, nth, 0);    // long rows: the old loop
    }
    for (int nth : {4, 5, 13, 24, 48}) for (int mul : {0, 1}) for (int64_t D : {2048, 2050, 3072, 6656, 6661}) bad += run(D, 1, 1, 0, mul, nth, 0);   // one long row, split
    if (const char * e = getenv("RMSNORM_BENCH")) {
        const int n = atoi(e);
        for (int mul : {0, 1}) { run(128, 32, 1024, 0, mul, 48, n); run(128, 16, 1024, 0, mul, 48, n); run(6656, 1, 1, 0, mul, 48, n * 20); }
    }
    printf("HASH %016llx\n", (unsigned long long) hsh);
    printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
    return bad != 0;
}
