// x86 packed weights: the iq4_xs 8x4 kernels against the row-by-row dot products, the packed layouts against the file layout
// (round trip through the CPU_REPACK buffer), and single-thread speed with weights in and out of the cache.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include "../ggml/src/ggml-common.h"
#include "../ggml/src/ggml-quants.h"
#include "../ggml/src/ggml-cpu/repack.h"
extern "C" {
#include "../ggml/src/ggml-cpu/quants.h"
}

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static std::mt19937 rng(42);

static std::vector<float> rnd(size_t n) {
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> v(n);
    for (auto & x : v) { x = d(rng); }
    return v;
}

static std::vector<uint8_t> quant(ggml_type t, const std::vector<float> & f, int64_t rows, int64_t n) {
    std::vector<uint8_t> q(rows * ggml_row_size(t, n));
    ggml_quantize_chunk(t, f.data(), q.data(), 0, rows, n, nullptr);
    return q;
}

static ggml_backend_buffer_type_t repack_buft() {
    auto * dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto fn = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    for (auto * b = fn(dev); b && *b; ++b) {
        if (std::string(ggml_backend_buft_name(*b)) == "CPU_REPACK") { return *b; }
    }
    return nullptr;
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char ** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "bench";
    int fail = 0;
    ggml_cpu_init();

    // 1. kernels
    for (int n : { 256, 768, 2048 }) {
        const int rows = 64;
        const auto w  = quant(GGML_TYPE_IQ4_XS, rnd((size_t) rows * n), rows, n);
        auto act = rnd((size_t) 4 * n);
        for (int i = 0; i < 4; i++) { act[i * n + 17] = (i % 2 ? 9.f : -9.f); }

        std::vector<block_iq4_xsx8> pk(rows / 8 * (n / 256));
        {
            ggml_init_params ip = { ggml_tensor_overhead() * 2, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ4_XS, n, rows);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, repack_buft());
            ggml_backend_tensor_set(t, w.data(), 0, w.size());
            memcpy((void *) pk.data(), t->data, w.size());
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
        std::vector<block_q8_K>   a(4 * n / 256), ar(4 * n / 256);
        std::vector<block_q8_Kx4> a4(n / 256);
        for (int i = 0; i < 4; i++) {
            quantize_row_q8_K(&act[i * n], &a[i * n / 256], n);
            quantize_row_q8_K_ref(&act[i * n], &ar[i * n / 256], n);
        }
        const bool q_ok = memcmp(a.data(), ar.data(), a.size() * sizeof(block_q8_K)) == 0;
        ggml_quantize_mat_q8_K_4x4(act.data(), a4.data(), n);

        std::vector<float> mm(4 * rows), mmg(4 * rows);
        ggml_gemm_iq4_xs_8x4_q8_K(n, mm.data(), rows, pk.data(), a4.data(), 4, rows);
        ggml_gemm_iq4_xs_8x4_q8_K_generic(n, mmg.data(), rows, pk.data(), a4.data(), 4, rows);
        double e_mv = 0, e_mm = 0, e_mg = 0, e_gg = 0, ref_max = 0;
        for (int i = 0; i < 4; i++) {
            std::vector<float> mv(rows), mg(rows);
            ggml_gemv_iq4_xs_8x4_q8_K(n, mv.data(), rows, pk.data(), &a[i * n / 256], 1, rows);
            ggml_gemv_iq4_xs_8x4_q8_K_generic(n, mg.data(), rows, pk.data(), &a[i * n / 256], 1, rows);
            for (int r = 0; r < rows; r++) {
                float ref;
                ggml_vec_dot_iq4_xs_q8_K(n, &ref, 0, w.data() + r * ggml_row_size(GGML_TYPE_IQ4_XS, n), 0, &a[i * n / 256], 0, 1);
                ref_max = std::max(ref_max, (double) fabsf(ref));
                e_mv = std::max(e_mv, (double) fabsf(mv[r] - ref));
                e_mg = std::max(e_mg, (double) fabsf(mg[r] - ref));
                e_mm = std::max(e_mm, (double) fabsf(mm[i * rows + r] - ref));
                e_gg = std::max(e_gg, (double) fabsf(mmg[i * rows + r] - ref));
            }
        }
        const double tol = 2e-5 * ref_max;
        const bool ok = q_ok && e_mv < tol && e_mm < tol && e_mg < tol && e_gg < tol;
        printf("iq4_xs n=%4d: max |diff| gemv %.1e gemm %.1e generic %.1e %.1e (values up to %.0f), q8_K same as reference: %s  %s\n",
                n, e_mv, e_mm, e_mg, e_gg, ref_max, q_ok ? "yes" : "NO", ok ? "OK" : "FAIL");
        fail += !ok;
    }

    // 2. packed -> file layout, whole tensor and a slice, 3D like the experts
    for (ggml_type ty : { GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K }) {
        const int64_t n = 768, rows = 32, ne = 5;
        const auto w = quant(ty, rnd(n * rows * ne), rows * ne, n);
        ggml_init_params ip = { ggml_tensor_overhead() * 2, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t = ggml_new_tensor_3d(ctx, ty, n, rows, ne);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, repack_buft());
        ggml_backend_tensor_set(t, w.data(), 0, w.size());
        std::vector<uint8_t> r(w.size());
        ggml_backend_tensor_get(t, r.data(), 0, r.size());
        const bool moved = memcmp(t->data, w.data(), w.size()) != 0;
        bool ok = moved && r == w;
        std::vector<uint8_t> sl(t->nb[2]);
        ggml_backend_tensor_get(t, sl.data(), 3 * t->nb[2], sl.size());
        ok = ok && memcmp(sl.data(), w.data() + 3 * t->nb[2], sl.size()) == 0;
        printf("%-7s packed and back: %s\n", ggml_type_name(ty), ok ? "OK, identical bytes" : "FAIL");
        fail += !ok;
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // 3. speed of one thread
    if (bench) {
        const int n = 2048;
        for (size_t mib : { 1, 512 }) {
            const int rows = (int) (mib * 1024 * 1024 / ggml_row_size(GGML_TYPE_IQ4_XS, n)) / 8 * 8;
            const int small = 64;
            const auto w0 = quant(GGML_TYPE_IQ4_XS, rnd((size_t) small * n), small, n);
            std::vector<uint8_t> w(rows * ggml_row_size(GGML_TYPE_IQ4_XS, n));
            for (size_t o = 0; o < w.size(); o += w0.size()) { memcpy(&w[o], w0.data(), std::min(w0.size(), w.size() - o)); }
            auto act = rnd(4 * n);
            std::vector<block_q8_K> a(4 * n / 256);
            std::vector<block_q8_Kx4> a4(n / 256);
            for (int i = 0; i < 4; i++) { quantize_row_q8_K(&act[i * n], &a[i * n / 256], n); }
            ggml_quantize_mat_q8_K_4x4(act.data(), a4.data(), n);
            std::vector<float> out(4 * (size_t) rows);
            const int reps = mib == 1 ? 400 : 2;
            const double gb = (double) w.size() * reps / 1e9;
            double t[3] = { 1e9, 1e9, 1e9 };
            for (int pass = 0; pass < 3; pass++) {
                double t0 = now();
                for (int k = 0; k < reps; k++) for (int r = 0; r < rows; r++) ggml_vec_dot_iq4_xs_q8_K(n, &out[r], 0, &w[r * ggml_row_size(GGML_TYPE_IQ4_XS, n)], 0, a.data(), 0, 1);
                t[0] = std::min(t[0], now() - t0); t0 = now();
                for (int k = 0; k < reps; k++) ggml_gemv_iq4_xs_8x4_q8_K(n, out.data(), rows, w.data(), a.data(), 1, rows);
                t[1] = std::min(t[1], now() - t0); t0 = now();
                for (int k = 0; k < reps; k++) ggml_gemm_iq4_xs_8x4_q8_K(n, out.data(), rows, w.data(), a4.data(), 4, rows);
                t[2] = std::min(t[2], now() - t0);
            }
            printf("weights %3zu MiB, 1 thread: row by row %.1f GB/s | packed %.1f GB/s (%.2fx) | packed, 4 tokens at once %.1f GB/s (%.2fx per token)\n",
                    mib, gb / t[0], gb / t[1], t[0] / t[1], gb / t[2], 4 * t[0] / t[2]);
        }
    }
    printf("%s\n", fail ? "FAILED" : "all tests passed");
    return fail ? 1 : 0;
}
