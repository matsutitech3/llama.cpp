// Q4_G64 (fork-local type): quantize / dequantize error vs q4_0 on heavy-tailed rows, the imatrix path, and a CPU mul_mat
// (generic vec_dot against q8_0 activations) vs an f32 reference computed from the dequantized weights.
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static double rel_rms(const std::vector<float> & a, const std::vector<float> & b) {
    double e = 0, n = 0;
    for (size_t i = 0; i < a.size(); i++) { e += (a[i] - b[i]) * (double) (a[i] - b[i]); n += (double) a[i] * a[i]; }
    return std::sqrt(e / n);
}

static std::vector<float> roundtrip(ggml_type t, const std::vector<float> & w, int rows, int cols, const float * imat) {
    std::vector<uint8_t> q(ggml_row_size(t, cols) * rows);
    ggml_quantize_chunk(t, w.data(), q.data(), 0, rows, cols, imat);
    std::vector<float> out((size_t) rows * cols);
    for (int r = 0; r < rows; r++) ggml_get_type_traits(t)->to_float(q.data() + ggml_row_size(t, cols) * r, out.data() + (size_t) r * cols, cols);
    return out;
}

int main() {
    std::mt19937 rng(7);
    std::student_t_distribution<float> st(4.0f);
    const int rows = 256, cols = 2048;
    std::vector<float> w((size_t) rows * cols);
    for (auto & v : w) v = 0.02f * st(rng);
    int bad = 0;
    ggml_quantize_init(GGML_TYPE_Q4_G64);
    const double e40 = rel_rms(w, roundtrip(GGML_TYPE_Q4_0, w, rows, cols, nullptr));
    const double e41 = rel_rms(w, roundtrip(GGML_TYPE_Q4_1, w, rows, cols, nullptr));
    const double eg  = rel_rms(w, roundtrip(GGML_TYPE_Q4_G64, w, rows, cols, nullptr));
    std::vector<float> imat(cols); for (auto & v : imat) v = 0.5f + (rng() % 1000) / 1000.0f;
    const double egi = rel_rms(w, roundtrip(GGML_TYPE_Q4_G64, w, rows, cols, imat.data()));
    printf("relative RMS error: q4_0 %.4f  q4_1 %.4f  q4_g64 %.4f (%.2fx q4_0)  q4_g64+imatrix %.4f\n", e40, e41, eg, eg / e40, egi);
    if (!(eg < e40)) { printf("FAIL q4_g64 error not below q4_0\n"); bad++; }
    if (!(egi < 1.2 * e40)) { printf("FAIL q4_g64 imatrix path error\n"); bad++; }
    printf("type q4_g64: block %lld, %zu bytes, %.2f bits per weight\n", (long long) ggml_blck_size(GGML_TYPE_Q4_G64), ggml_type_size(GGML_TYPE_Q4_G64),
           8.0 * ggml_type_size(GGML_TYPE_Q4_G64) / ggml_blck_size(GGML_TYPE_Q4_G64));

    // CPU mul_mat: W (rows x cols, q4_g64) * X (cols x T, f32) -> rows x T
    for (int nth : {1, 4}) {
        const int T = 5;
        ggml_init_params ip = { (size_t) 64 << 20, nullptr, false };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * W = ggml_new_tensor_2d(c, GGML_TYPE_Q4_G64, cols, rows);
        ggml_quantize_chunk(GGML_TYPE_Q4_G64, w.data(), W->data, 0, rows, cols, nullptr);
        ggml_tensor * X = ggml_new_tensor_2d(c, GGML_TYPE_F32, cols, T);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int64_t i = 0; i < cols * T; i++) ((float *) X->data)[i] = nd(rng);
        ggml_tensor * Y = ggml_mul_mat(c, W, X);
        ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, Y);
        ggml_graph_compute_with_ctx(c, g, nth);
        std::vector<float> wd((size_t) rows * cols);
        for (int r = 0; r < rows; r++) ggml_get_type_traits(GGML_TYPE_Q4_G64)->to_float((char *) W->data + ggml_row_size(GGML_TYPE_Q4_G64, cols) * r, wd.data() + (size_t) r * cols, cols);
        double e = 0, n = 0;
        for (int t = 0; t < T; t++) for (int r = 0; r < rows; r++) {
            double ref = 0; for (int k = 0; k < cols; k++) ref += (double) wd[(size_t) r * cols + k] * ((float *) X->data)[(size_t) t * cols + k];
            const double d = ((float *) Y->data)[(size_t) t * rows + r] - ref; e += d * d; n += ref * ref;
        }
        const double rr = std::sqrt(e / n);
        printf("mul_mat q4_g64 x f32 (q8_0 activations), nth=%d: relative RMS vs f32 reference %.2e %s\n", nth, rr, rr < 1e-2 ? "OK" : "FAIL");
        bad += !(rr < 1e-2);
        ggml_free(c);
    }
    printf(bad ? "FAILED\n" : "ALL OK\n");
    return bad != 0;
}
