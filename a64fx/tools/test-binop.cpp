// scalar-broadcast binary ops (src1 ne0 = 1): MUL / ADD / SUB / DIV against a scalar reference, several shapes and thread counts
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
int main() {
    std::mt19937 rng(3); std::uniform_real_distribution<float> U(0.5f, 2.f);
    int bad = 0;
    const int shapes[][4] = {{2048, 1, 1, 1}, {2048, 4, 1, 1}, {4096, 1, 1, 1}, {128, 32, 2, 1}, {7, 3, 1, 1}};
    for (auto & sh : shapes) for (int s1rows : {0, 1, 2, 3}) for (int inpl = 0; inpl < 2; inpl++) for (int nth : {1, 4}) for (int opk = 0; opk < 4; opk++) {
        // s1rows: 0 scalar, 1 one value per row, 2 same shape (flat path), 3 one full row repeated (flat path); inpl: dst = src0
        ggml_init_params ip = { 64 << 20, nullptr, false };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * a = ggml_new_tensor_4d(c, GGML_TYPE_F32, sh[0], sh[1], sh[2], sh[3]);
        ggml_tensor * b = s1rows == 1 ? ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, sh[1], sh[2], sh[3]) : s1rows == 2 ? ggml_new_tensor_4d(c, GGML_TYPE_F32, sh[0], sh[1], sh[2], sh[3]) : s1rows == 3 ? ggml_new_tensor_4d(c, GGML_TYPE_F32, sh[0], 1, 1, 1) : ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, 1, 1, 1);
        for (int64_t i = 0; i < ggml_nelements(a); i++) ((float *) a->data)[i] = U(rng);
        for (int64_t i = 0; i < ggml_nelements(b); i++) ((float *) b->data)[i] = U(rng);
        std::vector<float> a0((float *) a->data, (float *) a->data + ggml_nelements(a));
        ggml_tensor * r = inpl ? (opk == 0 ? ggml_mul_inplace(c, a, b) : opk == 1 ? ggml_add_inplace(c, a, b) : opk == 2 ? ggml_sub_inplace(c, a, b) : ggml_div_inplace(c, a, b))
                               : (opk == 0 ? ggml_mul(c, a, b) : opk == 1 ? ggml_add(c, a, b) : opk == 2 ? ggml_sub(c, a, b) : ggml_div(c, a, b));
        ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, r);
        ggml_graph_compute_with_ctx(c, g, nth);
        double mx = 0;
        for (int64_t i3 = 0; i3 < sh[3]; i3++) for (int64_t i2 = 0; i2 < sh[2]; i2++) for (int64_t i1 = 0; i1 < sh[1]; i1++) for (int64_t i0 = 0; i0 < sh[0]; i0++) {
            const int64_t ia = ((i3 * sh[2] + i2) * sh[1] + i1) * sh[0] + i0;
            const int64_t ib = s1rows == 1 ? (i3 * sh[2] + i2) * sh[1] + i1 : s1rows == 2 ? ia : s1rows == 3 ? i0 : 0;
            const float x = a0[ia], y = ((float *) b->data)[ib];
            const float ref = opk == 0 ? x * y : opk == 1 ? x + y : opk == 2 ? x - y : x / y;
            mx = std::max(mx, (double) std::fabs(((float *) r->data)[ia] - ref));   // element-wise op: must be exact
        }
        if (mx > 0) { printf("FAIL op=%d shape=%dx%dx%d s1rows=%d inplace=%d nth=%d err=%g\n", opk, sh[0], sh[1], sh[2], s1rows, inpl, nth, mx); bad++; }
        ggml_free(c);
    }
    printf(bad ? "FAILED %d\n" : "ALL OK\n", bad);
    return bad != 0;
}
