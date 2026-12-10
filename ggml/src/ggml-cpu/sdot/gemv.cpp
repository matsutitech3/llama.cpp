#include "gemv.h"
#include <cstdlib>

#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE) && defined(__ARM_FEATURE_SVE_BITS) && __ARM_FEATURE_SVE_BITS == 512
#define GEMV_AVAILABLE 1
#endif

#ifndef GEMV_AVAILABLE
bool ggml_f32_gemv_eligible(const struct ggml_tensor *) { return false; }
void ggml_f32_gemv_compute(const struct ggml_compute_params *, struct ggml_tensor *) {}
#else

#include "ggml-cpu-impl.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"
#include <arm_sve.h>

typedef svfloat32_t v_f32 __attribute__((arm_sve_vector_bits(512)));

bool ggml_f32_gemv_eligible(const struct ggml_tensor * dst) {
    static int en = -1;
    if (en < 0) { const char * e = getenv("GGML_F32GEMV"); en = e ? atoi(e) : 1; }
    if (!en) return false;
    const ggml_tensor * a = dst->src[0], * b = dst->src[1];
    return a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           b->ne[1] == 1 && a->ne[2] == 1 && a->ne[3] == 1 && b->ne[2] == 1 && b->ne[3] == 1 &&
           a->ne[0] % 64 == 0 && a->nb[0] == 4 && b->nb[0] == 4 && ggml_is_contiguous(b) && dst->nb[0] == 4;
}

// two rows per step, four vectors of K per row in flight
static inline void dot2(const float * w0, const float * w1, const float * x, int K, float * o0, float * o1) {
    const svbool_t pg = svptrue_b32();
    v_f32 a0 = svdup_n_f32(0), a1 = svdup_n_f32(0), a2 = svdup_n_f32(0), a3 = svdup_n_f32(0);
    v_f32 b0 = svdup_n_f32(0), b1 = svdup_n_f32(0), b2 = svdup_n_f32(0), b3 = svdup_n_f32(0);
    for (int k = 0; k < K; k += 64) {
        const v_f32 x0 = svld1_f32(pg, x + k), x1 = svld1_f32(pg, x + k + 16), x2 = svld1_f32(pg, x + k + 32), x3 = svld1_f32(pg, x + k + 48);
        a0 = svmla_f32_x(pg, a0, svld1_f32(pg, w0 + k), x0); a1 = svmla_f32_x(pg, a1, svld1_f32(pg, w0 + k + 16), x1);
        a2 = svmla_f32_x(pg, a2, svld1_f32(pg, w0 + k + 32), x2); a3 = svmla_f32_x(pg, a3, svld1_f32(pg, w0 + k + 48), x3);
        b0 = svmla_f32_x(pg, b0, svld1_f32(pg, w1 + k), x0); b1 = svmla_f32_x(pg, b1, svld1_f32(pg, w1 + k + 16), x1);
        b2 = svmla_f32_x(pg, b2, svld1_f32(pg, w1 + k + 32), x2); b3 = svmla_f32_x(pg, b3, svld1_f32(pg, w1 + k + 48), x3);
    }
    *o0 = svaddv_f32(pg, svadd_f32_x(pg, svadd_f32_x(pg, a0, a1), svadd_f32_x(pg, a2, a3)));
    *o1 = svaddv_f32(pg, svadd_f32_x(pg, svadd_f32_x(pg, b0, b1), svadd_f32_x(pg, b2, b3)));
}

void ggml_f32_gemv_compute(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const ggml_tensor * a = dst->src[0], * b = dst->src[1];
    const int K = (int) a->ne[0], M = (int) a->ne[1];
    const int items = (M + 1) / 2;
    const int ith = params->ith, nth = params->nth;
    const int lo = (int) ((int64_t) items * ith / nth), hi = (int) ((int64_t) items * (ith + 1) / nth);
    const char * wb = (const char *) a->data;
    const float * x = (const float *) b->data;
    float * y = (float *) dst->data;
    for (int it = lo; it < hi; it++) {
        const int r0 = 2 * it, r1 = r0 + 1 < M ? r0 + 1 : r0;
        float o0, o1;
        dot2((const float *) (wb + (size_t) r0 * a->nb[1]), (const float *) (wb + (size_t) r1 * a->nb[1]), x, K, &o0, &o1);
        y[r0] = o0;
        if (r1 != r0) y[r1] = o1;
    }
}
#endif
