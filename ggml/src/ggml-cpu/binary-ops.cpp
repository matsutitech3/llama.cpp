#include "binary-ops.h"

#include <type_traits>
#include <cstdlib>
#if defined(__ARM_FEATURE_SVE) && defined(__aarch64__)
#include <arm_sve.h>
#endif

#if defined(GGML_USE_ACCELERATE)
#include <Accelerate/Accelerate.h>

using vDSP_fn_t = void (*)(const float *, vDSP_Stride, const float *, vDSP_Stride, float *, vDSP_Stride, vDSP_Length);
#endif

static inline float op_add(float a, float b) {
    return a + b;
}

static inline float op_sub(float a, float b) {
    return a - b;
}

static inline float op_mul(float a, float b) {
    return a * b;
}

static inline float op_div(float a, float b) {
    return a / b;
}

// f32 element-wise ops with SVE intrinsics. The graph allocator runs most element-wise ops in place (dst == src0); the compiler's
// vectorized loop checks for overlap at run time and falls back to scalar code when dst == src exactly, so in the real decode graph
// MUL(4096) executed 26.4K instructions (6.4 per element) instead of 2.7K (GGML_PMU, tl-analyze join). Load-before-store per vector
// is correct for exact aliasing. GGML_BINOP_SVE=0: compiler loops, for same-job A/B.
#if defined(__ARM_FEATURE_SVE) && defined(__aarch64__)
static bool binop_sve_on() {
    static const bool on = [] { const char * e = getenv("GGML_BINOP_SVE"); return !e || atoi(e) != 0; }();
    return on;
}
template <float (*op)(float, float)>
static inline svfloat32_t sve_binop(svbool_t pg, svfloat32_t a, svfloat32_t b) {
    if constexpr (op == op_add) return svadd_f32_x(pg, a, b);
    else if constexpr (op == op_sub) return svsub_f32_x(pg, a, b);
    else if constexpr (op == op_mul) return svmul_f32_x(pg, a, b);
    else return svdiv_f32_x(pg, a, b);
}
// exact aliasing or no overlap (partial overlap never occurs in a valid graph; checked so it falls back to the scalar loop)
static inline bool sve_alias_ok(const float * z, const float * x, int64_t n) {
    return z == x || z + n <= x || x + n <= z;
}
template <float (*op)(float, float)>
static inline bool sve_vv(int64_t n, float * z, const float * x, const float * y) {
    if (!binop_sve_on() || !sve_alias_ok(z, x, n) || !sve_alias_ok(z, y, n)) return false;
    const int64_t vl = (int64_t) svcntw();
    int64_t i = 0;
    const svbool_t pt = svptrue_b32();
    for (; i + 2*vl <= n; i += 2*vl) {
        const svfloat32_t a0 = svld1_f32(pt, x + i), b0 = svld1_f32(pt, y + i);
        const svfloat32_t a1 = svld1_f32(pt, x + i + vl), b1 = svld1_f32(pt, y + i + vl);
        svst1_f32(pt, z + i, sve_binop<op>(pt, a0, b0));
        svst1_f32(pt, z + i + vl, sve_binop<op>(pt, a1, b1));
    }
    for (; i < n; i += vl) {
        const svbool_t pg = svwhilelt_b32_s64(i, n);
        svst1_f32(pg, z + i, sve_binop<op>(pg, svld1_f32(pg, x + i), svld1_f32(pg, y + i)));
    }
    return true;
}
template <float (*op)(float, float)>
static inline bool sve_vs(int64_t n, float * z, const float * x, float yv) {
    if (!binop_sve_on() || !sve_alias_ok(z, x, n)) return false;
    const int64_t vl = (int64_t) svcntw();
    const svfloat32_t y = svdup_n_f32(yv);
    for (int64_t i = 0; i < n; i += vl) {
        const svbool_t pg = svwhilelt_b32_s64(i, n);
        svst1_f32(pg, z + i, sve_binop<op>(pg, svld1_f32(pg, x + i), y));
    }
    return true;
}
#endif

template <float (*op)(float, float), typename src0_t, typename src1_t, typename dst_t>
static inline void vec_binary_op_contiguous(const int64_t n, dst_t * z, const src0_t * x, const src1_t * y) {
    constexpr auto src0_to_f32 = type_conversion_table<src0_t>::to_f32;
    constexpr auto src1_to_f32 = type_conversion_table<src1_t>::to_f32;
    constexpr auto f32_to_dst  = type_conversion_table<dst_t >::from_f32;
#if defined(__ARM_FEATURE_SVE) && defined(__aarch64__)
    if constexpr (std::is_same_v<src0_t, float> && std::is_same_v<src1_t, float> && std::is_same_v<dst_t, float>) {
        if (sve_vv<op>(n, z, x, y)) return;
    }
#endif

    for (int i = 0; i < n; i++) {
        z[i] = f32_to_dst(op(src0_to_f32(x[i]), src1_to_f32(y[i])));
    }
}

template <float (*op)(float, float), typename src0_t, typename src1_t, typename dst_t>
static inline void vec_binary_op_non_contiguous(const int64_t n, const int64_t ne10, const int64_t nb10, dst_t * z, const src0_t * x, const src1_t * y) {
    constexpr auto src0_to_f32 = type_conversion_table<src0_t>::to_f32;
    constexpr auto src1_to_f32 = type_conversion_table<src1_t>::to_f32;
    constexpr auto f32_to_dst  = type_conversion_table<dst_t >::from_f32;

    for (int i = 0; i < n; i++) {
        int i10 = i % ne10;
        const src1_t * y_ptr = (const src1_t *)((const char *)y + i10*nb10);
        z[i] = f32_to_dst(op(src0_to_f32(x[i]), src1_to_f32(*y_ptr)));
    }
}

template <float (*op)(float, float), typename src0_t, typename src1_t, typename dst_t>
static void apply_binary_op(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(ggml_can_repeat(src1, src0) && ggml_are_same_shape(src0, dst));

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT( nb0 == sizeof(dst_t));
    GGML_ASSERT(nb00 == sizeof(src0_t));

    const auto [ir0, ir1] = get_thread_range(params, src0);
    const bool is_src1_contiguous_rows = ggml_is_contiguous_rows(src1);

#ifdef GGML_USE_ACCELERATE
    vDSP_fn_t vDSP_op = nullptr;
    // TODO - avoid the f32-only check using type 'trait' lookup tables and row-based src-to-float conversion functions
    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        if (op == op_add) {
            vDSP_op = vDSP_vadd;
        } else if (op == op_sub) {
            vDSP_op = vDSP_vsub;
        } else if (op == op_mul) {
            vDSP_op = vDSP_vmul;
        } else if (op == op_div) {
            vDSP_op = vDSP_vdiv;
        }
    }
#endif

    // all f32 and contiguous, src1 the same shape or one row repeated: one flat pass over this thread's rows. The row loop below
    // spends ~100 instructions of index arithmetic per row; for the small tensors of decode (e.g. 128x32) that dominated
    // (GGML_PMU=3: 17k instructions per MUL(128x32) call on thread 0). Same element-wise op, same results.
    static const bool flat_on = [] { const char * e = getenv("GGML_BINOP_FLAT"); return !e || atoi(e) != 0; }();   // 0 = row loop only
    if constexpr (std::is_same_v<src0_t, float> && std::is_same_v<src1_t, float> && std::is_same_v<dst_t, float>) {
        if (flat_on && ir0 < ir1 && ggml_is_contiguous(src0) && ggml_is_contiguous(dst) && ggml_is_contiguous(src1) && ne10 == ne00 && ne00 > 1) {
            const int64_t n1 = ggml_nelements(src1);
            const float * a = (const float *) src0->data + ir0*ne00;
            const float * b = (const float *) src1->data;
            float       * d = (float *) dst->data + ir0*ne00;
            const int64_t ne = (ir1 - ir0)*ne00;
            if (n1 == ggml_nelements(src0)) {
                b += ir0*ne00;
                vec_binary_op_contiguous<op>(ne, d, a, b);
                return;
            }
            if (n1 == ne00) {
                for (int64_t r = 0; r < ir1 - ir0; r++) {
                    vec_binary_op_contiguous<op>(ne00, d + r*ne00, a + r*ne00, b);
                }
                return;
            }
        }
    }

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        const int64_t i13 = i03 % ne13;
        const int64_t i12 = i02 % ne12;
        const int64_t i11 = i01 % ne11;

        dst_t        * dst_ptr  = (dst_t  *)       ((char *)       dst->data  + i03*nb3  + i02*nb2  + i01*nb1 );
        const src0_t * src0_ptr = (const src0_t *) ((const char *) src0->data + i03*nb03 + i02*nb02 + i01*nb01);
        const src1_t * src1_ptr = (const src1_t *) ((const char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11);

        if (ne10 == 1 && ne00 > 1) {
            // one value of src1 per row (a gate or scale, e.g. the shared-expert gate): the loop below would call the row kernel ne00
            // times with n = 1 (FX700: 12-20 us for a 2048-float row on one thread). One pass with the value hoisted instead.
            const float yv = type_conversion_table<src1_t>::to_f32(*src1_ptr);
            constexpr auto src0_to_f32 = type_conversion_table<src0_t>::to_f32;
            constexpr auto f32_to_dst  = type_conversion_table<dst_t >::from_f32;
#if defined(__ARM_FEATURE_SVE) && defined(__aarch64__)
            if constexpr (std::is_same_v<src0_t, float> && std::is_same_v<dst_t, float>) {
                if (sve_vs<op>(ne00, dst_ptr, src0_ptr, yv)) continue;
            }
#endif
            for (int64_t i = 0; i < ne00; i++) {
                dst_ptr[i] = f32_to_dst(op(src0_to_f32(src0_ptr[i]), yv));
            }
            continue;
        }
        if (is_src1_contiguous_rows) {
            // src1 is broadcastable across src0 and dst in i1, i2, i3
            const int64_t nr0 = ne00 / ne10;

            for (int64_t r = 0; r < nr0; ++r) {
#ifdef GGML_USE_ACCELERATE
                if constexpr (std::is_same_v<src0_t, float> && std::is_same_v<src1_t, float> && std::is_same_v<dst_t, float>) {
                    if (vDSP_op != nullptr) {
                        vDSP_op(src1_ptr, 1, src0_ptr + r*ne10, 1, dst_ptr + r*ne10, 1, ne10);
                        continue;
                    }
                }
#endif
                vec_binary_op_contiguous<op>(ne10, dst_ptr + r*ne10, src0_ptr + r*ne10, src1_ptr);
            }
        } else {
            vec_binary_op_non_contiguous<op>(ne0, ne10, nb10, dst_ptr, src0_ptr, src1_ptr);
        }
    }
}

// TODO: Use the 'traits' lookup table (for type conversion fns), instead of a mass of 'if' conditions with long templates
template <float (*op)(float, float)>
static void binary_op(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    /*  */ if (src0->type == GGML_TYPE_F32  && src1->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_F32) { // all f32
        apply_binary_op<op, float, float, float>(params, dst);
    } else if (src0->type == GGML_TYPE_F16  && src1->type == GGML_TYPE_F16  && dst->type == GGML_TYPE_F16) { // all f16
        apply_binary_op<op, ggml_fp16_t, ggml_fp16_t, ggml_fp16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16) { // all bf16
        apply_binary_op<op, ggml_bf16_t, ggml_bf16_t, ggml_bf16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_BF16) {
        apply_binary_op<op, ggml_bf16_t, float, ggml_bf16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_F32) {
        apply_binary_op<op, ggml_bf16_t, float, float>(params, dst);
    } else if (src0->type == GGML_TYPE_F16  && src1->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_F16) {
        apply_binary_op<op, ggml_fp16_t, float, ggml_fp16_t>(params, dst);
    } else if (src0->type == GGML_TYPE_F16  && src1->type == GGML_TYPE_F32  && dst->type == GGML_TYPE_F32) {
        apply_binary_op<op, ggml_fp16_t, float, float>(params, dst);
    } else {
        GGML_ABORT("%s: unsupported types: dst: %s, src0: %s, src1: %s\n", __func__,
            ggml_type_name(dst->type), ggml_type_name(src0->type), ggml_type_name(src1->type));
    }
}

void ggml_compute_forward_add_non_quantized(const ggml_compute_params * params, ggml_tensor * dst) {
    binary_op<op_add>(params, dst);
}

void ggml_compute_forward_sub(const ggml_compute_params * params, ggml_tensor * dst) {
    binary_op<op_sub>(params, dst);
}

void ggml_compute_forward_mul(const ggml_compute_params * params, ggml_tensor * dst) {
    binary_op<op_mul>(params, dst);
}

void ggml_compute_forward_div(const ggml_compute_params * params, ggml_tensor * dst) {
    binary_op<op_div>(params, dst);
}
