#pragma once
// A64FX (SVE-512) f32 matrix x vector for decode (one token): static row split over all threads, no chunk counter.
// Used for the MoE router (K=2048, M=256) and other small f32 weights. Env GGML_F32GEMV=0 disables it.
#include "ggml.h"
#ifdef __cplusplus
extern "C" {
#endif
struct ggml_compute_params;
bool ggml_f32_gemv_eligible(const struct ggml_tensor * dst);
void ggml_f32_gemv_compute(const struct ggml_compute_params * params, struct ggml_tensor * dst);
// f32 x f32 for more tokens than the gemv takes (prefill): 4-row x 6-token register tiles, threads on a row x token grid.
// The MoE router (K=2048, M=256) and the shared-expert gate (M=1) in prefill. Env GGML_F32GEMM=0 disables it.
bool ggml_f32_gemm_eligible(const struct ggml_tensor * dst);
void ggml_f32_gemm_compute(const struct ggml_compute_params * params, struct ggml_tensor * dst);
bool ggml_ssm_conv_sve_eligible(const struct ggml_tensor * dst);
void ggml_ssm_conv_sve_compute(const struct ggml_compute_params * params, struct ggml_tensor * dst);
// dst[j] = sum_e (ex[j,e] * w[0,e]) in the same association order as MUL followed by a chain of ADDs over the row views (MoE output, one token)
void ggml_moe_sum_compute(const struct ggml_compute_params * params, const struct ggml_tensor * mul, struct ggml_tensor * dst);
void ggml_moe_topk_f32(const float * p, int n, int k, int32_t * ids);   // k largest of p[0..n), descending, lowest index first on ties
#ifdef __cplusplus
}
#endif
