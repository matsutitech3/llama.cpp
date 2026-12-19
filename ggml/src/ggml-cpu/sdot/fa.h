#pragma once
// A64FX (SVE-512) prefill flash attention: f32 Q, f16 K/V, f32 accumulation, GQA-batched, register-blocked FMA kernels.
// Enabled by default when built for SVE-512; env GGML_SDOT_FA=0 falls back to the stock kernels.
#include "ggml.h"
#ifdef __cplusplus
extern "C" {
#endif
struct ggml_compute_params;
bool   ggml_fa_sve_eligible(const struct ggml_tensor * dst);
size_t ggml_fa_sve_wsize(const struct ggml_tensor * dst, int n_threads);
void   ggml_fa_sve_compute(const struct ggml_compute_params * params, struct ggml_tensor * dst);
bool   ggml_li_sve_try(const struct ggml_compute_params * params, struct ggml_tensor * dst);   // lightning indexer, GGML_LI_T=1
#ifdef __cplusplus
}
#endif
