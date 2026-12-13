#pragma once
// A64FX (SVE-512) W4A8 SDOT path for q4_0 weights: extra CPU buffer type, enabled with env GGML_SDOT_Q4=1.
// Tile layout "T16x32" (256 B = one A64FX cache line per 16 rows x 32 K), see a64fx/bench/sdot_q4.c.
#include "ggml-backend.h"
#ifdef __cplusplus
extern "C" {
#endif
// nullptr when not compiled for SVE-512 or when GGML_SDOT_Q4 is not set to a non-zero value
ggml_backend_buffer_type_t ggml_backend_cpu_sdot_buffer_type(void);
// prefetch the weights of a MUL_MAT / MUL_MAT_ID node into this thread's CMG L2 (thread 0 excluded); returns lines issued
long ggml_sdot_prefetch(const struct ggml_tensor * op, int ith, int nth);
// Decode (one token) gate + up + SwiGLU as ONE node, for a pair of sdot-converted q4_0 weights (dense MUL_MAT or MUL_MAT_ID) that share
// their input: the two matmuls and the GLU become one pass, one barrier; only the SwiGLU result is written (into glu's buffer).
struct ggml_compute_params;
bool ggml_sdot_glu_eligible(const struct ggml_tensor * gate, const struct ggml_tensor * up, const struct ggml_tensor * glu, int nth);
bool ggml_sdot_batchable(const struct ggml_tensor * op, int nth);   // barrier-free decode MUL_MAT / MUL_MAT_ID (batchable)
void ggml_sdot_glu_compute(const struct ggml_compute_params * params, struct ggml_tensor * gate, struct ggml_tensor * up, struct ggml_tensor * glu);
// Decode MUL_MAT whose input is SILU(x * s): x (one F32 row of K values) is read raw and SILU(x * s) is applied while the
// activations are quantized, so the SCALE and SILU nodes in front of it need no pass of their own. Results are bit-identical
// to SCALE -> SILU -> MUL_MAT (same SVE silu, exact scale). Call on every thread; returns without work when not eligible.
bool ggml_sdot_xsilu_eligible(const struct ggml_tensor * mm, const struct ggml_tensor * x, int nth);
void ggml_sdot_xsilu_compute(const struct ggml_compute_params * params, struct ggml_tensor * mm, const struct ggml_tensor * x, float s);
#ifdef __cplusplus
}
#endif
