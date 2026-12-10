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
#ifdef __cplusplus
}
#endif
