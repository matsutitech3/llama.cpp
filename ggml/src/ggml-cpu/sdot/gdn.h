#pragma once
// A64FX (SVE-512) gated delta net: one pass over the state per call. The state rows stay in registers across all
// tokens of the call (row j depends only on row j), two rows are interleaved to hide the reduction latency, and the
// work is split over (head, 16-row group) with static ranges, so there is no internal barrier and no chunk counter.
// Enabled by default when built for SVE-512; env GGML_GDN_SVE=0 falls back to the stock kernel.
#include "ggml.h"
#ifdef __cplusplus
extern "C" {
#endif
struct ggml_compute_params;
bool ggml_gdn_sve_eligible(const struct ggml_tensor * dst);
void ggml_gdn_sve_compute(const struct ggml_compute_params * params, struct ggml_tensor * dst);
// bytes of work buffer the chunked prefill form needs for this node (0: it will not use it)
size_t ggml_gdn_sve_work_size(const struct ggml_tensor * dst, int n_tasks);
#ifdef __cplusplus
}
#endif
