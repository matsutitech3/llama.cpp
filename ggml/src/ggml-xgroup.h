#pragma once
// a group of nodes that computes one graph together, see ggml-xgroup.cpp
#include "ggml.h"

#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
GGML_API int          ggml_xg_size(void);                          // nodes in the group; 1: none. The first call connects them
GGML_API int          ggml_xg_rank(void);
GGML_API uint64_t     ggml_xg_next(void);                          // number of the round that the next post makes
GGML_API void *       ggml_xg_send_buf(uint64_t round);            // this node's part goes here
GGML_API void         ggml_xg_post(size_t bytes);                  // one thread, once all of the part is written
GGML_API const void * ggml_xg_wait(int rank, uint64_t round);      // any thread: spins until that node's part is here
GGML_API struct ggml_tensor * ggml_xg_sum(struct ggml_context * ctx, struct ggml_tensor * a);   // tensor parallelism: a (f32) summed over the nodes, bit for bit the same everywhere
GGML_API struct ggml_tensor * ggml_xg_gather(struct ggml_context * ctx, struct ggml_tensor * a, int64_t n);   // a (f32) holds this node's part of rows of n values: node r has values r S .. (r + 1) S - 1, S = n / nodes rounded up to 64; all of them
#ifdef __cplusplus
}
#endif
