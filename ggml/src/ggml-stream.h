#pragma once
// GGML_STREAM_EXPERTS=1: MoE experts that stay on the SSD (machines with less RAM than the model needs).
//  * small batches (CPU): an expert cache in RAM; ggml_stream_acquire() reads the missing experts of an op.
//  * large batches (GPU): whole layers are read in order into a few slots, see ggml-opencl.cpp.
// The tensors live in a buffer type without memory: only its address range is reserved.
#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

GGML_API bool ggml_stream_enabled(void);
GGML_API bool ggml_stream_type_ok(enum ggml_type type);   // plain block layouts that CPU and GPU both read in place
GGML_API ggml_backend_buffer_type_t ggml_stream_buffer_type(void);
GGML_API void ggml_stream_set_alloc(void * (*alloc)(size_t size), void (*alloc_slots)(size_t layer_size));
GGML_API void ggml_stream_add_slot(void * base, size_t size);
GGML_API void ggml_stream_lend_slots(bool lend);
GGML_API bool ggml_stream_is_buft(ggml_backend_buffer_type_t buft);
GGML_API void ggml_stream_register(const struct ggml_tensor * t, const char * path, size_t offs);

// CPU: called by all threads of an op. Returns the address of each expert, or NULL if the tensor is not streamed.
GGML_API const char * const * ggml_stream_acquire(const struct ggml_tensor * t, const struct ggml_tensor * ids, int ith, int nth,
                                                  void (*barrier)(void *), void * barrier_arg);

// whole layers
struct ggml_stream_part { int layer; size_t offs; size_t stride; };                    // offs: first expert inside a layer slot, stride: to the next one
GGML_API bool   ggml_stream_locate(const struct ggml_tensor * t, struct ggml_stream_part * part);
GGML_API int    ggml_stream_next_layer(int layer);                                     // -1: none; layer = -1: the first
GGML_API size_t ggml_stream_max_layer_size(void);
GGML_API bool   ggml_stream_read_layer(int layer, char * dst);                         // dst: 4 KiB aligned
// copy the most used experts of a layer from its slot into the cache; count[n_expert]
GGML_API int    ggml_stream_n_expert(int layer);
GGML_API void   ggml_stream_seed(int layer, const char * slot, const int * count);

// rows of a table on the SSD (the n-gram embeddings), through a small page cache
struct ggml_stream_rows;
GGML_API struct ggml_stream_rows * ggml_stream_rows_open(const char * path, size_t offs, size_t row_size, size_t cache_bytes);
GGML_API bool ggml_stream_rows_enabled(void);                                          // LLAMA_PLE_DIRECT, default: on with streamed experts
GGML_API void ggml_stream_rows_register(const struct ggml_tensor * t, const char * path, size_t offs);
GGML_API struct ggml_stream_rows * ggml_stream_rows_find(const struct ggml_tensor * t); // NULL: read the tensor itself
GGML_API bool ggml_stream_rows_read(struct ggml_stream_rows * r, const int32_t * rows, size_t n, char * dst);

#ifdef __cplusplus
}
#endif
