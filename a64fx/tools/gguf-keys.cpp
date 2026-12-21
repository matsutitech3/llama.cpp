// Print GGUF metadata keys that contain a substring (default "ple"), with array values in full (ints) or truncated.
// Usage: gguf-keys MODEL [SUBSTR]
#include "gguf.h"
#include <cstdio>
#include <cstring>
int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s MODEL [SUBSTR]\n", argv[0]); return 1; }
    const char * sub = argc > 2 ? argv[2] : "ple";
    gguf_init_params p = { /*no_alloc*/ true, /*ctx*/ nullptr };
    gguf_context * g = gguf_init_from_file(argv[1], p);
    if (!g) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
    for (int64_t i = 0; i < gguf_get_n_kv(g); i++) {
        const char * k = gguf_get_key(g, i);
        if (!strstr(k, sub) && !strstr(k, "block_count") && !strstr(k, "attention.head") && !strstr(k, "context_length") && !strstr(k, "key_length")) continue;
        const gguf_type t = gguf_get_kv_type(g, i);
        printf("%s = ", k);
        switch (t) {
            case GGUF_TYPE_UINT32: printf("%u", gguf_get_val_u32(g, i)); break;
            case GGUF_TYPE_INT32:  printf("%d", gguf_get_val_i32(g, i)); break;
            case GGUF_TYPE_UINT64: printf("%llu", (unsigned long long) gguf_get_val_u64(g, i)); break;
            case GGUF_TYPE_FLOAT32: printf("%g", gguf_get_val_f32(g, i)); break;
            case GGUF_TYPE_BOOL: printf("%d", gguf_get_val_bool(g, i)); break;
            case GGUF_TYPE_STRING: printf("%s", gguf_get_val_str(g, i)); break;
            case GGUF_TYPE_ARRAY: {
                const gguf_type at = gguf_get_arr_type(g, i); const size_t n = gguf_get_arr_n(g, i);
                printf("[%zu] ", n);
                const void * d = at == GGUF_TYPE_STRING ? nullptr : gguf_get_arr_data(g, i);
                for (size_t j = 0; j < n && j < 64; j++) {
                    if (at == GGUF_TYPE_UINT32) printf("%u ", ((const uint32_t *) d)[j]);
                    else if (at == GGUF_TYPE_INT32) printf("%d ", ((const int32_t *) d)[j]);
                    else if (at == GGUF_TYPE_UINT64) printf("%llu ", (unsigned long long) ((const uint64_t *) d)[j]);
                    else if (at == GGUF_TYPE_INT64) printf("%lld ", (long long) ((const int64_t *) d)[j]);
                    else if (at == GGUF_TYPE_FLOAT32) printf("%g ", ((const float *) d)[j]);
                    else { printf("(type %d)", (int) at); break; }
                }
                break; }
            default: printf("(type %d)", (int) t);
        }
        printf("\n");
    }
    gguf_free(g); return 0;
}
