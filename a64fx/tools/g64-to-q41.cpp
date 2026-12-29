// The same weights in a type that every backend knows: Q4_G64 (64 values, one scale and offset, x = d q + m) as two Q4_1 blocks (32 values, the same form) with the same d and m.
// No value changes; 4.5 -> 5 bits each. For prompts read on a GPU and answered on the A64FX with one set of weights.   g64-to-q41 IN.gguf OUT.gguf     (every tensor is read back and compared)
#include "ggml.h"
#include "gguf.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
struct g64 { uint16_t d, m; uint8_t q[32]; }; struct q41 { uint16_t d, m; uint8_t q[16]; };
int main(int argc, char ** argv) {
    if (argc != 3) { puts("g64-to-q41 IN OUT"); return 2; }
    if (FILE * x = fopen(argv[2], "rb")) { fclose(x); printf("%s exists: not touched\n", argv[2]); return 1; }
    ggml_context * c = nullptr; gguf_init_params ip = { true, &c }; gguf_context * in = gguf_init_from_file(argv[1], ip); if (!in) return 1;
    gguf_context * out = gguf_init_empty(); gguf_set_kv(out, in); gguf_set_val_u32(out, "general.file_type", 3 /* mostly Q4_1 */); const int64_t n = gguf_get_n_tensors(in); int64_t changed = 0;
    for (int64_t i = 0; i < n; i++) { const char * nm = gguf_get_tensor_name(in, i); ggml_tensor * t = ggml_get_tensor(c, nm); gguf_add_tensor(out, t); if (t->type == GGML_TYPE_Q4_G64) { gguf_set_tensor_type(out, nm, GGML_TYPE_Q4_1); changed++; } }
    std::string tmp = std::string(argv[2]) + ".part"; if (!gguf_write_to_file(out, tmp.c_str(), true)) return 1;
    FILE * f = fopen(argv[1], "rb"), * o = fopen(tmp.c_str(), "ab"); if (!f || !o) return 1; const size_t base = gguf_get_data_offset(in), al = gguf_get_alignment(out); std::vector<char> a, b; std::vector<float> x, y; size_t pos = 0;
    for (int64_t i = 0; i < n; i++) {
        const char * nm = gguf_get_tensor_name(in, i); const ggml_tensor * t = ggml_get_tensor(c, nm); if (pos != gguf_get_tensor_offset(out, i)) { printf("offset of %s\n", nm); return 1; }
        fseeko(f, (off_t) (base + gguf_get_tensor_offset(in, i)), SEEK_SET); size_t left = ggml_nbytes(t), wrote = 0; const size_t CH = (size_t) 36 << 20; const bool g = t->type == GGML_TYPE_Q4_G64;
        while (left) {
            const size_t k = left < CH ? left : CH; a.resize(k); if (fread(a.data(), 1, k, f) != k) { puts("read"); return 1; } const char * w = a.data(); size_t wk = k;
            if (g) { const size_t nb = k / sizeof(g64); b.resize(nb * 2 * sizeof(q41)); const g64 * s = (const g64 *) a.data(); q41 * d = (q41 *) b.data();
#pragma omp parallel for
                for (int64_t j = 0; j < (int64_t) nb; j++) for (int h = 0; h < 2; h++) { q41 & r = d[2 * j + h]; r.d = s[j].d; r.m = s[j].m; for (int e = 0; e < 16; e++) { const int sh = 4 * h; r.q[e] = (uint8_t) (((s[j].q[e] >> sh) & 15) | (((s[j].q[16 + e] >> sh) & 15) << 4)); } }
                const int64_t ne = (int64_t) nb * 64; x.resize(ne); y.resize(ne); ggml_get_type_traits(GGML_TYPE_Q4_G64)->to_float(a.data(), x.data(), ne); ggml_get_type_traits(GGML_TYPE_Q4_1)->to_float(b.data(), y.data(), ne);
                if (memcmp(x.data(), y.data(), sizeof(float) * ne)) { printf("%s: values differ\n", nm); return 1; } w = b.data(); wk = b.size(); }
            if (fwrite(w, 1, wk, o) != wk) { puts("write"); return 1; } left -= k; wrote += wk;
        }
        const size_t pad = (al - wrote % al) % al; const std::vector<char> z(pad, 0); if (pad && fwrite(z.data(), 1, pad, o) != pad) return 1; pos += wrote + pad;
    }
    if (fclose(o)) return 1; if (rename(tmp.c_str(), argv[2])) return 1; printf("%s: %lld of %lld tensors as Q4_1, every value the same, %.2f GB\n", argv[2], (long long) changed, (long long) n, pos / 1e9); return 0;
}
