// q4_K -> Q4_G64 without a new quantization, for weights quantized in groups of 64 or more (Muse Glimmer 1.5 INT4: scale + zero point per
// 256 weights, stored as q4_K). Both formats keep the 4-bit codes in the same order and have the same size (144 bytes per 256 weights);
// q4_K has a scale and a minimum per 32 weights, G64 per 64: where each pair of sub-blocks shares them, the codes are copied as they are
// and only the scale and minimum are written as products (fp16). Blocks whose pairs differ are quantized again (counted).
//   q4k-to-g64 IN.gguf OUT.gguf      q4k-to-g64 IN.gguf      (only the statistics)
// token_embd (get_rows) and tensors with a row length that is not a multiple of 256 stay q4_K.
#include "ggml.h"
#include "gguf.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
struct q4k { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; };   // block_q4_K
struct g64 { uint16_t d, m; uint8_t qs[32]; };
static_assert(sizeof(q4k) == 144 && sizeof(g64) == 36, "layout");
static inline void sub(const uint8_t * q, int j, int & s, int & m) {
    if (j < 4) { s = q[j] & 63; m = q[j + 4] & 63; }
    else { s = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s IN.gguf [OUT.gguf]\n", argv[0]); return 1; }
    const bool write = argc > 2;
    ggml_context * ctx = nullptr; gguf_init_params ip = { true, &ctx };
    gguf_context * g = gguf_init_from_file(argv[1], ip); if (!g) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
    const int64_t nt = gguf_get_n_tensors(g); const size_t base = gguf_get_data_offset(g);
    { ggml_init_params p = { ggml_tensor_overhead(), nullptr, true }; ggml_context * c = ggml_init(p); ggml_free(c); }   // fp16 tables
    if (ggml_row_size(GGML_TYPE_Q4_K, 256) != 144 || ggml_row_size(GGML_TYPE_Q4_G64, 256) != 144) { fprintf(stderr, "sizes differ\n"); return 1; }
    struct ent { std::string name; size_t off, size; int64_t k, rows; bool conv; }; std::vector<ent> es; size_t by[GGML_TYPE_COUNT] = {};
    for (int64_t i = 0; i < nt; i++) {
        const char * n = gguf_get_tensor_name(g, i); const ggml_tensor * t = ggml_get_tensor(ctx, n);
        const bool conv = t->type == GGML_TYPE_Q4_K && t->ne[0] % 256 == 0 && strncmp(n, "token_embd", 10) != 0;
        es.push_back({ n, gguf_get_tensor_offset(g, i), ggml_nbytes(t), t->ne[0], ggml_nrows(t), conv }); by[t->type] += ggml_nbytes(t);
    }
    for (int i = 0; i < GGML_TYPE_COUNT; i++) if (by[i]) printf("type %-8s %8.3f GB\n", ggml_type_name((ggml_type) i), by[i] / 1e9);
    FILE * in = fopen(argv[1], "rb"), * out = nullptr; if (!in) return 1;
    size_t obase = 0;
    if (write) {
        for (auto & e : es) if (e.conv) gguf_set_tensor_type(g, e.name.c_str(), GGML_TYPE_Q4_G64);
        for (int64_t i = 0; i < nt; i++) if (gguf_get_tensor_offset(g, i) != es[i].off) { fprintf(stderr, "offset of %s moved\n", es[i].name.c_str()); return 1; }
        std::vector<uint8_t> meta(gguf_get_meta_size(g)); gguf_get_meta_data(g, meta.data()); obase = meta.size();
        out = fopen(argv[2], "wb"); if (!out || fwrite(meta.data(), 1, meta.size(), out) != meta.size()) { fprintf(stderr, "cannot write %s\n", argv[2]); return 1; }
    }
    int64_t tot = 0, same64 = 0, same256 = 0, redo = 0, conv_t = 0; double e2 = 0, x2 = 0, emax = 0;
    std::vector<uint8_t> buf, ob; const size_t CH = (size_t) 144 << 18;   // whole q4_K blocks, 38 MB
    for (auto & e : es) {
        conv_t += e.conv;
        for (size_t o = 0; o < e.size; o += CH) {
            const size_t n = std::min(CH, e.size - o); buf.resize(n);
            if (fseeko(in, (off_t) (base + e.off + o), SEEK_SET) || fread(buf.data(), 1, n, in) != n) { fprintf(stderr, "read error in %s\n", e.name.c_str()); return 1; }
            if (e.conv) {
                const int64_t nb = (int64_t) (n / 144); ob.resize(n); int64_t s64 = 0, s256 = 0, rd = 0; double le = 0, lx = 0, lm = 0;
#pragma omp parallel for reduction(+ : s64, s256, rd, le, lx) reduction(max : lm)
                for (int64_t b = 0; b < nb; b++) {
                    const q4k & q = ((const q4k *) buf.data())[b]; g64 * w = (g64 *) ob.data() + 4 * b;
                    const float d = ggml_fp16_to_fp32(q.d), dm = ggml_fp16_to_fp32(q.dmin);
                    int s[8], m[8]; for (int j = 0; j < 8; j++) sub(q.scales, j, s[j], m[j]);
                    bool all = true; for (int j = 1; j < 8; j++) all &= s[j] == s[0] && m[j] == m[0];
                    s256 += all;
                    for (int p = 0; p < 4; p++) {
                        float x[64], y[64]; const uint8_t * qs = q.qs + 32 * p;
                        for (int l = 0; l < 32; l++) { x[l] = d * s[2 * p] * (qs[l] & 15) - dm * m[2 * p]; x[l + 32] = d * s[2 * p + 1] * (qs[l] >> 4) - dm * m[2 * p + 1]; }
                        if (s[2 * p] == s[2 * p + 1] && m[2 * p] == m[2 * p + 1]) {
                            s64++; w[p].d = ggml_fp32_to_fp16(d * s[2 * p]); w[p].m = ggml_fp32_to_fp16(-dm * m[2 * p]); memcpy(w[p].qs, qs, 32);
                        } else { rd++; ggml_quantize_chunk(GGML_TYPE_Q4_G64, x, w + p, 0, 1, 64, nullptr); }
                        const float nd = ggml_fp16_to_fp32(w[p].d), nm = ggml_fp16_to_fp32(w[p].m);
                        for (int l = 0; l < 32; l++) { y[l] = nd * (w[p].qs[l] & 15) + nm; y[l + 32] = nd * (w[p].qs[l] >> 4) + nm; }
                        for (int l = 0; l < 64; l++) { const double df = (double) y[l] - x[l]; le += df * df; lx += (double) x[l] * x[l]; lm = std::max(lm, std::fabs(df)); }
                    }
                }
                tot += 4 * nb; same64 += s64; same256 += s256; redo += rd; e2 += le; x2 += lx; emax = std::max(emax, lm);
            }
            if (write && (fseeko(out, (off_t) (obase + e.off + o), SEEK_SET) || fwrite(e.conv ? ob.data() : buf.data(), 1, n, out) != n)) { fprintf(stderr, "write error\n"); return 1; }
        }
    }
    if (write) {   // the padding behind the last tensor belongs to the file
        const size_t al = gguf_get_alignment(g), end = es.empty() ? 0 : es.back().off + es.back().size, pad = (al - end % al) % al; std::vector<char> z(pad, 0);
        if (fseeko(out, (off_t) (obase + end), SEEK_SET) || fwrite(z.data(), 1, pad, out) != pad || fclose(out)) { fprintf(stderr, "write error\n"); return 1; }
    }
    printf("%lld tensors, %lld blocks of 64: codes copied %.4f%%, quantized again %lld; one scale per 256: %.4f%%\n", (long long) conv_t, (long long) tot, tot ? 100.0 * same64 / tot : 0.0, (long long) redo, tot ? 400.0 * same256 / tot : 0.0);
    printf("relative rms difference of the weights %.3e, largest %.3e\n", x2 > 0 ? std::sqrt(e2 / x2) : 0.0, emax);
    return 0;
}
