// llama-swap-tensor in.gguf out.gguf tensor_name new_type [from_type]
// Copies a gguf verbatim, requantizing one tensor to new_type (dequantize, then quantize, no imatrix).
// tensor_name may be "re:<regex>" (ECMAScript, searched in each name); then every matching tensor (of from_type, if given)
// is requantized.
#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <regex>

#ifdef _WIN32
#define SEEK64 _fseeki64
#define TELL64 _ftelli64
#else
#define SEEK64 fseeko
#define TELL64 ftello
#endif

static ggml_type parse_type(const char * s) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * n = ggml_type_name((ggml_type) t);
        if (n && strcasecmp(n, s) == 0) { return (ggml_type) t; }
    }
    fprintf(stderr, "unknown type %s\n", s);
    exit(1);
}

int main(int argc, char ** argv) {
    if (argc != 5 && argc != 6) { fprintf(stderr, "usage: %s in out tensor|re:regex type [from_type]\n", argv[0]); return 1; }
    const char * fin = argv[1]; const char * fout = argv[2]; const char * tname = argv[3];
    const ggml_type nt = parse_type(argv[4]);

    ggml_context * meta = nullptr;
    gguf_init_params ip = { /*no_alloc*/ true, &meta };
    gguf_context * g = gguf_init_from_file(fin, ip);
    if (!g) { fprintf(stderr, "cannot read %s\n", fin); return 1; }
    const int64_t n = gguf_get_n_tensors(g);
    const size_t align = gguf_get_alignment(g);
    const size_t data_off = gguf_get_data_offset(g);

    std::vector<size_t> src_off(n), src_size(n);
    std::vector<ggml_type> src_type(n);
    for (int64_t i = 0; i < n; ++i) {
        src_off[i] = gguf_get_tensor_offset(g, i);
        src_size[i] = gguf_get_tensor_size(g, i);
        src_type[i] = gguf_get_tensor_type(g, i);
    }
    const bool have_from = argc == 6;
    const ggml_type from_t = have_from ? parse_type(argv[5]) : GGML_TYPE_COUNT;
    std::vector<char> is_swap(n, 0);
    int64_t nswap = 0;
    if (strncmp(tname, "re:", 3) == 0) {
        std::regex re(tname + 3);
        for (int64_t i = 0; i < n; ++i) {
            const char * nm = gguf_get_tensor_name(g, i);
            if (!std::regex_search(nm, re)) { continue; }
            if (have_from && src_type[i] != from_t) { continue; }
            if (src_type[i] == nt) { continue; }
            is_swap[i] = 1; ++nswap;
        }
    } else {
        const int64_t tid = gguf_find_tensor(g, tname);
        if (tid < 0) { fprintf(stderr, "tensor %s not found\n", tname); return 1; }
        is_swap[tid] = 1; nswap = 1;
    }
    if (!nswap) { fprintf(stderr, "no tensor matched\n"); return 1; }
    size_t bytes_before = 0;
    for (int64_t i = 0; i < n; ++i) {
        if (!is_swap[i]) { continue; }
        const char * nm = gguf_get_tensor_name(g, i);
        ggml_tensor * tt = ggml_get_tensor(meta, nm);
        fprintf(stderr, "%s [%lld x %lld] %s -> %s\n", nm, (long long) tt->ne[0], (long long) ggml_nrows(tt), ggml_type_name(src_type[i]), ggml_type_name(nt));
        bytes_before += src_size[i];
        gguf_set_tensor_type(g, nm, nt);
    }
    fprintf(stderr, "%lld tensors, %.1f MB before\n", (long long) nswap, bytes_before / 1e6);

    FILE * fi = fopen(fin, "rb");
    FILE * fo = fopen(fout, "wb");
    if (!fi || !fo) { fprintf(stderr, "open failed\n"); return 1; }
    // metadata with updated tensor infos, then data; header size is unchanged by a type change
    if (!gguf_write_to_file_ptr(g, fo, true)) { fprintf(stderr, "meta write failed\n"); return 1; }
    const size_t meta_size = gguf_get_meta_size(g);
    // pad to the data offset (same as the source)
    {
        int64_t pos = TELL64(fo);
        if ((size_t) pos != meta_size) { fprintf(stderr, "meta size mismatch %lld vs %zu\n", (long long) pos, meta_size); }
        std::vector<char> z(data_off > (size_t) pos ? data_off - pos : 0, 0);
        fwrite(z.data(), 1, z.size(), fo);
    }

    std::vector<char> buf;
    const size_t CH = 64u << 20;
    for (int64_t i = 0; i < n; ++i) {
        size_t written = 0;
        if (is_swap[i]) {
            const char * nm_i = gguf_get_tensor_name(g, i);
            ggml_tensor * tt = ggml_get_tensor(meta, nm_i);
            const int64_t ne0 = tt->ne[0], nrows = ggml_nrows(tt);
            const ggml_type ot = src_type[i];
            const ggml_type_traits * tr = ggml_get_type_traits(ot);
            const size_t rs_src = ggml_row_size(ot, ne0), rs_dst = ggml_row_size(nt, ne0);
            std::vector<char> in(rs_src * 1024);
            std::vector<float> f(ne0 * 1024);
            std::vector<char> out(rs_dst * 1024);
            SEEK64(fi, (int64_t) (data_off + src_off[i]), SEEK_SET);
            for (int64_t r = 0; r < nrows; r += 1024) {
                const int64_t m = std::min<int64_t>(1024, nrows - r);
                if (fread(in.data(), rs_src, m, fi) != (size_t) m) { fprintf(stderr, "read fail\n"); return 1; }
                if (ot == GGML_TYPE_F32) { memcpy(f.data(), in.data(), m * ne0 * 4); }
                else { for (int64_t k = 0; k < m; ++k) tr->to_float(in.data() + k * rs_src, f.data() + k * ne0, ne0); }
                size_t sz = ggml_quantize_chunk(nt, f.data(), out.data(), 0, m, ne0, nullptr);
                if (sz != rs_dst * m) { fprintf(stderr, "size mismatch\n"); return 1; }
                fwrite(out.data(), 1, sz, fo);
                written += sz;
            }
        } else {
            SEEK64(fi, (int64_t) (data_off + src_off[i]), SEEK_SET);
            size_t left = src_size[i];
            buf.resize(std::min(left, CH));
            while (left) {
                size_t c = std::min(left, CH);
                if (fread(buf.data(), 1, c, fi) != c) { fprintf(stderr, "read fail t%lld\n", (long long) i); return 1; }
                fwrite(buf.data(), 1, c, fo);
                left -= c; written += c;
            }
        }
        const size_t pad = GGML_PAD(written, align) - written;
        if (pad) { std::vector<char> z(pad, 0); fwrite(z.data(), 1, pad, fo); }
    }
    fclose(fo); fclose(fi);
    fprintf(stderr, "done\n");
    return 0;
}
