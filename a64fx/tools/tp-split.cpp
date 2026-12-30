// Tensor parallelism: one GGUF per node of a group.   tp-split IN.gguf OUT-PREFIX E   -> OUT-PREFIX-tp0ofE.gguf ..   With RANK, that node's file alone: every node makes its own on its local SSD
// Node r holds query heads [r H / E, (r + 1) H / E) with the key / value heads they use, the same share of the rows of ffn_gate / ffn_up, and the matching COLUMNS of attn_output and ffn_down, so that
// attn_output and ffn_down give partial sums of the stream: ggml_xg_sum adds them up (two exchanges a layer). The output head by rows (general.tp_head). Everything else is on every node. Dense models with these tensor names (Muse Glimmer)
#include "ggml.h"
#include "gguf.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
static bool ends(const std::string & s, const char * e) { const size_t n = strlen(e); return s.size() >= n && s.compare(s.size() - n, n, e) == 0; }
int main(int argc, char ** argv) {
    if (argc != 4 && argc != 5) { puts("tp-split IN OUT-PREFIX E [RANK]"); return 2; }
    const int E = atoi(argv[3]); ggml_context * c = nullptr; gguf_init_params ip = { true, &c }; gguf_context * in = gguf_init_from_file(argv[1], ip); if (!in || E < 2) return 1;
    const auto die = [&](const char * w) { printf("tp-split: %s\n", w); exit(1); };
    const std::string A = gguf_get_val_str(in, gguf_find_key(in, "general.architecture")); const auto key = [&](const char * k) { return A + "." + k; };
    // a value of layer il: one for all layers or an array
    const auto u32 = [&](const std::string & k, int64_t il) { const int64_t i = gguf_find_key(in, k.c_str()); if (i < 0) die(k.c_str()); const gguf_type t = gguf_get_kv_type(in, i);
        if (t == GGUF_TYPE_UINT32) return (int64_t) gguf_get_val_u32(in, i); const gguf_type a = t == GGUF_TYPE_ARRAY ? gguf_get_arr_type(in, i) : t; if ((a != GGUF_TYPE_UINT32 && a != GGUF_TYPE_INT32) || il >= (int64_t) gguf_get_arr_n(in, i)) die(k.c_str());
        return (int64_t) ((const int32_t *) gguf_get_arr_data(in, i))[il]; };
    const auto put = [&](gguf_context * out, const std::string & k, auto f) { const int64_t i = gguf_find_key(in, k.c_str()); if (gguf_get_kv_type(in, i) == GGUF_TYPE_UINT32) { gguf_set_val_u32(out, k.c_str(), (uint32_t) f(gguf_get_val_u32(in, i))); return; }
        std::vector<int32_t> v((const int32_t *) gguf_get_arr_data(in, i), (const int32_t *) gguf_get_arr_data(in, i) + gguf_get_arr_n(in, i)); for (auto & x : v) x = (int32_t) f(x); gguf_set_arr_data(out, k.c_str(), gguf_get_arr_type(in, i), v.data(), v.size()); };
    const bool ink = A.rfind("inkling2", 0) == 0;   // attention and, unless TP_EXPERTS=0, the hidden units of every expert (gate and up by rows, down by columns); the output head stays whole
    const bool exps = ink && !(getenv("TP_EXPERTS") && atoi(getenv("TP_EXPERTS")) == 0);
    const auto unit = [&](int64_t h, int k) { const int64_t u = h % 64 == 0 && h / 64 >= E ? 64 : h % 32 == 0 && h / 32 >= E ? 32 : 1, b = h / u; return (b / E * k + std::min<int64_t>(k, b % E)) * u; };   // first hidden unit of node k: whole blocks, 1152 over 4 nodes: 320 320 256 256
    const auto kv_share = [&](int64_t K) { return K >= E ? K / E : 1; };
    printf("%s: %s cut over %d nodes\n", A.c_str(), ink ? (exps ? "attention and experts" : "attention") : "attention, ffn and output head", E);
    const int64_t n = gguf_get_n_tensors(in); const size_t base = gguf_get_data_offset(in); FILE * f = fopen(argv[1], "rb"); if (!f) return 1;
    for (int r = 0; r < E; r++) { if (argc == 5 && r != atoi(argv[4])) continue;
        const std::string name = std::string(argv[2]) + "-tp" + std::to_string(r) + "of" + std::to_string(E) + ".gguf", tmp = name + ".part"; if (FILE * x = fopen(name.c_str(), "rb")) { fclose(x); printf("%s exists: not touched\n", name.c_str()); return 1; }
        gguf_context * out = gguf_init_empty(); gguf_set_kv(out, in); put(out, key("attention.head_count"), [&](int64_t v) { return v / E; }); put(out, key("attention.head_count_kv"), kv_share); if (!ink) put(out, key("feed_forward_length"), [&](int64_t v) { return v / E; });
        if (exps) { put(out, key("expert_feed_forward_length"), [&](int64_t v) { return unit(v, r + 1) - unit(v, r); }); gguf_set_val_u32(out, "general.tp_experts", 1); }
        gguf_set_val_u32(out, "general.tp_size", E); gguf_set_val_u32(out, "general.tp_rank", r); if (!ink) gguf_set_val_u32(out, "general.tp_head", 1);
        ggml_init_params mp = { ggml_tensor_overhead() * (n + 9), nullptr, true }; ggml_context * oc = ggml_init(mp); struct cut { int64_t r0, r1, c0, c1, r2 = -1; };   // r2: a second range of as many rows (gate and up in one tensor)
        std::vector<cut> cs; std::vector<int64_t> from;   // of each tensor written: rows and columns, its number in IN
        for (int64_t i = 0; i < n; i++) {
            const ggml_tensor * t = ggml_get_tensor(c, gguf_get_tensor_name(in, i)); const std::string s = t->name; cut q = { 0, t->ne[1], 0, t->ne[0] }; int il = 0; const bool blk = sscanf(s.c_str(), "blk.%d.", &il) == 1;
            const int64_t H = blk ? u32(key("attention.head_count"), il) : E, K = blk ? u32(key("attention.head_count_kv"), il) : E, F = blk && !ink ? u32(key("feed_forward_length"), il) : E, Hr = H / E, Kr = kv_share(K), Fr = F / E, k0 = K >= E ? r * Kr : (int64_t) r * K / E;
            if (H % E || F % E || (K % E && E % K) || Hr % Kr) die("heads or rows do not divide"); int64_t D = 1; if (ends(s, ".attn_output.weight")) D = t->ne[0] / H; else if (ends(s, ".attn_q.weight") || ends(s, ".attn_gate.weight")) D = t->ne[1] / H;
            if (ends(s, ".attn_q.weight") || ends(s, ".attn_gate.weight")) { q.r0 = r * Hr * D; q.r1 = q.r0 + Hr * D; }
            else if (ends(s, ".attn_k.weight") || ends(s, ".attn_v.weight") || ends(s, ".attn_k_conv.weight") || ends(s, ".attn_v_conv.weight") || ends(s, ".attn_k_conv_proj.weight") || ends(s, ".attn_v_conv_proj.weight")) { const int64_t w = t->ne[1] / K; q.r0 = k0 * w; q.r1 = q.r0 + Kr * w; }
            else if (ends(s, ".attn_rel.weight") || ends(s, ".attn_rel_clip.weight") || ends(s, ".attn_q_clip.weight") || ends(s, ".attn_sink_proj.weight")) { const int64_t w = t->ne[1] / H; q.r0 = r * Hr * w; q.r1 = q.r0 + Hr * w; }
            else if (ends(s, ".ffn_gate.weight") || ends(s, ".ffn_up.weight")) { q.r0 = r * Fr; q.r1 = q.r0 + Fr; }
            else if (ends(s, ".attn_output.weight")) { q.c0 = r * Hr * D; q.c1 = q.c0 + Hr * D; }
            else if (ends(s, ".ffn_down.weight")) { q.c0 = r * Fr; q.c1 = q.c0 + Fr; }
            else if (s == "output.weight" && !ink) { const int64_t S = (t->ne[1] / E + 63) / 64 * 64; q.r0 = r * S; q.r1 = std::min(t->ne[1], q.r0 + S); if (q.r1 <= q.r0) die("too few tokens"); }   // logits: rows, gathered by ggml_xg_gather
            else if (exps && ends(s, ".ffn_gate_up_exps.weight")) { const int64_t h = t->ne[1] / 2; q.r0 = unit(h, r); q.r1 = unit(h, r + 1); q.r2 = h + q.r0; }
            else if (exps && ends(s, ".ffn_down_exps.weight")) { q.c0 = unit(t->ne[0], r); q.c1 = unit(t->ne[0], r + 1); }
            else if (ink) { }
            else if (s.find("_exps") != s.npos || ends(s, ".bias") || ends(s, ".attn_qkv.weight")) die(("no rule for " + s).c_str());
            if (q.r1 > t->ne[1] || q.c1 > t->ne[0] || q.c0 % ggml_blck_size(t->type) || q.c1 % ggml_blck_size(t->type)) die(("shape of " + s).c_str());
            int64_t ne[4] = { q.c1 - q.c0, (q.r1 - q.r0) * (q.r2 >= 0 ? 2 : 1), t->ne[2], t->ne[3] }; ggml_tensor * o = ggml_new_tensor(oc, t->type, ggml_n_dims(t), ne); ggml_set_name(o, t->name); gguf_add_tensor(out, o); cs.push_back(q); from.push_back(i);
            if (r == 0 && s == "output.weight" && q.r1 < t->ne[1]) { ggml_tensor * a = ggml_new_tensor(oc, t->type, ggml_n_dims(t), t->ne); ggml_set_name(a, "output.draft"); gguf_add_tensor(out, a); cs.push_back({ 0, t->ne[1], 0, t->ne[0] }); from.push_back(i); }   // whole, for a drafter on node 0
        }
        if (!gguf_write_to_file(out, tmp.c_str(), true)) die("cannot write"); FILE * o = fopen(tmp.c_str(), "ab"); const size_t al = gguf_get_alignment(out); size_t pos = 0; std::vector<char> b;
        for (size_t o1 = 0; o1 < cs.size(); o1++) { const int64_t i = from[o1];
            const ggml_tensor * t = ggml_get_tensor(c, gguf_get_tensor_name(in, i)); const cut q = cs[o1]; if (pos != gguf_get_tensor_offset(out, o1)) die("offset"); const off_t at = (off_t) (base + gguf_get_tensor_offset(in, i));
            const size_t rs = ggml_row_size(t->type, t->ne[0]), a = ggml_row_size(t->type, q.c0), w = ggml_row_size(t->type, q.c1) - a; size_t wrote = 0; const bool whole = w == rs; const int64_t rows = q.r1 - q.r0, step = std::max<int64_t>(1, (int64_t) ((size_t) 32 << 20) / (int64_t) rs);
            for (int64_t e = 0; e < t->ne[2] * t->ne[3]; e++) for (int64_t first : { q.r0, q.r2 }) for (int64_t y = 0; first >= 0 && y < rows; y += step) { const int64_t m = std::min(step, rows - y); b.resize(m * rs); fseeko(f, at + (off_t) ((e * t->ne[1] + first + y) * rs), SEEK_SET); if (fread(b.data(), 1, b.size(), f) != b.size()) die("read");
                if (!whole) for (int64_t z = 0; z < m; z++) memmove(b.data() + z * w, b.data() + z * rs + a, w); if (fwrite(b.data(), 1, m * w, o) != (size_t) m * w) die("write"); wrote += m * w; }
            const size_t pad = (al - wrote % al) % al; const std::vector<char> z(pad, 0); if (pad && fwrite(z.data(), 1, pad, o) != pad) die("write"); pos += wrote + pad;
        }
        if (fclose(o) || rename(tmp.c_str(), name.c_str())) die("write"); printf("%s: %.2f GB\n", name.c_str(), pos / 1e9); ggml_free(oc); gguf_free(out);
    }
    return 0;
}
