// A DFlash-2 drafter from Hugging Face (model.safetensors, BF16, one file, with its config.json) to GGUF, without Python: the cluster has neither numpy nor torch.
//   st-dflash DIR TARGET.gguf OUT.gguf [type=q4_g64]        type: of the large matrices (q4_g64, q8_0, bf16)
// The tokenizer comes from the target. Taps: "block_readout" (TensorFold, NemoChonk) of layer i is what the attention of layer i + 1 reads: attn_input of i + 1.
#include "ggml.h"
#include "gguf.h"
#include "nlohmann/json.hpp"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>
using json = nlohmann::json;
static std::string name_of(const std::string & n0) {
    std::string n = n0.rfind("model.", 0) == 0 ? n0.substr(6) : n0;
    static const std::map<std::string, std::string> top = { { "fc.weight", "fc.weight" }, { "hidden_norm.weight", "enc.output_norm.weight" }, { "norm.weight", "output_norm.weight" },
        { "candidate_selector.predecessor_codebook", "selector_predecessor.weight" }, { "candidate_selector.successor_codebook", "selector_successor.weight" }, { "candidate_selector.hidden_projection.weight", "selector_hidden.weight" } };
    static const std::map<std::string, std::string> lay = { { "input_layernorm.weight", "attn_norm.weight" }, { "post_attention_layernorm.weight", "ffn_norm.weight" }, { "self_attn.q_proj.weight", "attn_q.weight" },
        { "self_attn.k_proj.weight", "attn_k.weight" }, { "self_attn.v_proj.weight", "attn_v.weight" }, { "self_attn.o_proj.weight", "attn_output.weight" }, { "self_attn.q_norm.weight", "attn_q_norm.weight" },
        { "self_attn.k_norm.weight", "attn_k_norm.weight" }, { "mlp.gate_proj.weight", "ffn_gate.weight" }, { "mlp.down_proj.weight", "ffn_down.weight" }, { "mlp.up_proj.weight", "ffn_up.weight" },
        { "attention_conv.base_kernel", "attn_conv_base" }, { "attention_conv.kernel_projection.weight", "attn_conv_proj.weight" }, { "mlp_conv.base_kernel", "ffn_conv_base" }, { "mlp_conv.kernel_projection.weight", "ffn_conv_proj.weight" } };
    auto t = top.find(n); if (t != top.end()) return t->second;
    if (n.rfind("layers.", 0) == 0) { const size_t d = n.find('.', 7); auto l = lay.find(n.substr(d + 1)); if (l != lay.end()) return "blk." + n.substr(7, d - 7) + "." + l->second; }
    return "";
}
int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s DIR TARGET.gguf OUT.gguf [q4_g64|q8_0|bf16]\n", argv[0]); return 1; }
    const std::string dir = argv[1], tn = argc > 4 ? argv[4] : "q4_g64"; const ggml_type big = tn == "q8_0" ? GGML_TYPE_Q8_0 : tn == "bf16" ? GGML_TYPE_BF16 : GGML_TYPE_Q4_G64;
    json c; { std::ifstream f(dir + "/config.json"); if (!f) { fprintf(stderr, "no config.json\n"); return 1; } f >> c; }
    const json & d = c.at("dflash_config"); const std::string tap = d.value("tap_mode", d.value("feature_tap_mode", "hc_mean"));
    if (tap != "block_readout" && tap != "hc_mean") { fprintf(stderr, "unknown tap %s\n", tap.c_str()); return 1; }
    { ggml_init_params p = { ggml_tensor_overhead(), nullptr, true }; ggml_free(ggml_init(p)); }
    gguf_init_params ip = { true, nullptr }; gguf_context * tg = gguf_init_from_file(argv[2], ip); if (!tg) { fprintf(stderr, "cannot read %s\n", argv[2]); return 1; }
    gguf_context * g = gguf_init_empty(); gguf_set_kv(g, tg);   // all of the target's, then only the tokenizer stays
    { std::vector<std::string> del; for (int64_t i = 0; i < gguf_get_n_kv(g); i++) { std::string k = gguf_get_key(g, i); if (k.rfind("tokenizer.", 0) != 0 || k.find("chat_template") != std::string::npos) del.push_back(k); } for (auto & k : del) gguf_remove_key(g, k.c_str()); }
    const std::string a = "dflash."; auto u = [&](const char * k, uint32_t v) { gguf_set_val_u32(g, (a + k).c_str(), v); }; const int nl = c.at("num_hidden_layers");
    gguf_set_val_str(g, "general.architecture", "dflash"); gguf_set_val_u32(g, "tokenizer.ggml.mask_token_id", d.at("mask_token_id"));
    u("block_count", nl); u("context_length", c.at("max_position_embeddings")); u("embedding_length", c.at("hidden_size")); u("feed_forward_length", c.at("intermediate_size")); u("block_size", d.at("block_size"));
    u("conv_kernel_size", d.at("conv_kernel_size")); u("conv_group_size", d.at("conv_group_size")); u("selector_rank", d.at("selector_rank")); u("selector_top_k", d.at("selector_top_k"));
    u("attention.head_count", c.at("num_attention_heads")); u("attention.head_count_kv", c.at("num_key_value_heads")); u("attention.key_length", c.at("head_dim")); u("attention.value_length", c.at("head_dim")); u("rope.dimension_count", c.at("head_dim"));
    gguf_set_val_f32(g, "dflash.rope.freq_base", c.at("rope_theta")); gguf_set_val_f32(g, "dflash.attention.layer_norm_rms_epsilon", c.at("rms_norm_eps")); gguf_set_val_bool(g, "dflash.attention.causal", c.value("is_causal", false));
    std::vector<int32_t> tl; for (int i : d.at("target_layer_ids")) tl.push_back(i + 1);
    gguf_set_arr_data(g, "dflash.target_layers", GGUF_TYPE_INT32, tl.data(), tl.size()); gguf_set_val_str(g, "dflash.target_feature_tap", tap == "block_readout" ? "attn_input" : "layer_input");
    std::vector<int8_t> swa, rope(nl, 1); bool full = false; if (c.contains("no_rope_layers")) for (int i : c["no_rope_layers"]) rope.at(i) = 0;
    if (c.value("use_sliding_window", false)) { for (auto & t : c.at("layer_types")) { swa.push_back(t == "sliding_attention"); full = full || t != "sliding_attention"; } u("attention.sliding_window", c.at("sliding_window")); gguf_set_arr_data(g, "dflash.attention.sliding_window_pattern", GGUF_TYPE_BOOL, swa.data(), swa.size()); }
    gguf_set_arr_data(g, "dflash.attention.rope_pattern", GGUF_TYPE_BOOL, rope.data(), rope.size()); gguf_set_val_bool(g, "dflash.full_context", full);

    FILE * in = fopen((dir + "/model.safetensors").c_str(), "rb"); uint64_t hl = 0; if (!in || fread(&hl, 8, 1, in) != 1) { fprintf(stderr, "cannot read model.safetensors\n"); return 1; }
    std::string hs(hl, 0); if (fread(&hs[0], 1, hl, in) != hl) return 1; json h = json::parse(hs); h.erase("__metadata__");
    ggml_init_params p = { (h.size() + 4) * ggml_tensor_overhead(), nullptr, true }; ggml_context * ctx = ggml_init(p);
    struct ent { ggml_tensor * t; uint64_t o0, o1; }; std::vector<ent> es; size_t bad = 0;
    for (auto & kv : h.items()) {
        const std::string n = name_of(kv.key()); const auto s = kv.value().at("shape").get<std::vector<int64_t>>(); if (n.empty() || kv.value().at("dtype") != "BF16") { fprintf(stderr, "unexpected tensor %s\n", kv.key().c_str()); bad++; continue; }
        std::vector<int64_t> ne(s.rbegin(), s.rend()); ggml_type ty = GGML_TYPE_F32;
        if (ne.size() == 2) ty = n.rfind("selector_", 0) == 0 && n != "selector_hidden.weight" ? GGML_TYPE_BF16 : n == "selector_hidden.weight" || n.find("conv_proj") != std::string::npos ? GGML_TYPE_Q8_0 : big;
        if (ne[0] % ggml_blck_size(ty)) ty = GGML_TYPE_F32;
        ggml_tensor * t = ggml_new_tensor(ctx, ty, (int) ne.size(), ne.data()); ggml_set_name(t, n.c_str()); gguf_add_tensor(g, t); es.push_back({ t, kv.value()["data_offsets"][0], kv.value()["data_offsets"][1] });
    }
    if (bad) return 1;
    std::vector<uint8_t> meta(gguf_get_meta_size(g)); gguf_get_meta_data(g, meta.data()); FILE * out = fopen(argv[3], "wb"); if (!out || fwrite(meta.data(), 1, meta.size(), out) != meta.size()) { fprintf(stderr, "cannot write %s\n", argv[3]); return 1; }
    std::map<std::string, size_t> by;
    for (auto & e : es) {
        const int64_t n = ggml_nelements(e.t), k = e.t->ne[0], rows = n / k; if (e.o1 - e.o0 != (uint64_t) n * 2) { fprintf(stderr, "size of %s\n", e.t->name); return 1; }
        std::vector<ggml_bf16_t> b(n); if (fseeko(in, (off_t) (8 + hl + e.o0), SEEK_SET) || fread(b.data(), 2, n, in) != (size_t) n) { fprintf(stderr, "read error in %s\n", e.t->name); return 1; }
        const size_t nb = ggml_nbytes(e.t); std::vector<uint8_t> o(nb);
        if (e.t->type == GGML_TYPE_BF16) memcpy(o.data(), b.data(), nb);
        else {
            std::vector<float> f(n); ggml_bf16_to_fp32_row(b.data(), f.data(), n);
            if (e.t->type == GGML_TYPE_F32) memcpy(o.data(), f.data(), nb);
            else { const int T = std::max(1u, std::min(48u, std::thread::hardware_concurrency())); std::vector<std::thread> w;
                ggml_quantize_init(e.t->type); for (int i = 0; i < T; i++) w.emplace_back([&, i] { const int64_t r0 = rows * i / T, r1 = rows * (i + 1) / T; if (r1 > r0) ggml_quantize_chunk(e.t->type, f.data(), o.data(), r0 * k, r1 - r0, k, nullptr); }); for (auto & x : w) x.join(); }
        }
        const size_t pad = GGML_PAD(nb, gguf_get_alignment(g)) - nb; o.resize(nb + pad); if (fwrite(o.data(), 1, o.size(), out) != o.size()) { fprintf(stderr, "write error\n"); return 1; }
        by[ggml_type_name(e.t->type)] += nb;
    }
    if (fclose(out)) return 1;
    printf("%zu tensors:", es.size()); for (auto & x : by) printf(" %s %.1f MB", x.first.c_str(), x.second / 1e6); printf("; taps %s of", tap.c_str()); for (int i : tl) printf(" %d", i); printf("; full context %d\n", full); return 0;
}
