#include "models.h"
#include "../../ggml/src/ggml-xgroup.h"

void llama_model_muse_glimmer::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);
    ml.get_key(LLM_KV_LOGIT_SCALE,                 hparams.f_logit_scale);

    hparams.rope_freq_base_train_swa = hparams.rope_freq_base_train;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);

    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    load_swa_pattern(ml, 4);
    hparams.rope_pattern = hparams.is_swa_impl;

    // pipeline with a block drafter on the last stage: the layer inputs that it reads (LLAMA_PIPE_FEATS=il,il,..) travel behind the residual stream
    if (const char * e = getenv("LLAMA_PIPE_FEATS")) {
        while (*e && hparams.dsv41_n_feat < 8) {
            char * end = nullptr;
            const long il = strtol(e, &end, 10);
            if (end == e) { break; }
            hparams.dsv41_feat[hparams.dsv41_n_feat++] = (int32_t) il;
            e = *end == ',' ? end + 1 : end;
        }
        hparams.dsv41_n_pipe = hparams.n_embd*(1 + hparams.dsv41_n_feat);
    }

    switch (hparams.n_layer()) {
        case 52: type = LLM_TYPE_30B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_muse_glimmer::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    int64_t n_head_rows = n_vocab;   // tensor parallelism (a64fx/tools/tp-split.cpp): this node's rows of the output head
    if (gguf_kv.count("general.tp_head")) { const int64_t E = atoi(gguf_kv.at("general.tp_size").c_str()), r = atoi(gguf_kv.at("general.tp_rank").c_str()), S = (n_vocab / E + 63) / 64 * 64; n_head_rows = std::min<int64_t>(n_vocab, (r + 1) * S) - r * S; }
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_head_rows}, 0);
    output_draft = n_head_rows < n_vocab ? create_tensor(tn(LLM_TENSOR_OUTPUT, "draft"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED) : nullptr;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        // Pre/post-attention norms (Muse Glimmer's `weight + 1` applied at conversion time).
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);

        // Q/K/V/O projections.
        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        // QK-norm. Weights are synthesized at conversion time to absorb `qk_scale_factor`.
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);

        // Attention output gate: sigmoid(gate) * attn_out before o_proj (same as afmoe).
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head_k * n_head}, 0);

        // Pre/post-FFN norms (FFN_PRE_NORM is aliased to LLM_TENSOR_FFN_NORM).
        layer.ffn_norm      = create_tensor(tn(LLM_TENSOR_FFN_NORM,      "weight", i), {n_embd}, 0);
        layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM, "weight", i), {n_embd}, 0);

        // Dense FFN (unlike afmoe, no MoE branches).
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
    }
}

llama_model_muse_glimmer::graph::graph(const llm_graph_params & params)
    : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Different to f_norm_rms_eps for post-attn / post-FFN norms
    const float post_norm_eps = 1e-8f;

    ggml_tensor * cur;
    ggml_tensor * inpL;

    // pipeline stage (llama_set_pipe_stage): layers [l0, l1) only, the residual stream comes in as the state embedding / goes out as t_h_nextn.
    // A stage needs a layer of each attention kind (window, full), as both masks are set
    const int l0 = cparams.pipe_l0;
    const int l1 = cparams.pipe_l1 < 0 ? (int) n_layer : cparams.pipe_l1;
    if (l0 > 0 || l1 < n_layer) {
        bool swa = false, full = false;
        for (int il = l0; il < l1; ++il) { (hparams.is_swa(il) ? swa : full) = true; }
        GGML_ASSERT(l0 >= 0 && l0 < l1 && l1 <= n_layer && swa && full && "a pipeline stage holds layers of both attention kinds");
    }

    ggml_tensor * feat[8] = {};
    const int64_t n_pipe = hparams.n_embd_pipe();

    if (l0 == 0) {
        inpL = build_inp_embd(model.tok_embd);
        inpL = build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1);
        cb(inpL, "embd_norm", -1);
    } else {
        auto input = std::make_unique<llm_graph_input_embd_h>(n_embd, n_pipe);
        input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        input->embd   = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(input->tokens);
        ggml_set_input(input->embd);
        input->h = build_inp_embd_state(input.get(), n_pipe);
        ggml_build_forward_expand(gf, ubatch.token ? input->tokens : input->embd);   // set_input writes it though no layer reads it
        inpL = input->h;
        if (hparams.dsv41_n_feat > 0) {
            ggml_tensor * h = input->h;
            const auto part = [&](int64_t k) { return ggml_cont(ctx0, ggml_view_2d(ctx0, h, n_embd, n_tokens, h->nb[1], k*n_embd*h->nb[0])); };
            inpL = part(0);
            for (uint32_t k = 0; k < hparams.dsv41_n_feat; ++k) {
                const int32_t f = hparams.dsv41_feat[k];
                if (f < l0) {
                    feat[k] = part(1 + k);
                    if ((size_t) f < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[f]) {
                        res->t_layer_inp[f] = feat[k];
                        ggml_build_forward_expand(gf, feat[k]);
                    }
                }
            }
        }
        res->add_input(std::move(input));
    }

    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn = build_attn_inp_kv_iswa();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    // tensor parallelism: this node's file (a64fx/tools/tp-split.cpp) holds a share of the heads and of the FFN; attn_output and ffn_down give partial sums
    const auto tpk = model.gguf_kv.find("general.tp_size");
    const int  tp  = tpk == model.gguf_kv.end() ? 1 : atoi(tpk->second.c_str());
    GGML_ASSERT((tp == 1 || (tp == ggml_xg_size() && atoi(model.gguf_kv.at("general.tp_rank").c_str()) == ggml_xg_rank())) && "this file belongs to another node or group (GGML_XG_HOSTS, GGML_XG_RANK)");

    for (int il = l0; il < l1; ++il) {
        // expose per-layer residual for speculative drafts (see LLM_KV_TARGET_LAYERS).
        res->t_layer_inp[il] = inpL;
        for (uint32_t k = 0; k < hparams.dsv41_n_feat; ++k) {
            if (hparams.dsv41_feat[k] == il) { feat[k] = inpL; }
        }

        ggml_tensor * inpSA = inpL;

        // pre-attention norm (weight+1 folded at conversion time)
        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention: attention output gate around SDPA (afmoe.cpp:147-191)
        {
            ggml_tensor * attn_inp = cur;  // save input for gate computation

            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            // QK-norm. attn_q_norm weight was synthesized at conversion to broadcast
            // qk_scale_factor across head_dim; attn_k_norm is identity (ones).
            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);
            cb(Kcur, "Kcur_normed", il);

            Qcur = build_rope(Qcur, inp_pos, il);
            cb(Qcur, "Qcur_rope", il);

            Kcur = build_rope(Kcur, inp_pos, il);
            cb(Kcur, "Kcur_rope", il);

            // SDPA. wo is deferred; the gate goes between attn_out and o_proj.
            cur = build_attn(inp_attn,
                    NULL, NULL,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "attn_out", il);

            if (il == n_layer - 1 && inp_out_ids) {
                cur      = ggml_get_rows(ctx0, cur,      inp_out_ids);
                attn_inp = ggml_get_rows(ctx0, attn_inp, inp_out_ids);
                inpSA    = ggml_get_rows(ctx0, inpSA,    inp_out_ids);
            }

            // gate = wqkv_gate @ attn_inp (from pre-attn hidden state)
            ggml_tensor * gate = build_lora_mm(model.layers[il].wqkv_gate, attn_inp);
            cb(gate, "attn_gate_proj", il);

            gate = ggml_sigmoid(ctx0, gate);
            cb(gate, "attn_gate_sig", il);
            cur = ggml_mul(ctx0, cur, gate);
            cb(cur, "attn_gated", il);

            cur = build_lora_mm(model.layers[il].wo, cur);
            if (tp > 1) { cur = ggml_xg_sum(ctx0, cur); }
            cb(cur, "attn_o_proj", il);
        }

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].attn_post_norm);
        cb(cur, "attn_post_norm", il);

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // pre-FFN norm
        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        // SwiGLU dense FFN
        cur = build_ffn(cur,
                model.layers[il].ffn_up,   NULL,
                model.layers[il].ffn_gate, NULL,
                model.layers[il].ffn_down, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        if (tp > 1) { cur = ggml_xg_sum(ctx0, cur); }
        cb(cur, "ffn_out", il);

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].ffn_post_norm);
        cb(cur, "ffn_post_norm", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    if (l1 < n_layer) {   // every token's stream goes to the next stage as the unmasked nextn embedding
        for (uint32_t k = 0; k < hparams.dsv41_n_feat; ++k) {   // zeros for a layer that is still to come
            ggml_tensor * f = feat[k] ? feat[k] : ggml_scale(ctx0, inpL, 0.0f);
            cur = k == 0 ? f : ggml_concat(ctx0, cur, f, 0);
        }
        res->t_h_nextn = hparams.dsv41_n_feat > 0 ? ggml_concat(ctx0, inpL, cur, 0) : inpL;
        cb(res->t_h_nextn, "pipe_out", -1);
        ggml_build_forward_expand(gf, res->t_h_nextn);
        ggml_build_forward_expand(gf, inp_out_ids);
        return;
    }

    cur = inpL;

    // final norm
    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head, followed by output multiplier
    cur = build_lora_mm(model.output, cur);
    cur = ggml_scale(ctx0, cur, hparams.f_logit_scale);

    // Final logit tanh softcap (from gemma3.cpp).
    if (hparams.f_final_logit_softcapping) {
        cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
        cur = ggml_tanh(ctx0, cur);
        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
    }

    if (model.output->ne[1] < model.tok_embd->ne[1]) { cur = ggml_xg_gather(ctx0, cur, model.tok_embd->ne[1]); }   // every node gets all logits
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::unique_ptr<llm_graph_context> llama_model_muse_glimmer::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}
