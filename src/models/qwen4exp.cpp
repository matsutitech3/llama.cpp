#include "models.h"

#include "../../ggml/src/ggml-xgroup.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <cinttypes>
#include <cstring>
#include <deque>
#include <mutex>

// LLAMA_PLE_ASYNC=1: read a prefill ubatch's PLE rows in the background from set_input on, gather where the PLE layer uses them
// LLAMA_PLE_SPEC=1: speculative PLE read for the next token. At the end of a one-token decode, llama_context takes the argmax of
// its logits (the greedy pick) and calls this hook, which hashes that candidate's n-gram rows (the same emit_rows as set_input,
// with the decoded token and its predecessors as context) and starts their direct reads on the read-ahead thread while the host
// samples and builds the next step; the next gather finds them in flight or landed. A different sampled token reads as before.
#include <functional>
std::function<int(const llama_token *, int32_t, int32_t)> g_qwen4exp_ple_push;   // llama_prefetch_tokens
std::function<void(int32_t)> g_qwen4exp_ple_spec;   // set by set_input (decode), called from llama_context
static bool qwen4exp_ple_spec_on() {
    static const bool v = getenv("LLAMA_PLE_SPEC") && atoi(getenv("LLAMA_PLE_SPEC")) != 0;
    return v;
}

static bool qwen4exp_ple_async() {
    static const bool v = getenv("LLAMA_PLE_ASYNC") && atoi(getenv("LLAMA_PLE_ASYNC")) != 0;
    return v;
}

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

// tensor parallelism (LLAMA_TP=E, the nodes of GGML_XG_HOSTS): every node runs all layers on a share of the weights. Node r has key heads [r Hk / E, ..) of a delta-net layer with the value
// heads that use them (h % Hk), query heads [r H / E, ..) of an attention layer with the key / value heads they use, and hidden units [tp_unit(F, r), ..) of every expert and of the
// shared expert; ssm_out, attn_output and ffn_down then give partial sums, which ggml_xg_sum (prompts) or the one-node steps (decode) add up over the nodes. Hyper-connections, router, indexer
// and the output head are whole on every node, so all nodes hold the same streams, bit for bit. The loader reads only the share (llama_model_loader::cuts)
static int64_t tp_unit(int64_t h, int64_t E, int64_t k) { const int64_t u = h % 64 == 0 && h / 64 >= E ? 64 : h % 32 == 0 && h / 32 >= E ? 32 : 1, b = h / u; return (b / E * k + std::min<int64_t>(k, b % E)) * u; }
// the experts of a layer: where the units do not divide, the larger shares go round over the nodes 1 .. E - 1 from layer to layer, so that the nodes need about the same memory; node 0, which also holds
// the drafter, always has a small one (p125: 0.7 GB left on two nodes and 6.6 GB on the others with a fixed order)
static std::pair<int64_t, int64_t> tp_exps(int64_t F, int64_t E, int64_t r, int64_t il) {
    const int64_t u = F % 64 == 0 && F / 64 >= E ? 64 : F % 32 == 0 && F / 32 >= E ? 32 : 1, b = F / u, x = b % E; int64_t at = 0;
    const auto n = [&](int64_t k) { int64_t c = b / E; if (k > 0) for (int64_t j = 0; j < x; j++) c += 1 + (il * x + j) % (E - 1) == k; return c; };   // x <= E - 1: no node twice
    for (int64_t k = 0; k < r; k++) at += n(k);
    return { at * u, (at + n(r)) * u };
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_nextn_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = 2; // raw key | pooled key
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
            LLAMA_LOG_INFO("%s: PLE layer %u of %u\n", __func__, il, hparams.n_layer_all);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        const uint64_t ple_n_heads = (uint64_t)(hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        if (ple_n_heads == 0 || ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %" PRIu64 " is out of range", ple_n_heads));
        }
        hparams.ple_n_heads  = (uint32_t) ple_n_heads;
        hparams.ple_head_dim = hparams.n_embd_per_layer;

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }

        // each head owns its own rows; overlap means corrupt metadata (e.g. values rounded to bf16 by the converter)
        for (uint32_t a = 0; a < hparams.ple_n_heads; ++a) {
            for (uint32_t b = a + 1; b < hparams.ple_n_heads; ++b) {
                if (head_offsets[a] < head_offsets[b] + head_vocab_sizes[b] &&
                    head_offsets[b] < head_offsets[a] + head_vocab_sizes[a]) {
                    throw std::runtime_error(format(
                        "PLE heads %u and %u have overlapping row ranges [%" PRIu64 ", %" PRIu64 ") and [%" PRIu64 ", %" PRIu64 "); "
                        "the PLE metadata is corrupt (integers rounded through a float type during conversion?)",
                        a, b, head_offsets[a], head_offsets[a] + head_vocab_sizes[a],
                        head_offsets[b], head_offsets[b] + head_vocab_sizes[b]));
                }
            }
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    if (const char * e = getenv("LLAMA_TP"); e && atoi(e) > 1 && ml.get_weight("blk.0.hc_attn_norm.weight")) {   // (a file with the MTP head alone stays whole: node 0 drafts)
        const uint32_t E = (uint32_t) atoi(e), r = (uint32_t) ggml_xg_rank();
        if ((int) E != ggml_xg_size()) throw std::runtime_error(format("LLAMA_TP=%u, but GGML_XG_HOSTS has %d nodes", E, ggml_xg_size()));
        if (hparams.ssm_n_group % E || hparams.ssm_dt_rank % hparams.ssm_n_group || hparams.ssm_d_inner != hparams.ssm_dt_rank * hparams.ssm_d_state) throw std::runtime_error("LLAMA_TP: the delta-net heads do not divide");
        hparams.tp_n = E; hparams.tp_r = r;
        hparams.ssm_n_group /= E; hparams.ssm_dt_rank /= E; hparams.ssm_d_inner /= E;
        for (uint32_t il = 0; il < hparams.n_layer_all; il++) {
            uint32_t & H = hparams.n_head_arr[il], & K = hparams.n_head_kv_arr[il];
            if (H % E || (K % E && E % K)) throw std::runtime_error("LLAMA_TP: the attention heads do not divide");
            H /= E; K = K >= E ? K / E : 1;
            uint32_t & F = hparams.n_ff_exp_arr[il]; const auto x = tp_exps(F, E, r, il); F = (uint32_t) (x.second - x.first);
        }
        hparams.n_ff_shexp = (uint32_t) (tp_unit(hparams.n_ff_shexp, E, r + 1) - tp_unit(hparams.n_ff_shexp, E, r));
        gguf_kv["general.tp_size"] = std::to_string(E); gguf_kv["general.tp_rank"] = std::to_string(r);
        LLAMA_LOG_INFO("%s: tensor parallelism: node %u of %u, %u / %u delta-net heads, %u expert hidden units\n", __func__, r, E, hparams.ssm_n_group, hparams.ssm_dt_rank, hparams.n_ff_exp_arr[0]);
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }

    // pipeline with a block drafter on the last stage: the layer inputs that it reads (LLAMA_PIPE_FEATS=il,il,..) travel behind the residual stream
    if (const char * e = getenv("LLAMA_PIPE_FEATS")) {
        while (*e && hparams.dsv41_n_feat < 8) {
            char * end = nullptr;
            const long il = strtol(e, &end, 10);
            if (end == e) { break; }
            hparams.dsv41_feat[hparams.dsv41_n_feat++] = (int32_t) il;
            e = *end == ',' ? end + 1 : end;
        }
        hparams.dsv41_n_pipe = hparams.n_embd*(std::max(1u, hparams.dsv4_hc_mult) + hparams.dsv41_n_feat);
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    // stages of several nodes (PIPE_TP): a node holds its share of its stage's layers alone. LLAMA_TP_LAYERS=first:end
    int tl0 = 0, tl1 = n_layer;
    if (const char * e = getenv("LLAMA_TP_LAYERS"); e && hparams.tp_n > 1 && sscanf(e, "%d:%d", &tl0, &tl1) == 2) {
        if (tl1 < 0) { tl1 = n_layer; }
        if (tl0 < 0 || tl0 >= tl1 || tl1 > n_layer) { throw std::runtime_error("LLAMA_TP_LAYERS: no such layers"); }
    } else { tl0 = 0; tl1 = n_layer; }

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    if (tl1 < n_layer) {   // the last stage alone has logits
        create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED | TENSOR_SKIP);
    } else if (has_lm_head()) {
        int64_t n_out = n_vocab;
        if (hparams.tp_n > 1 && hparams.tp_r > 0 && n_vocab >= 64 * (int64_t) hparams.tp_n && ml.get_weight("output.weight")) {   // tensor parallelism: the logits of the rows [r S, ..), gathered by ggml_xg_gather. Node 0 keeps the whole head for its drafter and uses the first rows
            const int64_t S = (n_vocab / hparams.tp_n + 63) / 64 * 64, r0 = hparams.tp_r * S, r1 = std::min<int64_t>(n_vocab, r0 + S); GGML_ASSERT(r1 > r0);
            ml.cuts["output.weight"] = { { { "output.weight", { { r0, r1 } } } }, { { 0, n_embd } } }; n_out = r1 - r0;
        }
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_out }, TENSOR_NOT_REQUIRED);
        if (output && hparams.tp_n > 1 && hparams.tp_r == 0 && n_vocab >= 64 * (int64_t) hparams.tp_n) {   // the first rows of the whole head lie in one memory node: 1.8 ms for a quarter, 0.8 for all (p128)
            const int64_t S = (n_vocab / hparams.tp_n + 63) / 64 * 64;
            ml.cuts["output.share"] = { { { "output.weight", { { 0, S } } } }, { { 0, n_embd } } };
            output_share = create_tensor(tn(LLM_TENSOR_OUTPUT, "share"), { n_embd, S }, TENSOR_DUPLICATED);
        }
        if (output == NULL) {
            output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
        }
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY);
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }
    }

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp(il) ? hparams.n_ff_exp(il) : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        if (hparams.tp_n > 1 && (!(flags & TENSOR_SKIP) || il < n_layer)) {   // which rows and columns of the file are this node's
            using rg = std::vector<std::pair<int64_t, int64_t>>;
            const int64_t E = hparams.tp_n, r = hparams.tp_r, S = head_k_dim, hk = n_k_heads, Hk = hk * E, Hv = n_v_heads * E;
            const auto nm = [&](llm_tensor t, const char * suf = "weight") { return tn(t, suf, il).str(); };
            const auto at = [&](const char * k) { uint32_t v = 0; ml.get_key(std::string("qwen4exp.") + k, v); return (int64_t) v; };
            const auto one = [&](const std::string & n, rg rows, rg cols) { ml.cuts[n] = { { { n, std::move(rows) } }, std::move(cols) }; };
            // rows of [a | b] (n_a rows in a): from the merged tensor of the file or from the two
            const auto two = [&](llm_tensor t_m, llm_tensor t_a, llm_tensor t_b, int64_t n_a, int64_t n_in, const rg & rows) {
                llama_model_loader::cut c; c.cols = { { 0, n_in } };
                if (ml.get_weight(nm(t_m).c_str())) { c.parts = { { nm(t_m), rows } }; }
                else { rg a, b; for (const auto & x : rows) { if (x.first < n_a) { GGML_ASSERT(x.second <= n_a); a.push_back(x); } else b.push_back({ x.first - n_a, x.second - n_a }); } c.parts = { { nm(t_a), a }, { nm(t_b), b } }; }
                ml.cuts[nm(t_m)] = c;
            };
            const auto heads = [&](int64_t w, int64_t o) { rg v; for (int64_t j = 0; j < Hv / Hk; j++) v.push_back({ o + (j * Hk + r * hk) * w, o + (j * Hk + (r + 1) * hk) * w }); return v; };   // this node's value heads, w values each
            const auto cat = [](rg a, const rg & b) { a.insert(a.end(), b.begin(), b.end()); return a; };
            if (hparams.is_recr(il)) {
                const rg qk = { { r * hk * S, (r + 1) * hk * S }, { (Hk + r * hk) * S, (Hk + (r + 1) * hk) * S } }, qkv = cat(qk, heads(S, 2 * Hk * S));
                two(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, (2 * Hk + Hv) * S, n_embd, cat(qkv, heads(S, (2 * Hk + Hv) * S)));
                two(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, Hv, n_embd, cat(heads(1, 0), heads(1, Hv)));
                one(nm(LLM_TENSOR_SSM_CONV1D), qkv, { { 0, hparams.ssm_d_conv } });
                one(nm(LLM_TENSOR_SSM_DT, "bias"), { { 0, 1 } }, heads(1, 0));
                one(tn(LLM_TENSOR_SSM_A_NOSCAN, il).str(), { { 0, 1 } }, heads(1, 0));
                one(nm(LLM_TENSOR_SSM_OUT), { { 0, n_embd } }, heads(S, 0));
            } else {
                const int64_t D = n_embd_head_k, h = hparams.n_head(il), H = h * E, k = hparams.n_head_kv(il), K = at("attention.head_count_kv"), k0 = K >= E ? r * k : r * K / E;
                const rg q = { { r * h * 2 * D, (r + 1) * h * 2 * D } }, kv = { { k0 * D, (k0 + k) * D } };
                if (ml.get_weight(nm(LLM_TENSOR_ATTN_QKV).c_str())) { const int64_t o = H * 2 * D, o2 = o + K * D; one(nm(LLM_TENSOR_ATTN_QKV), cat(q, { { o + k0 * D, o + (k0 + k) * D }, { o2 + k0 * D, o2 + (k0 + k) * D } }), { { 0, n_embd } }); }
                else { one(nm(LLM_TENSOR_ATTN_Q), q, { { 0, n_embd } }); one(nm(LLM_TENSOR_ATTN_K), kv, { { 0, n_embd } }); one(nm(LLM_TENSOR_ATTN_V), kv, { { 0, n_embd } }); }
                one(nm(LLM_TENSOR_ATTN_OUT), { { 0, n_embd } }, { { r * h * D, (r + 1) * h * D } });
                if (ml.get_weight(nm(LLM_TENSOR_ATTN_Q, "bias").c_str())) { one(nm(LLM_TENSOR_ATTN_Q, "bias"), { { 0, 1 } }, q); one(nm(LLM_TENSOR_ATTN_K, "bias"), { { 0, 1 } }, kv); one(nm(LLM_TENSOR_ATTN_V, "bias"), { { 0, 1 } }, kv); }
            }
            const int64_t F = at("expert_feed_forward_length"), Fs = at("expert_shared_feed_forward_length"), u0 = tp_exps(F, E, r, il).first, u1 = tp_exps(F, E, r, il).second, s0 = tp_unit(Fs, E, r), s1 = tp_unit(Fs, E, r + 1);
            if (ml.get_weight(nm(LLM_TENSOR_FFN_GATE_UP_EXPS).c_str())) one(nm(LLM_TENSOR_FFN_GATE_UP_EXPS), { { u0, u1 }, { F + u0, F + u1 } }, { { 0, n_embd } });
            else for (llm_tensor t : { LLM_TENSOR_FFN_GATE_EXPS, LLM_TENSOR_FFN_UP_EXPS }) one(nm(t), { { u0, u1 } }, { { 0, n_embd } });
            one(nm(LLM_TENSOR_FFN_DOWN_EXPS), { { 0, n_embd } }, { { u0, u1 } });
            for (llm_tensor t : { LLM_TENSOR_FFN_GATE_SHEXP, LLM_TENSOR_FFN_UP_SHEXP }) one(nm(t), { { s0, s1 } }, { { 0, n_embd } });
            one(nm(LLM_TENSOR_FFN_DOWN_SHEXP), { { 0, n_embd } }, { { s0, s1 } });
        }

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                if (ml.cuts.count(tn(t_merged, "weight", il).str())) { return; }   // both parts are counted
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            ml.merges[tn(t_merged, "weight", il).str()] = { tn(t_a, "weight", il).str(), tn(t_b, "weight", il).str() };
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, 1, hc_dim }, flags | TENSOR_ALLOW_RESHAPE);
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            return;
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    // a looped transformer (Agnes 3.1: layers 16..19 run 3 times) written once by a64fx/tools/gguf-mix -loop: [first, period, times]; the later passes use the
    // first one's tensors. Each pass keeps its own cache and recurrent state
    int loop[3] = { 0, 0, 1 };
    if (const int64_t k = ml.metadata ? gguf_find_key(ml.metadata, "qwen4exp.loop") : -1; k >= 0) {
        GGML_ASSERT(gguf_get_arr_type(ml.metadata, k) == GGUF_TYPE_INT32 && gguf_get_arr_n(ml.metadata, k) == 3);
        memcpy(loop, gguf_get_arr_data(ml.metadata, k), sizeof(loop));
        GGML_ASSERT(loop[0] >= 0 && loop[1] > 0 && loop[2] > 0 && loop[0] + loop[1] * loop[2] <= n_layer);
        LLAMA_LOG_INFO("%s: layers %d..%d run %d times with one set of weights\n", __func__, loop[0], loop[0] + loop[1] - 1, loop[2]);
    }
    for (int il = 0; il < n_layer; ++il) {
        if (il >= loop[0] + loop[1] && il < loop[0] + loop[1] * loop[2]) {
            layers[il] = layers[loop[0] + (il - loop[0]) % loop[1]];
            continue;
        }
        load_block(il, il >= tl0 && il < tl1 ? trunk_flags : trunk_flags | TENSOR_SKIP);
    }

    // the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
    for (int il = n_layer; il < n_layer_all; ++il) {
        load_block(il, mtp_flags);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, mtp_flags);
        nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, mtp_flags);
        // one RMS over the whole hc*n_embd trunk residual, not per hc stream (as in the reference MTP)
        nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { hc_dim }, mtp_flags);
        nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, mtp_flags);
        nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, mtp_flags);
    }
}

llama_model::memory_layers llama_model_qwen4exp::get_memory_layers(const llama_memory_params & params, const llama_cparams &) const {
    memory_layers res = get_memory_layers_trunk();

    if (hparams.indexer_head_size > 0) {
        // QSA runs on the dense-attention layers only
        res.idx = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il); };
    }

    // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        res.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };
        res.recr = [](uint32_t)        { return false; };
        if (res.idx) {
            res.idx = [this](uint32_t il) { return il >= hparams.n_layer(); };
        }
    }

    // a null idx filter means the GGUF has no indexer tensors
    res.use_idx = true;

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// build_hc_mix returns the mixed [n_embd, T] stream and the [hc, T] scatter weights.
llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // decode (one token): the whole mix as one SDOT node (stage 2 of the decode engine; dsAE: ~25 us and 6 barriers per mix, 80 per
    // token). Built where the CPU backend supports it for these weights, with the raw inject of the fused combine.
    // prefill ubatches (nt > 1) too, LLAMA_HC_MIX_PP (default 1): the node's prefill path (GGML_SDOT_HC_MIX_PP in ggml-cpu/sdot)
    static const bool hc_pp = !(getenv("LLAMA_HC_MIX_PP") && atoi(getenv("LLAMA_HC_MIX_PP")) == 0);
    if ((nt == 1 || hc_pp) && cparams.hc_engine && cparams.fused_dsv4_hc_post_x && cparams.fused_dsv4_hc_pre && il >= 0 && w_down_inject &&
        x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && w_norm->type == GGML_TYPE_F32 && (!loras || loras->empty()) &&
        !get_weight_scale(w_down_inject) && !get_input_scale(w_down_inject) && !get_weight_scale(w_up) && !get_input_scale(w_up) &&
        w_down_inject->buffer && w_up->buffer) {
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * args[4] = { x, w_norm, w_down_inject, w_up };
        static const char * id = "ggml_internal_sdot_hc_mix";   // GGML_SDOT_HC_MIX_OP_ID in ggml-cpu/sdot/sdot.h
        // nt tokens: [n_embd x nt] mixed, then [hc x nt] raw inject (nt = 1: the old [n_embd + hc] layout)
        ggml_tensor * node = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd + hc, nt, 1, 1, args, 4, nullptr, GGML_N_TASKS_MAX, (void *) id);
        node->op_params[GGML_INTERNAL_OP_PARAMS]     = (int32_t) hc;
        node->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) n_lo;
        const float eps = hparams.f_norm_rms_eps;
        memcpy(&node->op_params[GGML_INTERNAL_OP_PARAMS + 2], &eps, sizeof(float));
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w_down_inject->buffer));
        if (dev && ggml_backend_dev_supports_op(dev, node)) {
            cb(node, "hc_mix_engine", il);
            ggml_tensor * mixed  = ggml_view_2d(ctx0, node, n_embd, nt, ggml_row_size(node->type, n_embd), 0);
            ggml_tensor * inject = ggml_view_2d(ctx0, node, hc, nt, ggml_row_size(node->type, hc), ggml_row_size(node->type, n_embd * nt));
            cb(mixed, "hc_mixed", il);
            return { mixed, inject };
        }
        static bool told = false;
        if (!told && getenv("LLAMA_MOE_ENGINE_DEBUG")) { told = true; LLAMA_LOG_INFO("%s: layer %d: hc mix engine not supported for these weights (%s, %s), using the graph\n", __func__, il, ggml_type_name(w_down_inject->type), ggml_type_name(w_up->type)); }
    }

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps);
    // "norm" keeps the first op of the layer on the layer's device, so only the residual crosses a device boundary
    cb(xn, "norm", il);
    xn = ggml_mul(ctx0, xn, w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    // the fused combine takes the inject logits unscaled and applies the 1/hc itself (build_hc_combine), so no separate SCALE
    // reads them; the lo rows get their own SCALE -> SILU, which the CPU backend runs inside the hc_gate matmul at decode
    const bool raw_inject = cparams.fused_dsv4_hc_post_x && il >= 0;
    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows; both use 1/hc
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        lo     = ggml_scale(ctx0, lo, 1.0f / (float) hc);
        inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        if (!raw_inject) inject = ggml_scale(ctx0, inject, 1.0f / (float) hc);
        cb(inject, "hc_inject", il);
    } else {
        lo = ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
        // LLAMA_HC_PP_NOISE=eps (KLD floor, prefill only): the graph path's mixed stream scaled by 1 + eps, a perturbation of the size
        // that separates the hc mix node from this path (~1e-7 relative, test-hcmix). The batched prefill path is otherwise
        // bit-deterministic (dsUV: GGML_SPLITK and GGML_SDOT_PK_KC both give KLD 0.000000), so it had no floor
        static const float hc_noise = getenv("LLAMA_HC_PP_NOISE") ? (float) atof(getenv("LLAMA_HC_PP_NOISE")) : 0.0f;
        if (hc_noise != 0.0f && nt > 1) mixed = ggml_scale(ctx0, mixed, 1.0f + hc_noise);
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (!w_down_inject && w_inject) {
        inject = build_lora_mm(w_inject, xn);
        if (!raw_inject) inject = ggml_scale(ctx0, inject, 1.0f / (float) hc);
        cb(inject, "hc_inject", il);
    }

    return { mixed, inject };
}

// LLAMA_CROP_LATE (default on): in a prefill ubatch (more than 4 tokens) run the last layer on every row and drop the non-output
// rows after it. q125 (d131k): cropped first, the last layer's one-row tail went through the one-token engines and cost 80-114 ms
// per ubatch (l_last-39; with LLAMA_FFN_HALF=0, 53 + 50 ms in hc_mix_engine-39 / ffn_out-39), vs ~10 ms for the layer's
// FFN half on all 1024 rows
// q126: d131k pp4096 408.3 -> 435.3 tok/s, greedy output identical; at d0 pp512 925.7 -> 894.6 (the cropped tail is cheap there), so
// only from LLAMA_CROP_LATE_MIN cached + new cells (default 16384). Set per graph in the constructor (graph building is serial)
static thread_local bool g_qwen4exp_crop_late = false;
static bool qwen4exp_crop_late_decide(int64_t n_tokens, int64_t n_kv) {
    static const bool on = !(getenv("LLAMA_CROP_LATE") && atoi(getenv("LLAMA_CROP_LATE")) == 0);
    static const int64_t mn = getenv("LLAMA_CROP_LATE_MIN") ? atoll(getenv("LLAMA_CROP_LATE_MIN")) : 16384;
    return on && n_tokens > 4 && n_kv >= mn;
}
static bool qwen4exp_crop_late(int64_t) { return g_qwen4exp_crop_late; }

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il,
        ggml_tensor * y,
        ggml_tensor * g) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    if (cparams.fused_dsv4_hc_post_x && il >= 0) {
        // one op: (block_out + sigmoid(g) * y) * 2*sigmoid(inject) + residual per stream (no separate sigmoid / scale / mul / add)
        // inject arrives unscaled (build_hc_mix, same condition): the op applies the 1/hc to the logits
        ggml_tensor * cur = ggml_dsv4_hc_post_x(ctx0, block_out, residual, inject, 2.0f, 1.0f / (float) hc, y, g);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST_X, cur, il});
        cb(cur, "hc_combine", il);
        return cur;
    }
    if (y) {
        block_out = ggml_add(ctx0, block_out, ggml_mul(ctx0, y, ggml_sigmoid(ctx0, g)));
        cb(block_out, "ffn_out", il);
    }

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, inject);
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

// LLAMA_MIXER_HALF=2: compares the mixer half node's block output (node - input streams) with the separate nodes' one, per layer
static double g_mxchk_worst[512]; static long g_mxchk_n[512]; static int g_mxchk_lines = 0;
static void qwen4exp_mixer_check(ggml_tensor * dst, int ith, int, void * ud) {
    if (ith != 0) return;
    const int il = (int) (intptr_t) ud;
    const float * a = (const float *) dst->src[0]->data, * b = (const float *) dst->src[1]->data, * r = (const float *) dst->src[2]->data;
    const int64_t n = ggml_nelements(dst->src[1]);
    double se = 0, sr = 0;
    for (int64_t i = 0; i < n; i++) { const double da = (double) a[i] - r[i], db = (double) b[i] - r[i]; se += (da - db) * (da - db); sr += db * db; }
    const double e = std::sqrt(se / (sr + 1e-30));
    static bool reg = false;
    if (!reg) { reg = true; atexit([] { fprintf(stderr, "mixer check: worst block-output rel_rms per layer:"); for (int l = 0; l < 512; l++) if (g_mxchk_n[l]) fprintf(stderr, " %d:%.1e", l, g_mxchk_worst[l]); fprintf(stderr, "\n"); }); }
    if (il >= 0 && il < 512) { g_mxchk_worst[il] = std::max(g_mxchk_worst[il], e); g_mxchk_n[il]++; }
    if (g_mxchk_lines < 64 && (e > 1e-4 || g_mxchk_lines < 8)) { g_mxchk_lines++; fprintf(stderr, "mixer check: layer %d call %ld: block output rel_rms %.2e\n", il, il >= 0 && il < 512 ? g_mxchk_n[il] : 0L, e); }
}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    auto * inp = build_inp_mem_hybrid();
    g_qwen4exp_crop_late = qwen4exp_crop_late_decide(n_tokens, (int64_t) inp->mctx->get_attn()->get_n_kv());

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    // pipeline stage (llama_set_pipe_stage): main layers [pl0, pl1) only
    const int pl0 = cparams.pipe_l0;
    const int pl1 = cparams.pipe_l1 < 0 ? n_layer : cparams.pipe_l1;
    const bool pipe_in  = pl0 > 0;       // the residual stream comes in as the state embedding
    const bool pipe_out = pl1 < n_layer; // and goes out as the unmasked nextn embedding, no head
    bool stage_ple = false, stage_attn = false, stage_recr = false;
    for (int il = pl0; il < pl1; ++il) {
        stage_ple  |= hparams.is_ple(il);
        stage_recr |= hparams.is_recr(il);
        stage_attn |= !hparams.is_recr(il);
    }
    GGML_ASSERT(pl0 >= 0 && pl0 < pl1 && pl1 <= n_layer && (pl0 == 0 || stage_attn) &&
            "a pipeline stage holds at least one attention layer (its mask and k-pool inputs are used there)");

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0 && stage_ple) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split (LLAMA_PLE_ASYNC=1, CPU only: leave the gather where
        // the PLE layer consumes it, after the layers before it, while its rows are read in the background)
        if (!qwen4exp_ple_async()) ggml_build_forward_expand(gf, ple_emb);
    }

    ggml_tensor * inpL = nullptr;
    ggml_tensor * hin  = nullptr;
    ggml_tensor * feat[8] = {};   // layer inputs on their way to the drafter
    if (!pipe_in) {
        inpL = build_inp_embd(model.tok_embd);
        cb(inpL, "model.input_embed", -1);
        ggml_build_forward_expand(gf, inpL);
    } else {
        // later stage: the hc-wide residual of the previous stage, one n_embd_pipe row per token
        GGML_ASSERT(hparams.n_embd_pipe() == (uint32_t) (n_embd*(hc + hparams.dsv41_n_feat)) && "qwen4exp pipeline stream width mismatch");
        auto inp_h = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_pipe());
        inp_h->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp_h->tokens);
        inp_h->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
        ggml_set_input(inp_h->embd);
        inp_h->h = build_inp_embd_state(inp_h.get(), hparams.n_embd_pipe());
        // set_input writes the tokens (or the input embeddings): keep that tensor allocated though no layer here reads it
        ggml_build_forward_expand(gf, ubatch.token ? inp_h->tokens : inp_h->embd);
        hin = inp_h->h;
        if (hparams.dsv41_n_feat > 0) {
            ggml_tensor * h = inp_h->h;
            hin = ggml_cont(ctx0, ggml_view_2d(ctx0, h, n_embd*hc, n_tokens, h->nb[1], 0));
            for (uint32_t k = 0; k < hparams.dsv41_n_feat; ++k) {
                const int32_t f = hparams.dsv41_feat[k];
                if (f < pl0) {
                    feat[k] = ggml_cont(ctx0, ggml_view_2d(ctx0, h, n_embd, n_tokens, h->nb[1], (hc + k)*n_embd*h->nb[0]));
                    if ((size_t) f < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[f]) {
                        res->t_layer_inp[f] = feat[k];
                        ggml_build_forward_expand(gf, feat[k]);
                    }
                }
            }
        }
        cb(hin, "pipe_in", -1);
        res->add_input(std::move(inp_h));
    }

    // the QSA layers share one set of k-pool inputs
    // the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it scores with plain ops
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the wide residual starts as hc identical copies of the embedding (a later pipeline stage: as the previous stage left it)
    ggml_tensor * res_hc = pipe_in ? ggml_reshape_3d(ctx0, hin, n_embd, hc, n_tokens) : ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    if (!stage_recr) {
        ggml_build_forward_expand(gf, inp->get_recr()->s_copy);   // no linear layer here, but the input is still set
    }
    // make sure hc_init is in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, res_hc);

    // pipeline-boundary precision test (PIPELINE-PLAN.md): LLAMA_PIPE_CUT="10,20,30" rounds the residual stream entering those
    // layers to LLAMA_PIPE_PREC (f16 or bf16) and back, as a stage boundary that ships it in that format would; off by default
    static const std::vector<int> pipe_cut = [] {
        std::vector<int> v; const char * e = getenv("LLAMA_PIPE_CUT");
        for (const char * p = e; p && *p; ) { v.push_back(atoi(p)); p = strchr(p, ','); if (p) { ++p; } }
        return v;
    }();
    static const ggml_type pipe_prec = [] {
        const char * e = getenv("LLAMA_PIPE_PREC");
        return e && !strcmp(e, "bf16") ? GGML_TYPE_BF16 : e && !strcmp(e, "f16") ? GGML_TYPE_F16 : GGML_TYPE_F32;
    }();
    // LLAMA_PIPE_PREC=copy: an f32 -> f32 copy at the cuts, no rounding: separates the cost of the rounding from that of the graph
    // change at the cut (fusions across the boundary broken), which a real stage boundary has too
    static const bool pipe_copy = getenv("LLAMA_PIPE_PREC") && !strcmp(getenv("LLAMA_PIPE_PREC"), "copy");

    for (int il = pl0; il < pl1; ++il) {
        if ((pipe_prec != GGML_TYPE_F32 || pipe_copy) && std::find(pipe_cut.begin(), pipe_cut.end(), il) != pipe_cut.end()) {
            res_hc = pipe_copy ? ggml_cont(ctx0, ggml_scale(ctx0, res_hc, 1.0f)) : ggml_cast(ctx0, ggml_cast(ctx0, res_hc, pipe_prec), GGML_TYPE_F32);
            cb(res_hc, "pipe_cut", il);
        }
        for (uint32_t k = 0; pipe_out && k < hparams.dsv41_n_feat; ++k) {
            if (hparams.dsv41_feat[k] == il) { feat[k] = hc_stream_mean(ctx0, res_hc); }
        }
        const bool tap_layer_inp = (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];

        if (tap_layer_inp && !cparams.embeddings_layer_inp_attn) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        // decode: the whole mixer half of a delta-net layer (hc mix, in_proj, conv, delta rule, gated norm, ssm_out, hc combine) as one
        // engine node (token engine, stage 3)
        // LLAMA_MIXER_HALF=2 (check): the node runs on copies of the states next to the separate nodes, and a check node compares the
        // two block outputs per layer (printed; per-layer worst at exit)
        static const int mh_mode = getenv("LLAMA_MIXER_HALF") ? atoi(getenv("LLAMA_MIXER_HALF")) : 1;
        ggml_tensor * mh_shadow = (mh_mode == 2 && hparams.is_recr(il)) ? build_mixer_half(inp->get_recr(), res_hc, inp_out_ids, il, true) : nullptr;
        ggml_tensor * res_in = res_hc;
        ggml_tensor * mh = (mh_mode != 2 && hparams.is_recr(il) && !(tap_layer_inp && cparams.embeddings_layer_inp_attn)) ? build_mixer_half(inp->get_recr(), res_hc, inp_out_ids, il) : nullptr;
        if (mh) {
            res_hc = mh;
            cb(res_hc, "mixer_half", il);
        } else {
            hc_mix attn_mix = build_hc_mix(res_hc,
                    model.layers[il].hc_attn_norm,
                    model.layers[il].hc_attn_down,
                    model.layers[il].hc_attn_up,
                    model.layers[il].hc_attn_inject,
                    model.layers[il].hc_attn_down_inject,
                    il);
            ggml_tensor * cur = attn_mix.cur;

            if (tap_layer_inp && cparams.embeddings_layer_inp_attn) {
                res->t_layer_inp[il] = cur;
                cb(res->t_layer_inp[il], "layer_inp", il);
            }

            ggml_build_forward_expand(gf, cur);

            if (hparams.is_recr(il)) {
                cur = build_layer_attn_linear(inp->get_recr(), cur, il);
            } else {
                cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
            }

            if (il == n_layer - 1 && crop_before_nextn(inp_out_ids) && !qwen4exp_crop_late(n_tokens)) {
                // everything below is per token, so drop the rows that produce no output
                cur = ggml_get_rows(ctx0, cur, inp_out_ids);
                attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

                res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
                res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
                res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
            }

            res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);
            if (mh_shadow) {
                ggml_tensor * a3[3] = { mh_shadow, res_hc, res_in };
                ggml_tensor * chk = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, 1, 1, 1, a3, 3, qwen4exp_mixer_check, 1, (void *) (intptr_t) il);
                ggml_build_forward_expand(gf, chk);
            }
        }

        // decode: the whole FFN half (hc mix, MoE with the shared expert, hc combine) as one engine node (token engine, stage 3)
        if (ggml_tensor * fh = build_ffn_half(res_hc, il)) {
            res_hc = build_cvec(fh, il);
            cb(res_hc, "l_last", il);
            continue;
        }

        hc_mix ffn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                il);
        ggml_tensor * cur = ffn_mix.cur;

        ggml_tensor * shexp_y = nullptr, * shexp_g = nullptr;
        cur = build_layer_ffn(cur, il, &shexp_y, &shexp_g);
        cb(cur, shexp_y ? "ffn_moe_out" : "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il, shexp_y, shexp_g);

        res_hc = build_cvec(res_hc, il);
        cb(res_hc, "l_last", il);
    }

    if (pipe_out) {
        // stage boundary: every token's residual goes to the next stage (unmasked nextn extraction), nothing else here
        res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
        for (uint32_t k = 0; k < hparams.dsv41_n_feat; ++k) {   // zeros for a layer that is still to come
            if (!feat[k]) { feat[k] = ggml_scale(ctx0, hc_stream_mean(ctx0, res_hc), 0.0f); }
            res->t_h_nextn = ggml_concat(ctx0, res->t_h_nextn, ggml_reshape_2d(ctx0, feat[k], n_embd, n_tokens), 0);
        }
        cb(res->t_h_nextn, "pipe_out", -1);
        ggml_build_forward_expand(gf, res->t_h_nextn);
        ggml_build_forward_expand(gf, inp_out_ids);
        ggml_build_forward_expand(gf, inp_pos);
        return;
    }

    if (qwen4exp_crop_late(n_tokens) && crop_before_nextn(inp_out_ids)) {
        // prefill ubatch: the last layer ran on all rows (its one-row tail went through the one-token engines at ~50-100 ms,
        // q125); drop the rows that produce no output here
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }
    // the MTP head reads the hc-wide residual, before the final mixer
    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    if (crop_after_nextn(inp_out_ids)) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (const int64_t n_voc = model.tok_embd->ne[1]; hparams.tp_n > 1 && model.output != nullptr && (hparams.tp_r > 0 ? model.output->ne[1] < n_voc : model.output_share != nullptr) && n_voc >= 64 * (int64_t) hparams.tp_n) {   // a share of the rows on every node
        ggml_tensor * W = hparams.tp_r == 0 ? model.output_share : model.output;
        cur = ggml_xg_gather(ctx0, build_lora_mm(W, cur), n_voc);
    } else {
        cur = build_lora_mm(model.output, cur);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_nextn() == (uint32_t) (n_embd*hc) && "qwen4exp MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && layer.nextn.hc_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_nextn());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_nextn());

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        tok_embd = ggml_get_rows(ctx0, model.tok_embd, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_hyb->get_idx() && hparams.indexer_kpool > 0) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * h_norm = build_norm(h, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    h_norm = ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    // one matmul over all hc*n_tokens rows: a 3D input runs as n_tokens matmuls of hc columns each
    ggml_tensor * eh_in  = ggml_concat(ctx0, e_norm, h_norm, 0); // [2*n_embd, hc, n_tokens]
    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_reshape_2d(ctx0, eh_in, 2*n_embd, hc*n_tokens));
    res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, n_tokens);
    cb(res_hc, "mtp_eh_proj", il);

    hc_mix attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
    ggml_tensor * cur    = attn_mix.cur;
    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

    // the MTP block's FFN half as one engine node, as in the trunk (LLAMA_FFN_HALF=0: separate nodes)
    if (ggml_tensor * fh = build_ffn_half(res_hc, il)) {
        res_hc = fh;
    } else {
        hc_mix ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
        cur    = ffn_mix.cur;
        ggml_tensor * shexp_y = nullptr, * shexp_g = nullptr;
        cur    = build_layer_ffn(cur, il, &shexp_y, &shexp_g);
        res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il, shexp_y, shexp_g);
    }

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, il);
    cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // LLAMA_MTP_VOCAB=n (test): the draft head over the first n vocab rows only (the low ids, the frequent BPE merges), the other
    // logits -inf. dsUO: the q4_0 head (248320 x 2048, 286 MB) is 0.39 ms of a ~1.4 ms draft token, at memory bandwidth. A draft
    // that cannot propose a rare token only costs acceptance there; the target still verifies every token
    static const int64_t mtp_vocab = getenv("LLAMA_MTP_VOCAB") ? atoll(getenv("LLAMA_MTP_VOCAB")) & ~(int64_t) 15 : 0;
    ggml_tensor * W = model.output;
    if (mtp_vocab > 0 && mtp_vocab < W->ne[1] && W->buffer && W->data && (!loras || loras->empty())) {
        ggml_tensor * Wv = ggml_view_2d(ctx0, W, W->ne[0], mtp_vocab, W->nb[1], 0);
        Wv->buffer = W->buffer; Wv->extra = W->extra;   // a view of a weight: buffer and extra-buffer traits of its source
        ggml_tensor * lv = ggml_mul_mat(ctx0, Wv, cur);
        ggml_tensor * rest = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, W->ne[1] - mtp_vocab, lv->ne[1]), -INFINITY);
        cur = ggml_concat(ctx0, lv, rest, 0);
    } else {
        cur = build_lora_mm(model.output, cur);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                    int64_t   n_seq_tokens,
                    int64_t   n_seqs,
                        int   il) {
    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

// QSA k-pool inputs, shared by the QSA layers: blocks of compress_ratio cells in sequence order, see llama_memory_hybrid_idx
class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool) : mctx(mctx), kpool(kpool) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        if (mctx == nullptr) {
            set_input_no_mem(ubatch);
            return;
        }
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        mctx->set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                              ubatch, new_pool_pos);
    }

    // the cells are the ubatch tokens, the blocks are kpool consecutive tokens of one sequence
    void set_input_no_mem(const llama_ubatch * ubatch) {
        const int64_t n_tokens = ubatch->n_tokens;
        const int64_t n_pool   = pool_mask->ne[0];

        GGML_ASSERT(n_kv >= n_tokens && pool_mask->ne[1] == n_tokens);

        std::vector<int32_t> pidx(kpool*n_pool, n_kv);
        std::vector<int32_t> tidx((kpool - 1)*n_tokens, n_kv);
        std::vector<int32_t> ppos(4*n_pool, 0);

        std::vector<llama_seq_id> pool_seq;
        std::vector<int32_t>      pool_last; // a block is visible from its last member on

        std::map<llama_seq_id, std::vector<int32_t>> open;
        for (int32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            auto & members = open[s];
            members.push_back(i);

            if ((int64_t) members.size() < kpool) {
                std::copy(members.begin(), members.end(), tidx.begin() + i*(kpool - 1));
                continue;
            }

            const int64_t b = pool_seq.size();
            GGML_ASSERT(b < n_pool);
            std::copy(members.begin(), members.end(), pidx.begin() + b*kpool);
            for (int64_t k = 0; k < 4; ++k) {
                ppos[k*n_pool + b] = ubatch->pos[k*n_tokens + members[0]];
            }
            pool_seq.push_back(s);
            pool_last.push_back(i);
            members.clear();
        }

        std::vector<ggml_fp16_t> mask(n_pool*n_tokens, ggml_fp32_to_fp16(-INFINITY));
        for (int64_t i = 0; i < n_tokens; ++i) {
            for (size_t b = 0; b < pool_seq.size(); ++b) {
                if (pool_seq[b] == ubatch->seq_id[i][0] && pool_last[b] <= i) {
                    mask[i*n_pool + b] = ggml_fp32_to_fp16(0.0f);
                }
            }
        }

        ggml_backend_tensor_set(pool_mask,    mask.data(), 0, ggml_nbytes(pool_mask));
        ggml_backend_tensor_set(pool_idxs,    pidx.data(), 0, ggml_nbytes(pool_idxs));
        ggml_backend_tensor_set(tail_idxs,    tidx.data(), 0, ggml_nbytes(tail_idxs));
        ggml_backend_tensor_set(new_pool_pos, ppos.data(), 0, ggml_nbytes(new_pool_pos));
    }

    bool can_reuse(const llm_graph_params & params) override {
        // without memory, the shapes depend only on n_tokens
        if (mctx == nullptr) {
            return params.mctx == nullptr && pool_mask->ne[1] == params.ubatch.n_tokens;
        }

        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        bool res = true;

        res &= k_idxs->ne[0]     == params.ubatch.n_tokens;
        res &= pool_cells->ne[0] == mctx->get_n_kpool();
        res &= pool_mask->ne[1]  == params.ubatch.n_tokens;
        res &= tail_idxs->ne[1]  == params.ubatch.n_tokens;
        // the scatter mask shape follows n_kv
        res &= n_kv              == idx->get_n_kv();
        res &= n_new             == mctx->get_n_kpool_new();
        res &= n_group           == sel_group(params.cparams, params.ubatch);

        return res;
    }

    // length of the cell lists in whole flash attention tiles: n_group times one token's selection, which bounds the
    // union of the group's picked blocks plus each token's own tail. a list then takes the same bytes at every group
    // size, so the prompt-size reserve graph covers them all
    static uint32_t n_sel_rows(uint32_t n_sel, uint32_t n_group) {
        return n_group*GGML_PAD(n_sel, 256);
    }

    // tokens per cell list, 0 for the n_kv-wide mask: flash attention reads only the listed rows, so the other
    // sequences of a unified cache cost nothing
    // with few tokens per sequence (decode, drafts) each token has its own list, a prompt shares one list per 8 tokens,
    // the query tile of the flash attention kernels
    // every graph takes the lists, at any cache size: a graph of another shape replaces the reserved allocation, and
    // the growing graphs of a prompt then re-plan it at every ubatch
    static uint32_t sel_group(const llama_cparams & cparams, const llama_ubatch & ubatch) {
        if (!cparams.flash_attn || !cparams.fused_kv_rows || !cparams.fused_top_k_mask) {
            return 0;
        }
        return ubatch.n_tokens <= 8*ubatch.n_seqs_unq && ubatch.n_tokens <= 64 ? 1 : 8;
    }

    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]         cell caching each block's pooled key
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool]  member cells per block, n_kv sentinel for the padded blocks
    ggml_tensor * pool_mask     = nullptr; // F16 [n_pool, n_tokens]
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]   members of the blocks to re-pool this ubatch
    ggml_tensor * new_pool_flat = nullptr; // I32 [kpool*n_new]    view of new_pool_idxs, shared by the QSA layers
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]          cell to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    uint32_t n_new = 0; // padded to a stable bound, never below 1
    uint32_t n_sel = 0;
    uint32_t n_kv  = 0;
    uint32_t n_group = 0; // see sel_group
};

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = mctx_hyb->get_n_kpool();

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool);

    inp->k_idxs     = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    inp->pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
    inp->pool_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    inp->pool_mask  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
    inp->tail_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    ggml_set_input(inp->pool_cells);
    ggml_set_input(inp->pool_idxs);
    ggml_set_input(inp->pool_mask);
    ggml_set_input(inp->tail_idxs);

    // set_input fills them all, so keep them allocated even when no op reads them
    ggml_build_forward_expand(gf, inp->pool_cells);
    ggml_build_forward_expand(gf, inp->pool_idxs);
    ggml_build_forward_expand(gf, inp->pool_mask);
    ggml_build_forward_expand(gf, inp->tail_idxs);

    inp->n_kv  = mctx_idx->get_n_kv();
    inp->n_new = mctx_hyb->get_n_kpool_new();
    // the top blocks plus the tail
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;
    inp->n_group = llm_graph_input_kpool::sel_group(cparams, ubatch);

    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    // one view for all layers: each view of a host input is a separate upload
    inp->new_pool_flat = ggml_reshape_1d(ctx0, inp->new_pool_idxs, kpool*inp->n_new);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    ggml_set_input(inp->new_pool_rep);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// same inputs without memory: one block per kpool tokens, new_pool_pos holds the position of each block
llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool_no_mem() {
    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = std::max<uint32_t>(n_tokens / kpool, 1);

    auto inp = std::make_unique<llm_graph_input_kpool>(nullptr, kpool);

    inp->pool_idxs    = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    inp->pool_mask    = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
    inp->tail_idxs    = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*n_pool);
    for (ggml_tensor * t : { inp->pool_idxs, inp->pool_mask, inp->tail_idxs, inp->new_pool_pos }) {
        ggml_set_input(t);
        ggml_build_forward_expand(gf, t);
    }

    // padded as build_attn_inp_no_cache() does, the padded cells are never selected
    inp->n_kv  = GGML_PAD(n_tokens, 256);
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// the cells that ggml_top_k_mask keeps, as one list per group of n_group rows for ggml_flash_attn_ext_rows
// internal op "ggml_internal_top_k_rows", see ggml_compute_forward_top_k_rows in ggml-cpu/ops.cpp
//
// top_k, score, blocks, extra: as in ggml_top_k_mask
// type I32: [n_res, ceil(ne1/n_group), ne2, ne3] the cells of the picks that are live in any row of the group, in pick
//           order, then the extra cells of each row of the group, then padding. dead picks, cells out of [0, n_kv)
//           and the padding are -1
// F16, F32: [n_res, ceil(ne1/n_group)*n_group, ne2, ne3] the mask of each row over its group's list: 0 where the entry
//           is a cell of a live pick of the row or one of its own extra cells, else -inf. the rows past ne1 that
//           complete the last group are -inf
// a cell that is listed twice is attended twice, the picks and the extra cells of a row must not overlap
static ggml_tensor * qsa_top_k_rows(
        ggml_context * ctx,
         ggml_tensor * top_k,
         ggml_tensor * score,
         ggml_tensor * blocks,
         ggml_tensor * extra,
             int64_t   n_kv,
             int64_t   n_res,
             int64_t   n_group,
           ggml_type   type) {
    GGML_ASSERT(type == GGML_TYPE_I32 || type == GGML_TYPE_F16 || type == GGML_TYPE_F32);
    GGML_ASSERT(top_k->type == GGML_TYPE_I32 && score->type == GGML_TYPE_F32);
    GGML_ASSERT(blocks->type == GGML_TYPE_I32 && extra->type == GGML_TYPE_I32);
    GGML_ASSERT(score->ne[1] == top_k->ne[1] && score->ne[2] == top_k->ne[2] && score->ne[3] == top_k->ne[3]);
    GGML_ASSERT(extra->ne[1] == top_k->ne[1] && extra->ne[2] == top_k->ne[2] && extra->ne[3] == top_k->ne[3]);
    GGML_ASSERT(blocks->ne[1] == score->ne[0] && blocks->ne[2] == 1 && blocks->ne[3] == 1);
    GGML_ASSERT(n_kv > 0 && n_kv <= INT32_MAX);
    // a group marks its rows in the bits of one 32-bit word per pick
    GGML_ASSERT(n_group >= 1 && n_group <= 32);
    GGML_ASSERT(n_res >= std::min(blocks->ne[1], n_group*top_k->ne[0])*blocks->ne[0] + n_group*extra->ne[0]);

    const int64_t n_grp1 = (top_k->ne[1] + n_group - 1)/n_group;
    const int64_t ne1    = type == GGML_TYPE_I32 ? n_grp1 : n_grp1*n_group;

    ggml_tensor * args[] = { top_k, score, blocks, extra };
    ggml_tensor * res = ggml_custom_4d(ctx, type, n_res, ne1, top_k->ne[2], top_k->ne[3], args, 4,
            nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_rows"));
    const int32_t params[2] = { (int32_t) n_kv, (int32_t) n_group };
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));

    return res;
}

// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail, like the glm5-next k-pool indexer
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
// returns the selection mask over the n_kv cells, or with row lists (inp_kpool->n_group > 0) the mask of each row
// over its group's list, and sets *sel_rows to the lists
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        ggml_tensor **                          sel_rows,
        int                                     il) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_cells->ne[0];
    const int64_t n_new   = inp_kpool->n_new;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // LLAMA_IDX_QFIRST=1: the q projection is scheduled before the k projection (dsXF: the first matvec after the hc mix engine
    // takes ~40 us, the indexer k_proj; does the cost follow the position?)
    static const bool qfirst = getenv("LLAMA_IDX_QFIRST") && atoi(getenv("LLAMA_IDX_QFIRST")) != 0;
    ggml_tensor * q_early = nullptr;
    if (qfirst) {
        q_early = build_lora_mm(model.layers[il].index_q_proj, cur);
        ggml_build_forward_expand(gf, q_early);
    }

    // cache rows store raw key | pooled key: pooling precedes norm and rotation, so the raw key gets neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * pzero  = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_tokens), 0.0f);
    ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2*idx_dim, 1, n_tokens);
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il));

    // the raw keys and the persistent pooled slots, see llama_memory_hybrid_idx::mem_idx_stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    // pool only the blocks this ubatch completes or regroups
    ggml_tensor * rows = kpool_cache.gather_key_gate(inp_kpool->new_pool_flat);
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_new);

    // mean over the members; kpool is small, so summing slices beats a transpose plus sum_rows
    ggml_tensor * pooled_new = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_new, rows->nb[2], i*rows->nb[1]);
        pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
    }
    pooled_new = ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool);
    pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, n_new);
    pooled_new = build_rope(pooled_new, inp_kpool->new_pool_pos, il);
    pooled_new = ggml_reshape_2d(ctx0, pooled_new, idx_dim, n_new);
    cb(pooled_new, "indexer_pool_k_new", il);

    // scatter the fresh pooled keys into their rep rows, then gather all n_pool of them by cell:
    // the older pools come from the rows earlier ubatches wrote
    ggml_build_forward_expand(gf, kpool_cache.scatter_pooled(pooled_new, inp_kpool->new_pool_rep));
    // LI-IND (LLAMA_LI_IND_MAX, default 8 tokens): a short ubatch (decode, MTP drafts) reads the pooled keys in place through
    // pool_cells. dsZz4: the gathered copy of all n_pool keys (f16 -> f32) was 0.17 ms per QSA layer per decode token at d131k,
    // 1.7 ms of 15; it grows with the context. A prompt keeps the gather (shared by its many tokens)
    static const int64_t ind_max = getenv("LLAMA_LI_IND_MAX") ? atoll(getenv("LLAMA_LI_IND_MAX")) : 8;
    // only where the CPU has the cache: other backends do not know the op's list of rows, they take the first n_pool cache rows for the keys (L40S, p092: nll 1.43 instead of 0.8 for its own answers)
    const bool li_ind = n_tokens <= ind_max && model.devices.empty();
    ggml_tensor * pooled = nullptr;
    if (!li_ind) {
        pooled = kpool_cache.gather_pooled(inp_kpool->pool_cells);
        pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
        cb(pooled, "indexer_k", il);
    }

    return build_qsa_mask(inp_kpool, pooled, cur, inp_pos, sel_rows, il, q_early, li_ind ? kpool_cache.pooled_rows() : nullptr);
}

// same as build_qsa_sel, without memory: the ubatch holds the whole sequence
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel_no_mem(
        llm_graph_input_kpool * inp_kpool,
        ggml_tensor *           cur,
        ggml_tensor *           inp_pos,
        int                     il) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_mask->ne[0];

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // zero rows up to the n_kv sentinel of the padded blocks
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    k_raw = ggml_pad(ctx0, k_raw, 0, inp_kpool->n_kv + 1 - n_tokens, 0, 0);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * rows = ggml_get_rows(ctx0, k_raw, ggml_reshape_1d(ctx0, inp_kpool->pool_idxs, kpool*n_pool));
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_pool);

    ggml_tensor * pooled = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_pool, rows->nb[2], i*rows->nb[1]);
        pooled = pooled ? ggml_add(ctx0, pooled, slice) : ggml_cont(ctx0, slice);
    }
    pooled = ggml_scale(ctx0, pooled, 1.0f/(float) kpool);
    pooled = build_norm(pooled, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    pooled = build_rope(pooled, inp_kpool->new_pool_pos, il);
    cb(pooled, "indexer_k", il);

    // n_group is 0 without memory, so there are no row lists
    return build_qsa_mask(inp_kpool, pooled, cur, inp_pos, nullptr, il);
}

// score the pooled keys [idx_dim, 1, n_pool], keep the top blocks and the tail
// pooled_rows (pooled is null then): the cache rows that hold them, read in place through pool_cells
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_mask(
        llm_graph_input_kpool * inp_kpool,
        ggml_tensor *           pooled,
        ggml_tensor *           cur,
        ggml_tensor *           inp_pos,
        ggml_tensor **          sel_rows,
        int                     il,
        ggml_tensor *           q_early,
        ggml_tensor *           pooled_rows) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = pooled ? pooled->ne[2] : inp_kpool->pool_cells->ne[0];

    ggml_tensor * q = q_early ? q_early : build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = build_rope(q, inp_pos, il);
    cb(q, "indexer_q", il);

    // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
    // which is the lightning indexer with every head weight set to that scale
    ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens), 1.0f/sqrtf((float) idx_dim));
    ggml_tensor * score = pooled_rows
            ? ggml_lightning_indexer_ind(ctx0, q, pooled_rows, inp_kpool->pool_cells, weights, inp_kpool->pool_mask)
            : ggml_lightning_indexer(ctx0, q, pooled, weights, inp_kpool->pool_mask); // [n_pool, n_tokens]
    cb(score, "indexer_score", il);

    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens], unordered
    cb(top_k, "indexer_top_k", il);

    // flash attention requires an f16 mask
    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // keep the cells of the live picked pools and the tail, -inf elsewhere
    // all retained cells are in the token's sequence, so the kq_mask is not needed
    if (inp_kpool->n_group > 0) {
        GGML_ASSERT(sel_rows != nullptr);
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        const int64_t n_group = inp_kpool->n_group;
        const int64_t n_res   = llm_graph_input_kpool::n_sel_rows(inp_kpool->n_sel, n_group);

        *sel_rows = qsa_top_k_rows(ctx0, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs,
                inp_kpool->n_kv, n_res, n_group, GGML_TYPE_I32); // [n_res, n_groups]
        cb(*sel_rows, "indexer_sel_rows", il);

        ggml_tensor * sel = qsa_top_k_rows(ctx0, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs,
                inp_kpool->n_kv, n_res, n_group, type_mask); // [n_res, n_groups*n_group]
        cb(sel, "indexer_sel", il);

        // probed with the row-list attention: a backend without the op keeps the mask path
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, *sel_rows, il});
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, sel,       il});

        return sel;
    }

    if (cparams.fused_top_k_mask) {
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, type_mask, inp_kpool->n_kv), 0.0f);
        ggml_tensor * sel  = ggml_top_k_mask(ctx0, keep, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs); // [n_kv, n_tokens]
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
        cb(sel, "indexer_sel", il);

        return sel;
    }

    // the top blocks, then the incomplete tail with n_kv for missing cells
    ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
            ggml_reshape_1d(ctx0, top_k, n_top_pool*n_tokens)); // [kpool, n_top_pool*n_tokens]
    sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, n_tokens);
    sel_idx = ggml_concat(ctx0, sel_idx, inp_kpool->tail_idxs, 0);
    const int64_t n_sel = sel_idx->ne[0];
    GGML_ASSERT(n_sel == inp_kpool->n_sel);

    ggml_build_forward_expand(gf, sel_idx);

    // TODO: figure out to reduce the large copmute buffer that this creates

    // scatter zeros for the selected cells into an all -inf row, each dead slot into its own dump row n_kv + slot
    // seeding from sel_idx ties the scatter storage lifetime to this layer
    const int64_t n_kv = inp_kpool->n_kv;

    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx0, type_mask, n_kv + n_sel, 1, 1, 1);
    mask_all = ggml_fill(ctx0, mask_all, -INFINITY);
    mask_all = ggml_repeat_4d(ctx0, mask_all, n_kv + n_sel, n_tokens, 1, 1);
    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, n_tokens);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, type_mask, n_sel, 1, 1, 1);
    zeros = ggml_fill(ctx0, zeros, 0.0f);
    zeros = ggml_repeat_4d(ctx0, zeros, n_sel, n_tokens, 1, 1);
    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_tokens);

    // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and
    // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write
    // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)
    // a picked pool is live when visible: a visible score is a rectified sum >= 0, an invisible one is -inf
    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k); // [1, n_top_pool, n_tokens]
    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool*n_top_pool, n_tokens);
    // a tail cell is live unless it is the n_kv sentinel
    ggml_tensor * live_tail = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32);
    live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, n_tokens]

    // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source
    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);

    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));

    sel = ggml_view_2d(ctx0, sel, n_kv, n_tokens, sel->nb[2], 0);
    sel = ggml_cont(ctx0, sel);
    cb(sel, "indexer_sel", il);

    return sel;
}

// Dense GQA self-attention over the cells that the QSA mask keeps.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             sel,
        ggml_tensor *             sel_rows,
        int64_t                   n_sel,
        float                     kq_scale,
        int                       il) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_sel, so the selection is unaffected.
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    // finish the selection on the device before cpy_k/cpy_v so store + host gather stay in one CPU split
    if (sel_rows) {
        ggml_build_forward_expand(gf, sel_rows);
        ggml_build_forward_expand(gf, sel);
    }

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    ggml_tensor * cur = nullptr;
    if (sel_rows) {
        // one slice per group of tokens over the group's list of cells, K/V are shared by the slices
        const int64_t n_group  = sel->ne[1]/sel_rows->ne[1];
        const int64_t n_tokens = q->ne[2];
        GGML_ASSERT(k->ne[3] == 1 && sel->ne[1] == n_group*sel_rows->ne[1]);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], n_group, 1, sel_rows->ne[1]);
        cb(sel, "kq_mask_qsa", il);

        // pad the queries to whole groups, the padding rows see no cells and are dropped
        // decode pads by 0 rows: every graph then has the nodes of the reserved prompt graph and reuses its allocation,
        // where a view of q in place of the pad would let q's memory be reused before the attention reads it
        q = ggml_pad(ctx0, q, 0, 0, n_group*sel_rows->ne[1] - n_tokens, 0);
        cb(q, "q_qsa", il);

        cur = build_attn_mha(q, k, v, sel, sel_rows, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
        cur = ggml_view_2d(ctx0, cur, cur->ne[0], n_tokens, cur->nb[1], 0);
    } else {
        // the selection replaces the kq_mask: split it into the streams of the K view
        const int64_t n_stream = k->ne[3];
        GGML_ASSERT(sel->ne[0] == k->ne[2] && sel->ne[1] % n_stream == 0);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
        cb(sel, "kq_mask_qsa", il);

        cur = build_attn_mha(q, k, v, sel, nullptr, nullptr, nullptr, nullptr, nullptr, n_sel, kq_scale, il);
    }
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    ggml_tensor * sel_rows = nullptr;
    ggml_tensor * sel = nullptr;
    if (qsa) {
        sel = mctx_hyb ? build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, &sel_rows, il) : build_qsa_sel_no_mem(inp_kpool, cur, inp_pos, il);
    }

    // Each query head packs the query and gate together.
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (inp == nullptr) {
        // no memory: the selection is the mask over the tokens of the ubatch, padded to n_kv
        GGML_ASSERT(sel != nullptr);
        const int64_t n_kv_pad = sel->ne[0] - Kcur->ne[2];
        Kcur = ggml_pad(ctx0, Kcur, 0, 0, n_kv_pad, 0);
        Vcur = ggml_pad(ctx0, Vcur, 0, 0, n_kv_pad, 0);
        cur = build_attn_mha(Qcur, Kcur, Vcur, sel, nullptr, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
    } else if (sel) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, sel, sel_rows, inp_kpool->n_sel, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    // the sigmoid reads the strided gate view in place: gate the attention output per head
    cur = ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, n_tokens);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tokens);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);
    if (hparams.tp_n > 1) { cur = ggml_xg_sum(ctx0, cur); }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp ? inp->mctx : nullptr;

    // without memory, the ubatch is one sequence that starts from a zero state
    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = inp ? ubatch.n_seqs : 1;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = inp ? ubatch.n_seq_tokens : ubatch.n_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(!inp || ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, n_seq_tokens, n_seqs, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    // decode (one token): fused small-op chains (internal CPU ops), where the CPU backend takes them; LLAMA_GDN_FUSE=0 off
    const bool fuse = cparams.gdn_fuse && n_seq_tokens == 1 && n_seqs == 1 && (!loras || loras->empty());
    auto internal = [&](const char * id, ggml_tensor ** args, int n_args, int64_t ne0, int64_t ne1) -> ggml_tensor * {
        ggml_tensor * node = ggml_custom_4d(ctx0, GGML_TYPE_F32, ne0, ne1, 1, 1, args, n_args, nullptr, GGML_N_TASKS_MAX, (void *) id);
        return node;
    };
    static const bool gdn_dbg = getenv("LLAMA_MOE_ENGINE_DEBUG") != nullptr;
    auto why = [&](const char * what, const char * reason) {
        static int n = 0;
        if (gdn_dbg && n++ < 6) fprintf(stderr, "%s: layer %d: GDN fusion %s not used: %s\n", __func__, il, what, reason);
    };
    auto supported = [&](ggml_tensor * node, const ggml_tensor * w) -> bool {
        if (!w || !w->buffer) { why(ggml_get_name(node), "reference weight has no buffer"); return false; }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer));
        // host buffers (mmap / -lm none) report no device (dsAL): they are CPU memory, so ask the CPU device
        if (!dev && ggml_backend_buft_is_host(ggml_backend_buffer_get_type(w->buffer))) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!dev) { why("op", "no device for the weight's buffer type"); return false; }
        if (!ggml_backend_dev_supports_op(dev, node)) {
            static char msg[256];
            snprintf(msg, sizeof(msg), "device %s (buffer %s) does not support the node", ggml_backend_dev_name(dev), ggml_backend_buft_name(ggml_backend_buffer_get_type(w->buffer)));
            why("op", msg); return false;
        }
        return true;
    };
    if (gdn_dbg && !fuse) why("all", cparams.gdn_fuse ? "not a one-token one-sequence ubatch or LoRA" : "LLAMA_GDN_FUSE=0");

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    ggml_tensor * gate = nullptr;
    {
        ggml_tensor * ba = model.layers[il].ssm_beta_alpha_cat ? beta->view_src : nullptr;
        if (fuse && !ba) why("gates", model.layers[il].ssm_beta_alpha_cat ? "beta is not a view of the beta/alpha matmul" : "no merged beta/alpha weight");
        ggml_tensor * dt = model.layers[il].ssm_dt, * A = model.layers[il].ssm_a;
        if (fuse && ba && ba->type == GGML_TYPE_F32 && ggml_is_contiguous(ba) && ggml_nelements(ba) == 2 * num_v_heads &&
            dt && A && dt->type == GGML_TYPE_F32 && A->type == GGML_TYPE_F32 && ggml_nelements(dt) == num_v_heads && ggml_nelements(A) == num_v_heads &&
            ggml_is_contiguous(dt) && ggml_is_contiguous(A)) {
            ggml_tensor * args[3] = { ba, dt, A };
            ggml_tensor * node = internal("ggml_internal_gdn_gates", args, 3, 2 * num_v_heads, 1);
            if (supported(node, A)) {
                cb(node, "gdn_gates", il);
                beta = ggml_view_4d(ctx0, node, 1, num_v_heads, 1, 1, ggml_element_size(node), ggml_element_size(node) * num_v_heads,
                        ggml_element_size(node) * num_v_heads, 0);
                gate = ggml_view_4d(ctx0, node, 1, num_v_heads, 1, 1, ggml_element_size(node), ggml_element_size(node) * num_v_heads,
                        ggml_element_size(node) * num_v_heads, ggml_element_size(node) * num_v_heads);
            }
        }
    }
    if (!gate) {
        beta = ggml_sigmoid(ctx0, beta);
        cb(beta, "beta_sigmoid", il);

        ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
        ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
        cb(alpha_softplus, "a_softplus", il);

        gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
        cb(gate, "gate", il);

        gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);
    }

    ggml_tensor * conv_states_all = mctx_cur ? mctx_cur->get_r_l(il) : nullptr;
    ggml_tensor * ssm_states_all  = mctx_cur ? mctx_cur->get_s_l(il) : nullptr;

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    if (conv_kernel->type == GGML_TYPE_BF16) conv_kernel = ggml_cast(ctx0, conv_kernel, GGML_TYPE_F32);
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    // prefill: the direct conv (no concat, silu folded in); decode and the other cases: concat + SSM_CONV + SILU
    ggml_tensor * conv_output_silu = build_dconv(inp, conv_states_all, qkv_mixed, conv_kernel,
            conv_kernel_size - 1, 1, conv_channels, true, il);
    ggml_tensor * conv_input = conv_output_silu ? nullptr : build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il);

    ggml_tensor * state = nullptr;
    if (inp) {
        state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    } else {
        state = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, hparams.n_embd_s()*n_seqs), 0.0f);
    }
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    if (!conv_output_silu) {
        ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
        cb(conv_output_proper, "conv_output_raw", il);
        conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    }
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    bool qk_done = false;
    if (fuse && conv_qkv_mix->type == GGML_TYPE_F32 && ggml_is_contiguous(conv_qkv_mix)) {
        ggml_tensor * args[1] = { conv_qkv_mix };
        ggml_tensor * node = internal("ggml_internal_gdn_qk_l2", args, 1, 2 * head_k_dim * num_k_heads, 1);
        node->op_params[GGML_INTERNAL_OP_PARAMS]     = (int32_t) num_k_heads;
        node->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) head_k_dim;
        memcpy(&node->op_params[GGML_INTERNAL_OP_PARAMS + 2], &eps_norm, sizeof(float));
        if (supported(node, model.layers[il].ssm_a)) {
            cb(node, "gdn_qk_l2", il);
            const size_t es = ggml_element_size(node);
            q_conv = ggml_view_4d(ctx0, node, head_k_dim, num_k_heads, 1, 1, es * head_k_dim, es * head_k_dim * num_k_heads,
                    es * 2 * head_k_dim * num_k_heads, 0);
            k_conv = ggml_view_4d(ctx0, node, head_k_dim, num_k_heads, 1, 1, es * head_k_dim, es * head_k_dim * num_k_heads,
                    es * 2 * head_k_dim * num_k_heads, es * head_k_dim * num_k_heads);
            qk_done = true;
        }
    }
    if (!qk_done) {
        q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
        k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);
    }

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = nullptr;
    if (inp) {
        output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);
    } else {
        output = build_delta_net(q_conv, k_conv, v_conv, gate, beta, state).first;
    }

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = nullptr;
    {
        ggml_tensor * w = model.layers[il].ssm_norm;
        if (fuse && output->type == GGML_TYPE_F32 && output->nb[0] == sizeof(float) && output->ne[0] == head_v_dim &&
            ggml_nrows(output) == num_v_heads && z_2d->type == GGML_TYPE_F32 && z_2d->nb[0] == sizeof(float) &&
            w && w->type == GGML_TYPE_F32 && ggml_nelements(w) == head_v_dim && ggml_is_contiguous(w) &&
            ggml_is_contiguous_rows(output) && ggml_is_contiguous_rows(z_2d)) {
            ggml_tensor * o2 = ggml_reshape_2d(ctx0, ggml_is_contiguous(output) ? output : ggml_cont(ctx0, output), head_v_dim, num_v_heads);
            ggml_tensor * z2 = ggml_view_2d(ctx0, z_2d, head_v_dim, num_v_heads, z_2d->nb[1], 0);
            ggml_tensor * args[3] = { o2, w, z2 };
            ggml_tensor * node = internal("ggml_internal_gdn_norm_gate", args, 3, head_v_dim, num_v_heads);
            const float eps = hparams.f_norm_rms_eps;
            memcpy(&node->op_params[GGML_INTERNAL_OP_PARAMS], &eps, sizeof(float));
            if (supported(node, w)) { cb(node, "gdn_norm_gate", il); attn_out_norm = node; }
        }
    }
    if (!attn_out_norm) attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);
    if (hparams.tp_n > 1) { cur = ggml_xg_sum(ctx0, cur); }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_moe_engine(ggml_tensor * cur, const int il) {
    const auto & L = model.layers[il];
    static const bool dbg = getenv("LLAMA_MOE_ENGINE_DEBUG") != nullptr;
    auto no = [&](const char * why) -> ggml_tensor * {
        static int n = 0;
        if (dbg && cur->ne[1] == 1 && n++ < 3) fprintf(stderr, "%s: layer %d: graph MoE (%s)\n", __func__, il, why);
        return nullptr;
    };
    if (!cparams.moe_engine) return nullptr;
    if (cur->ne[1] != 1 || hparams.tp_n > 1) return nullptr;   // decode only
    if (cparams.moe_random_routing || moe_cache != nullptr || (loras && !loras->empty())) return no("random routing, MoE cache or LoRA");
    if (cur->type != GGML_TYPE_F32 || ggml_nelements(cur) != cur->ne[0] || !ggml_is_contiguous(cur)) return no("input not a contiguous F32 vector");
    if (!L.ffn_gate_inp || !L.ffn_down_exps || !(L.ffn_gate_up_exps || (L.ffn_gate_exps && L.ffn_up_exps))) return no("missing expert tensors");
    if (il >= 0 && il < LLAMA_MAX_LAYERS && hparams.swiglu_clamp_exp[il] > 1e-6f) return no("clamped SwiGLU");
    ggml_tensor * ws[] = { L.ffn_gate_inp, L.ffn_gate_up_exps, L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps,
                           L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_down_shexp, L.ffn_gate_inp_shexp };
    for (ggml_tensor * w : ws) {
        if (w && (get_weight_scale(w) || get_input_scale(w) || !w->buffer)) return no("weight or input scale, or no buffer");
    }
    ggml_tensor * args[9] = { cur, L.ffn_gate_inp, L.ffn_gate_up_exps ? L.ffn_gate_up_exps : L.ffn_gate_exps, L.ffn_down_exps,
                              L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_down_shexp, L.ffn_gate_inp_shexp,
                              L.ffn_gate_up_exps ? nullptr : L.ffn_up_exps };
    if ((args[4] || args[5] || args[6]) && !(args[4] && args[5] && args[6])) return no("partial shared expert");
    static const char * id = "ggml_internal_sdot_moe";   // GGML_SDOT_MOE_OP_ID in ggml-cpu/sdot/sdot.h
    ggml_tensor * node = ggml_custom_4d(ctx0, GGML_TYPE_F32, cur->ne[0], 1, 1, 1, args, args[8] ? 9 : 8, nullptr, GGML_N_TASKS_MAX, (void *) id);
    node->op_params[GGML_INTERNAL_OP_PARAMS] = (int32_t) n_expert_used;
    const float w_scale = (hparams.expert_weights_scale != 0.0f) ? hparams.expert_weights_scale : 1.0f;
    memcpy(&node->op_params[GGML_INTERNAL_OP_PARAMS + 1], &w_scale, sizeof(float));
    // the device of the expert weights decides (the SDOT buffer's supports_op checks types, shapes, layout and limits)
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(args[2]->buffer));
    const bool ok = dev && ggml_backend_dev_supports_op(dev, node);
    static bool told[2] = { false, false };
    if (!told[ok] && dbg) {
        told[ok] = true;
        fprintf(stderr, "%s: layer %d: %s (experts %s %s, gate/up %s, router %s, shared expert %s)\n", __func__, il,
            ok ? "MoE FFN as one SDOT engine node" : "MoE engine not supported for these weights, using the graph",
            ggml_type_name(args[2]->type), ggml_backend_buft_name(ggml_backend_buffer_get_type(args[2]->buffer)),
            args[8] ? "separate" : "merged", ggml_type_name(args[1]->type), args[4] ? ggml_type_name(args[4]->type) : "none");
    }
    return ok ? node : nullptr;
}

// stage 3 of the decode engine (one token): hc mix -> MoE FFN with the gated shared expert -> hc combine as one SDOT node, in place of
// three engine/fused nodes with their barriers. Needs the same conditions as the hc mix and MoE engine nodes, merged gate_up experts.
// LLAMA_FFN_HALF=0 disables.
// the weights past a custom op's 9 sources, read in place by the node (same layout as ggml_sdot_ffn_half_extra in ggml-cpu/sdot/sdot.h)
struct qwen4exp_mixer_extra { const ggml_tensor * hc_norm, * dt, * a, * conv_w, * norm_w, * next_wd, * next_wu; int64_t tp; };   // = ggml_sdot_mixer_extra

ggml_tensor * llama_model_qwen4exp::graph::build_mixer_half(llm_graph_input_rs * inp, ggml_tensor * res_hc, ggml_tensor * inp_out_ids, const int il, bool shadow) {
    static const bool on = !(getenv("LLAMA_MIXER_HALF") && atoi(getenv("LLAMA_MIXER_HALF")) == 0);
    static const bool dbg = getenv("LLAMA_MOE_ENGINE_DEBUG") != nullptr;
    const auto & L = model.layers[il];
    const int64_t hc = hparams.dsv4_hc_mult;
    auto no = [&](const char * why) -> ggml_tensor * {
        static int n = 0;
        if (dbg && res_hc->ne[2] <= 4 && n++ < 2) fprintf(stderr, "%s: layer %d: separate nodes (%s)\n", __func__, il, why);
        return nullptr;
    };
    if (!on || il < 0) return nullptr;
    // rollback by replay (MTP / speculative verification): the replay node, up to LLAMA_MIXER_RP_T (default 16) tokens, of one or several sequences with the same number (at most 8) each
    static const int64_t rp_max = getenv("LLAMA_MIXER_RP_T") ? std::max(0, atoi(getenv("LLAMA_MIXER_RP_T"))) : 16;
    const bool rp = cparams.rs_replay;
    // one token of each of up to LLAMA_MIXER_MS (default 16, 1: a single sequence only) sequences
    static const int64_t ms_max = getenv("LLAMA_MIXER_MS") ? std::max(1, std::min(64, atoi(getenv("LLAMA_MIXER_MS")))) : 16;
    const int64_t T = (int64_t) ubatch.n_tokens;
    if (T < 1 || T > (rp ? std::min<int64_t>(rp_max, 64) : ms_max) || (rp && ubatch.n_seq_tokens > 8)) return nullptr;   // decode (and verify passes) only
    if (res_hc->ne[2] != T || (rp ? (int64_t) ubatch.n_seqs * ubatch.n_seq_tokens != T : (int64_t) ubatch.n_seqs != T || ubatch.n_seq_tokens != 1)) return nullptr;
    if (il == n_layer - 1 && crop_before_nextn(inp_out_ids) && !qwen4exp_crop_late(n_tokens)) return no("output rows cropped in this layer");
    if (!cparams.hc_engine || !cparams.fused_dsv4_hc_post_x || !cparams.fused_dsv4_hc_pre) return no("an engine or fusion is off");
    if (inp->mctx->get_rs_snapshots()) return no("state snapshots");
    if (rp ? (cparams.n_rs_seq == 0 || !inp->has_rep || !inp->rep_n) : cparams.n_rs_seq != 0) return no("rollback without replay inputs");
    if (res_hc->type != GGML_TYPE_F32 || !ggml_is_contiguous(res_hc) || res_hc->ne[1] != hc) return no("streams not contiguous F32");
    if (loras && !loras->empty()) return no("LoRA");
    if (!L.wqkv_z || !L.ssm_beta_alpha_cat || !L.ssm_dt || !L.ssm_a || !L.ssm_conv1d || !L.ssm_norm || !L.ssm_out) return no("missing delta-net tensors");
    if (!L.hc_attn_down_inject || !L.hc_attn_up || !L.hc_attn_norm) return no("missing hc tensors");
    ggml_tensor * ws[] = { L.wqkv_z, L.ssm_beta_alpha_cat, L.ssm_out, L.hc_attn_down_inject, L.hc_attn_up };
    for (ggml_tensor * w : ws) {
        if (get_weight_scale(w) || get_input_scale(w) || !w->buffer) return no("weight or input scale, or no buffer");
    }
    if (L.hc_attn_norm->type != GGML_TYPE_F32 || !ggml_is_contiguous(L.hc_attn_norm)) return no("hc norm not contiguous F32");

    const int64_t S = hparams.ssm_d_state, Hk = hparams.ssm_n_group, Hv = hparams.ssm_dt_rank;
    const int64_t n_qkv = (2 * Hk + Hv) * S;
    const int64_t hist = L.ssm_conv1d->ne[0] - 1;
    ggml_tensor * conv_states_all = inp->mctx->get_r_l(il);
    ggml_tensor * ssm_states_all  = inp->mctx->get_s_l(il);
    const int64_t n_pend = (int64_t) cparams.n_rs_seq + 1;
    if (conv_states_all->ne[0] != (rp ? hist + n_pend : hist) * n_qkv) return no("conv state row is not this convolution's state");
    if (rp) return build_mixer_half_rp(inp, res_hc, il, shadow, conv_states_all, ssm_states_all, n_pend);
    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, conv_states_all->ne[0], (int32_t) T)).first;
    ggml_tensor * cst = it->second;
    ggml_tensor * sst = build_rs(inp, ssm_states_all, hparams.n_embd_s(), (int32_t) T);
    if (shadow) { cst = ggml_dup(ctx0, cst); sst = ggml_dup(ctx0, sst); }   // LLAMA_MIXER_HALF=2: the node updates copies only

    static std::mutex mx; static std::deque<qwen4exp_mixer_extra> pool;
    // the next engine node is this layer's FFN half: its hc mix weights requested into L2 at the end of this node (GGML_HC_NEXT_PF)
    const qwen4exp_mixer_extra want = { L.hc_attn_norm, L.ssm_dt, L.ssm_a, L.ssm_conv1d, L.ssm_norm, L.hc_ffn_down_inject, L.hc_ffn_up, hparams.tp_n > 1 };
    const qwen4exp_mixer_extra * ex = nullptr;
    {
        std::lock_guard<std::mutex> lk(mx);
        for (const auto & e : pool) if (!memcmp(&e, &want, sizeof(want))) { ex = &e; break; }
        if (!ex) { pool.push_back(want); ex = &pool.back(); }
    }
    ggml_tensor * args[8] = { res_hc, L.hc_attn_down_inject, L.hc_attn_up, L.wqkv_z, L.ssm_beta_alpha_cat, L.ssm_out, cst, sst };
    static const char * id = "ggml_internal_sdot_mixer";   // GGML_SDOT_MIXER_OP_ID in ggml-cpu/sdot/sdot.h
    ggml_tensor * node = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd, hc, T, 1, args, 8, nullptr, GGML_N_TASKS_MAX, (void *) id);
    node->op_params[GGML_INTERNAL_OP_PARAMS]     = (int32_t) Hk;
    node->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) Hv;
    node->op_params[GGML_INTERNAL_OP_PARAMS + 2] = (int32_t) S;
    const float eps = hparams.f_norm_rms_eps;
    memcpy(&node->op_params[GGML_INTERNAL_OP_PARAMS + 3], &eps, sizeof(float));
    const uintptr_t exp = (uintptr_t) ex;
    memcpy(&node->op_params[GGML_INTERNAL_OP_PARAMS + 4], &exp, sizeof(exp));
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(L.wqkv_z->buffer));
    const bool ok = dev && ggml_backend_dev_supports_op(dev, node);
    static bool told[2] = { false, false };
    if (dbg && !told[ok]) { told[ok] = true; fprintf(stderr, "%s: layer %d: %s\n", __func__, il, ok ? "mixer half as one SDOT node" : "mixer half not supported, using separate nodes"); }
    if (!ok) return nullptr;
    // the node writes the new states into the cells it read them from: nothing in this graph reads them afterwards
    ggml_build_forward_expand(gf, node);
    return node;
}

struct qwen4exp_mixer_rp_extra {   // = ggml_sdot_mixer_rp_extra
    const ggml_tensor * hc_norm, * dt, * a, * conv_w, * norm_w, * spk, * spv, * spgb;
    int64_t no_pend_store;
    int64_t keep_min;
    int64_t tp;
};

// the mixer half for T = 1..4 tokens with rollback by replay (see GGML_SDOT_MIXER_RP_OP_ID in ggml-cpu/sdot/sdot.h): the cell's conv
// history [window | pending], its state, rep_n, and the pending input caches, which the node replays and rewrites as the separate
// nodes of build_conv_state_replay / build_recurrent_attn_replay do
ggml_tensor * llama_model_qwen4exp::graph::build_mixer_half_rp(llm_graph_input_rs * inp, ggml_tensor * res_hc, const int il, bool shadow,
        ggml_tensor * conv_states_all, ggml_tensor * ssm_states_all, int64_t n_pend) {
    static const bool dbg = getenv("LLAMA_MOE_ENGINE_DEBUG") != nullptr;
    const auto & L = model.layers[il];
    const int64_t T = res_hc->ne[2];
    ggml_tensor * spk = inp->mctx->get_spk_l(il), * spv = inp->mctx->get_spv_l(il), * spgb = inp->mctx->get_spgb_l(il);
    if (!spk || !spv || !spgb || !spk->data || !spv->data || !spgb->data) {
        static int n = 0;
        if (dbg && n++ < 4) fprintf(stderr, "%s: layer %d: T=%lld: separate nodes (pending caches: k %s, v %s, gb %s; conv row %lld, n_rs_seq %u)\n", __func__, il,
                (long long) T, !spk ? "null" : spk->data ? "ok" : "no data", !spv ? "null" : spv->data ? "ok" : "no data", !spgb ? "null" : spgb->data ? "ok" : "no data",
                (long long) conv_states_all->ne[0], cparams.n_rs_seq);
        return nullptr;
    }
    const uint32_t head = inp->mctx->get_head();
    const int32_t nq = (int32_t) ubatch.n_seqs;
    ggml_tensor * cst = build_rs(inp, conv_states_all, conv_states_all->ne[0], nq);
    ggml_tensor * sst = build_rs(inp, ssm_states_all, hparams.n_embd_s(), nq);
    // the pending caches are read and written through the extra (ggml_custom takes 9 sources): their gathers (cell moves, zeroing)
    // are expanded here, before the node
    ggml_build_forward_expand(gf, build_rs(inp, spk, spk->ne[0], nq));
    ggml_build_forward_expand(gf, build_rs(inp, spv, spv->ne[0], nq));
    ggml_build_forward_expand(gf, build_rs(inp, spgb, spgb->ne[0], nq));
    if (shadow) { cst = ggml_dup(ctx0, cst); sst = ggml_dup(ctx0, sst); }   // LLAMA_MIXER_HALF=2: copies, the pending inputs untouched

    static std::mutex mx; static std::deque<qwen4exp_mixer_rp_extra> pool;
    qwen4exp_mixer_rp_extra want;
    memset(&want, 0, sizeof(want));
    want.hc_norm = L.hc_attn_norm; want.dt = L.ssm_dt; want.a = L.ssm_a; want.conv_w = L.ssm_conv1d; want.norm_w = L.ssm_norm;
    want.spk = spk; want.spv = spv; want.spgb = spgb; want.no_pend_store = shadow ? 1 : 0; want.keep_min = llama_rs_keep_min(); want.tp = hparams.tp_n > 1;
    const qwen4exp_mixer_rp_extra * ex = nullptr;
    {
        std::lock_guard<std::mutex> lk(mx);
        for (const auto & e : pool) if (!memcmp(&e, &want, sizeof(want))) { ex = &e; break; }
        if (!ex) { pool.push_back(want); ex = &pool.back(); }
    }
    ggml_tensor * args[9] = { res_hc, L.hc_attn_down_inject, L.hc_attn_up, L.wqkv_z, L.ssm_beta_alpha_cat, L.ssm_out, cst, sst, inp->rep_n };
    static const char * id = "ggml_internal_sdot_mixer_rp";   // GGML_SDOT_MIXER_RP_OP_ID in ggml-cpu/sdot/sdot.h
    ggml_tensor * node = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd, hparams.dsv4_hc_mult, T, 1, args, 9, nullptr, GGML_N_TASKS_MAX, (void *) id);
    node->op_params[GGML_INTERNAL_OP_PARAMS]     = (int32_t) hparams.ssm_n_group;
    node->op_params[GGML_INTERNAL_OP_PARAMS + 1] = (int32_t) hparams.ssm_dt_rank;
    node->op_params[GGML_INTERNAL_OP_PARAMS + 2] = (int32_t) hparams.ssm_d_state;
    const float eps = hparams.f_norm_rms_eps;
    memcpy(&node->op_params[GGML_INTERNAL_OP_PARAMS + 3], &eps, sizeof(float));
    const uintptr_t exp = (uintptr_t) ex;
    memcpy(&node->op_params[GGML_INTERNAL_OP_PARAMS + 4], &exp, sizeof(exp));
    node->op_params[GGML_INTERNAL_OP_PARAMS + 6] = (int32_t) n_pend;
    node->op_params[GGML_INTERNAL_OP_PARAMS + 7] = (int32_t) head;
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(L.wqkv_z->buffer));
    const bool ok = dev && ggml_backend_dev_supports_op(dev, node);
    static bool told[2] = { false, false };
    if (dbg && !told[ok]) { told[ok] = true; fprintf(stderr, "%s: layer %d: T=%lld: %s\n", __func__, il, (long long) T, ok ? "mixer half (replay) as one SDOT node" : "replay mixer half not supported, using separate nodes"); }
    if (!ok) return nullptr;
    ggml_build_forward_expand(gf, node);
    return node;
}

struct qwen4exp_ffn_half_extra { const ggml_tensor * sh_gate_inp, * hc_norm, * up, * next_wd, * next_wu, * s_gate, * s_up, * s_down; int64_t tp; };   // = ggml_sdot_ffn_half_extra

ggml_tensor * llama_model_qwen4exp::graph::build_ffn_half(ggml_tensor * res_hc, const int il) {
    static const bool on = !(getenv("LLAMA_FFN_HALF") && atoi(getenv("LLAMA_FFN_HALF")) == 0);
    static const bool dbg = getenv("LLAMA_MOE_ENGINE_DEBUG") != nullptr;
    const auto & L = model.layers[il];
    const int64_t hc = hparams.dsv4_hc_mult;
    auto no = [&](const char * why) -> ggml_tensor * {
        static int n = 0;
        if (dbg && res_hc->ne[2] == 1 && n++ < 2) fprintf(stderr, "%s: layer %d: separate nodes (%s)\n", __func__, il, why);
        return nullptr;
    };
    if (!on || il < 0) return nullptr;
    // decode, and verify passes or several users, up to LLAMA_FFN_HALF_T tokens (default 16)
    static const int64_t max_t = getenv("LLAMA_FFN_HALF_T") ? std::max(1, atoi(getenv("LLAMA_FFN_HALF_T"))) : 16;
    if (res_hc->ne[2] < 1 || res_hc->ne[2] > std::min<int64_t>(max_t, 64)) return nullptr;
    if (!cparams.moe_engine || !cparams.hc_engine || !cparams.fused_dsv4_hc_post_x || !cparams.fused_dsv4_hc_pre) return no("an engine or fusion is off");
    if (res_hc->type != GGML_TYPE_F32 || !ggml_is_contiguous(res_hc) || res_hc->ne[1] != hc) return no("streams not contiguous F32");
    if (cparams.moe_random_routing || moe_cache != nullptr || (loras && !loras->empty())) return no("random routing, MoE cache or LoRA");
    if (!L.ffn_gate_inp || !L.ffn_down_exps || !(L.ffn_gate_up_exps || (L.ffn_gate_exps && L.ffn_up_exps))) return no("missing expert tensors");
    if (!L.hc_ffn_down_inject || !L.hc_ffn_up || !L.hc_ffn_norm) return no("missing hc tensors");
    if (il < LLAMA_MAX_LAYERS && hparams.swiglu_clamp_exp[il] > 1e-6f) return no("clamped SwiGLU");
    if ((L.ffn_gate_shexp || L.ffn_up_shexp || L.ffn_down_shexp) && !(L.ffn_gate_shexp && L.ffn_up_shexp && L.ffn_down_shexp)) return no("partial shared expert");
    ggml_tensor * ws[] = { L.ffn_gate_inp, L.ffn_gate_up_exps, L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps, L.ffn_gate_shexp, L.ffn_up_shexp,
                           L.ffn_down_shexp, L.ffn_gate_inp_shexp, L.hc_ffn_down_inject, L.hc_ffn_up };
    for (ggml_tensor * w : ws) {
        // factors of the experts' own weights go into the node (NVFP4); others not
        const bool ex = w == L.ffn_gate_exps || w == L.ffn_up_exps || w == L.ffn_down_exps;
        // (an input scale divides x before its quantization and multiplies the result: nothing for x records with a scale of their own)
        if (w && ((get_weight_scale(w) && !ex) || (get_input_scale(w) && !ex) || !w->buffer)) return no("weight or input scale, or no buffer");
    }
    if (L.hc_ffn_norm->type != GGML_TYPE_F32 || !ggml_is_contiguous(L.hc_ffn_norm)) return no("hc norm not contiguous F32");
    // per-layer extras live as long as the process (the model's tensors outlive every graph built from them)
    static std::mutex mx; static std::deque<qwen4exp_ffn_half_extra> pool;
    // the next engine node: the next layer's mixer half or attention hc mix (GGML_HC_NEXT_PF)
    const bool has_next = il + 1 < n_layer;
    const qwen4exp_ffn_half_extra want = { L.ffn_gate_inp_shexp, L.hc_ffn_norm, L.ffn_gate_up_exps ? nullptr : L.ffn_up_exps,
                                           has_next ? model.layers[il + 1].hc_attn_down_inject : nullptr, has_next ? model.layers[il + 1].hc_attn_up : nullptr,
                                           L.ffn_gate_exps ? get_weight_scale(L.ffn_gate_exps) : nullptr, L.ffn_up_exps ? get_weight_scale(L.ffn_up_exps) : nullptr, get_weight_scale(L.ffn_down_exps), hparams.tp_n > 1 };
    const qwen4exp_ffn_half_extra * ex = nullptr;
    {
        std::lock_guard<std::mutex> lk(mx);
        for (const auto & e : pool) if (!memcmp(&e, &want, sizeof(want))) { ex = &e; break; }
        if (!ex) { pool.push_back(want); ex = &pool.back(); }
    }
    ggml_tensor * gate = L.ffn_gate_up_exps ? L.ffn_gate_up_exps : L.ffn_gate_exps;
    ggml_tensor * args[9] = { res_hc, L.hc_ffn_down_inject, L.hc_ffn_up, L.ffn_gate_inp, gate, L.ffn_down_exps,
                              L.ffn_gate_shexp, L.ffn_up_shexp, L.ffn_down_shexp };
    const int n_args = L.ffn_gate_shexp ? 9 : 6;
    static const char * id = "ggml_internal_sdot_ffn_half";   // GGML_SDOT_FFN_HALF_OP_ID in ggml-cpu/sdot/sdot.h
    ggml_tensor * node = ggml_custom_4d(ctx0, GGML_TYPE_F32, n_embd, hc, res_hc->ne[2], 1, args, n_args, nullptr, GGML_N_TASKS_MAX, (void *) id);
    node->op_params[GGML_INTERNAL_OP_PARAMS] = (int32_t) n_expert_used;
    const float w_scale = (hparams.expert_weights_scale != 0.0f) ? hparams.expert_weights_scale : 1.0f;
    memcpy(&node->op_params[GGML_INTERNAL_OP_PARAMS + 1], &w_scale, sizeof(float));
    const float eps = hparams.f_norm_rms_eps;
    memcpy(&node->op_params[GGML_INTERNAL_OP_PARAMS + 2], &eps, sizeof(float));
    const uintptr_t exp = (uintptr_t) ex;
    memcpy(&node->op_params[GGML_INTERNAL_OP_PARAMS + 3], &exp, sizeof(exp));
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(gate->buffer));
    const bool ok = dev && ggml_backend_dev_supports_op(dev, node);
    static bool told[2] = { false, false };
    if (dbg && !told[ok]) { told[ok] = true; fprintf(stderr, "%s: layer %d: %s\n", __func__, il, ok ? "FFN half as one SDOT node" : "FFN half not supported, using separate nodes");
        if (const ggml_tensor * f = ex->s_gate) fprintf(stderr, "%s: experts %s, factors of gate [%lld, %lld], shared expert %s\n", __func__, ggml_type_name(gate->type), (long long) f->ne[0], (long long) f->ne[1], L.ffn_gate_shexp ? ggml_type_name(L.ffn_gate_shexp->type) : "none"); }
    if (!ok) return nullptr;
    cb(node, "ffn_half", il);
    return node;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il, ggml_tensor ** y_out, ggml_tensor ** g_out) {
    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL,
            model.layers[il].ffn_gate, NULL,
            model.layers[il].ffn_down, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    // decode (one token): the whole MoE FFN with the gated shared expert as one node, the SDOT persistent engine (2.9x the
    // ~15-node graph per sublayer, dsAB). Built only where the CPU backend supports it for these weights; otherwise the graph.
    if (ggml_tensor * eng = build_moe_engine(cur, il)) {
        cb(eng, "ffn_out", il);
        return eng;
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps);
    cb(moe_out, "ffn_moe_out", il);

    // shared experts, as in the Qwen3Next reference
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL,
                model.layers[il].ffn_gate_shexp, NULL,
                model.layers[il].ffn_down_shexp, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        if (y_out && g_out && cparams.fused_dsv4_hc_post_x && il >= 0 && hparams.tp_n == 1) {
            // build_hc_combine folds sigmoid(gate) * shared + moe into the hc post
            *y_out = ffn_shexp;
            *g_out = shared_gate;
            return moe_out;
        }

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }
    if (hparams.tp_n > 1) { cur = ggml_xg_sum(ctx0, cur); }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = params.mctx ? static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn() : nullptr;
        return rows->ne[0] == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok), or in the ubatch if there is no memory
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
};

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    std::vector<int32_t> idx(n_heads * n_tokens);

    // one token's n_heads row indices from its context ctx[0..n_gram-1] (token, then predecessors)
    auto emit_rows = [&](const int64_t * ctx, int32_t * out) {
        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                out[h_i] = (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
            }
        }
    };

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    if (mctx) {
        // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
        mctx->get_prev_tokens(*ubatch, n_prev, prev);
    } else {
        // the ubatch holds the whole sequences, in order
        prev.assign(n_tokens*n_prev, LLAMA_TOKEN_NULL);
        std::map<llama_seq_id, std::vector<llama_token>> hist;
        for (int64_t i = 0; i < n_tokens; ++i) {
            auto & h = hist[ubatch->seq_id[i][0]];
            std::copy(h.begin(), h.end(), prev.begin() + i*n_prev + (n_prev - (int64_t) h.size()));
            h.push_back(tok_of(i));
            if ((int64_t) h.size() > n_prev) {
                h.erase(h.begin());
            }
        }
    }

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        std::vector<int64_t> ctx(n_gram);
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        emit_rows(ctx.data(), &idx[i * n_heads]);

        // LLAMA_PLE_SPEC: after the last token of a one-token decode, remember its context for the next token's candidate
        if (qwen4exp_ple_spec_on() && n_tokens == 1 && i == n_tokens - 1 && model.can_prefetch.count(model.per_layer_tok_embd)) {
            const llama_hparams * hp = &hparams;
            ggml_tensor * ple_t = model.per_layer_tok_embd;
            std::vector<int64_t> hist(ctx.begin(), ctx.end());
            g_qwen4exp_ple_spec = [hp, ple_t, hist, n_gram, n_heads, per_gram, eos](int32_t cand) {
                std::vector<int64_t> c(n_gram);
                c[0] = cand;
                bool cut2 = false;
                for (int64_t s2 = 1; s2 < n_gram; ++s2) {
                    const int64_t t = cut2 ? (int64_t) LLAMA_TOKEN_NULL : hist[s2 - 1];
                    cut2 = cut2 || t < 0 || t == eos;
                    c[s2] = cut2 ? eos : t;
                }
                std::vector<int32_t> r(n_heads);
                for (int64_t n = 2; n <= n_gram; ++n) {
                    uint64_t mixed = (uint64_t) c[0] * hp->ple_layer_multipliers[0];
                    for (int64_t j = 1; j < n; ++j) mixed ^= (uint64_t) c[j] * hp->ple_layer_multipliers[j];
                    const int64_t base = (n - 2) * per_gram;
                    for (int64_t g = 0; g < per_gram; ++g) {
                        const int64_t h_i = base + g;
                        r[h_i] = (int32_t) (mixed % hp->ple_head_vocab_sizes[h_i] + hp->ple_head_offsets[h_i]);
                    }
                }
                ggml_file_rows_prefetch_spec(ple_t->data, ggml_row_size(ple_t->type, ple_t->ne[0]), ple_t->nb[1], r.data(), (int64_t) r.size());
            };
        }
    }

    {
        ggml_tensor * ple = model.per_layer_tok_embd;

        const bool prefetch = model.can_prefetch.count(ple);
        if (prefetch && !g_qwen4exp_ple_push) {
            const llama_hparams * hp = &hparams;
            g_qwen4exp_ple_push = [hp, ple, n_gram, n_heads, per_gram, eos](const llama_token * seq, int32_t n_hist, int32_t n) {   // seq: n_hist tokens before them, then the n
                std::vector<int32_t> r((size_t) n*n_heads); std::vector<int64_t> c(n_gram);
                for (int64_t i = 0; i < n; ++i) {
                    bool cut = false; c[0] = seq[n_hist + i];
                    for (int64_t s = 1; s < n_gram; ++s) {
                        const int64_t q = n_hist + i - s; const llama_token t = (cut || q < 0) ? LLAMA_TOKEN_NULL : seq[q];
                        cut = cut || t < 0 || t == eos; c[s] = cut ? eos : t;
                    }
                    for (int64_t g = 2; g <= n_gram; ++g) {
                        uint64_t mixed = (uint64_t) c[0] * hp->ple_layer_multipliers[0];
                        for (int64_t j = 1; j < g; ++j) mixed ^= (uint64_t) c[j] * hp->ple_layer_multipliers[j];
                        for (int64_t k = 0; k < per_gram; ++k) { const int64_t h = (g - 2)*per_gram + k; r[i*n_heads + h] = (int32_t) (mixed % hp->ple_head_vocab_sizes[h] + hp->ple_head_offsets[h]); }
                    }
                }
                return ggml_file_rows_push(ple->data, ggml_row_size(ple->type, ple->ne[0]), ple->nb[1], r.data(), (int64_t) r.size());
            };
        }
        if (prefetch) {
            // decode: start the direct reads of this token's rows now; the gather in the graph waits for them.
            // LLAMA_PLE_ASYNC=1: prefill too, and the gather node sits in the PLE layer (not first in the graph), so the reads
            // overlap the layers before it (FX700: an extra thread beside the 48 compute threads; Fugaku/FX1000: assistant cores)
            // LLAMA_PLE_INLINE (default 0 until measured): decode rows submitted with AIO from this thread (no read-ahead thread)
            static const bool inl = getenv("LLAMA_PLE_INLINE") && atoi(getenv("LLAMA_PLE_INLINE")) != 0;
            if (inl && n_tokens <= 4) {
                ggml_file_rows_submit(ple->data, ggml_row_size(ple->type, ple->ne[0]), ple->nb[1], idx.data(), (int64_t) idx.size());
            } else if (n_tokens <= 4 || qwen4exp_ple_async()) {
                ggml_file_rows_prefetch_now(ple->data, ggml_row_size(ple->type, ple->ne[0]), ple->nb[1], idx.data(), (int64_t) idx.size());
            }
            // LLAMA_PREFETCH_AHEAD=0 restores the old behaviour (prefetch only this ubatch, just before its gather).
            // By default a ubatch is prefetched while the previous one computes: the prompt tokens are known up front,
            // and landing 8k random 64 KiB pages takes 0.3-0.6 s on Lustre, longer than the gather can wait.
            static const bool ahead = !(getenv("LLAMA_PREFETCH_AHEAD") && atoi(getenv("LLAMA_PREFETCH_AHEAD")) == 0);
            if (!ahead || mctx->is_first_ubatch()) {
                llama_prefetch_rows(ple, idx.data(), idx.size());
            }
            const llama_ubatch * nxt = ahead ? mctx->peek_next_ubatch() : nullptr;
            // a pipeline gets one ubatch per batch: what follows comes from the server
            std::vector<llama_token> hint; if (!nxt && ahead && ubatch->token && !ubatch->is_mixed() && ubatch->n_seqs == 1 && n_tokens > 64) hint.swap(llama_next_tokens());
            const llama_token * nxt_tok = nxt ? nxt->token : hint.data(); const int64_t nxt_n = nxt ? (int64_t) nxt->n_tokens : (int64_t) hint.size();
            const bool ahead_ok = !hint.empty() || (nxt && nxt->token && ubatch->token && !ubatch->is_mixed() && !nxt->is_mixed() &&
                ubatch->n_seqs == 1 && nxt->n_seqs == 1 && nxt->n_tokens > 0);
            // GGML_ROWS_AHEAD: every prefill ubatch moves the read-ahead batches on (an empty set when there is no next ubatch)
            if (!ahead_ok && n_tokens > 4) ggml_file_rows_ahead_set(ple->data, ggml_row_size(ple->type, ple->ne[0]), ple->nb[1], nullptr, 0);
            if (ahead_ok) {
                // advisory only: predecessors are taken from the tail of this ubatch (same single sequence assumed),
                // a wrong guess just prefetches a page that is not needed
                const int64_t tail = std::min<int64_t>(n_prev, n_tokens);
                std::vector<llama_token> seq(ubatch->token + (n_tokens - tail), ubatch->token + n_tokens);
                seq.insert(seq.end(), nxt_tok, nxt_tok + nxt_n);
                std::vector<int32_t> nidx(n_heads * nxt_n);
                std::vector<int64_t> c(n_gram);
                for (int64_t i = 0; i < nxt_n; ++i) {
                    const int64_t pos = tail + i;
                    bool cut = false;
                    c[0] = seq[pos];
                    for (int64_t s = 1; s < n_gram; ++s) {
                        const int64_t q = pos - s;
                        const llama_token t = (cut || q < 0) ? LLAMA_TOKEN_NULL : seq[q];
                        cut = cut || t < 0 || t == eos;
                        c[s] = cut ? eos : t;
                    }
                    emit_rows(c.data(), &nidx[i * n_heads]);
                }
                llama_prefetch_rows(ple, nidx.data(), nidx.size(), /*async=*/true);
                // GGML_ROWS_AHEAD=1: this ubatch's gather threads submit the next ubatch's rows (no read-ahead thread)
                ggml_file_rows_ahead_set(ple->data, ggml_row_size(ple->type, ple->ne[0]), ple->nb[1], nidx.data(), (int64_t) nidx.size());
                // the gather reads the table with direct I/O, past the page cache: read the next ubatch's rows into ggml's row
                // cache while this one computes (GGML_ROWS_PREFETCH=1; off by default, it cost 7% on pp4096)
                ggml_file_rows_prefetch(ple->data, ggml_row_size(ple->type, ple->ne[0]), ple->nb[1], nidx.data(), (int64_t) nidx.size());
            }
        }
    }

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    // without memory, the history is zero
    if (inp == nullptr) {
        ggml_tensor * state = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, state_cols, channels, x->ne[2]), 0.0f);
        return ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);
    }

    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il);
    }

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    build_conv_state_store(inp, conv_states_all, conv_input, state_cols, 0);

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_dconv(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        ggml_tensor *        w,
        int64_t              hist,
        int                  dilation,
        int64_t              channels,
        bool                 apply_silu,
        int                  il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    // rollback by replay (LLAMA_N_RS_SEQ, server MTP): a ubatch that commits (more tokens than the kept pending ones) reads the
    // conv window after the pending tokens from the [window | pending] history and stores its own last hist tokens as the new
    // window. LLAMA_DCONV_RP=0 keeps the separate concat / transpose / ssm_conv nodes (dsWX: 1.9 s vs 0.12 s per pp2048).
    static const bool dconv_rp = !(getenv("LLAMA_DCONV_RP") && atoi(getenv("LLAMA_DCONV_RP")) == 0);
    if (cparams.fused_dconv && dconv_rp && cparams.rs_replay && inp->has_rep && hist >= 1 && n_seq_tokens >= hist &&
            n_seq_tokens > (int64_t) cparams.n_rs_seq + 1) {
        const int64_t n_hist = hist + cparams.n_rs_seq + 1;
        if (conv_states_all->ne[0] == channels * n_hist) {
            ggml_tensor * win_cols = hist == inp->rep_cols_r->ne[0] ? inp->rep_cols_r : inp->rep_cols_p;
            if (win_cols && win_cols->ne[0] == hist) {
                auto it = rs_rows.find(conv_states_all);
                if (it == rs_rows.end()) {
                    it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, conv_states_all->ne[0], n_seqs)).first;
                }
                ggml_tensor * h     = ggml_reshape_3d(ctx0, it->second, channels, n_hist, n_seqs);
                ggml_tensor * state = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_get_rows(ctx0, h, win_cols)));   // [hist, channels, seqs]
                cb(state, "conv_state_rp", il);
                ggml_tensor * x3 = (x->ne[0] == channels && x->ne[1] == n_seq_tokens && x->ne[2] == n_seqs) ? x
                                 : ggml_reshape_3d(ctx0, x, channels, n_seq_tokens, n_seqs);
                ggml_tensor * y  = ggml_dconv_causal(ctx0, state, x3, w, dilation, apply_silu);
                res->add_fused_node({LLM_FUSED_OP_DCONV_CAUSAL, y, il});
                ggml_build_forward_expand(gf, y);   // before the store into the same cells (see below)
                // the new window: the last hist tokens, channels first as the replay history stores them
                ggml_tensor * tail = ggml_view_3d(ctx0, x3, channels, hist, n_seqs, x3->nb[1], x3->nb[2],
                        (size_t) (n_seq_tokens - hist) * x3->nb[1]);
                ggml_tensor * hist_all = ggml_reshape_3d(ctx0, conv_states_all, channels, n_hist, conv_states_all->ne[1]);
                ggml_tensor * hist_dst = ggml_view_3d(ctx0, hist_all, channels, hist, n_seqs, hist_all->nb[1], hist_all->nb[2],
                        inp->mctx->get_head() * hist_all->nb[2]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, hist_dst));
                return y;
            }
        }
    }
    if (!cparams.fused_dconv || cparams.rs_replay || cparams.n_rs_seq != 0 || n_seq_tokens < hist || hist < 1) {
        return nullptr;
    }
    const int64_t row_total = conv_states_all->ne[0];
    GGML_ASSERT(hist * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * state = ggml_reshape_3d(ctx0, it->second, hist, channels, n_seqs);
    cb(state, "conv_state_at", il);

    // the delta-net qkv is a strided view of the fused qkvz matmul: the op reads rows by their stride, so only reshape 2D input
    ggml_tensor * x3 = (x->ne[0] == channels && x->ne[1] == n_seq_tokens && x->ne[2] == n_seqs) ? x
                     : ggml_reshape_3d(ctx0, x, channels, n_seq_tokens, n_seqs);
    ggml_tensor * y  = ggml_dconv_causal(ctx0, state, x3, w, dilation, apply_silu);
    res->add_fused_node({LLM_FUSED_OP_DCONV_CAUSAL, y, il});

    // the conv (and the gather of the old history it reads) must come before the store into the same cache cells: the store
    // does not depend on them, so without this it was ordered first and the conv read the new history (dsK: KLD 0.39)
    ggml_build_forward_expand(gf, y);

    // the new history: the last hist tokens, time-major as the cache stores them
    ggml_tensor * last = ggml_transpose(ctx0, ggml_view_3d(ctx0, x3, channels, hist, n_seqs, x3->nb[1], x3->nb[2],
            (size_t) (n_seq_tokens - hist) * x3->nb[1]));
    const size_t row_size = conv_states_all->nb[1];
    ggml_tensor * cell = ggml_view_2d(ctx0, conv_states_all, hist * channels, n_seqs, row_size, inp->mctx->get_head() * row_size);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, last, cell));
    return y;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb ? mctx_hyb->get_attn() : nullptr);

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    // without memory, the ubatch is one sequence
    const int64_t n_seqs       = inp ? ubatch.n_seqs : 1;
    const int64_t n_seq_tokens = inp ? ubatch.n_seq_tokens : ubatch.n_tokens;

    ggml_tensor * w = model.layers[il].ple_conv1d;
    // Qwen3.8-Flash-Next's NVFP4 file keeps it in BF16; the depthwise convolutions take F32 and F16 (40 k values, a few us)
    if (w->type == GGML_TYPE_BF16) w = ggml_cast(ctx0, w, GGML_TYPE_F32);

    // prefill: the direct dilated conv with the silu folded in, [hc_dim, n_seq_tokens, n_seqs]
    static const bool dconv_ple = !(getenv("LLAMA_DCONV_PLE") && atoi(getenv("LLAMA_DCONV_PLE")) == 0);   // =0: the delta-net only
    ggml_tensor * direct = dconv_ple && inp ? build_dconv(inp, inp->mctx->get_p_l(il), normalized, w, hist, (int) dil, hc_dim, true, il) : nullptr;
    if (direct) {
        ggml_tensor * conv_out = ggml_reshape_3d(ctx0, direct, n_embd, hc, n_tokens);
        cb(conv_out, "ple_conv_out", il);
        return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
    }

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp ? inp->mctx->get_p_l(il) : nullptr,
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    ggml_tensor * conv_out;
    if (cparams.fused_conv_2d_dw) {
        // each channel is an image of one row, so the direct depthwise conv does the whole convolution in one op
        ggml_tensor * img = ggml_reshape_4d(ctx0, padded, padded->ne[0], 1, hc_dim, n_seqs);
        ggml_tensor * knl = ggml_reshape_4d(ctx0, w, kern, 1, 1, hc_dim);
        ggml_tensor * y   = ggml_conv_2d_dw_direct(ctx0, knl, img, 1, 1, 0, 0, dil, 1);
        res->add_fused_node({LLM_FUSED_OP_CONV_2D_DW, y, il});

        // [n_seq_tokens, hc_dim, n_seqs] -> [hc_dim, n_seq_tokens, n_seqs]
        conv_out = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_3d(ctx0, y, n_seq_tokens, hc_dim, n_seqs)));
    } else {
        // some backends have no dilated depthwise conv, so they keep the im2col + mul_mat form
        ggml_tensor * padded2 = ggml_reshape_3d(ctx0, padded, padded->ne[0], 1, hc_dim * n_seqs);
        ggml_tensor * kshape = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kern, 1);
        ggml_tensor * im = ggml_im2col(ctx0, kshape, padded2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
        ggml_tensor * x = ggml_reshape_4d(ctx0, im, kern, n_seq_tokens, hc_dim, n_seqs);
        ggml_tensor * y = ggml_mul_mat(ctx0, w, x);
        y = ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3));
        conv_out = ggml_reshape_3d(ctx0, y, hc_dim, n_seq_tokens, n_seqs);
    }

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
