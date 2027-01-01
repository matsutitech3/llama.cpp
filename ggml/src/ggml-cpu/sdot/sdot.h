#pragma once
// A64FX (SVE-512) W4A8 SDOT path for q4_0 weights: extra CPU buffer type, enabled with env GGML_SDOT_Q4=1.
// Tile layout "T16x32" (256 B = one A64FX cache line per 16 rows x 32 K), see a64fx/bench/sdot_q4.c.
#include "ggml-backend.h"
#ifdef __cplusplus
extern "C" {
#endif
// nullptr when not compiled for SVE-512 or when GGML_SDOT_Q4 is not set to a non-zero value
ggml_backend_buffer_type_t ggml_backend_cpu_sdot_buffer_type(void);
// prefetch the weights of a MUL_MAT / MUL_MAT_ID node into this thread's CMG L2 (thread 0 excluded); returns lines issued
long ggml_sdot_prefetch(const struct ggml_tensor * op, int ith, int nth);
// run-ahead stream (GGML_RA=KB per thread): the weights that a thread reads in a one-token graph, in order, requested that far ahead across matrices,
// layers and tokens. begin / add / end build the calling thread's list from the graph; 
bool ggml_sdot_ra_on(void);
bool ggml_sdot_ra_begin(uint64_t uid, int nth);   // false: the list of this graph is there already
void ggml_sdot_ra_add(const struct ggml_tensor * gate, const struct ggml_tensor * up, int ith, int nth);
void ggml_sdot_prefetch_start(const struct ggml_tensor * op, int ith, int nth, int lines);   // the first lines this thread reads of a one-token matvec
// Decode (one token) gate + up + SwiGLU as ONE node, for a pair of sdot-converted q4_0 weights (dense MUL_MAT or MUL_MAT_ID) that share
// their input: the two matmuls and the GLU become one pass, one barrier; only the SwiGLU result is written (into glu's buffer).
struct ggml_compute_params;
bool ggml_sdot_glu_eligible(const struct ggml_tensor * gate, const struct ggml_tensor * up, const struct ggml_tensor * glu, int nth);
bool ggml_sdot_batchable(const struct ggml_tensor * op, int nth);   // barrier-free decode MUL_MAT / MUL_MAT_ID (batchable)
void ggml_sdot_glu_compute(const struct ggml_compute_params * params, struct ggml_tensor * gate, struct ggml_tensor * up, struct ggml_tensor * glu);
// Decode MUL_MAT whose input is SILU(x * s): x (one F32 row of K values) is read raw and SILU(x * s) is applied while the
// activations are quantized, so the SCALE and SILU nodes in front of it need no pass of their own. Results are bit-identical
// to SCALE -> SILU -> MUL_MAT (same SVE silu, exact scale). Call on every thread; returns without work when not eligible.
// Static decode engine, stage 1: one MoE FFN sublayer at decode (one token) as a single persistent pass over nth threads
// instead of ~15 graph nodes with full barriers. Four CMG groups: every thread quantizes x itself; phase A splits the router rows
// and the shared expert's gate/up tiles by bytes over all threads; one global sync; every thread does the softmax / top-k itself;
// phase B: CMG g takes routed experts g, g+4 (gate/up + SwiGLU), prefetches its down tiles, syncs within the CMG only; phase C:
// down projections into a per-CMG partial (the shared expert's down tiles split over all threads); one global sync; phase D sums.
struct ggml_sdot_moe_layer {
    const struct ggml_tensor * router;                       // F32 [K, E]
    const struct ggml_tensor * gate, * up, * down;           // SDOT [K, F, E], [K, F, E], [F, K, E]; up NULL: gate is the merged
                                                             // gate_up [K, 2F, E] (gate rows [0, F), up rows [F, 2F))
    const struct ggml_tensor * sh_gate, * sh_up, * sh_down;  // SDOT [K, Fs], [K, Fs], [Fs, K]; or NULL
    const struct ggml_tensor * sh_gate_inp;                  // F32 [K]: y += sigmoid(sh_gate_inp . x) * shared expert; or NULL
    int   n_used;
    float w_scale;                                           // routed weights: softmax over the selected (normalized) times this
    // optional hc combine fused into the last phase (FFN half node): comb_dst[s][i] = y[i] * 2 sigmoid(comb_inj[s] / comb_hc)
    // + comb_res[s][i] for the hc streams s; y is then not written. comb_dst NULL: plain y
    const struct ggml_tensor * s_gate, * s_up, * s_down;     // factors of the experts' weights (F32 [E] or [1]), or NULL
    int tp;                                  // 1: the experts are this node's share of the hidden units; the output is summed over the nodes
    const float * comb_res; float * comb_dst; const float * comb_inj; int comb_hc;
};
struct ggml_sdot_moe_ctx;
struct ggml_sdot_moe_ctx * ggml_sdot_moe_ctx_new(int nth);
void ggml_sdot_moe_ctx_free(struct ggml_sdot_moe_ctx * c);
// every thread ith in [0, nth) calls this for the same token; y [K] complete when it returns on every thread
void ggml_sdot_moe_decode(struct ggml_sdot_moe_ctx * c, const struct ggml_sdot_moe_layer * L, const float * x, float * y, int ith);
// the ctx's global barrier, for callers driving their own threads
void ggml_sdot_moe_barrier(struct ggml_sdot_moe_ctx * c, int ith);
void ggml_sdot_moe_prof_print(struct ggml_sdot_moe_ctx * c);   // GGML_MOE_PROF=1: per-phase times
// the engine as a graph node: the internal op "ggml_internal_sdot_moe" (ggml_custom_4d with fun NULL), F32 [K, 1] =
// MoE FFN (+ gated shared expert) of src[0] (F32 [K, 1]). src: x, router, gate (or merged gate_up), down, sh_gate, sh_up, sh_down,
// sh_gate_inp, [up]; op_params[GGML_INTERNAL_OP_PARAMS] = n_used (i32), [+1] = w_scale (f32)
#define GGML_SDOT_MOE_OP_ID "ggml_internal_sdot_moe"
bool ggml_sdot_moe_op_supported(const struct ggml_tensor * op);
void ggml_sdot_moe_op_compute(struct ggml_tensor * dst, int ith, int nth);
// stage 2: the hc mix of one token as one node, the internal op "ggml_internal_sdot_hc_mix". src: x F32 [E, hc] (contiguous),
// w_norm F32 [E, hc], W_di SDOT [hc*E, n_lo + hc], W_up SDOT [n_lo, hc*E]. op_params[GGML_INTERNAL_OP_PARAMS] = hc, [+1] = n_lo,
// [+2] = rms eps (f32). dst F32 [E + hc]: the gated stream mean, then the raw inject logits.
#define GGML_SDOT_HC_MIX_OP_ID "ggml_internal_sdot_hc_mix"
// stage 3 (token engine), FFN half of a layer as one node, the internal op "ggml_internal_sdot_ffn_half": hc mix -> MoE FFN (+ gated
// shared expert) -> hc combine. src (9, the most a custom op takes): x F32 [E, hc] (residual streams), hc W_di [hc*E, n_lo + hc],
// hc W_up, router, gate_up (merged) or gate, down, sh_gate, sh_up, sh_down (or the last three NULL). op_params[GGML_INTERNAL_OP_PARAMS]
// = n_used, [+1] = w_scale (f32), [+2] = rms eps (f32), [+3..+4] = const struct ggml_sdot_ffn_half_extra * (model lifetime): the
// weights past the 9 sources. dst F32 [E, hc]: the new streams
struct ggml_sdot_ffn_half_extra {   // same layout as the copy in src/models/qwen4exp.cpp
    const struct ggml_tensor * sh_gate_inp;   // F32 [E] or NULL
    const struct ggml_tensor * hc_norm;       // F32 [E, hc]
    const struct ggml_tensor * up;            // separate expert up (gate in src 4), or NULL with merged gate_up
    // the next engine node's hc mix weights (W_di, W_up), or NULL: requested into L2 at the end of this node (GGML_HC_NEXT_PF)
    const struct ggml_tensor * next_wd, * next_wu;
    // factors of the expert gate, up and down weights (NVFP4: the ".scale" tensors), F32 [n_expert] or [1]; or NULL
    const struct ggml_tensor * s_gate, * s_up, * s_down;
    int64_t tp;                            // as in ggml_sdot_mixer_extra
};
#define GGML_SDOT_FFN_HALF_OP_ID "ggml_internal_sdot_ffn_half"
bool ggml_sdot_ffn_half_op_supported(const struct ggml_tensor * op);
void ggml_sdot_ffn_half_op_compute(struct ggml_tensor * dst, int ith, int nth);
// stage 3 (token engine), the mixer half of a gated delta-net layer as one node, the internal op "ggml_internal_sdot_mixer": hc mix ->
// in_proj (qkv rows, then z) and beta/alpha -> causal conv over the conv state + SiLU (q, k L2-normalized) -> gated delta rule over the
// recurrent state -> gated RMS norm -> ssm_out -> hc combine. One token of each of NS sequences (x, dst [E, hc, NS], states [.., NS]). The two states (src 6, 7: views of the cache
// cell the token's states live in) are updated in place, as the separate nodes' stores into the same cell do.
// src: x F32 [E, hc] (residual streams), hc W_di, hc W_up, W_qkvz SDOT [E, n_qkv + Hv*S], beta/alpha SDOT or F32 [E, 2*Hv] (beta rows,
// then alpha rows), ssm_out SDOT [Hv*S, E], conv state F32 [(d_conv-1)*n_qkv] (channel-major, d_conv-1 values per channel), recurrent
// state F32 [S*S*Hv]. op_params[GGML_INTERNAL_OP_PARAMS] = Hk, [+1] = Hv, [+2] = S, [+3] = rms eps (f32), [+4..+5] = const struct
// ggml_sdot_mixer_extra * (model lifetime). dst F32 [E, hc]: the new streams
struct ggml_sdot_mixer_extra {   // same layout as the copy in src/models/qwen4exp.cpp
    const struct ggml_tensor * hc_norm;    // F32 [E, hc]
    const struct ggml_tensor * dt;         // F32 [Hv]
    const struct ggml_tensor * a;          // F32 [Hv] (-exp(A_log))
    const struct ggml_tensor * conv_w;     // F32 [d_conv, n_qkv]
    const struct ggml_tensor * norm_w;     // F32 [S]
    const struct ggml_tensor * next_wd, * next_wu;   // the next engine node's hc mix weights, or NULL (GGML_HC_NEXT_PF)
    int64_t tp;                            // 1: the weights are this node's share, the output is summed over the nodes (ggml-xgroup.h)
};
#define GGML_SDOT_MIXER_OP_ID "ggml_internal_sdot_mixer"
bool ggml_sdot_mixer_op_supported(const struct ggml_tensor * op);
void ggml_sdot_mixer_op_compute(struct ggml_tensor * dst, int ith, int nth);
// The mixer half for 1..4 tokens with delta-net rollback by replay (MTP / speculative verification, cparams.rs_replay): the cache
// cell keeps one committed state, the conv history as [window | pending] (channel-major columns of n_qkv: d_conv-1 window columns,
// then n_pend pending columns) and the inputs of the last ubatch's tokens (k after L2, v, the log gate, beta). The node first replays
// the rep_n kept pending tokens (state only), then runs its own T tokens, as ggml_gated_delta_net_ext and the conv-history store do:
// keep (2 <= T <= n_pend): the state after the replay is committed, the new tokens' inputs stay pending; else the final state.
// src: 0..5 as the one-token node (x F32 [E, hc, T]), 6 conv history F32 [n_qkv * (d_conv - 1 + n_pend)], 7 recurrent state F32
// [S*S*Hv], 8 rep_n I32 [1] (ggml_custom takes 9 sources: the pending caches are in the extra). op_params as the one-token node,
// [+4..+5] = const struct ggml_sdot_mixer_rp_extra *, [+6] = n_pend, [+7] = the cell index (head) of the pending caches. dst F32 [E, hc, T]
struct ggml_sdot_mixer_rp_extra {   // same layout as the copy in src/models/qwen4exp.cpp
    const struct ggml_tensor * hc_norm, * dt, * a, * conv_w, * norm_w;   // as ggml_sdot_mixer_extra
    const struct ggml_tensor * spk;    // pending k cache F32 [S*Hk*n_pend, cells] (k after L2)
    const struct ggml_tensor * spv;    // pending v cache F32 [S*Hv*n_pend, cells]
    const struct ggml_tensor * spgb;   // pending gates, then betas F32 [Hv*2*n_pend, cells]
    int64_t no_pend_store;             // 1: leave the pending inputs alone (LLAMA_MIXER_HALF=2 shadow node)
    int64_t keep_min;                  // tokens from which a node keeps its new tokens pending: 2, or 1 (LLAMA_RS_KEEP1); 0 = 2
    int64_t tp;                        // as in ggml_sdot_mixer_extra
};
#define GGML_SDOT_MIXER_RP_OP_ID "ggml_internal_sdot_mixer_rp"
bool ggml_sdot_mixer_rp_op_supported(const struct ggml_tensor * op);
void ggml_sdot_mixer_rp_op_compute(struct ggml_tensor * dst, int ith, int nth);
// the engine context of nth threads: print its GGML_MOE_PROF phase profile, or reset it
void ggml_sdot_engine_prof(int nth, int reset);
// prefill kernel issue-mix microbenchmark (L1-resident): ns per call of one 16-row tile x 8 tokens x nb 32-blocks
double ggml_sdot_kern_bench(int variant, int md, int nb, int reps);
int ggml_sdot_kern_bench_tokens(int variant);
void ggml_sdot_pair_bench(int mode, const uint8_t * const * wq, const uint16_t * const * ws, int n, const uint8_t * xr, int nb, float * out);   // bench-tok1
bool ggml_sdot_hc_mix_op_supported(const struct ggml_tensor * op);
void ggml_sdot_hc_mix_op_compute(struct ggml_tensor * dst, int ith, int nth);
bool ggml_sdot_xsilu_eligible(const struct ggml_tensor * mm, const struct ggml_tensor * x, int nth);
void ggml_sdot_xsilu_compute(const struct ggml_compute_params * params, struct ggml_tensor * mm, const struct ggml_tensor * x, float s);
int ggml_sdot_tp_count(void);
double ggml_sdot_tp_bench(int i, long reps, int * n, int * ld, int * up);

#ifdef __cplusplus
}
#endif
