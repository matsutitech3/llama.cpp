# Decode and bench-vs-server (Snapdragon X2 Elite Extreme, iq4nl-d4 hybrid, production flags)

All numbers measured on the laptop loop, 2026-12-20. tok/s.

## Decode vs context depth (llama-bench tg128)
| depth | base | fast top-k build |
|---|---|---|
| 0 | 47.1 | |
| 4K | 42.3 | |
| 16K | 40.1 | |
| 32K | 37.9 | 37.3 |
| 64K | 32.5 | 31.0 |

Bench noise is about +-5%. The op profile resolves what end-to-end cannot:
TOP_K fell from 48.4 ms to 9.3 ms per 64 tokens at 32K (about 0.6 ms/token saved), greedy output identical.

## 32K op profile (per 64 tokens, thread 0)
FLASH_ATTN_EXT 114 ms, TOP_K 48 ms, GET_ROWS (pooled gather) 36 ms, TOP_K_MASK 14 ms, LIGHTNING_INDEXER 12 ms, FILL 3 ms.

## Bench vs server (2047-token prompt, 3 reps)
| preset | server pp | bench tg | server tg |
|---|---|---|---|
| prod | 305.3 | 41.7 | 42.5 |
| np1 | 304.7 | 45.1 | 40.5 |
| nosamp | 304.0 | 46.2 | 45.0 |
| prio | 307.0 | 44.6 | 44.8 |
| poll | 304.3 | 44.1 | 44.4 |
| c32k | 304.4 | 46.0 | 44.7 |
| bs (backend sampling) | 307.0 | 42.3 | 45.3 |
| warm2 (2 heavy warm-up rounds) | 306.1 | - | 39.6, 44.5, 44.6 |

Deep context in the server: 38.65 at 31K, 35.5 at 60K (bench 37.9 and 32.5 at 32K and 64K).

## Findings
- No steady-state server slowdown versus bench on this laptop (server within -3%..+7% of bench, inside noise).
- The first decode after server start is 5-10% slower (36-41 vs 44-45); it stays slow even after a prefill, so it is a load/cold-start effect, not post-prefill throttling.
- Decode right after a GPU prefill is not slower (recover test: 44.2-45.4).
- Untested: Windows Best-performance overlay (llmx bench -BestPerf) vs Balanced for deployment.

## Verdicts
keep: fast top-k (CPU, default on). revert: lut0, lut2, lut3, pf1, pf2, pd, tab (LUT4, exact but 210.6 vs 323.7). discarded: fused gather (slower).

## Power overlay A/B (Balanced vs Best performance, overlay restored afterwards)
| test | Balanced | Best performance |
|---|---|---|
| llama-server decode, prod preset (steady) | 44.62 | 44.58 |
| llama-server first decode after start | 39.8 | 40.5 |
| llama-bench decode, depth 0 | 45.07 | 46.55 |
| llama-bench decode, depth 32K | 35.23 (sd 2.2) | 38.15 (sd 0.9) |
Conclusion: the overlay does not explain a server-vs-bench gap (server decode identical); it helps llama-bench decode by about 3% at depth 0 and about 8% at 32K (noisy).

## lm_head Q6_K -> Q5_K (output.weight only, separate model copy, production untouched)
| metric | Q6_K (production) | Q5_K |
|---|---|---|
| KLD (2 chunks, 16K) | 0.005978 | 0.006868 (+14.9%) |
| top-1 agreement | 98.334% | 98.157% |
| bench decode depth 0, two paired runs | 44.55, 45.45 | 47.08, 46.75 (+4.2%) |
| bench decode depth 32K | 37.9 | 37.88 |
| server decode (steady) | 44.6 | 44.4 |
| bench prefill pp2048 | 322.6 | 272.5 (-15%) |
| server prefill | 307.0 | 259.7 (-15%) |
| greedy 80-token text | identical | identical |
Verdict: reject. Prefill drops 15%, server decode does not improve, KLD rises 15%.
(A first copy of the model was corrupt: 32-bit fseek in my copy tool. Its numbers were discarded; the second copy was verified tensor-by-tensor against the original.)

## Prefill: ub cliff, token tile, lazy mode (2026-12-20, laptop busy/slow during these runs: absolute numbers 10-25% below the morning ones, only pairs are comparable)
- Why -ub 2048 is slower than 1024 (GPU kernel profile, pp2048, current source): total GPU time 12.59 s at ub 1024 vs 14.09 s at ub 2048. The old concat kernel cliff is fixed (concat_b4_t1: 0.9 ms vs 8.9 ms per call, was 57 ms). The rest is spread over every kernel, elementwise ones included (moe_reorder +63%, hc_pre/post +60%, silu +117% for the same total elements), i.e. a cache-capacity effect of the larger activations. GEMM time itself does not shrink with a bigger batch (cpul dense+MoE 8.5 s vs 9.0 s), so bigger ub cannot help. pp4096 end to end: ub1024 283/267, ub2048 214/213, ub4096 does not allocate.
- Where the GPU time goes at ub 1024: dense cpul GEMM 38.8% (attn_qkv_gate 12288x2048 alone 2.0 s, 17 ms per call), MoE cpul GEMM 28.8%, gated_delta_net 9.1%, everything else under 2.2% each.
- Dense token tile 64 (acc[64], decode amortized over 64 tokens): 153 and 178 tok/s vs 250 and 230 for tile 32 on the same exe. Reject (register spill). Code reverted, not pushed.
- Slow first decode after server start is not lazy-mode page-in: with --lazy-mode off the first decode is still slow (28.6 and 33.5 vs 43.4 and 40.3 afterwards; lazy on 37.4 then 43.5). Runs were noisy; pp numbers in the last three runs are prefix-cache hits and are ignored.

## Dense kernel weight decode: float-scale epilogue (CPUL_FSC)
Dense iq4_nl GEMM with the per-token scale table kept as float in LDS and an fma epilogue (bias is a compile-time 0 for iq4_nl): 112.2 tok/s vs 229.9 and 227.3 for the half-scale reference (same exe, pp2048, laptop slow at the time, pairs only). Reject, code reverted, not pushed. Dense GEMM is 38.8% of GPU time at ub 1024; every variant tried on it (LUT forms, prefetch, pre-decode, LDS table, 64-token tile, float epilogue) is slower than the production kernel.

## Context caching and bench-vs-server settings (A64FX notes mapped to the Snapdragon fork, 2026-12-20, no laptop access)

Read from the A64FX OpenMP dialog (branch a64fx-base, FX700) and from tools/server/server-context.cpp of this fork. No new measurements here.

A64FX findings that carry over:
- Production server there: `-b 2048 -ub 1024 -bs` (backend sampling), no MTP, default context checkpoints. With these flags server decode equals llama-bench decode. Later chat turns reuse about 99% of the prompt (prefill 2.7 s -> 0.25 s).
- Their server-vs-bench step cost differed by about 2.4 ms per step against llama-speculative-simple, and MTP halved prompt speed. We found no steady decode gap on this laptop (DECODE.md, -3% to +7% across 8 presets), so the open item here is the first decode after server start (5-10% slower).

How reuse works for this model (hybrid gated-delta-net, recurrent state cannot be trimmed):
- A cached prefix is reused only from a context checkpoint. Checkpoints are made 4 and ub+4 tokens before the end of each prompt, at the last user-message start, and otherwise at least `--checkpoint-min-step` (default 8192) tokens after the previous one; at most `--ctx-checkpoints` (default 32) per slot, oldest evicted. Checkpoint creation logs only at `-lv 4`.
- Without a usable checkpoint the log says "forcing full prompt re-processing due to lack of cache data": the whole prompt is prefilled again.
- Consequence for a chat client: the reply tokens are not in the next prompt's checkpoint (checkpoints stop 4 tokens before the end of the previous PROMPT), so every turn re-evaluates at least the previous reply plus the new user text, and a client that edits earlier messages falls back to the last checkpoint before the edit.
- Prompt end handling splits the last tokens as [.., ub, 4]: one extra 4-token decode graph per request (small, but a prefill difference between bench and server).
- `--cache-ram` (default 8192 MiB) keeps whole slot states in host RAM for conversations that lose their slot; with -np 4 --kv-unified and 4 or fewer chats it should not engage.

Laptop test prepared: `scripts/srv-cache.ps1` (client only, run against the already started `.\llmx qwen4q4`). Expected runtime about 5 min. Gate: scenario A turns 2 and 3 should show prompt_n near TurnTokens and cache_n near the rest.

### Prompt-cache test, own server with production flags (2026-12-20 22:27-22:37 JST, AC, loop jobs srv-cache2 and srv-cache3)

Model iq4nl-d4, hybrid GPU prefill + CPU decode, `-np 4 --kv-unified -c 262144 -ub 1024`, prompts from kld-corpus.txt with a per-run unique header so no earlier cached prompt can match. 4000 corpus-token turns (about 5.5k model tokens).

| Request | prompt_n evaluated | cache_n reused | prompt_ms | tok/s |
|---|---|---|---|---|
| cold control, random words | 5079 | 0 | 18397 | 276 |
| A turn 1 (cold) | 5560 | 0 | 21750 | 256 |
| A turn 2 (prefix extension) | 5640 | 5556 | 23980 | 235 |
| A turn 3 (prefix extension) | 5822 | 11192 | 26067 | 223 |
| B chat 1 first request | 6120 | 0 | 23029 | 266 |
| B chat 2 first request | 5839 | 0 | 21246 | 275 |
| B chat 1 second request (after chat 2 ran) | 6390 | 6116 | 26928 | 237 |
| B chat 2 second request | 5869 | 5835 | 26385 | 222 |
| C: turn 2 of A with the last 200 chars edited | 1002 | 10168 | 4722 | 212 |

- Prefix reuse works, also for two interleaved chats (slot affinity holds with -np 4 --kv-unified) and for an edited tail: the server resumes from the checkpoint 1028 tokens before the end of the previous prompt and evaluates about 1000 tokens (4.7 s) instead of about 45 s.
- Tokens evaluated per turn exceed the new text by about 80 (previous reply plus the 4-token checkpoint offset). Cost of an edit: always at least about 1000 tokens, about 4-5 s.
- Cold server prefill at 5k context is 256-276 tok/s, 223-237 tok/s for the evaluated tokens at 5-11k depth (attention cost grows), against 323 tok/s llama-bench at pp2048 depth 0.
- RAM: server working set 29.4 GB before and 32.4 GB after; free RAM fell from 7.8 to 3.6 GB over the test (checkpoints, KV, page cache).
- Production server (llmx, port 8082, 2026-12-21 09:44 JST, same script with unique header, 4.5 min) agrees with the loop server within about 3% on every row: cold control 282 tok/s (5121 tokens), A turn 2 reused 5555 and evaluated 5640 (249 tok/s), A turn 3 reused 11191, B second requests reused 6115 and 5834, edited tail reused 10167 and evaluated 1002 in 4.6 s. Server working set 29.2 -> 32.5 GB, free RAM 5.6 -> 3.6 GB. So caching and prefill behave the same in production as in the loop's own server.
- Unexplained: the first run against llmx without the unique header reported 8000-22000 tok/s with cache_n 0 on prompts that should have been cold. It did not reproduce once every prompt carried a unique header; most likely those corpus slices had been served before and were restored without being counted in cache_n.

## Production update cpu40 -> cpu60 (2026-12-21)

Candidate cpu60 = fork exp-smalln 0e1ee6a72 (18 builds after production cpu40, d66e05a; includes fast top-k selection for long rows, GGML_CPU_TOPK_FAST=0 disables). Installed into C:\llama-hybrid on 2026-12-21 11:38 JST (previous build kept in C:\llama-hybrid-prev, install-hybrid.ps1 -Rollback restores it). Loop jobs c59-*, c60-*; model iq4nl-d4, gather 0 (as production), A/B interleaved, laptop on AC.

| Test | cpu40 (production) | cpu60 (installed) |
|---|---|---|
| pp2048 depth 0, llama-bench (tok/s, 13 / 2 runs) | 301.8-311.4 | 313.7, 314.1 |
| decode depth 0 (tok/s, 2 + 2 runs) | 39.2, 39.4 | 39.1, 38.6 |
| decode depth 32768 (tok/s, 2 runs each, drift between runs) | 32.9, 38.2 | 33.8, 39.3 |
| server, prod flags, 2047-token prompt: pp / tg (tok/s) | 289.1 / 43.8 | 293.7 / 44.1 |
| KLD vs reference (rule: <= 0.00718 + 5e-4) | 0.006295 | 0.006139 |
| greedy text, 80 tokens | identical to cpu58 | identical |
| cold prefill in the cache test (5k tokens, server) | 276-282 (llmx) | 308.8 |

Prompt cache behaviour is unchanged (turn 2 reuses 5557 of 5640 tokens, interleaved chats 6117 and 5836, edited tail 10169 reused / 1002 evaluated).

Prefill regression found and fixed on the way. The first candidate (cpu59, b0315b3bb) measured 288-294 tok/s pp2048 against 302-311 for production. Bisect: top-k off 291-293 (not the cause); cpu58 dev baseline 286; tiled ssm_conv off 277-278 and register-tiled indexer off 283-285 (both help, keep); the cause was commit 2ff812b2c (12-16), which keeps FILL and REPEAT on the CPU in hybrid mode (a crash fix for LLAMA_HYBRID_MIN_TOKENS < 32). A build without it measured 317.5 and 319.9. Fix in 0e1ee6a72: pin them to the CPU only when LLAMA_HYBRID_MIN_TOKENS < 32 (the default is 32, so the default path is on the GPU again).

Notes: a 4K decode pair in the cpu60 round read 36.4 (cpu40) against 35.1 (cpu60), a single pair within the run-to-run drift seen in the other pairs; the first candidate round gave 37.7 against 37.0. Absolute decode numbers in this session (39-42 tok/s at depth 0) are below the 44-48 of the morning because of laptop conditions; the install check read 39.9 tok/s. The first attempts at the 32K, KLD and greedy-text jobs crashed (OpenCL kernel build / image allocation failed) while the user's llmx server held about 30 GB; they passed after llmx was stopped.

## Resident q8_0 dense weights (prefill) and A64FX-derived decode ideas (2026-12-21 afternoon)

Installed build: cpu60. All A/B runs interleaved in the dev loop on the same laptop state. The laptop ran about 12% slower than in the morning (decode 34-35 tok/s at depth 0 instead of 39), so only ratios are meaningful.

### Prefill: dense iq4_nl weights stored as q8_0 (test copy, production untouched)
Test model: attn_qkv_gate, attn_q, attn_output, ssm_out and ffn_{gate,up,down}_shexp (200 tensors, 778.6 MB as iq4_nl) requantized to q8_0 with `llama-swap-tensor` (patches/swap-tensor.cpp); model grows by 0.69 GB.

| Test | iq4_nl production model | dense q8_0 copy |
|---|---|---|
| pp2048 depth 0 (tok/s, 2 runs interleaved) | 295.2, 295.3 | 307.9, 309.6 (+4.6%) |
| decode depth 0 (tok/s) | 34.1 | 28.8 (-15%) |
| KLD vs reference (limit 0.00737) | 0.006139 | 0.007355 |

Result: +4.6% prefill for +0.7 GB. Not worth a prefill-only shadow copy: the gain is below the 8% effort bar, and the KLD is at the limit. The conversion recomputed the block scale (dequantize, then quantize); an exact conversion (same fp16 scale, int8 q = kvalues[idx], which fits in +-127) would be lossless and should remove the KLD increase, but it does not change the speed.

### Decode ideas from the A64FX port (no quality trade-off)
Profile of one decode token on cpu60 (thread 0, depth 0): compute 20.4 ms + barrier wait 5.6 ms. iq4_nl dense matmul 6.5 + 1.9 wait, iq4_nl MoE 4.2 + 1.0, lm_head q6_K 3.2, q6_K MoE 1.2, gated delta net 1.1, router f32 0.7, everything else (UNARY, HC, RMS_NORM, ADD, MUL, SCALE, ARGSORT, ...) about 3 ms. The CPU backend already runs tiny ops in serial segments, fuses RMS_NORM+MUL and GDN+state copy, and prefetches weights with a fixed chunk schedule.

| Build | Change | depth 0, tok/s, interleaved vs cpu60 |
|---|---|---|
| c61 | per-thread quantization of the activation row in the repack matmul (drops the barrier after thread 0 quantized it) | 34.4, 35.2 vs 34.1, 34.3 (+1.7%, noise) |
| c62 | c61 plus the same for MUL_MAT_ID | 34.5, 34.7 vs 34.7, 35.0 (-0.7%) |
| c63 | fused 7-ADD expert sum (bit-identical, serial segments) plus partial_sort for the MoE top-8 argsort | 35.3, 34.3, 35.1, 34.6 vs 35.2, 34.9, 34.3, 31.1(outlier) ; mean 34.8 vs 34.8 |
| c61, c62 depth 32K | | 30.0 vs 30.9, 29.9 vs 29.6 (no change) |

Nothing reaches the +1.5% gate. The op profile explains why: removing a barrier moves time from compute to wait, so the wait is load imbalance between threads and not barrier latency. The ops removed (ADD 0.32 ms, ARGSORT 0.23 ms per token) are about 2% of a token together and below run-to-run noise (sd about 1.5% per run). The diff is kept in patches/c61-c63-no-gain.diff and is not in exp-smalln.

Remaining decode headroom is in memory streaming efficiency (matmuls read 115-136 GB/s against a measured 170 GB/s CPU ceiling) and in the quality-trade-off items (q6_K/q8_0 expert layers 1.4 ms, f32 router 0.4 ms, lm_head q5_K).

### Quality-trade-off items (test copies, production untouched; loop jobs qt-*)
Test models: `exp4` = all q6_K and q8_0 expert tensors requantized to iq4_nl (no imatrix; q4_0 MTP block left alone); `routbf16` = f32 router `ffn_gate_inp` converted to bf16. Built with `llama-swap-tensor` (patches/swap-tensor.cpp), cpu60 build, hybrid mode.

| Model | KLD (limit 0.007374; production 0.006139) | decode depth 0, tok/s | pp2048, tok/s |
|---|---|---|---|
| production iq4nl-d4 | 0.006139 | 38.50, 36.57 (noisy) | 303.5, 313.6 |
| exp4 (experts to iq4_nl) | 0.009151 | 38.96, 39.83 | 302.6 |
| routbf16 | 0.011541 | 38.81, 38.64 | 313.3 |

Both fail the KLD rule (+49% and +88% over production), so no further timing was run: the decode gains (about +3-5%, inside the noise of the production pair) cannot be used. The q6_K/q8_0 expert layers are there for a reason (they were chosen per layer), and the f32 router matters more than its size suggests: rounding its logits to bf16 changes expert selection. Both ideas are rejected; production recipe stays iq4nl-d4 with the f32 router and the mixed expert types.

### A64FX chunked-GDN prefill: assessed, not built (2026-12-21 evening)
The A64FX port lists a chunked gated-delta-net prefill as its largest remaining prefill item. Laptop GPU profile (pp2048, ub 1024, current source, prof3/ub1024): total 12.59 s; dense cpul GEMM 38.8%, MoE cpul GEMM 28.8%, gated_delta_net 9.1% (120 calls, 9.58 ms each, about 0.45 TFLOPS effective), every other kernel under 2.3%. Even a 2x faster GDN saves at most 4.5% of GPU time at depth 0 and less at depth (the recurrence cost is depth independent while attention grows), below the 8% effort bar and a high-risk new OpenCL kernel. The small ops that fusion could touch (rms_norm_mul, hc_pre/post, quant_a, moe_reorder) sum to about 9% and a fusion saves a fraction of that (about 1.6% for norm+quantize). Not built. The other A64FX items (PLE row cache, LLIO emulation, NUMA interleave, MoE engine node, CMG barrier) are Fugaku-specific or already measured here.

### Core switch ON, decode depth 0 (cpu60, high performance mode, 22:32 JST, AC 79%)
llama-core-switch window ON (Office/Chrome/Edge/... pinned to cores 0-5): tg 45.51, 45.04, 45.19 tok/s (sd 0.24-0.37 within run). Earlier the same day in high performance mode with the switch OFF: 43.77, 41.68, 42.77. Cross-time comparison (+5.6%), not interleaved; an interleaved ON/OFF pair needs the window toggled by hand.

### Core switch ON as administrator (system services pinned too), decode depth 0, cpu60, high performance mode (23:13-23:26 JST)
Clean runs (sd under 1.1): 44.02, 44.39, 44.11, 45.14, 44.64, 43.55, 44.68 (mean 44.4, with a per-process CPU sampler pinned to cores 0-5 running alongside), plus 45.19, 44.64, 44.49 and 42.19 without the sampler. Two further runs were disturbed (34.94 sd 5.5, 36.21 sd 4.2); the cause was not found: a later sampler (busiest non-llama process per second) showed only chrome, claude, msedgewebview2 and Task Manager bursts, all on the slow cores, and none of the seven sampler runs repeated it. Reference points the same day: switch OFF 42.8 (3 runs), switch ON as a normal user 45.2 (3 runs). So pinning the system services adds nothing measurable beyond the app pinning; the gain over OFF is about +4 to +5% and is not an interleaved result.

### Server bench, production preset, cpu60, admin core switch ON, high performance mode (23:38-23:42 JST, loop jobs sw-srv-a/b)
2047-token prompt, 3 reps each: run a pp 322.3 / tg 43.6 (pp reps 315.3, 322.5, 322.3; tg reps 43.0, 44.1, 43.6); run b pp 320.0 / tg 44.6 (pp reps 317.6, 320.0, 320.4; tg reps 43.4, 44.6, 44.7). Same preset earlier today: 11:35 pp 293.7 / tg 44.1; 16:25 (Balanced mode, switch off, apps running) pp 285.9 / tg 35.2. Prefill is +9 to +12% over both earlier runs; decode matches the morning figure.

## Production crash, soak test and allocation fallback (2026-12-22)

Production `llama-server` aborted after 7 h 54 min with `GGML_ASSERT(0)` in `ggml_cl_mul_mat_f16_f32_adreno_xmem` (a failed small OpenCL allocation; the error code was lost in the truncated log). Reproduced with `scripts/soak.ps1` (160 unique 2K-token prompts, 4 slots, prompt cache on):

| build | result |
|---|---|
| cpu60 (before) | died at request 82, same assert; private memory 30.6 -> 38.6 GB then flat; free RAM 1-3 GB throughout; handles, GPU shared memory and commit flat |
| cpu60p (allocation fallback, fork commit 32234dea0) | 160/160 requests, server alive |

Conclusion: memory pressure, not a leak. Whether the fallback fired in the patched run was not checked. Speed gate (interleaved): control pp 307.1 / 308.1, tg 41.4 / 42.2; patched pp 307.8 / 308.3 / 310.0, tg 42.6 / 41.9 / 38.7 (one outlier): equal within noise.
Mitigations shipped: `--cache-ram 2048` in the new launcher (default is 8192 MiB), and an auto-restart supervisor (abort, or no `/health` for 3 minutes).

![soak memory](img/soak_memory.png)

Charts for the whole project are in `img/`; the packaged copy with explanations is `docs/oryon/RESULTS.md` on branch `exp-smalln` of the code fork.
