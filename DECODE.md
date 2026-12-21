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
