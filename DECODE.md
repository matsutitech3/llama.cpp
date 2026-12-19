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
