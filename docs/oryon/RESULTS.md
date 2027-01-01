# Measured results

Machine: Snapdragon X2 Elite Extreme, reported by Windows as X2E-94-100 (12 prime + 6 performance cores, Adreno X2-90), 48 GB, Windows 11 ARM64, AC power, December 2026.
Model: Qwen4-35B-A3B, `iq4nl-d4` (33.7 GB). Mode: GPU prefill + CPU decode on the 12 prime cores (`GGML_OPENCL_HYBRID=1`, `-t 12 -C 0x3ffc0`).
Every number below was measured on this one laptop by the authors, with interleaved A/B runs where a difference of a few percent matters. Run-to-run noise of `llama-bench` decode is about +-5%; treat smaller differences as noise.
The raw logs are in the `bench-results` branch of the fork (`state.jsonl`, `DECODE.md`, `CAMPAIGN.md`). Charts are generated from those logs only.
Nothing here has been measured on another chip (see [CONFIGS.md](CONFIGS.md)).

## Summary

| What | Value | Where measured |
|---|---|---|
| Prefill, 2048 tokens at depth 0 | 305-322 tok/s | llama-bench / server |
| Prefill, 2048 tokens at 64K depth | 224 tok/s (gather attention; 141 without) | llama-bench |
| Decode, depth 0 | 42-47 tok/s | server / llama-bench |
| Decode, 32K depth | 37.9 tok/s (server 38.7 at 31K) | llama-bench |
| Decode, 64K depth | 32.5 tok/s (server 35.5 at 60K) | llama-bench |
| Context | 262144 tokens, 4 slots, unified KV | production flags |
| Prompt-cache hit on a chat turn | about 99% of the previous prompt reused | server log |
| Quality (KLD vs the reference logits of our loop) | 0.0061 on our corpus; rule limit 0.0074 | llama-perplexity |

![decode vs depth](img/decode_vs_depth.png)

## Against upstream main (29 December 2026)

`llama-bench`, 2048-token prompts and 64-token answers, tok/s, same model file, Balanced power mode. Upstream is main at `876762ce4`. Hybrid values are from this version. Two runs each, upstream CPU and 128K one run.

| depth | upstream GPU write / read | upstream CPU write / read | this version GPU only write / read | this version hybrid write / read |
|---|---|---|---|---|
| 0 | 10.6 / 138 | 19.1 / 87 | 24.3 / 304 | 42.3 / 257 |
| 9K | 10.4 / 116 | 19.6 / 73 | 22.8 / 279 | 37.6 / 237 |
| 16K | 10.6 / 97 | 10.8 (low run) / 71 | 22.5 / 274 | 36.3 / 232 |
| 32K | 10.5 / 75 | 16.4 / 65 | 21.3 / 263 | 35.1 / 216 |
| 64K | 10.0 / 41 | 15.9 / 52 | 20.3 / 241 | 31.9 / 184 |
| 128K | - | - | 17.4 / 182 | 14.9 and 23.8 / 138 and 165 |

## Coding mode (`oryon-serve.ps1 -Code`)

MTP drafts with Unsloth's Q4_K drafter, up to 3 per round, paused by the server when they do not pay. 29 December 2026, this version, 80 requests over two server starts alternating two short file edits (up to 150 tokens): 58 tok/s on average, 79-95% of the drafts accepted. JSON 55-68 tok/s, a new Python class 33-49, prose 28-38 (one or two runs each); without drafts the same prompts gave 34-42.

## Fitting into 32 GB

Measured on the 48 GB laptop on 29 December 2026 with a helper program holding memory, so that only the stated amount was free when the server started. No real 32 GB machine was tested. Setup: 32K context, one chat, `-ub 512`; short chat requests plus one 4343-token prompt.

| Free RAM at start | Reads the 4343-token prompt | Writes | Notes |
|---|---|---|---|
| 34-36 GB (64K context, 4 chats) | 188-207 tok/s | 40-42 tok/s | full settings |
| 24.7 GB | 155-158 tok/s | 37-40 tok/s | all weights shared with the GPU |
| 22.6-24.7 GB, driver refuses memory | 109-126 tok/s | 23-32 tok/s | 2-4 GB of weights in plain memory |
| 20.5 GB | 23 tok/s | 5-17 tok/s | Windows swaps |

At 24-25 GB free the driver sometimes refuses and sometimes does not. Below about 23 GB a start or a request can still abort (2 of 8 runs); `oryon-serve.ps1` then restarts the server and keeps more GPU memory free.

## Which file is best (1 January 2027)

Same laptop and day, `llama-bench` read 2048 / write 128, tok/s, mean of two rounds; the two 4-bit files ran in turn, the low-bit files in separate runs. "Same next word" is the agreement with the high-precision file described below, on code / Japanese / a 32K-token technical text. Tasks: number solved of 624, thinking off.

| File | In memory | Empty context | 16K | Same next word, % | Tasks |
|---|---|---|---|---|---|
| iq4nl-d4 (default) | 22.2 GB | 343 / 43 | 312 / 39 | 93.1 / 88.1 / 88.6 | 553 |
| Unsloth UD-IQ4_NL | 21.6 GB | 389 / 35 | 300 / 33 | **95.9 / 92.0 / 92.0** | 550 |
| IQ3_XXS | 17.3 GB | 390 / 35 | 320 / 32 | 95.0 / 89.6 / 90.2 | 558 |
| IQ2_S | 14.0 GB | 387 / 36 | 334 / 34 | 93.6 / 86.8 / 85.3 | 549 |

The totals do not differ significantly, so the closer files show no gain in real answers of this kind. The default stays iq4nl-d4 because it writes fastest.

**Where the 4-bit file loses accuracy.** Its attention, hyper-connection and shared-expert layers are 4-bit. We put those layers back at higher precision, one group at a time (experts unchanged):

| iq4nl-d4 with | Extra memory | Empty context | Same next word, % |
|---|---|---|---|
| nothing changed | - | 332 / 43 | 93.1 / 88.1 / 88.6 |
| hyper-connections q8_0 | 0.2 GB | not measured that day | 93.8 / 88.6 / 88.9 |
| all shared layers as in IQ2_S (q4_K to q8_0) | 0.3 GB | 370 / 38 | 95.2 / 90.4 / 90.6 |
| all shared layers as in IQ3_XXS (q5_K to q8_0) | 0.5 GB | 345 / 36 | 95.8 / 91.6 / 91.1 |
| all shared layers q8_0 | 0.9 GB | not measured that day | 95.7 / 91.6 / 91.4 |

The same change does not help the smaller files: IQ3_XXS stayed at 94.9 / 89.8 / 89.9 and read 12% slower, IQ2_S fell to 93.4 / 85.9 / 84.0. These variants are not shipped; take UD-IQ4_NL instead.

## Experts on the SSD, for 16 GB (2 January 2027)

IQ2_S, 48 GB laptop with memory held back to about 10 GiB free, context 32K, SPCC (Silicon Power) NVMe SSD.

| | all in RAM | from the SSD |
|---|---|---|
| Same next word as the reference, code / Japanese / long text, % | 93.59 / 86.60 / 85.27 | 93.59 / 86.60 / 85.27 |
| Mean KLD | 0.0750 / 0.1263 / 0.3084 | 0.0750 / 0.1263 / 0.3084 |
| Tasks solved, of 624 | 549 | 549 |
| Python functions (164) | 152 | 153 |
| Japanese common sense (200) | 192 | 191 |
| Japanese reading (120) / maths (80) / long documents (60) | 93 / 65 / 47 | 93 / 65 / 47 |
| Speed in the task run: writing | 34 tok/s on code | 20 on average, 21 on code, 14 on long documents |

What the speed depends on:

| Change | Effect |
|---|---|
| GPU instead of CPU reads the prompt, next layers loaded meanwhile | 5K prompt 53-55 -> 153 tok/s, with the earlier attention switch (below) 219 |
| cache in memory shared with the GPU instead of plain memory, 5.9 GiB | writing 20 -> 28 tok/s |
| the matrices of one expert side by side in the file | one SSD read per missing expert instead of three |
| cache also uses the layer slots while the GPU is idle, 2.9 -> 4.5 GiB | writing 17 -> 21.5 tok/s |
| 2 MTP drafts | writing 12-17 tok/s: the drafter takes the cache's memory |

The SSD read 3.5-3.8 GB/s in 4 MiB blocks, 1.3 GB/s in scattered 336 KiB blocks and only 7,800 blocks/s of 4 KiB at any queue depth. During the 90-minute task run free RAM once reached zero, probably because of another program; writing fell to about 9 tok/s for a few minutes and recovered.

## Long prompts from 2K to 8K of context (2 January 2027)

The gathered form of the sparse attention used to start at 4 times the selection (about 8K tokens); below that the GPU ran the slow form. It now starts at 2 times. Through the server, batch 1024, two runs each in turn, tok/s:

| iq4nl-d4, 48 GB | 1K prompt | 5K prompt | 19K prompt |
|---|---|---|---|
| before | 185, 181 | 175, 180 | 212, 212 |
| **now** | 180, 181 | **230, 230** | **292, 295** |

Same next word as the reference: 93.2 / 88.3 / 88.5% (before: 93.1 / 88.1 / 88.5). `GGML_OPENCL_QSA_GATHER_RATIO=4` restores the old switch. Earlier benchmarks tested only 0 and 16K of context and missed this range.

## Agnes 3.1 Flash

1 January 2027, `Agnes-3.1-Flash-IQ4_XS.gguf` by Preyazz (experts iq4_xs, shared layers q8_0), same laptop, mean of two rounds:

| | Memory of the program | Empty context | 16K |
|---|---|---|---|
| all three copies of the loop | 25.7 GiB | 280 / 31 | 251 / 28 |
| **one copy (default)** | **22.0 GiB** | 296 / 31 | 273 / 29 |

One copy gives the same next word as three on 98.9% (code) and 97.5% (Japanese) of the tokens, with the same perplexity (1.979 and 1.977; 5.292 and 5.291). The small difference comes from the experts, which the importance matrix rounded differently in each copy; the other tensors are the same in every copy (we compared the first megabyte of each).

Drafts from the layer inside the file (`-Code`, up to 2 per step), writing speed through the server:

| Drafts per step | Code | Japanese maths |
|---|---|---|
| 0 | 30 | 30 |
| 1 | 38 | 34 |
| **2** | **45** | **36** |
| 2, short vocabulary | 47 | 31 |
| 3, short vocabulary | 52 | 28 |
| 4, short vocabulary | 49 | 28 |

Prose: 29 tok/s with drafts, 27 without (one request each).

Slimmer attention layers (q5_K and q6_K instead of q8_0) gave 316 / 33 against 300 / 30 and the same next word on 97.7% (code) and 95.4% (Japanese). The gain is too small to ship another file.

Tasks solved, same prompts and limits as for Qwen4 (the jsquad row is an exact match):

| Task | Agnes, thinking off | Qwen4 iq4nl-d4, off | Agnes, low | Qwen4 IQ3_XXS, low |
|---|---|---|---|---|
| Python functions (164) | 155 | 151 | 152 | 156 |
| Japanese common sense (200) | 180 | 186 | - | - |
| Japanese reading (120) | 95 | 96 | - | - |
| Japanese maths (80) | 67 | 68 | 67 | 72 |
| Questions on long documents (60) | 46 | 52 | 59 | 58 |
| Total | 543 of 624 | 553 | 278 of 304 | 286 |

Neither total differs significantly (p = 0.21 and 0.10). With low thinking Agnes wrote 35% more tokens per task. Tool use, images and long coding sessions were not tested.

## Low-bit files (Q2_K_XL, IQ3_XXS, IQ2_S)

31 December 2026, 48 GB laptop, hybrid mode, Unsloth's Dynamic v3.5 files, `llama-bench` read 2048 / write 128, one run after the other (tok/s). "Converted" is the output of `oryon-tune-model.ps1` without `-Original`:

| File | Read / write, empty context | Read / write, 16K | Mean KLD | Same first choice | Perplexity |
|---|---|---|---|---|---|
| iq4nl-d4 (4-bit, our default) | 261 / 41 | 252 / 36 | 0.041 | 95.5% | 1.677 |
| **IQ3_XXS** | 373 / 35 | 325 / 32 | **0.020** | 96.7% | 1.659 |
| **Q2_K_XL** | 410 / 38 | 351 / 34 | 0.027 | 96.3% | 1.658 |
| **IQ2_S** | 432 / 39 | 390 / 36 | 0.036 | 95.5% | 1.657 |
| IQ3_XXS converted | 388 / 40 | 354 / 35 | 0.037 | 95.8% | 1.679 |
| Q2_K_XL converted | 419 / 42 | 380 / 33 | 0.043 | 95.4% | 1.673 |
| IQ2_S converted (no recipe shipped) | 434 / 42 | 391 / 37 | 0.048 | 94.8% | 1.677 |

**Use the original files.** The conversion gains 8 to 12% in writing and costs most of the quality advantage. The numbers of 30 December (up to 29% faster reading) came from a laptop short of free memory and measured quality against our own 4-bit file, which hid the loss.

KLD is against a high-precision file made from bartowski's Q8_0 (experts q5_K, everything else q8_0, perplexity 1.656), on one 32K-token text; it is a small test. The speeds are the first of two rounds for the IQ3_XXS and Q2_K_XL rows and iq4nl-d4, because the laptop slowed down during the second (iq4nl-d4 reached 308 / 42 two hours earlier with more RAM free); IQ2_S is the mean of both. Before the GPU could read these types, an older low-bit file read at 95 tok/s in hybrid mode; with it, 177.

**Expect less on a busy machine.** The same test that afternoon, with about 29 GiB free instead of 31 and another program using a part of the GPU (mean of two rounds, read / write):

| File | Empty context | 16K |
|---|---|---|
| iq4nl-d4 | 195 / 38 | 178 / 35 |
| IQ3_XXS | 275 / 31 | 238 / 29 |
| Q2_K_XL | 278 / 34 | 260 / 31 |
| IQ2_S | 343 / 35 | 311 / 32 |
| IQ3_XXS converted | 276 / 37 | 247 / 33 |
| Q2_K_XL converted | 304 / 38 | 254 / 35 |

Real tasks, thinking off, greedy, number of correct answers:

| Task | iq4nl-d4 | IQ3_XXS | IQ2_S |
|---|---|---|---|
| Python functions checked by their tests (HumanEval, 164) | 151 | 153 | 152 |
| Japanese common sense (JCommonsenseQA, 200) | 186 | 194 | 192 |
| Japanese reading, exact match (JSQuAD, 120) | 96 | 96 | 93 |
| Japanese maths (MGSM, 80) | 68 | 69 | 65 |
| One fact from a document of about 26K tokens (24) | 24 | 24 | 24 |
| Two or more facts combined from such a document (36) | 28 | 22 | 23 |
| Total (624) | 553 | 558 | 549 |

The totals do not differ significantly (paired sign tests, p > 0.2). Closeness to the same high-precision file on three more texts, first choice the same: code 93.1 / 95.0 / 93.6%, Japanese 88.1 / 89.6 / 86.8%, a 32K-token technical text 88.5 / 90.2 / 85.3% (iq4nl-d4 / IQ3_XXS / IQ2_S). Tool use and long coding sessions were not tested.

### Thinking low against off

IQ3_XXS, the same tasks, number of correct answers:

| Task | Off (`-NoThink`) | Low (the default) |
|---|---|---|
| Python functions (164) | 153 | 156 |
| Japanese maths (80) | 69 | 72 |
| One fact from a long document (24) | 24 | 24 |
| Two or more facts combined from a long document (36) | 22 | 34 |
| Total (304) | 268 | 286 |

The difference is significant (paired sign test, p = 0.001). Low wrote about twice as many tokens. Medium and high were not tested.

By context length (read / write). IQ2_S and IQ3_XXS are the real files, measured on 31 December; Q2_K_XL is a file built here with the same tensor types, and the real one reads faster:

| Context | IQ2_S | Q2_K_XL (look-alike) | IQ3_XXS |
|---|---|---|---|
| 0 | 423 / 40 | 274 / 35 | 333 / 35 |
| 8K | 388 / 37 | 263 / 29 | 314 / 31 |
| 16K | 378 / 32 | 269 / 28 | 311 / 30 |
| 32K | 339 / 34 | 253 / 30 | 247 / 31 |
| 64K | 265 / 31 | 238 / 28 | 229 / 27 |

Chats at once, each sending a long prompt at the same moment, memory held back:

| Free at start | Load | IQ2_S | Q2_K_XL | IQ3_XXS |
|---|---|---|---|---|
| 24 GiB | 4 chats, 11K-token prompts | | 184 s | 190 s; real file 216 s |
| 24 GiB | 4 chats, 22K-token prompts | | 358 s | 380 s; real file: did not start (3 tries) |
| 17 GiB | 1 chat, 11K-token prompt | 137-155 / 32 tok/s | 153 / 30 tok/s | 125 / 27 tok/s |
| 17 GiB | 2 chats, 11K-token prompts | 122-149 s | 129 s (second start) | 214 s |

Windows may give the GPU only half of the RAM. With the shared weights capped at 14 GiB (32 GB case) Q2_K_XL read at 189 and wrote at 28 tok/s; capped at 10 GiB (24 GB case) IQ2_S gave 123 / 28 and Q2_K_XL 84 / 21.

## Decode against context depth

`llama-bench tg128` at the given depth (tok/s):

| depth | 0 | 4K | 16K | 32K | 64K |
|---|---|---|---|---|---|
| tok/s | 47.1 | 42.3 | 40.1 | 37.9 | 32.5 |

Op profile at 32K (per 64 tokens, thread 0): flash attention 114 ms, top-k 48 ms, pooled gather 36 ms, top-k mask 14 ms, lightning indexer 12 ms. A faster top-k selection for long rows (default on, `GGML_CPU_TOPK_FAST=0` disables) cut the top-k from 48 ms to 9 ms per 64 tokens at 32K (about 0.6 ms per token); the end-to-end change is inside the bench noise, so we keep it for the op saving and do not claim a decode gain.

## Prefill against context depth: the gather attention

The model's sparse attention layers select a subset of keys per query. The fork gathers the selected K/V rows and runs ordinary attention on them (`GGML_OPENCL_QSA_GATHER`, default on), and a register-tiled indexer (`GGML_OCL_INDEXER_REG`, default on, 6.07x faster in the micro-benchmark).

`llama-bench pp2048`, tok/s, gather off -> on (campaign rounds, same exe, interleaved):

| depth | gather off | gather on | change |
|---|---|---|---|
| 8192 | 287.7 | 293.0 | +1.9% |
| 16384 | 257.1 | 282.9 | +10.0% |
| 32768 | 213.1 | 261.3 | +22.6% |
| 65536 | 141.4 | 223.6 | +58.2% |

The indexer on top of that: 32K +10.7%, 64K +23.8% (campaign `ix1`, kept). Two further attention ideas were built, tested and reverted (see Negative results).

![campaign](img/campaign.png)

![prefill speed](img/speed.png)

## Server against llama-bench

The server adds sampling, slot handling and a prompt cache. We measured eight server presets against the bench (3 repetitions each, 2047-token prompt):

| preset | server prefill | bench decode | server decode |
|---|---|---|---|
| prod (4 slots, unified KV, sampling) | 305.3 | 41.7 | 42.5 |
| np1 | 304.7 | 45.1 | 40.5 |
| no sampling | 304.0 | 46.2 | 45.0 |
| high priority | 307.0 | 44.6 | 44.8 |
| polling | 304.3 | 44.1 | 44.4 |
| 32K context | 304.4 | 46.0 | 44.7 |
| backend sampling | 307.0 | 42.3 | 45.3 |

![server vs bench](img/server_vs_bench.png)

There is no steady-state slowdown in the server (it is within -3% to +7% of the bench, inside noise). The first decode after a server start is 5-10% slower than later ones; it is a cold-start effect, not lazy loading (reproduced with `--lazy-mode off`) and not heat after a prefill.

## Windows power mode

A/B, Balanced against Best performance (same laptop state, overlay restored afterwards), tok/s:

| test | Balanced | Best performance |
|---|---|---|
| server decode, production flags (steady) | 44.62 | 44.58 |
| llama-bench decode, depth 0 | 45.07 | 46.55 |
| llama-bench decode, depth 32K | 35.23 (sd 2.2) | 38.15 (sd 0.9) |

The overlay does not change server decode; it helps the bench by about 3% at depth 0 and about 8% at 32K (noisy). Best performance is recommended anyway.

## The core switch

Keeping other programs off the prime cores: `llama-core-switch` pins Office, browsers and other apps (and, as administrator, services) to the six performance cores.

| Decode at depth 0 (tok/s) | runs | mean |
|---|---|---|
| switch OFF | 43.77, 41.68, 42.77 | 42.8 |
| switch ON, normal user | 45.51, 45.04, 45.19 | 45.2 |
| switch ON, administrator | 7 clean runs | 44.4 |

Server with the administrator switch: prefill 322.3 / 320.0, decode 43.6 / 44.6. On the same day without the switch the server read 293.7 / 44.1 in the morning and 285.9 / 35.2 in the afternoon (Balanced mode, many apps open). The ON/OFF comparison was not interleaved with enough runs to separate the switch from drift; the direction is consistent, the size (+4-5% decode) is approximate.

![core switch](img/core_switch.png)

## Where the GPU time goes (prefill)

Kernel profile of a 2048-token prefill at `-ub 1024`, total GPU time 12.59 s:

| kernel group | share |
|---|---|
| dense GEMM (iq4_nl, CPU-repacked weights read by the GPU) | 38.8% |
| MoE GEMM | 28.8% |
| gated delta net | 9.1% |
| everything else | each below 2.3% |

With `-ub 2048` the total is 14.09 s, which is why 1024 is the default. The dense and MoE GEMMs dominate: further prefill gains must come from those two kernels. Many variants of them were tried (see Negative results).

![GPU profile](img/gpu_profile.png)

## Prompt cache

Prompts of about 5.5K tokens, each with a unique header so that no earlier prompt can match; own server with the production flags:

| request | tokens evaluated | tokens reused | prefill tok/s |
|---|---|---|---|
| cold control, random words | 5079 | 0 | 276 |
| chat A, turn 1 | 5560 | 0 | 256 |
| chat A, turn 2 (prefix extension) | 5640 | 5556 | 235 |
| chat A, turn 3 | 5822 | 11192 | 223 |
| chat B1, first request | 6120 | 0 | 266 |
| chat B2, first request | 5839 | 0 | 275 |
| chat B1, second request (after B2 ran) | 6390 | 6116 | 237 |
| chat B2, second request | 5869 | 5835 | 222 |
| chat A turn 2 with the last 200 characters edited | 1002 | 10168 | 212 |

Reuse works for chat prefixes, for two interleaved chats and for an edited tail; an edit costs at least about 1000 tokens (4-5 s). The recurrent layers cannot be trimmed, so reuse starts from a context checkpoint; each turn re-evaluates the previous reply plus the new text (about 80 tokens more than the new text).

![prompt cache](img/prompt_cache.png)

## Quality and the acceptance rule

Candidates are accepted only if **KLD <= base x 1.15 + 5e-4** against fixed reference logits on a fixed corpus (limit 0.007374 for the production base 0.005978) **and** the end-to-end gain is at least +1.5%.

| change tried | KLD | speed effect | verdict |
|---|---|---|---|
| production `iq4nl-d4` | 0.006139 (cpu60 build) | - | production |
| lm_head Q6_K -> Q5_K | 0.006868 (vs base 0.005978: +14.9%) | prefill -15%, decode +4% bench only | rejected |
| dense layers iq4_nl -> q8_0 | 0.007355 | prefill +4.6%, decode -15% | rejected |
| experts iq4_nl everywhere | 0.009151 | - | rejected (limit 0.0074) |
| router bf16 | 0.011541 | - | rejected |
| old production **Q4_0** | KLD 0.208 against 0.125 for iq4nl-d4 (older measurement, different base: not comparable with the 0.006 values above) | - | rejected: quality loss |

lm_head Q5_K and dense q8_0 are under the KLD limit and were rejected on speed (the 1.5% end-to-end gain test fails); experts-to-iq4_nl and router-bf16 fail the KLD limit itself.

Note on bases: the lm_head row was measured against the earlier production base 0.005978; the others against the cpu60 base 0.006139. The corpus used for these numbers is a private file; the package ships a public corpus (`scripts/oryon/dev/prompts/corpus-public.txt`) and its KLD values are **not** directly comparable.

![quality](img/quality_kld.png)

## Stability: the soak test

160 unique 2K-token prompts over 4 slots with the prompt cache on (`scripts/oryon/dev/soak.ps1`, about 20 minutes), sampling process memory every request:

| build | result |
|---|---|
| before the fix | died at request 82 with `GGML_ASSERT` in the Adreno xmem GEMM (same abort as the production crash after 7 h 54 min) |
| with the fallback (`32234dea0`) | 160 of 160 requests, server alive |

Private memory rose from 30.6 to 38.6 GB while the 8 GiB prompt cache filled and then stayed flat: no leak. Free RAM sat at 1-3 GB the whole time: memory pressure, not a leak. The real OpenCL error code was never captured (the log was cut at the abort). Whether the fallback path actually fired during the patched run was not checked; the run shows only that the server survived the same load.

![soak memory](img/soak_memory.png)

Speed gate for the patch (interleaved A/B, same laptop state): control pp 307.1 / 308.1, tg 41.4 / 42.2; patched pp 307.8 / 308.3 / 310.0, tg 42.6 / 41.9 / 38.7 (one outlier). Equal within noise.

## Build upgrade history (production)

| step | pp2048 | server pp / tg | KLD |
|---|---|---|---|
| cpu40 | 301.8-311.4 | 289.1 / 43.8 | 0.006295 |
| cpu60 | 313.7, 314.1 | 293.7 / 44.1 | 0.006139 |
| cold 5K prefill in the server | 276-282 -> 308.8 | | |

## Negative results (tried, measured, reverted)

* Fused qk+softmax+pv gather attention (`QSA_FUSED`): +0.0% to +0.2% at 16K/32K. Reverted.
* Half-precision P*V in the gather (`QSA_PV16`): -61% at 16K. Reverted.
* Skipping fully masked flash-attention tiles: reverted.
* Dense GEMM token tile of 64: 153-178 tok/s against 230-250 for tile 32 (register spills).
* Two K sub-blocks per barrier pair in the GEMMs, pair loop variants: -22% and -29%.
* Float-scale epilogue (`CPUL_FSC`): 112 against 230 tok/s.
* iq4_nl lookup-table variants (LUT0, 2, 3, 4): all reverted; the exact one (LUT4) measured 210.6 against 323.7 tok/s for the default.
* `-ub 2048`: slower than 1024 (14.09 s against 12.59 s GPU time for a 2048-token prefill).
* Q4_0 production model: quality loss (see above), rejected by the project's own rule.
