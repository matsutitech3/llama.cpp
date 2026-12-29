# Prompts on GPUs, answers on A64FX: plan (2026-12-29, asked for by the user 08:35; starts when the NVFP4 work is done)

Goal: the best serving configuration for production, above all for the larger models: GPUs read the prompts, several A64FX nodes answer. The L40S stands in for Intel's Crescent Island, 1 Crescent Island = 2 L40S (the user's figure).

| | L40S | Crescent Island (Intel's own card) | ratio |
|---|---|---|---|
| FP8, dense | 733 TFLOPS | 1.3 PFLOPS | 1.8 |
| memory bandwidth | 864 GB/s | 1.5 TB/s | 1.7 |
| memory | 48 GB | 160 GB | 3.3 |
| power | 350 W | 350 W | 1 |

The proxy: two L40S as one Crescent Island for models cut in two; for one-card runs the prompt time divided by 2, with 1.75 as the careful figure. Memory does not scale the same way: a model that needs 3 L40S for its size fits one Crescent Island, so
every result is reported by compute (cards / 2) and by memory (GB / 160) apart.

## What the answering side asks for (measured, p086 / p087, Qwen4, 4 + 4 nodes)
New prompt tokens per answer token under load, 64 users: 6.7 (very mixed), 10.9 (uniform). An answering node gives ~41 - 56 tok/s in all, so it wants ~375 - 450 prompt tokens/s. State: 24.4 - 30 kB per token, so ~13 MB/s per answering node on
average; one 32k prompt is 1.0 GB: 0.8 s on 10 GbE, 0.08 s on 100 Gb/s. So the network limits the wait for the first token, not the throughput.
Nodes that one card feeds = its prompt tokens/s / ~450. DeepSeek V4.1 Flash (14 nodes, 171 tok/s for 14 users): ~1,150 - 1,870 prompt tokens/s; the 14 nodes themselves read 990.

## Steps
| | What | Done when |
|---|---|---|
| G0 | which L40S node this account may use, its network to the answering nodes (f012: sinfo and partitions) | a one-minute job there runs, bandwidth measured |
| G1 | Qwen4 on one L40S, llama.cpp CUDA (this fork): prompt tok/s at 512 .. 256k, batches 1024 .. 8192, 1 .. 8 prompts at once | table and graph beside 1 and 4 A64FX nodes |
| G2 | hand-over GPU -> one A64FX node with the existing router and state files; same tokens as when the node reads the prompt itself, KL of the first 200 tokens; the GPU may need another weight format than Q4_G64 (IQ4_NL or Q4_K_M, both on the cluster; never Q4_0) | chat test right, second turn reads only the new tokens |
| G3 | load test, 1 card + 4, then 8 answering nodes, 1 .. 64+ users, uniform .. very mixed, windows of 256k | answers in all, waits, how busy the card is: the number of nodes per card |
| G4 | larger models: Mistral 5 Nano 95B (2 cards), DeepSeek V4.1 Flash (as many cards as its size takes, layers split). Missing today: saving their state (hash / sparse key rows, taken-back snapshots) and cutting one state by layers for the stages of the answering pipeline | hand-over to 4 and 14 answering nodes right, load test as G3 |
| G5 | the configuration: cards : nodes per model for a given wait for the first token (median, 95%), against A64FX nodes that read (4 + 4, 14), per watt; then with 1 Crescent Island = 2 L40S, and with 1.75 | recommendation, settings as defaults, FUGAKU-SERVICE.md |

## Order of the questions
1. How many answering nodes keep one card busy (G1, G3)? That sets the ratio; the card must not wait and the queue must not grow.
2. Does the weight format of the card matter for the answers (G2)?
3. For the larger models: is it compute or memory that sets the number of cards? If memory, Crescent Island gains more than 2:1.
4. Long prompts: does the answering pipeline take its parts of the state in parallel (each stage its layers), so that a 256k prompt does not wait for one link?

Rules as always: jobs of this project only, L40S nodes only as this account may use them, no downloads without a yes, the single-node server stays as it is.

## G0, G1: done (p088 gpA, 2026-12-29 09:39)
Partition ai-l40s: 7 nodes with 8 L40S each (EPYC 9554 x 2, 1.5 TB, 3.5 TB local disk, NDR InfiniBand ports up at 200 / 400 Gb/s; PCIe gen 4 x 16), open to this account, one day at most, cards can be asked for one by one. CUDA 13.4, build of this
branch 324 s. The FX700 nodes have HDR100 (ib0): whether both are on one fabric is the first question of G2.
**Qwen4 IQ4_NL on one L40S, llama-bench, tok/s:** prompts 512 3,928; 2048 4,490 / 4,521 / 4,316 (batches of 1024 / 2048 / 4096); 8192 5,046 / 5,212 / 4,772; 32768 4,746; 131072 5,816 (one run each); answers 80.5. One A64FX node: 912 / 891 at 512 / 2048, answers 102;
four nodes in the load test: up to 1,792. Batches of 2048 from here on.
So one card feeds about 10 - 14 answering nodes (375 - 450 prompt tok/s each), one Crescent Island 20 - 28 (computed; G3 has to show it). A full window of 242k tokens: ~45 s against 155 s on four nodes.
Next, G2: the card's server as a job of its own (gpS) that leaves its host name in the home file system, the answering side as a pipe part that waits for it; state files over InfiniBand.

## The target for production, whatever the model (user, 2026-12-29 10:32)
**30 - 50 tok/s of decode per user, a window of ~250k tokens each.** So a layout counts only with its speed per user and at that depth, not with its total. What is known:
| Model, layout | decode, short | at 32k | at 64k | at ~250k |
|---|---|---|---|---|
| Qwen4, 1 node | 102 | 88 | 84 | 50 (real, p087) |
| Mistral + MTP, 4 nodes | 62 | 46 - 51 | 50 | ? |
| Muse + drafts, 4 nodes | 58 | 34 | ? | ? |
| Muse + drafts, 1 node | 47 | 24 - 26 | ? | ? |
| Inkling, 1 node | 45 | 29 | ? | ? |
| DeepSeek V4.1 Flash + drafts, 14 nodes | 44 - 59 | ? | ? | ? |
Load on 4 + 4 nodes, very mixed (p087): answers at 30 tok/s or more: all up to 8 users, 83% at 16, 92% at 32, 63% at 64. With 2 - 3 answers at once per node the target is not kept: admission has to follow the speed.
s022: lwI, lwQ, lwM, lwU, lwN fill 240k for real and measure; pd-load.py prints the share of answers at 30 and 50 tok/s, all and from 64k of context on.

## G2: done (p089, 2026-12-29 10:12)
Qwen4 read on an L40S (IQ4_NL), answered on one A64FX node (Q4_G64). The ai-l40s and FX700 nodes are on one InfiniBand network: 2.9 - 3.0 GB/s with state-send on any port (HDR100 on the A64FX side; Ethernet 0.11).
| Prompt | read + save + move + load | one node alone | |
|---|---|---|---|
| 2k | 0.69 + 0.09 + 0.10 + 0.12 = 1.0 s | 2.8 s | 2.8 x |
| 8k | 1.62 + 0.22 + 0.35 + 0.17 = 2.4 s | 11.0 s | 4.6 x |
| 32k | 5.73 + 0.58 + 0.34 + 0.44 = 7.1 s | 51.6 s | 7.3 x |
| 65k | 11.97 + 1.11 + 0.61 + 0.82 = 14.5 s | 104.9 s | 7.2 x |
Decode as on the node alone (92 - 84 tok/s). Chat API: first token after 10.4k tokens 2.4 s against 15.3; second turn 0.56 s (18 tokens read); the other user meanwhile 73 tok/s against 1.2. The greedy answers part from the node's own after
5 - 18 tokens: other weights (IQ4_NL against Q4_G64) and other arithmetic; whether that costs quality is what gpQ measures (nll of the true text, KL).
p090: gpQ, gpT, gpU failed (three servers on one GPU node wanted one port; now a port per job), gpV runs (1 card + 8 nodes). Again in s022.

## s022, p091, q205 (2026-12-29, 10:50 - 12:10)
**Decode in a window filled for real (one user, code question, tok/s) at 8k / 33k / 66k / 131k / 240k:** Qwen4 on one node 79 / 68 / 78 / 72 / **62**; Mistral + MTP on four nodes 56 / 57 / 52 / 44 / **36** (prose 41); Inkling (NVFP4) on one node 34 / 27 / 22 / 15 / **10**.
Muse with drafts crashed on one and on four nodes: with 2 - 15 tokens in a pass every thread's list of visible keys lay in a scratch slot for ~12k keys and ran into the next ones (fa.cpp; emulator: old crashes, new does not). Fixed; again in p092.
Inkling: its 8 full-attention layers take 8.9 ms each at 240k, 110 GB/s and 10% of the peak: every thread walks one of 8 key heads, 256 bytes out of every 2048. All heads of a key range per thread (rows in the order of memory) should reach 3 - 4 times that: ~50 ms per token, 33 are needed.
**Prompts on L40S:** Mistral (MXFP4) on two cards 4,016 / 3,957 / 3,663 / 2,786 tok/s at 2k / 8k / 32k / 131k (8k with batches of 4096: 4,843), 59 GB; four A64FX nodes: 770 - 990. DeepSeek on 8 cards (q205 gpC) waits for a whole node.
**One L40S + n answering nodes, Qwen4, very mixed (p091), against 4 + 4 A64FX nodes (p087); answers in all, tok/s, and share of answers at 30 tok/s or more:**
| Users | 4 + 4 | 1 L40S + 4 | 1 L40S + 8 |
|---|---|---|---|
| 8 | 169, 100% | 146, 96% | 212, 100% |
| 16 | 192, 83% | 197, 87% | 252, 98% |
| 32 | 205, 92% | 161, 39% | 186, 87% |
| 64 | 226, 63% | 178, 42% | 377, 51% |
The card is busy 7% (4 nodes) and 20% (8 nodes) of the time at up to 2,982 prompt tok/s: the answering nodes are the limit. All three layouts allow three answers at once per node; full, that leaves each 28 - 38 tok/s. The card keeps the nodes full, the four reading nodes did not, so 4 + 4 looks better per user at 32 and 64. **Two per node** should keep the target (expected 45 - 50 each; p092 gpR measures it). At 128 users the
card's server is the limit although the card is not: saving a state (0.68 s for 10k tokens) stops all reading. p092 gpR: 8 nodes, two answers each, 8 prompts at once.
**Larger models:** a server with all layers writes one state file per stage of the answering pipeline (LLAMA_STATE_CUTS), the router sends each to its node (D_HOST h0+h1+..). Tiny Qwen4, Mistral, DeepSeek V4.1 (cuts inside a shared-key group too) and Muse: answers exactly those
of one server. Real Mistral, two cards to four nodes: s023 gpN / pgN.

## s023, p092 (2026-12-29, 11:48 - 12:40)
**Accuracy: the L40S loses some (p092 gpQ, open).** True next 96 tokens of 4 texts each at 2k / 8k / 32k, scored one by one: nll A64FX alone 0.811; read on the L40S, answered on the A64FX **0.922** (KL 0.147, same most likely token 88%); L40S alone **1.430** (KL 0.73, 73%), at 32k 2.25 against
0.88. More than another weight file (IQ4_NL against Q4_G64) should cost. Reading and, more so, answering on the CUDA backend are affected. gpK looks for it (a001): KL against the CPU of the GPU node with each graph switch off, op tests, first tensors that differ. **No production use before that is settled.**
**Two answers per node keep the target (p092 gpR, 1 L40S + 8 nodes, very mixed):** answers at 30 tok/s or more at 8 / 16 / 32 / 64 / 128 users 100 / 100 / 89 / 89 / 88% (three per node: 100 / 98 / 87 / 51 / 43), median 88 / 87 / 51 / 45 / 45 tok/s each, in all 209 / 176 / 228 / 356 / 288 (212 / 252 / 186 / 377 / 306).
One prompt of 124,544 tokens refused at 128 users in both runs (HTTP 400), to look at. Card busy 20%.
**Mistral, two L40S to a pipeline of four nodes (s023 gpN), every node gets its own layers:** first token after 10.0k tokens 3.8 s (four nodes themselves 10.5), 19.2k 4.8 s; decode 36.9 without, 51 - 66 with the MTP head; the other user meanwhile 53 - 55 tok/s (0.6 when the nodes read themselves).
**Qwen4, one full window (gpU):** two requests at 242k in 87 s, answers at 48 tok/s. Uniform, 4 nodes with 3 answers: 26 - 52% of the answers at 30 tok/s from 16 users on.
**Muse in a full window, 4 nodes with drafts, after the fix:** 8k / 33k / 66k / 131k / 240k 40 / 38 / 30 / 24 / **17** tok/s. Decode attention by page of the cache for Muse and Inkling is written (exact in the emulator), measured in a001 (dpA, dpB, lwI, lwU).


## a001, q205 - q206, p092 lwM (2026-12-29, 13:14 - 14:00)
**Accuracy, cause found and fixed.** Reading on the L40S agrees with a CPU on the same weights (gpK: perplexity 4.356 against 4.382, ratio 0.994 +- 0.003, every graph switch alike). The fault was in passes of up to 8 tokens: this fork's indexer op takes the keys through a row list (src[4]), which the CUDA backend accepted and ignored. Now such graphs are built only without devices, and CUDA refuses the op. gpQ after it, 1,152 tokens, nll (KL to the A64FX alone, same most likely token): A64FX alone 0.811; handed over **0.914** (0.141, 88%; before 0.922); L40S alone **0.926** (0.242, 87%; before 1.430). What is left goes with other weights (IQ4_NL on the card, Q4_G64 on the A64FX); to be shown with the same weights on both: gpP ended because the A64FX server with IQ4_NL found no token to choose (NaN?), p093 dpD.
**DeepSeek V4.1 Flash read on 8 L40S (q205 gpC):** 976 / 966 / 1,005 / 1,027 tok/s at 2k / 8k / 32k / 131k, decode 24.5, 305 GB, 884 W: the cards work one after another. 14 A64FX nodes read ~990.
**Mistral on 2 L40S, larger batches:** -b 32768 -ub 4096: 5,235 tok/s at 32k (3,663 with the usual ones). Several ubatches on their way at once (-b > -ub, q206) give nothing.
**Muse in a full window on ONE node with drafts, code / prose (p092 lwM):** 8k 38 / 35, 33k 32 / 28, 66k 26 / 21, 131k 23 / 17, 240k **14 / 13** tok/s (four nodes 40 / 38 / 30 / 24 / 17). Before the page variant. lwP ran a build older than the crash fix (8abc91529) and crashed; again as lwF.
**Decode attention, one layer, one token, 245,760 keys (dpA, dpB):** Inkling 8.27 -> **4.25 ms** by pages (blocks ahead 0 / 1 / 2 / 3 / 4 / 6: 6.65 / 4.24 / 4.25 / 4.49 / 5.20 / 6.54); Muse 5.31 -> **2.70 ms**; with 4 / 12 tokens slightly slower (7.43 -> 7.58, 21.5 -> 22.4), so pages only for 1 - 2 tokens (GGML_FA_PG_N).
**fp16 arithmetic (GGML_FA_F16, off by default):** Muse: 16 queries x 2 keys per vector, no widening of the cache; Inkling: tiles of 16 keys. Weights are kept relative to their chunk's maximum, or the long tail of 240k keys would vanish. Emulator: relative error up to 2.6e-3 (f32 4e-7). s024: dpA, dpB timings, dpC perplexity.

## s024, s025, p093, q207, lwI, lwU (2026-12-29, 14:10 - 15:10)
**Two errors in short passes found by perplexity by pass size (s025 dpE).** (1) Inkling 2 read 2 or 3 tokens at a time: perplexity 85 / 254 against 6.23 with 1, 4 and more. Thread 0 runs small nodes alone, and between two of them there is no barrier; the next node was looked up without noticing that nodes of zero elements (a state reset of 0 rows) are skipped by all threads without a barrier: the node after it started on unfinished input. Any graph can have it, drafts and two-user passes are where 2 - 3 tokens occur. Fixed (ggml_cpu_next_node); tiny Inkling in the emulator: 0.3 -> 5e-6. (2) Qwen4 IQ4_NL with 1 - 2 tokens: NaN; the fused one-token expert op took every format that is not G64 for Q4_0. Fixed (falls back to the ordinary path). a64fx/tools/pass-size.cpp checks any model. s026 dpF: all production models by pass size.
**fp16 attention (s024):** 245,760 keys, one token: Muse 2.73 -> 2.40 ms, Inkling 4.23 -> 3.72 ms; Muse at 8,448 keys with slices 0.21 -> 0.12. Perplexity of Muse unchanged (3.8171 / 3.8167); Inkling's to be repeated. Half the arithmetic gave 12%: something else is the limit (105 GB/s).
**Full window after the page variant:** Inkling, 1 node, 8k / 33k / 66k / 131k / 240k: 36.7 / 32.6 / 28.9 / 22.3 / **16.6** tok/s (before 34 / 27 / 22 / 15 / 10); Muse with drafts, 4 nodes: 39.5 / 40.0 / 34.9 / 27.6 / **19.9** (40 / 38 / 30 / 24 / 17).
**DeepSeek on 8 L40S (q207):** larger or several batches change little: 957 - 1,102 tok/s.

## s026 - s028, a002, a003, p094 (2026-12-29, 15:30 - 17:40)
**One set of weights on both sides: the hand-over costs no accuracy (a003 gpQ).** Q4_G64 (x = d q + m per 64 values) rewritten as Q4_1 (the same form per 32) by a64fx/tools/g64-to-q41.cpp, every value compared, 98 s, 23 GB: ~/models/Qwen4-35B-A3B-Q4_G64-in-Q4_1.gguf; all GPU parts use it now.
| 1,152 true next tokens | nll | KL to the A64FX | same most likely token |
|---|---|---|---|
| A64FX alone | 0.8114 | | |
| read on the L40S, answered on the A64FX | **0.8117** | 0.014 | 97.0% |
| L40S alone | 0.8046 | 0.016 | 96.8% |
Speed the same as with IQ4_NL: 4,114 / 4,859 / 5,700 / 5,791 / 6,076 tok/s at 512 / 2k / 8k / 32k / 131k, 78 tok/s decode. The IQ4_NL file itself is clearly worse on these texts: perplexity 3.84 against 3.33 (8 x 4096), 5.20 against 4.33 (40 x 512). Do not use it.
**Barrier fix verified (s026 dpF):** Inkling 6.21 - 6.24 for 1 - 512 tokens a pass, Qwen4 G64 8.28 - 8.59, Muse 7.09 - 7.11. Qwen4 IQ4_NL still NaN with 1 - 2 tokens (cause open, not in small models): those kernels are off by default (GGML_SDOT_NL=1 turns them on).
**Inkling with its DSpark drafter, one node, window 131072 (no room behind 249088):** 24 / 21 / 18 / 14 tok/s at 8k / 33k / 66k / 120k against 37 / 33 / 29 / 22 without: acceptance ~40%, the adaptive rule soon stops drafting, and what remains (rollback state, features for the drafter) keeps the one-token ops off. Not used.
**Decode attention, one layer of Muse, one token, 245,760 keys: 5.36 ms (slices) -> 2.71 (pages) -> 2.40 (fp16) -> 2.24 (softmax with FEXPA) -> 1.70 ms (no rearranging of the cache).** At 8,448 keys 0.21 -> 0.105. GGML_FA_PROF shows the phases, ns per key: dot products 72, softmax 15, weighted sum 49, prefetch 15. Prefetch into L1 makes it slower. On by default (GGML_FA_F16).
**Muse on one node without drafts, first fp16 kernel (p094 lwF):** 8k / 33k / 66k / 131k / 240k 32 / 29 / 26 / 21 / **16** tok/s; with drafts (before) 38 / 32 / 26 / 23 / 14. s029: with the kernel above.

## s029, first two parts (2026-12-29, 18:23)
**The fp16 kernel without rearranging keeps the accuracy (dpC):** perplexity f32 / fp16: Muse (4 tokens a pass, 3 x 4096) 3.8168 / 3.8186, Inkling (2 tokens a pass, 4 x 2048) 3.587 / 3.596.
**Muse with drafts, 4 nodes, window filled for real (lwU), code / prose:** 8k 41.7 / 41.6, 33k 38.5 / 35.2, 66k 34.6 / 31.5, 131k 32.8 / 26.4, 240k **26.6 / 24.8** tok/s (pages only: 19.9 / 21.7; start 17).

## s029 (rest), a004, p095 dpH (2026-12-29, 18:50 - 19:32)
**Muse on ONE node, window filled for real, code / prose, tok/s:** without drafts (lwF, GGML_FA_DEC3=1) 32.0 / 32.0, 30.0 / 30.0, 27.4 / 27.4, 23.3 / 23.3, 240k **18.7 / 18.7** (first fp16 kernel 32 / 29 / 26 / 21 / 16); with drafts (lwM) 36.5 / 33.2, 36.5 / 29.3, 29.2 / 24.6, 23.0 / 22.5, **17.5 / 16.7**. Drafts pay up to ~66k on one node, not beyond. GGML_FA_DEC3=1 is the default now.
**Inkling's decode attention is not limited by memory (a004 dpH):** the same time per key with all keys in L2. Of 92 ns per key and head 34 were the bias / softmax step on 16 keys, 28 the products, 21 the weighted sum. fp16 on 32 keys at once with FEXPA and one bias value where a block lies in one distance bin (GGML_FA_BIAS_32): 67 ns; one layer at 245,760 keys **4.46 -> 3.15 ms** (both with the timers on). Ask one block of 32 ahead (two: 3.83, three: 4.68). p095: dpC, lwG.

## p095 (2026-12-29, 19:27 - 20:22)
**Inkling on one node with the 32-key fp16 kernel (lwG), code / prose alike:** 8k / 33k / 66k / 131k / 240k 36.1 / 33.1 / 30.8 / 24.8 / **19.3** tok/s (pages only 36.7 / 32.6 / 28.9 / 22.3 / 16.6; this morning 34 / 27 / 22 / 15 / 10). Perplexity f32 / fp16 3.591 / 3.592; Muse 3.817 / 3.819.
**Tensor parallelism (asked by the user, 19:40 and 20:22):** yes for Muse first, then Inkling, Mistral third. Order: exchange cost under load for ~100 exchanges a token (stop above ~5 ms), Muse on 2 nodes, 4 nodes with drafts, Inkling, Mistral. p096: Mistral at 240k with today's kernels first (lwN of s022: 36.4 / 41.1).
