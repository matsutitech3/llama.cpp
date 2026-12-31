
## Tensor parallelism, Muse, first measurements (2026-12-30)

Decode without drafts, tok/s at 0 / 8k / 64k of context (p098): 1 node 35 / 32 / 28, 2 nodes 41 / 38 / 35, 4 nodes 52 / 49 / 42 (s032: 53 / 50 / 42). Reading 4096 tokens: 241 / 369 / 354 tok/s. Same log probability (1.6486 / 1.6468 / 1.6475).
Time per token at 8k by op profile (s032), ms on 1 / 2 / 4 nodes: feed-forward 14.9 / 10.3 / 5.6, attention 4.7 / 3.2 / 2.5, its matrices 5.6 / 3.1 / 2.5, sum over the nodes 0 / 4.6 / 5.3, output head 0.9 / 0.9 / 0.9, norms, adds, rest 5.1 / 5.3 / 5.2; total 31 / 27 / 22.
- Attention kernel for 8 queries on a key head (GGML_FA_Q8): 42 -> 44 tok/s at 64k, but 53 -> 50 at 0 and 50 -> 47 at 8k: used from 16k keys on.
- Sum: 38 us on 4 nodes (copy 6, wait 18, add 11), two per layer. s033 tests 4 threads and 16-bit floats.
- Next: sum + norm + add + norm as one step (5 ms that do not shrink), the output head by rows.
Mistral with MTP on 4 nodes, today's kernels (p096): 56 / 53 / 49 / 50 / 38 tok/s on code at 8k / 33k / 66k / 131k / 240k.
s033 (sum over the nodes; 0 / 8k tokens, tok/s): 1 thread, 32 bits 57.8 / 54.2; 4 threads 59.6 / 56.3; 4 threads, 16 bits 61.1 / 56.7; 8 threads, 16 bits 61.2 / 57.5 (default) on 4 nodes; 2 nodes 45.8 / 41.2 with all of them. Log probability 1.6475 -> 1.6485 with 16 bits.
p099 (behind 240k, before these changes and the 8-query kernel): 2 nodes 28.3, 4 nodes 28.7 tok/s.
q208: Qwen4 with GGML_FA_Q8 88.8 -> 87.7 at 32k, 76.9 -> 75.4 at 131k: the kernel is now for rows of up to 128 only.
Queued: s034 norm chain (post-norm, residual, pre-norm as one node), p100 240k again with everything, q209 the chain on one node with Qwen4, Muse, Inkling.
s034, norm chain off / on (0; 8k tokens, tok/s): 1 node 35.4 / 36.4; 32.6 / 33.5, 2 nodes 45.1 / 46.6; 41.3 / 42.8, 4 nodes 61.5 / 64.1; 57.7 / 59.9. Sum with 8 / 16 / 48 threads 60.2 / 58.7 / 54.1. Log probability 1 node 1.6486 / 1.6503.
q209, one node: Qwen4 97.5 / 101.8 at 0, 94.5 / 93.4 at 8k (left out: rows of 2048), Inkling 44.6 / 44.4, 37.0 / 37.2.
Queued: s035 the output head cut over the nodes (new split files *-h-tpRofE.gguf; the older *-tpRofE.gguf are no longer used).
Server with tensor parallelism (a64fx-pipe): the same llama-server command on every node with TP_HOSTS=h0,h1,.. and -m FILE-h-tp0ofE.gguf. Node 0 serves, samples and drafts; the others repeat its batches (sent before it computes), memory operations, checkpoints and cached prompts, each keeping its share on its own SSD. Local test (a64fx/tools/tp-server-test.py): same tokens as one server for 10 requests, with and without drafts, two users at once and after a relaunch.
Queued: s036, Muse with drafts behind 8k - 240k on 4 and 2 nodes.
p100, Muse behind 240k, 4 nodes, no drafts: 42.5 tok/s (p099: 28.7) with the 8-query kernel, the cheaper sum and the norm chain.
p100, 2 nodes behind 240k: 31.0 tok/s without drafts. s035, output head cut over the nodes, 0 / 8k / 64k: 2 nodes 48.1 / 43.6 / 40.3, 4 nodes 68.2 / 63.0 / 56.8 (cancelled by its time limit before the log probability).
Inkling 2: tp-split cuts the attention alone (q, k, v, gate, output, relative bias, sinks, convolutions of k and v); experts stay whole on every node, one sum a layer. Local test: 2 and 4 nodes equal the whole model. Queued: p101.
p101, Inkling, attention cut over the nodes, 0 / 8k / 64k / 240k: 1 node 44.8 / 38.0 / 32.3 / 19.3, 2 nodes 43.5 / 39.9 / 35.7 / -, 4 nodes 45.3 / 43.1 / 40.1 / 32.9 tok/s. Log probability 1.1174 / 1.1196.
s036, Muse server with drafts on 4 nodes: aborted at the start. The DFlash-2 drafter uses the target's output matrix, of which node 0 had its rows only: tp-split now adds the whole matrix as output.draft to node 0's file (prefix -t). Queued: p102.
Mistral: 38 (code) / 47 (prose) tok/s behind 240k with the pipeline and MTP on 4 nodes, inside the target; its layers are mostly linear attention, so tensor parallelism waits.
s036 lwR, Muse server with tensor parallelism on 2 nodes (drafts from half of the output matrix; behind 8k / 33k / 66k / 131k / 240k): code 46 / 41 / 42 / 36 / 26, prose 44 / 37 / 33 / 32 / 27 tok/s.
p102 lwT, lwR: tp-split could not write its files (home directory probably full) and the loop's reports stop at the same time. Split files now go to each node's local SSD. Queued: p103.
Hand-over to tensor-parallel nodes (Muse): LLAMA_STATE_TP=E on the reading server writes FILE, FILE.s1 .. with each node's key / value heads; the group restores them as the pipeline does its stages. Local test on 2 and 4 nodes: same tokens as one server, 1 token read after the restore. Next: with an L40S.
s037 / p105, servers with tensor parallelism (tok/s behind 8k / 33k / 66k / 131k / 240k):
- Muse, 4 nodes, DFlash-2: code (9.7: one stall) / 51 / 46 / 42 / 36, prose 51 / 48 / 47 / 42 / 33. The benchmark without drafts gives 63 at 8k, 57 at 64k, 42.5 at 240k: no drafts on 4 nodes.
- Muse, 2 nodes, DFlash-2: code 44 / 52 / 44 / 40 / 32, prose 47 / 38 / 42 / 34 / 27; without drafts 44 at 8k, 40 at 64k, 31 at 240k: about even.
- Inkling, 4 nodes, no drafts: 42 / 41 / 39 / 36 / 32. Two nodes behind 240k: 26.3 (benchmark).
- Reading the last 108k tokens before 240k: Muse 61 (2 nodes) / 84 (4 nodes), Inkling 159 tok/s (4 nodes): a card's work.
Queued: s038, 16-bit sums for prompts; the Muse server on 4 nodes without drafts.
s038, Muse server on 4 nodes without drafts, 249088 window (8k / 33k / 66k / 131k / 240k): 62 / 60 / 56 / 51 / 44 tok/s, code and prose alike: the production setting. Reading 503 / 358 / 239 / 155 / 95 tok/s.
Sums of prompts with 16-bit floats (4096 tokens, ubatch 1024): 2 nodes 369 -> 406, 4 nodes 413 -> 533 tok/s; loss 1.6492 -> 1.6457. The wait for the network is 4.2 ms a sum, 41 MB received: near the link's speed; reduce-scatter + allgather would halve it.
p105 tqH: with the head cut 1.6492 (1 node 1.6503).
LLAMA_STATE_TP for Inkling: each node's key / value heads and its channels of the convolution state. Local test on 2 and 4 nodes: same tokens. Queued: a006 (gpZ + pgZ).

## Muse and Inkling: one L40S reads, four A64FX nodes answer with tensor parallelism (2026-12-30)

- a004, Muse on one L40S: 3322 / 3017 / 2428 tok/s for prompts of 8k / 32k / 128k; perplexity 7.0891 (A64FX 7.09 - 7.11). It decodes at 40 tok/s there: slower than four A64FX nodes (62).
- a005, Muse, no drafts, prompts of 3k / 19k / 47k tokens: first token after 1.9 / 8.0 / 19.4 s, decode 61.7 / 59.6 / 57.2 tok/s. The four nodes read 1 token. Same answer as the nodes alone on the 3k prompt. Reading took 16.1 of the 19.4 s, saving 1.4, moving 0.5, loading 0.4.
- With drafts 52 / 49 / 53 on new text, 71 / 61 / 49 on second turns.
- a006, Inkling: card 5613 - 5852 / 4410 / 2206 tok/s for 8k / 32k / 128k; prompts of 4k / 26k / 65k: first token after 2.4 / 9.5 / 28.3 s, decode 41.6 / 40.6 / 38.5 tok/s. The answer to the 4k prompt differs from the nodes' own (a4236325 / 9fd415dd).
- A second long prompt waited for the only slot: one slot (-np 1) in these tests.
- s039, Inkling behind 240k with 16-bit prompt sums: 32.8 tok/s.
Queued: a007, a008, load tests with 4 (Muse) and 2 (Inkling) full windows.
a007, load test of Muse (L40S + 4 nodes, 4 windows of 249088, 11 GB left on each node), no request failed:
- one full window: 226485 tokens, first token after 123 s, second turn 15 s, 43.9 tok/s.
- very mixed, users 1 / 2 / 4 / 8: each answer (median) 61 / 36 / 22 / 21 tok/s, answers of 30 tok/s or more 100 / 100 / 29 / 7%, first token (median) 2.4 / 2.7 / 3.2 / 20.9 s; the card reads 3 - 10% of the time.
a008, the same for Inkling with 2 windows (4 GB left): 230966 tokens: first token 246 s, second turn 9 s, 32.3 tok/s; users 1 / 2 / 4: 41 / 24 / 23 tok/s, 100 / 7 / 14% at 30 or more.
Two answers at once take 1.7 times as long a pass as one: the matrix work of 2 - 8 tokens does not share the memory traffic as it should. Queued: s040 (tqL), the profile.
s040 - s042, why two answers at once took 1.7 times one pass: every thread quantized all rows itself (54 us for 6656 x 4992 with 2 tokens, 28 with one), the matrix with 19968 inputs fell off the
fast path (limit of T x blocks), the few-token kernel had 2 accumulators per token (a quarter of the pipes for 2 tokens), and the norms ran one row per thread. Now the rows are quantized once per CMG
(GGML_SDOT_SKT_CQ), 4 accumulators for 2 and 3 tokens (GGML_SDOT_KT_ACC), the norm chain takes up to 8 rows (GGML_NORM_CHAIN_ROWS). Muse, tok/s of all answers, 1 / 2 / 3 / 4 / 8 at once:
1 node 36.5 / 43.2 / 57.4 / 70.0 / 130 -> 36.6 / 51.9 / 68.9 / 74.3 / 133; 4 nodes 69.0 / 85.7 / 105.5 / 122.8 / 223 -> 69.1 / 110.3 / 140.0 / 145.8 / 226; behind 8k tokens each, 4 nodes: 63 / 87 / - / 103.
Queued: s043 (Inkling), s044 (the 4th token: packed kernels from 5 on, 16 accumulators).
s043, Inkling with 1 / 2 / 3 / 4 answers at once: 4 nodes 44.8 / 54.4 / 68.0 / 62.3 tok/s together: the merged small ops were for one token only (43.6 against 25.0 ms a pass), and with 4 queries the
attention fell to prompt units (330 - 500 us). s044, Muse with 4 at once: 16 accumulators 73.7 -> 84.0 (1 node), 145.5 -> 157 - 163 (4 nodes): now the default (GGML_SDOT_KT_ACC44).
Written since: attention of each user over its own keys (GGML_FA_SPLIT, before: every query times the keys of all users in the pass), decode units for up to 8 queries (GGML_FA_BIAS_DEC),
Inkling's gates and convolutions for up to 8 users (LLAMA_INK_ONE_T). Queued: s045 (tqR, tqS), a009 and a010 (the load tests a007, a008 again).
s045, 4 nodes, tok/s of all answers together, 1 / 2 / 3 / 4 at once: Inkling 44.8 / 54.4 / 68.0 / 62.3 -> 44.8 / 69.2 / 87.1 / 96.3 (1 node 44.1 / 67.8 / 83.0 / 91.0); behind 8k each 42.5 / 61.9 / - / 82.2.
Muse behind 8k each 62.1 / 91.3 / - / 119.7; 2 users with 32k each 73.2 -> 84.1 with each user's attention over its own keys (Inkling: 58.9 / 57.5, no gain).
a009, a010, the load tests a007, a008 with this code, very mixed work, median tok/s of an answer (together):
Muse users 1 / 2 / 4 / 8: 60 (26) / 43 (43) / 30 (52) / 26 (77), before 61 (29) / 36 (41) / 22 (43) / 21 (49); Inkling 1 / 2 / 4: 41 (23) / 30 (43) / 29 (45), before 41 (23) / 24 (36) / 23 (26).
New: PD_RUN (router: the most answers at once per server). Queued: s046 (2 x 100k; Qwen4), a011 (Muse, PD_RUN=3, full windows at the same time), a012 (Inkling).
s046, 2 users with 100k tokens each, 4 nodes, tok/s together: Muse 48.0 -> 69.5 with each user's attention over its own keys; Inkling 48.9 / 47.3, no gain.
Qwen4 on one node, tok/s together, 1 / 2 / 4 / 8 answers: 93 / 130 / 174 / 184 (short), 86 / 123 / 148 behind 8k each (attention over all keys: 86 / 106 / 115), 82 / 113 / 137 behind 32k each.
a011, Muse, at most 3 answers at once: very mixed 3 / 4 / 8 users: median 41 / 34 / 31 tok/s, 100 / 100 / 63% at 30 or more. Full windows (226k) answering at the same time: 2 users 27.6 each, 4 users 19.3.
a012, Inkling: 2 full windows 27.3 each. Hand-over against the nodes' own reading (pd-diff, 3k / 20k tokens): log-probabilities differ by 0.15 / 0.12 on average, 96 of 96 tokens the same at 20k; Muse, which is known
to be right (perplexity), differs as much (0.12 / 0.07): rounding of the card's other kernels, not an error of the hand-over.
Misses (a full window read again: first token 983 s, second turns after 30 s): the answering server saved every idle conversation to the SSD and cleared it whenever another request started (upstream's
--cache-idle-slots), files for tensor-parallel nodes carried checkpoints that the other nodes have no part of, and an older cached copy won because it shared one token more although it could only go on from
far earlier. Now LLAMA_SLOT_CACHE=1 (server behind a router) keeps idle conversations in memory, such files have no checkpoints, and cached prompts are compared by what can be reused of them.
Time of a pass on 4 nodes: Muse 10 + 5.5 x answers + 0.033 x thousands of context tokens in ms, Inkling 14.8 + 8.4 + 0.034: PD_PASS in the router admits an answer only if all keep 30 tok/s (PD_TPS).
Queued: a013 (Muse), a014 (Inkling) with all of it.
a013, Muse with PD_PASS (30 tok/s): 2 / 4 full windows answering together: every answer at 30 or more (40 / 36 median), no conversation lost. Very mixed 2 / 4 / 8 users: only 93 / 50 / 11% at 30 or more
(a011 with at most 3 answers: 3 / 4 / 8 users 100 / 100 / 63%): the rule gives the undisturbed speed, answers also stand still while states load and follow-ups are read. Now PD_TPS=34 for Muse.
a014, Inkling: the second full window's first token still after 976 s with nothing lost, so the lost conversation of a012 was not its cause: the first window is read in 247 s, the second in 728: 3 times,
as the card's one memory for all slots makes it scan the other user's 227k tokens too. Now --no-kv-unified there; for that a file of one conversation no longer depends on the number of streams.
Second turns at 226k took 8 - 25 s: the router let the nodes read up to 1/32 of the context themselves (7000 tokens at 95 tok/s). Now PD_READ: whoever is sooner, the pause of the others counted.
Queued: a015 (Inkling), a016 (Muse).
a016, Muse with PD_TPS=34 and PD_READ: very mixed 2 / 4 / 8 users: 100 / 100 / 85% of the answers at 30 tok/s or more (median 42 / 40 / 33; together 37 / 65 / 73 tok/s), first token median 3 / 3 / 21 s.
Full windows, 2 / 4 users: all at 30 or more (40 / 36), first token 125 s for the first and 113 - 120 s more for each further one. This is the setting.
a015, Inkling with a memory per slot on the card: full windows read in 166 / 336 s (first token 181 / 351 s; before 247 / 976). Mixed 2 / 4 users: median 30 / 29 tok/s, 36 / 29% at 30 or more.
A full window's state: saved in 6 - 8.5 s, moved in 2, loaded in 2.
Inkling's experts are now cut over the nodes (320 / 320 / 256 / 256 of 1152 hidden units): about 7 of the 28 ms of a pass with two answers, and 17 GB on every node before. The sums are the same bits on
all nodes, so all route alike. Queued: s047 (speed, log probability), a017 (load test).
s047, Inkling with the experts cut over 4 nodes, tok/s together, 1 / 2 / 3 / 4 answers: 44.7 / 70.1 / 86.8 / 96.8 -> 54.2 / 83.7 / 107.4 / 128.5; behind 8k each 42.3 / 62.2 / - / 82.8 -> 50.4 / 72.7 / - / 103.9;
2 x 32k 57 -> 66.5. Reading 8k: 441 -> 631 tok/s. 17.1 -> 5.7 GB of weights a node. Log probability 1.1164 (1 token a pass) / 1.1212 (2) against 1.1256 / 1.1192: the same within the error.
a017, load test: mixed 2 / 4 users: all answers at 30 or more (median 36 / 35; before 30 / 29 with 36 / 29% at 30); 2 full windows 27.7 and 30.4 (one of them stood still while the other's state came).
Follow-ups "not held" (4 in each run), likely cause, not proven yet: the load test forces the answers' length past their end, so their text comes back as other tokens from there on; P then reads them. The server finds everything in a small local test.
Pass of Inkling now 13 + 6.2 x answers + 0.045 x k tokens, Qwen4 on one node 6.2 + 4.6 + 0.025. Queued: a018 (Inkling, 4 windows on D, 3 full at once, 4 / 8 users), a019 (Qwen4, L40S + 4 x 1 node, PD_PASS).
a018, Inkling with 4 windows on D (7.3 - 9.4 GB left a node): slower, 29 / 30% of the mixed answers at 30 (a017 with 2 windows: 100%). Not the answers' number: a single one had 26 tok/s where it has 48 in a small cache.
Cause by reading the code: with 1M cells every pass filled a mask and a position index of all cells for each user on one thread, and every thread looked for the user's cells from both ends, in every layer. 3 full windows at once: 23 tok/s.
Now only the user's own cells are visited (seq_bits), attention gets the user's range through the mask's op_params, new cells go behind the conversation's last one (LLAMA_KV_HOME). Queued: a020 (Inkling), a021 (Muse, 4 windows).
a019, Qwen4, L40S + 4 x 1 node: 1 - 8 users 100% at 30, 16 users 91%, 32 and 64 users 76%; first token 1.5 / 3.7 / 6.6 / 40 s at 8 / 16 / 32 / 64 users.
a020 / a021, only the user's own cells visited: full windows now Inkling 23.0 (3 users) -> 36.8 tok/s, Muse 40.3 / 35.5 (2 / 4 users) -> 46.5 / 46.7 (median answers; the prompts are read one after the other, so the answers seldom overlap).
Mixed work did not gain: Inkling, 4 windows, 4 / 8 users 36 / 37% at 30; Muse 2 / 4 / 8 users 100 / 86 / 67% (a016: 100 / 100 / 85). So the large cache was not what slows mixed work; the note on a018 was wrong there.
Open: from the server several answers together reach about 60% of llama-batched-bench (Inkling about 60 of 100 tok/s, Muse 75 of 110 - 140, Qwen4 at 32 users about 31 a user where the bench has 60). First guess: 48 compute threads on 48 cores leave none for HTTP and
the answers' events, each of which stops one thread and so the whole pass. Queued: s048 tqX (server against bench, 1 - 4 answers, with and without streaming, 48 / 47 / 44 threads, times per pass).
s048: the first guess was wrong: with a small cache the server is as fast as the bench (Qwen4, 1 - 4 answers 95 / 125 / 155 / 166 against 88 / 126 / 155 / 164 tok/s together), 47 threads slower (73 alone), 44 the same as 48. With a window of 249088 and 4 slots
single passes took 6 - 19 s: most likely memory (4 slots leave none on one node). To do: production's slot count with the memory watched.
Asked by the user on 12-31: Qwen4 pipeline + MTP as the default, DFlash again, A64FX prefill with pipeline and tensor parallelism. Queued p106 muQ. Then: reading for Qwen4 with tensor parallelism (tp-split has no Qwen4 yet), and both together.
Qwen4's drafter in ~/models/drafters (unsloth-dflash-*-Q8_0) is a DFlash-2 file (its commit says so), so RadixArk's download, approved on 12-31 only for the case of an older version, was not made. Its card: 5 layers, block 8 (7 drafts), 395M weights.
12-31, drafts for several users in a pipeline (asked for by the user): before, only one user alone got drafts. Now every sequence has its drafts, its rollback states and its part of the drafter; drafts while at most stages - 1 users generate and at most
as many batches are in flight as there are stages. Small models (Mistral type with an MTP head on 2 / 3 stages, Muse type with DFlash-2 on 4), 1 - 4 and 6 users, right and wrong drafts: every answer as without drafts. p107 muR measures Qwen4.
p106 muQ, Qwen4 on 4 nodes, one user, all code / prose: none 87.3 / 87.3; MTP 1 ahead 130.5 / 124.0, 2 ahead 124.3 / 114.0, 3 ahead 106.4 / 92.9. At 8k / 32k code: none 81.1 / 77.3, MTP 1 117.9 / 109.9. Reading 8k 1790, 32k 1930 - 2000 tok/s.
1 / 2 / 4 at once (random words), each: none 80.2 / 82.1 / 65.7; with the MTP head loaded, drafts only for one user (old code): 111.9 / 74.3 / 44.1: the head costs 10 / 33% although it does not draft. Watch it in p107.
DFlash-2 did not run: Qwen4's graph did not carry the layer inputs through the pipeline; it does now (small model: same tokens, same 59 blocks on 2 and 3 stages). p107 (built before that) measures MTP, p108 muS DFlash-2.
Queued 12-31 10:30: s049 tqY (Muse) / s050 tqZ (Inkling): the 4-node groups' server against the bench, small and production cache; a022 gpT / pgT: Qwen4 with at most two answers a node (a019 with three had pauses of 3.5 - 8.3 s, s048 with four passes of 6 - 19 s).
p107 muR, Qwen4 on 4 nodes, tok/s each on code at 1 / 2 / 3 / 4 / 5 / 6 / 8 users: none 85.5 / 82.6 / 82.6 / 65.4 / 45.6 / 44.5 / 40.0; MTP for the only user 124.0 / 73.9 / 61.5 / 53.5 / 49.9 / 35.7 / 35.1; for up to 3: 124.0 / 78.0 / 56.1 / 54.7; for up to 4: 123.3 / 77.9 / 46.5 / 41.3; 2 ahead, up to 3: 118.4 / 70.8 / 46.1.
So drafts for 2 - 3 users do not pay, and the loaded head alone costs users who get none 10 - 26%. A cause found in the code: every token moved the recurrent state to another cell, to be able to take it back. Now only drafts do (e174b22c8), and drafts are for one user by default. p109 muT measures it, and fewer layers on the last node.
p108, Qwen4 on 4 nodes, drafts kept loaded, code, tok/s each at 1 / 2 / 3 / 4 / 5 / 6 / 8 answers: DFlash-2 (2 of 7) 105 / 69 / 45 / 53 / 49 / 35 / 31, MTP (1 ahead) 123 / 78 / 56 / 54 / 51 / 36 / 35. DFlash-2 loses to MTP at every count.
s049, Muse on 4 nodes: benchmark, all together at 1 / 2 / 3 / 4 answers behind 1k: 63 / 94 / 115 / 125; server, each: 64 / 46 / 38 / 31, the same with the production settings. The server costs nothing; the pass does (10.2 + 5.5 ms an answer, as the router assumes).
Production settings and launcher: a64fx/serve on a64fx-pipe. Queued: p110 (prA, prB), a023 (gpO, prO), p111 (prD: DeepSeek on 14 nodes, 249088, drafts for one user against drafts for 8).
p110 / a023, the production launcher: 14 configurations started, answered and stopped. s050, Inkling on 4 nodes: benchmark, all together at 1 - 4 answers behind 1k 51 / 76 / 94 / 110, server each 52 / 38 / 32 / 29, the same as in production: no server overhead.
a022, Qwen4, L40S + 4 single nodes, two answers a node: 30 tok/s or more for 100 / 100 / 100 / 100 / 98 / 96 / 96 % at 1 - 64 users (a019, three a node: 100 / 91 / 76 / 76 % at 8 - 64), first token 5 / 15 / 58 s at 16 / 32 / 64 users.
p109: no result, the test part's command line was damaged (repeated as p112). Mistral on 4 nodes: 49 / 29 / 15 tok/s each at 1 / 2 / 4 answers: its indexer, the top k and the attention cut the whole cache of 4 windows over the
threads, so one user's keys were the work of a few of them. Now only the user's cells (7df8225cf), bit for bit the same values; a024 measures.
