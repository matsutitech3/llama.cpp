# Pipeline-parallel Qwen4-35B-A3B for Fugaku: plan (branch a64fx-pipe)

Status: P0 started 2026-12-23 in parallel with single-node work (two autoloop lanes: "q2NN @pipe <parts>" builds ~/llama-pipe
from branch a64fx-pipe as pipe-* jobs, independent of the sdot-* lane). Earlier status: plan only. The branch `a64fx-pipe` starts at a64fx-base 5167b63 and stays unused until the single-node work
pauses. a64fx-base (production single-node server) is never changed by pipeline work: generic fixes go base -> pipe by
rebase, pipe-only code never merges back until it beats the single-node service on every metric below.

## Facts that shape the design (from dsZE metadata and the model code)

- 41 blocks: 40 main layers + 1 (MTP). Full attention every 4th layer (layers 3, 7, ..., 39: 10 layers), 30 GDN layers.
- PLE is used at **layer 1 only** (`ple.layers = [1]`). Every token's PLE vector is 16 heads x head_dim, gathered from
  16 row ranges (one per head, `ple.head_offsets`, ~10M rows each), then projected by layer 1's ple_key / ple_value.
  So only the stage holding layer 1 ever needs PLE rows, and each head is one contiguous row range of the table.
- The residual stream between layers is hc x n_embd FP32 per token (hyper-connections): the only activation a stage
  boundary has to carry. Token ids, positions and seq ids ride along.
- All fused/custom ops (hc_mix engine, FA psparse, file_rows, ...) run in-process. Upstream ggml-rpc cannot carry them
  (dsZD: rpc-server crash on GGML_OP_CUSTOM) and is a star through one master anyway, so it is not the path.

## Architecture

1. **Native stage processes.** One process per node, `--stage s/P` with a layer range [l0, l1). It loads only its
   layers' tensors; stage 0 also the token embedding, the last stage the output norm, lm_head and MTP layer.
   Its graph starts from an input residual tensor and ends with the output residual (last stage: logits/sampling).
2. **Stage balance.** Boundaries chosen from measured per-layer time (GGML_TL timelines at 4k / 32k / 128k depth),
   not by layer count: full-attention layers grow with context; stage 0 (PLE layer 1) and the last stage (lm_head over
   248k vocab, MTP, sampling) carry extra work. Even splits that also balance attention: P = 2 (5 FA each),
   P = 5 (8 layers, 2 FA each), P = 10 (4 layers, 1 FA each). P = 4 needs uneven boundaries.
3. **Distributed PLE, no master.** The table is sharded **by head** across the P nodes of a group: node k holds the
   row ranges of heads {k, k+P, ...} in DRAM (10.7 GB / P: 2.7 GB at P = 4, 2.1 GB at P = 5). Each node serves its
   shard with the existing ple-server code (registered MR, remote read). Stage 0's gather routes each row to its
   head's owner (local memcpy or one-sided get): the rows-remote client generalised from one endpoint to a
   range -> endpoint map. FX700: IB verbs RDMA_READ (6 us QD1, 1.16 M IOPS per thread measured). Fugaku: uTofu get.
   Prefill rows are known for the whole prompt, so the gather runs ahead of the pipeline; decode rows are hidden
   behind layer 0 (GDN) with the existing ROWS_AHEAD path. Fallbacks kept: local NVMe / LLIO file reads.
4. **Activation transport.** MPI point-to-point between consecutive stages (Fujitsu MPI over Tofu on Fugaku;
   check OpenMPI/srun --mpi on FX700 first, else verbs send/recv). Persistent Isend/Irecv, double-buffered, so the
   transfer of micro-batch m overlaps the compute of m + 1.
5. **Scheduling.**
   - Decode: up to P micro-batches in flight (slots split into P rotating groups); the last stage samples and returns
     the token ids to stage 0. One stream gets no speedup (latency = sum of stages + hops); aggregate tok/s scales ~P.
   - Prefill: long prompts split into ubatches that flow through the stages back to back. Causality holds because
     chunk c at stage s only needs that stage's own KV / GDN state from chunks < c. Long-prompt prefill throughput
     should approach P x the per-stage rate after the fill.
6. **Context and prompt cache, distributed.** Every stage owns the KV cells of its attention layers and the GDN
   states and checkpoints of its recurrent layers. Stage 0 keeps the cache index (token prefixes, LCP matching, LRU)
   and sends cache commands (save seq -> key, restore key -> seq, drop key, checkpoint n) in the control header
   of the pipeline messages; each stage executes them on its own slice and spills to its own SSD tier
   (node NVMe on FX700, LLIO localtmp on Fugaku), with the LLAMA_CACHE_DISK code reused per stage.
   A restore is complete only when all P stages acknowledge; on any failure, stage 0 falls back to re-prefill.
7. **Server.** Stage 0 runs llama-server (HTTP, OpenAI API, slots, cache index); stages 1..P-1 run a worker loop
   with no HTTP. Groups of P nodes behind a front router; on Fugaku a group sits inside one 16-node I/O-node set.
8. **Memory.** Per node: weights / P + PLE / P + KV and GDN state for its layers. At P = 4 roughly 5 GB of weights
   + 2.7 GB of PLE, leaving ~20 GB for context: the full 1M trained context fits in one group, or many 256K streams.

## Phases (after the single-node push)

| Phase | Work | Test (FX700) | Pass |
|---|---|---|---|
| P0 | branch-aware autoloop (`q2NN @pipe ...` builds ~/llama-pipe, own build dir); MPI check; IB ping-pong 32 KiB-32 MiB; per-layer timeline at 4k/32k/128k | dsP0, dsP1@2 | MPI runs under srun; latency/BW table |
| P1 | layer-range loading + stage graphs; two stages run back to back in one process | dsP2 | logits identical to single node (KLD = 0 on wikitext) |
| P2 | head-sharded PLE: range -> endpoint routing, every node serves its shard | dsP3@P | rows md5-identical; gather rate >= single-node NVMe |
| P3 | MPI pipeline in llama-bench / batched-bench: pp, tg, micro-batched tg, chunked long prefill | dsP4@2, dsP5@4/5 | tg1 >= 95 tok/s; tg aggregate ~P x; pp128k ~0.8 P x single node |
| P4 | server: stage-0 scheduler, P batches in flight, distributed prompt cache with per-stage SSD spill | dsP6@P | 256K multi-turn test (dsZT) passes with cache hits and SSD restore |
| P5 | Fugaku port: Fujitsu MPI + uTofu PLE gets, pjsub scripts, LLIO stage-in of per-node shards, router | on Fugaku | same metrics on Fugaku |

## Open decisions

- Pipeline depth: P = 4 (fits 16-node I/O sets 4 ways) vs P = 5 (attention-balanced). Plan: build for any P,
  measure 2 / 4 / 5.
- PLE placement: head-sharded across the group (plan) vs whole table on stage 0 with fewer layers there.
- Activation precision at stage boundaries: **FP32** (measured). dsZU: rounding the residual stream to FP16 or BF16 at the cuts
  costs mean KLD 0.008 (2 stages) to 0.019 (10 stages) on prefill, 0.011-0.039 on decode, FP16 = BF16; dsZU2: an f32 copy at
  the same cuts gives KLD 0 (as FP32 reruns, dsZW), so the cost is the rounding itself. FP32 boundaries are exact.
- MTP / speculative decoding across stages: draft on the last stage, verify through the whole pipeline. Later.

## Results 2026-12-23 (p001, p002)

- **IB between FX700 nodes (dsP1, fx04-fx05, mlx5 HDR100):** ib_send_lat 2.33 us at 8 B, 15.9 us at 128 KiB, 90 us at 1 MiB;
  ib_write_bw 11.8 GB/s from 8 KiB up. No MPI compiler on the FX700s (modules: FJSVstclanga, mpi/mpich-aarch64; srun pmi2/pmix),
  so the cloud transport is ibverbs (already linked for GGML_ROWS_REMOTE); Fugaku gets the same interface over Fujitsu MPI / uTofu.
- **What crosses a cut:** one f32 row of n_embd_out per token. Decode: one row (tens of KB) per step, ~10 us on IB. Prefill
  ubatch of 1024: tens of MB, ~3 ms against ~600 ms of stage compute. The link is not the limit.
- **P1, stages in one process (dsP2, pipe-eval on a64fx-pipe 21f5be205):** bitwise identical logits to the whole model
  (max |dlogit| 0) on a 2048-token prompt and 32 greedy steps, for 2 stages (cut 20) and 4 stages (10/20/30). Balance:
  2 stages: prefill 1187 / 1329 ms, decode 5.9 / 6.3 ms; 4 stages: prefill 660 / 618 / 618 / 632 ms, decode 3.4 / 3.1 / 2.8 / 3.9 ms
  (the last stage holds the head).
- **Next (P2):** stage memory holds only its own layers (memory layer filter), then two processes on two nodes over ibverbs
  (send the stream row block after each ubatch, receive before the next stage's decode), then the PLE layer placement and the
  per-stage prompt cache.

## Order of work (user, 2026-12-24): finish pipeline optimization first, then expert parallelism

Pipeline (current): p014 decode groups (8 seqs, 4 stages, G=4: 232.4 tok/s, 0.78 of 4 separate nodes, derived); p015 measured
data-parallel baselines and P=16/32; p016 one user with 16k/32k prompts. Remaining pipeline items, in order:
1. Last stage lighter (lm_head + logits): cut search around 10,20,31 / 10,21,31; multithreaded argmax; no full-vocab hash in
   production mode (hash only under a test flag).
2. Per-stage prompt cache and persistent context (as on the single node, SSD tier per stage).
3. Prefill chunk size for one long prompt (512 vs 1024) from p016; stage balance for prefill (attention layers at 3,7,...).
4. Serving integration: llama-server front end on stage 0, groups formed from active slots.
Pipeline is "optimized" when: decode per-node efficiency >= 0.85 of data-parallel at the same total sequences, single-user long
prefill >= 3x one node, and outputs identical to one node.

Expert parallelism (next): split each MoE layer's experts across the nodes of a group (each node 1/E of the experts, attention and
shared parts replicated or tensor-split); per layer: router on every node, all-to-all of routed token rows over verbs, local
experts, reduce back. For ONE user decode is latency bound, not HBM-bandwidth bound (corrected 2026-12-25: of ~10.2 ms per
token only ~2.2 ms is the time to stream the ~2 GB read at 912 GB/s); it is bandwidth bound with several users in a batch: target 2-3x one-node
single-user decode. Cost: ~2 exchanges per MoE layer (~80 per token) at ~2.3 us IB latency, ~0.2-0.4 ms per token vs ~14 ms
compute. Combines with the pipeline: stages across groups (capacity, many users), experts within a group (latency).
First steps: (a) measure per-layer expert time split and routing skew on one node; (b) in-process emulation of a 4-way expert
split (bitwise check vs whole model, like pipe-eval); (c) two-node verbs all-to-all microbenchmark at decode row sizes.

Decision (user, 2026-12-24 08:14): order stays: pipeline optimization first, then expert parallelism. Context-parallel attention
(splitting each user's KV/attention across a group, projected to matter for 50 tok/s/user at 256k) is noted, not scheduled.

Status 2026-12-24 18:00: item 1 done (p021: 288.9 / 384.1 / 502.5 tok/s at 8 / 16 / 32 sequences, 0.83 / 0.86 / 0.86 of 4 separate
nodes, no hash on either side; one graph per group LLAMA_GRAPH_CACHE, decode sends inline, stage-only weights ~6 GB per stage).
Item 3 met at 32k (p016: 3.1x one node). Item 2 in test (p022, PIPE_CACHE). Then item 4 (llama-server on stage 0), then expert parallelism.

Item 2 done (p022): 4 prompts of 16k tokens restored on 4 stages in 0.92 s against 30.9 s prefill, tokens and logits hashes identical;
files lost on one node -> all prefilled, one damaged and one cut short -> only those two. Whole prompts only (no prefix match) and
probably read from the page cache, not cold SSD.

Item 4 design: llama-server on stage 0, the other stages run a worker (pipe-node's loop).
- The server keeps its slots, HTTP, chat templates, tools, grammar and samplers. Its slots are divided into G groups (G = stages).
- update_slots() per turn: take the oldest group on the ring, wait for its logits, post_decode() for its slots (sample, stream), then
  pre_decode() builds that group's next batch and submits it. Each group has its own batch, so G batches are in flight. An idle group
  is skipped; one active user means one batch in flight, as now.
- Last stage returns the full logits of the output rows; stage 0 writes them into the context's output buffer, so
  llama_get_logits_ith and the samplers work unchanged. p023 measures this and the sampling time on stage 0, which also computes.
- Ring messages besides decode: seq_rm / seq_cp / checkpoint / cache save, probe, load (kinds 6-9 exist), in ring order, so a stage
  sees them in the same order as stage 0.
- KV: one stream per slot (-no-kvu; q148: unified is 44% slower at 16). Context shift, MTP and embeddings are off in the first version.
Steps: (a) ring + worker out of pipe-node into a small library; (b) server with one group (correct, no overlap) against the
single-node server's answers; (c) G groups; (d) per-stage cache with prefix match in place of the single-node SSD tier.

Item 4 step (a) (2026-12-24 21:45): a64fx/tools/pipe-ring.h holds the ring, stage-only weights and stage cache; pipe-node is built on it;
regression p025. Sampling on stage 0: full logits back cost 2-5%, a sampler chain 0.75 -> 0.19 ms per token with the top-k
prefilter (p023, p024): 271.7 / 343.6 / 436.2 tok/s at 8 / 16 / 32 sequences, 455.1 at 32 with cuts 8,19,30.

Step (a) passed (p025): 4 stages identical to one node at 8 / 16 / 32 sequences, ~6-7 GB per stage, all cache cases as in p022.
Step (b) next. No new base-lane or fx700 queue entries on 2026-12-25 until the user's demo (jobs/demo.sh) is over.

Step (b) written (2026-12-25): one llama-server command line on every node with PIPE_HOSTS / PIPE_CUTS; stage 0 serves HTTP and samples,
the others follow (tools/server/server-pipe.cpp). The link sits in llama_context (llama_set_pipe_link): decode, memory operations and
sequence states go round the ring, logits land in the context's own output buffer, so slots, samplers, grammar, checkpoints and the prompt
cache are unchanged. A batch without outputs returns after stage 0, so prefill overlaps. A dropped remote state means a new prefill.
Checked on a tiny 6-layer model, 3 stages over TCP on one machine, unified and separate KV: 31 requests, all tokens as one server.
Real model on 4 nodes: p026 (dsP4p).

Step (c) written (2026-12-25): up to PIPE_GROUPS batches (default: the number of stages) in flight. No fixed groups: a slot whose token is
under way sits out, each batch takes at most its share of the generating slots plus a prompt chunk, and the oldest batch is waited for only
when the ring is full or nobody is free. Every batch is acknowledged by the last stage, so a long prompt cannot fill the ring in front of
other users' tokens. Found on the tiny model and fixed: the graph allocator did not check the inputs' sizes when a cached graph was
followed by another shape (an assert here, silent memory overlap in a release build; pipe-node had one shape per group); a cancelled
request's batch index was taken over by the slot's next request. 34 requests incl. bursts of cancelled ones: all tokens as one server.
Real model: p026 (one batch at a time, up to 32k prompts), p027 (dsP4q: 4 in flight, 8 slots, 1-8 users).

Steps (b) and (c) on the real model (p026, p027; 2026-12-25): llama-server on 4 nodes gives the tokens of one node for every one-at-a-time
request; simultaneous ones can differ (batch mix; one node against itself still to be compared). Decode per user, 512-token prompts, 8 slots:
79.0 / 78.9 / 67.8 / 36.1 tok/s at 1 / 2 / 4 / 8 users with 4 batches in flight (one node 89.2 / 47.4 / 20.5 / 17.2; one batch in flight
79.2 / 43.6 / 27.9 / 16.4). Prompt reading 1219 / 1911 / 2097 tok/s at 2k / 16k / 32k (one node 764 / 646 / 636). Decode loss against
4 ideal nodes at 8 users, per batch and stage: +0.50 ms extra compute, +0.38 ms imbalance, +0.30 ms hand-over on 5.14 ms (p021).
Requirement for expert parallelism (capacity): 25 KiB of context per token, 1.9 GiB per 256k user on a stage with 3 attention layers, so
~10 such users per 4 nodes; a user's context must live on ONE node of an expert group, copies on all 4 would hold ~11 users on 16 nodes.
Next: p028 cuts and 128k / 256k contexts; then step (d), SSD cache with prefix match.

p028 / p029 (2026-12-25): cuts 10,21,32 give 303.7 tok/s at 8 users and 396.3 at 16 (10,20,31: 288.0 / 381.3; +5.5% / +3.9%): use them.
One node against itself differs in the simultaneous requests just as the pipeline does (10 of 34 with 4 and with 8 slots, never in one-at-a-time ones): it is the
batch mix, not the pipeline. Contexts, 4 stages, RssAnon after context creation: 1 x 256k 7.6-8.2 GB, 4 x 128k 9.2-10.4 GB per node; prompt
2021 tok/s at 128k, 1782 at 256k (one node 555 at 128k). Decode, mean of 64 steps incl. the first ones: 40.0 tok/s at 128k, 30.8 at 256k,
4 users 128k 32 each; one node 19.6, but llama-bench's steady speed there is ~60-68: p030 dsP4u separates the first steps.

p030 (steps 16+ of 160, one user, cuts 10,21,32): 13.0 ms per token at 2k (76.7 tok/s), 18.0 at 128k (55.5), 22.1 at 256k (45.2); one node
14.5 at 128k (69.0). The first step after a prompt takes 0.16 / 0.47 / 0.69 s (all four stages): it made the means of p028 look like 40 and
31 tok/s. At 256k a stage takes 5.5 ms, its graph 4.0: the k-pool input lists (65k pools, ~1.4 MB + 1.3 MB of marks) were rebuilt for the
whole context on every token AND in every stage. Now kept across batches (0c34f4d92; tiny model: 34 requests identical to the old code, and
pipeline = one server, with LLAMA_KPOOL_CHECK=1); p031 dsP4v and q157 dsZz19 measure it.

p031 (k-pool lists kept; median step, one user): 77.2 / 65.4 / 57.7 tok/s at 2k / 128k / 256k (rebuilt lists: 41.6 at 256k); 4 users with 256k
each: 53.2 each, 12-16 GB per node. One node (q157): 85.4 against 77.9 tok/s at 32k, 72.0 against 67.5 at 128k. Means are lower (39.9 at 256k):
a pause of ~0.29 s per stage each time the pool list crosses a multiple of 64 (every 256 tokens). Cause: the decode graph's work buffer
reserved the prefill path's f32 K / V area (1.3 GiB at 256k, never used in decode), and a slightly larger graph doubled it. dec_area() needs
~1 MB. p032 dsP4w, q158 dsZz20.

p032 (both fixes; averages of steps 16+): one user 65.6 tok/s at 128k, 58.4 at 256k (320 steps, slowest step per stage 6 ms: the pause is
gone); first step 0.17 s instead of 0.48 / 0.67 s. **4 users with 256k each: 52.7 tok/s each, 211 in all: the target of ~50 tok/s per user
at 256k holds with 4 users on 4 nodes.** 8 users with 128k each: 29.5 each, 236 in all. Per node 12-16 GB resident after context creation
with 1M tokens of context in all. One node at 128k: 74.8 tok/s (q158; 67.5 at the start of the evening). A stage takes 4.0-4.5 ms per
batch of one token and 7.2-8.3 ms for two: batching two sequences saves only ~10%. p033 dsP4x: where the second token's time goes.

p033: a decode batch of 1 / 2 / 4 sequences takes 2.98 / 5.80 / 8.78 ms on stage 1 at 2k (graph of 130 / 298 / 298 nodes): with more than one
sequence the delta-net layers left their engine for ~21 separate nodes each; and at 64k the indexer took 0.94 ms for two sequences (0.29 for
one), half of it threads idle on the other sequence's masked keys. Now: the engine takes NS sequences (groups of 4, weight passes shared,
states in place; bit-identical to one at a time in the emulator) and each token's visible keys are split evenly. q160 dsZz22, p034 dsP4y.
q159: GGML_MOE_XPF1 97.93 against 97.77 tok/s: noise, stays off.

q160 / p034 (several sequences per batch): the engine is identical to one sequence at a time at the model's shapes (2, 3, 4, 6 sequences; 1, 12,
48 threads). One node, 512-token prompts: 1 / 2 / 4 / 8 users 85.8 / 60.9 / 39.8 / 22.1 tok/s each (before 84.5 / 50.0 / 32.9 / 20.1).
4 nodes, cuts 10,21,32, steps 16+: 2k context 8 users 49.6 each (41.4), 16 users 32.1 each (26.6); 128k 8 users 37.7 each (29.5);
**192k, 8 users: 33.4 each, 267 in all, 15-21 GB resident per node** (1.57M tokens of context). Greedy tokens of a batch part from one at a time
at near ties (before and after); p037 dsP5b measures the log probability instead.

Step (d), written: every stage keeps its part of a cached prompt on its own SSD (LLAMA_CACHE_DISK, server-pipe.cpp stage_files), named by the id
that stage 0's file carries. Prefix matching stays on stage 0. All stages restore at once (messages 19, 15); a dropped entry is dropped
everywhere (17); at launch the stages agree on the entries that are whole (18), the rest is removed; a missing or damaged part means a
new prefill. Device writes run in the background. New for one node too: the last 4 checkpoints go into the file, so a chat whose template drops earlier
reasoning goes on from the SSD (before: a new prefill). Checked on the tiny model (a64fx/tools/pipe-cache-test.py): relaunch, a file deleted,
one damaged, all stages killed, chat continuation. p035 dsP4z on the real model; p036 dsP5a: timeline of a batch of 2 and 4.

p035 (step (d) on the real model; the files out of the page cache before the relaunch): a 153k-token chat goes on after a relaunch in 2.4 s
(restore 1.86 s, 30 new tokens 0.56 s) against 84.2 s without the cache; 32k: 2.3 against 16.9 s, 4.6k: 0.9 against 2.9 s. All three reused all but the
last answer's reasoning (checkpoints in the files). A save holds each stage 0.45 s at 153k. 5.1 GB for the three chats on 4 nodes.
p037: batches of 1 / 2 / 4 / 8: log probability of a real text 1.6455 / 1.6485 / 1.6491 / 1.6476 per token (standard error of the difference 0.005):
no measurable loss, but 4.4% other first choices, as before the new engine. p039 dsP5d looks for the source.
p036: what is left in a 2-user batch at 2k (4.57 ms on stage 1): engines 2.80, matrix products outside 0.73, attention 0.48, small nodes 0.56.

Expert share (from the engine's phase tables, q154 / q157, one user, per layer): experts 48 us (gate/up 24, their prefetch 5.5, wait 6, down 9.4, quantize 3),
router and shared parts 12, hyper-connection part of the FFN half 36, delta-net half 79. Per token (~10.2 ms): experts ~1.9 ms, 19%. Split over
4 nodes with perfect balance and a 6 us exchange per layer this saves ~1.2 ms per token at the very most: 12%, not the 2-3x hoped for above. All nodes of a
group can hold all experts (a stage's weights are ~3 GB), so the split can balance the active experts exactly; inputs need no exchange,
only the summed output (8 KB per token). p038 dsP5c measures the exchange. For throughput and capacity, independent pipelines win: 16 nodes as
4 x (4 stages) are 16 users with 256k each at ~52 tok/s (4 users per pipeline measured, p032).

p040 (bench-xchg): one exchange between 4 nodes: 4.8 us for 2 KB from each, 6.7 us for 8 KB (8.8 with a one-thread sum); between 2 nodes 3.8 and 4.8 us.
q161 (one-node server, cold SSD, relaunch): a 66k-token chat goes on in 2.5 s (109 s without the cache), 8.7k in 0.8 s (12.2 s).
p039 / p041: the other first choices in a batch (4.4%) show from the first step on, whichever engine is off; the rotary base times 1 + 1e-4, always one token
per batch, gives the same (4.8%, rms 0.245 against 0.227): the 8-bit activations answer a small change of the input like this. p043 repeats it with
a change in the last place only (1 + 1e-6 was lost in rounding).
One user, options: experts over 4 nodes saves ~1.15 ms per token (77 -> 84 tok/s at 2k, 58 -> 63 at 256k) for 4x the nodes; one draft token per result in the idle
stages, 70% right (MTP d1 on one node: 55-83%), 1.5 ms per draft: ~118 and ~91 tok/s (simulation, rollback of the recurrent states not counted), same nodes.
Expert parallelism, first version: ggml-xgroup.cpp, sdot.cpp decode_t (GGML_XG_HOSTS); p042 dsP5f measures it on 1 / 2 / 4 nodes in lockstep.

p043: the last place of the rotary factor changed, one token per batch: 4.5% other first choices, like batching (4.4%). Closed: 8-bit activations amplify any change.
p042 (experts over a group of nodes): right (same log probability on every node, 1.690 / 1.693 / 1.690 on 1 / 2 / 4 nodes) but no faster. The engine's call: p50 58.0 / 53.9 / 47.0 us,
mean 59.0 / 58.4 / 56.8: a layer now waits for the slowest of the nodes (their parts arrive 11 / 20 us after the own is done, the wire takes 5 / 7), and
rare slow calls hit every node. 32k: 86 tok/s on one node, 83-86 on 4. Stopped here; the code stays, off by default.
Speculation in the idle stages (PIPE_SPEC): tiny model, 3 stages: tokens identical with 0 / 76 / 100% right drafts, 75 / 124 / 163 tok/s against 89. p044 dsP5g: real model.

## 2026-12-26: upstream sync, Mistral 5 (NemoChonk) stages, speculation on the real model

**Sync.** Upstream 26d4e0308 (691 commits since 7258196bf) merged on `a64fx-sync` (31 conflicts in 12 files), then into the pipeline on
`a64fx-pipe-sync` (8 more in 6 files). Lane `sync` of the autoloop (~/llama-sync, syncqueue.txt) tests it next to the base build; it goes
into a64fx-base / a64fx-pipe when syA / syB show no loss. Tiny model on x86: tokens equal to the base, log p within 5e-7; one node, three
stages, cache over restarts, speculation all pass. The tiny model had to change: pooling type -1 is refused now, attention biases are
applied now (the old code ignored them; the real Qwen4 has none). Row lists for the sparse attention (LLAMA_KV_ROWS=1) are off by default
on CPU-only systems, since the A64FX attention engine does not take them.

**Mistral 5 Nano / Flash.** A stage's memory is made in one place for every architecture; NemoChonk's graph runs a range of layers; the
stream is `n_embd_pipe` wide (3 x n_embd there, 4 x n_embd for Qwen4). Tiny random NemoChonk, 6 layers: 34 requests on 3 stages = one node.
Missing: the model file on the cluster, and A64FX engines for its gated DeltaProduct mixer (3 Householder steps per token) and its MoE
(512 experts, 10 used, squared ReLU, latent width); until then it runs on the generic kernels.

**Speculation (p046, 4 nodes, one user, oracle drafts).** Every token equal to the run without drafts.

| context | no drafts | 0% right | 73% right | 100% right |
|---|---|---|---|---|
| 2k  | 72.5 tok/s | 72.6 | 114.6 | 136.0 |
| 64k | 66.0 tok/s | -    | 104.7 | -     |

p044 / p045: the rollback input `rep_cols` has no reader on a later stage with the merged mixer node, so it had no buffer (fixed). The MTP
head was loaded without weights (`load_mtp` off): p047. **Expert split, no context:** 98.0 tok/s on one node, 98.0 on four: closed.

**Prompt cache.** The SSD copy of a conversation stays until its longer successor is on the SSD too; before, a crash lost both.

**syB, p047, merge done (2026-12-26).** 131k context: 74.5 tok/s before and after the upstream merge, prefill at 65k 533 / 536 tok/s; the sparse
attention's row lists (LLAMA_KV_ROWS=1) are 3.4x slower at 32k (26 against 87 tok/s), so they stay off. a64fx-base and a64fx-pipe have the merge.
MTP head in the idle stages, 4 nodes, one user, tokens equal: 2k documentation 75.2 -> 107.9 tok/s (74% right), 2k source 74.4 -> 116.0 (87%), 64k
47.3 -> 106.1 (87%; without drafts p046 gave 66: p049 repeats it, on the merged branch). A draft takes 1.9-2.0 ms.

**Mistral 5 Nano.** 28 MoE layers, 512 experts of 2 x 768 x 4096, top 10, mxfp4 (1.71 GB per layer). mxfp4 experts on the SDOT tiles without loss (MD 4:
FP4 codes by table lookup, byte exponents); emulation: rel. error 2e-4 against the generic path. p048 dsM1: first runs, starts when the file is there.

**p048 dsM1: Mistral 5 Nano on 4 nodes, first runs.** Works, chat answers make sense. Experts on the generic kernels / on the SDOT tiles: prefill 2k 25.9 / 138.3
tok/s end to end, decode 11.2 / 18.6 tok/s; 32k: 287.8 and 16.7. 13-15 GB of weights per node. Stage profile (prefill, 2 ubatches, 5.65 s): stream mixes
(MUL_MAT 3 x 3, 1 x 3, 3 x 1) 3.2 s, tanh (clamp of the experts' activation) 0.94 s, experts 0.40, SSM_CONV 0.18, GATED_DELTA_NET 0.18, 3072 x 24 matrices 0.13,
router 0.12. Decode 14.4 ms per stage and token: tanh 4.0, stream mixes ~1.7. Fixed: SVE tanh, a kernel for tiny weight matrices, 24-row q8_0 matrices on the
int8 tiles. p050 dsM2 measures it, and the MTP head.

### p049 (merged branch, MTP head, 4 nodes, one user)
2k documentation 75.3 -> 112.9 tok/s (83% of drafts right), 2k source 75.1 -> 115.7 (87%); 64k without drafts 68.6 (p047: 47.3, p046: 66).
64k with the MTP head 13.2 tok/s at 76 ms per step, against 106.1 in p047, with 90% of the drafts right and the same tokens. Slow 64k runs come
and go, with and without drafts, so it is not the draft code alone. Not explained: p051 dsP5j logs every step on every stage.

### Fork housekeeping (12-26)
- `build-cann.yml` has no active job upstream, so GitHub reported a failed run (and an e-mail) for every push to any branch. Disabled in the fork's Actions
  settings; the file is unchanged, so upstream merges stay clean. Back on: `gh workflow enable build-cann.yml`.
- Old Qwen4 copies (HF original, UD-Q4_K_S, both Q4_0 files) were deleted from ~/models: parts that name the Q4_0 baseline (`$Q40`) no longer run.

### p050 dsM2: Mistral 5 Nano after SVE tanh, stream mixes and 24-row matrices (4 nodes, one user; p048 before)
| | p048 | p050 |
|---|---|---|
| prefill 2k / 32k, tok/s | 138.3 / 287.8 | 465.8 / 766.2 |
| decode 2k / 32k, tok/s | 18.6 / 16.7 | 36.2 / 29.8 |
| decode 2k, rollback mode without drafts | - | 33.5 |
| decode 2k with the MTP head | - | 53.0 (77% of 127 drafts right, 2.6 ms per draft, all 129 tokens equal) |
Stage 1 profile, prefill of 2 ubatches (thread 0, with waits): experts 415 ms, delta-net 175, SSM_CONV 158, router 136, CONCAT 56, q8 matrices about 450.
Next (p052 dsM3): delta-net skips the 64 of 128 state rows whose values are padding, SVE SSM_CONV, router in K blocks.

### p051 dsP5j: 64k decode traced, fx04-07
Three runs each: 66.6 / 66.6 / 66.9 tok/s without drafts, 104.0 / 103.3 / 103.4 with the MTP head; no slow step on any stage. The slow runs of p047 (no drafts,
47) and p049 (MTP, 13) were both on nodes among fx24-28, where other runs of the same jobs were fast: it comes and goes, cause not found.

### p052 dsM3: Mistral 5 Nano, second round (4 nodes, one user, fx08-11)
| | old kernels | new |
|---|---|---|
| prefill 32k | 770.4 | 824.1 / 820.7 |
| decode 32k | 29.8 | 30.4 / 30.1 (all 129 tokens equal) |
| prefill / decode 2k | 465.8 / 36.2 (p050) | 522.5 / 36.3 |
| decode 32k, rollback mode, without drafts / with the MTP head | - | 29.0 / 50.1 (94.5% right, 129 of 129 tokens equal) |
Per call, prefill: SSM_CONV 9.9 -> 1.4 ms, delta-net 11.0 -> 4.1, router 8.5 -> 3.3. The four stages are balanced (35-36 s of compute each).
Found: LIGHTNING_INDEXER 56 ms per call at 5k keys (two per ubatch and stage, grows with the context) ran the generic loop, because this model's indexer
cache is f16 and the SVE kernel took f32 keys only. f16 path written (8 tokens share tiles of 32 converted keys); p053 dsM4.

### Muse Glimmer 1.5 30B (dense; asked for 12-26)
Architecture in the fork since the sync. Meta's INT4 weights (scale + zero point per 256, stored as q4_K, 15.7 GB) become Q4_G64 with the 4-bit codes copied
(a64fx/tools/q4k-to-g64.cpp; the scales are rounded to fp16). q162 mgA: conversion, perplexity of both files, speed on one node. Drafter (DFlash-2, 1.9 GB) not fetched.

### DeepSeek V4.1 Flash
All 8 parts in ~/models/deepseek41, SHA-256 checked (12-26 13:23).

### p053 dsM4: Mistral 5 Nano, f16 indexer keys (4 nodes, one user, fx24-27)
32k: new 816.6 / 822.6, old 825.4 tok/s of prefill (no gain); decode 34.3 / 34.1 against 30.5 (129 of 129 tokens equal); with the MTP head 56.4 (94.5% right,
tokens equal). 64k: 645.6 and 32.3. 2k: 526.0 and 36.5. At 32k the indexer is 11.2 s of stage 1's 35.5 s (188 ms per call, two per ubatch), at 1.6 TFLOPS
before and after for D = 128, H = 64: the number format was not the limit, the kernel was. LI-GEMM (2 vectors of heads x 12 keys, 24 accumulators, tests OK): p054.

### q162 mgA: Muse Glimmer 1.5 30B on one node
Every one of 414 M blocks of 64 weights copied exactly (one scale per 256 throughout); perplexity 5.0121 as Q4_G64, 5.0129 as Meta's q4_K (8 x 512 tokens).
Prefill 218.2 (512) / 196.4 (4096) tok/s, decode 31.5 / 28.6 tok/s at depth 4096. Meta's file as it is, on the generic kernels: 6.3 / 5.1 tok/s.
Profile, decode: FFN and attention matrices 49% of the bandwidth roofline, RMS_NORM of the hidden state 9% on one thread (14 us per call): split, q164.

### q163 mgB: Muse Glimmer 1.5 with the DFlash-2 drafter (one node, llama-server, greedy, 400 tokens each)
| decode, tok/s (drafts accepted) | code | prose | text edit |
|---|---|---|---|
| no drafts | 31.0 | 31.0 | 30.2 |
| at most 3 | 33.9 (60%) | 26.6 (40%) | 41.1 (85%) |
| at most 7 | 42.4 (36%) | 27.7 (18%) | 69.0 (74%) |
| at most 15 | 22.6 (16%) | 18.4 (12%) | 48.1 (48%) |
With drafts 8 of 9 greedy texts leave the one without drafts after 80-807 characters. Batches of several tokens take other kernels than single tokens, so rounding
is the likely cause, but this is NOT shown yet: compare the logits of T = 1 and T = 8 on the same text. Next: draft length that follows the acceptance rate
(prose loses speed today), cost of one draft pass.

### p054 dsM5: Mistral 5 Nano, indexer (4 nodes, one user, fx24-27)
| | p053 | p054 |
|---|---|---|
| prefill 32k / 64k | 819.6 / 645.6 | 1187.9 (1185.3, 1190.5) / 1219.2 |
| decode 32k / 64k | 34.2 / 32.3 | 34.9 / 33.1 |
| decode 32k with the MTP head | 56.4 | 57.7 (94.5% right, 129 of 129 tokens equal) |
Indexer 187.8 -> 13.2 ms per call. CORRECTION to p053: the run with GGML_LI_GEMM=0 is just as fast (1185.7), so LI-GEMM is not what helped. At H = 64 the new time
would mean 23 TFLOPS (peak 6.1): this model has 8 indexer heads or fewer, p053's f16 path excluded those for prompts (they stayed on the generic loop), and the
few-heads f16 path added with LI-GEMM is the gain. The 64 heads came from the tiny test model, not from the real file. LI-GEMM itself: 9% at H = 64
(26.7 against 29.5 ms, 6144 keys). GGML_RMS_SPLIT: decode 34.1 -> 34.9.
Stage 1 at 32k now: experts 6.6 s of 25 s, q8 matrices about 7.8, delta-net 0.93, CONCAT 0.90, indexer 0.79, router 0.65.

### q164 mgC: Muse Glimmer 1.5, one node
RMS_NORM split: decode 31.56 -> 32.74 / 33.18 tok/s. Prompt of 16k: 172.4 tok/s; decode 26.9 at 16k and 23.8 at 32k. Next: q165 mgD (cost of a draft round).

### q165 mgD, q166 mgE: a round of drafts (Muse Glimmer 1.5, one node)
- Rounding explains the different greedy texts: ub 8 against ub 1 on the same text, mean KLD 0.0005, the same top token at 98.8% of positions (ub 512: 98.2%).
- A round takes about 82 ms; the target's pass over 8 tokens is 61 of them, the drafter (T = 8, head included) and the rest about 20. The earlier guess that the drafter
  takes half was wrong. ms per batch: 1: 30.0, 2: 42.4, 3: 48.8, 4: 63.2, 5: 72.2, 8: 60.8, 9: 63.7, 12: 73.2, 16: 110.0, 24: 133.9, 32: 159.8.
  At the rate of long prompts 8 tokens would take 39. FFN gate + up run at 8.9 TOPS at T = 8 (fused), ffn_down 8.0, attention 5.7-6.6; prefill 11.5.
- Next: q167 mgF (switches of the dense kernel at small T), then a draft length that follows acceptance and these costs.

### q167 mgF: small batches (Muse Glimmer 1.5, ms per pass)
Default 2 / 4 / 5 / 8 / 16 tokens: 42 / 63 / 72 / 61 / 109. PK_MINT=4: 4 tokens 56, 5 tokens 54 (2 tokens on it: 46, worse). PK_PF=5 (weights also into L2): 8 tokens
57.6, 16 tokens 105. KC, TG = 8, L2D 32 / 64: nothing. New defaults: MINT 4, L2 prefetch up to 24 tokens (sdot.cpp pk_pf_t). The bound for 8 tokens is about
39 ms of compute at the prompt rate plus 17 ms to stream 15.7 GB once: 39 alone is not reachable. From 5 to 12 tokens the cost is nearly flat, so longer drafts are cheap.
common/speculative.cpp: drafts pause when a round costs more per token than plain decoding (one sequence; LLAMA_SPEC_ADAPT=0 off). q168 mgG measures both.

### q168 mgG: small-batch defaults and pausing drafts
Muse, ms per pass of 4 / 5 / 8 / 12 tokens: 62 / 73 / 62 / 73 -> 52 / 50 / 58 / 72. Qwen4: unchanged or a little faster (5 tokens 37-38 -> 34; 512 tokens 558-573 both).
Muse decode, tok/s (prose / code / text edit): no drafts 31.8 / 31.8 / 30.9; up to 7, always 29.4 / 45.0 / 72.8; up to 7, pausing 32.9 / 43.7 / 72.7;
up to 11, always 24.5 / 36.0 / 67.1; up to 11, pausing 30.8 / 30.7 / 67.0. Recommended for this model: --spec-draft-n-max 7, pausing (default).
Longer drafts do not pay: 11 is slower on every task (acceptance falls, and target and drafter both run 12 tokens).

### DeepSeek V4.1 Flash: stages (12-26 evening)
File: 40 layers, n_embd 5120, 384 experts (6 used) of 5120 x 2304 in mxfp4: 7.2 GB of experts per layer, dense matrices Q8_0; 3 layers per node = 14 stages.
N-gram (Engram) table: 768 M rows of 256 values, Q4_K, 110 GB, read by layers 1 and 14 only (stages 0 and 4: LLAMA_STAGE_DIR on their NVMe).
Row between stages: 4 streams + pre-mix (20484), top-k ids (512), candidate blocks (2048), one new compressed row (640) = 23684 floats, 95 KB per token.
The compressed KV of the source layers (2, 8, 14, 20) is not sent whole: every later stage keeps a mirror and gets the new rows with the stream.
Tiny random model (test-llama-archs -a deepseek41 -o): 2 to 6 stages, every cut, one and two sequences: logits / tokens identical to the whole model.
Kernels: gate + up + SwiGLU as one node for mxfp4 (before: q4_0, q4_G64 only) and for the clamped SwiGLU; emulated tests OK.
Queued: q169 (kernel test, 48 threads), p055 (first runs on 14 nodes: 2k, op profile, 32k, chat).

### s002 dsD2: first DeepSeek layers on nodes (12-26 20:00)
3 layers on one node: prefill 85.9 tok/s, decode 18.85 ms (53.0 tok/s); 6 layers on two nodes: 38.2 / 27.0. RssAnon 22.7 GB for 3 layers. The n-gram table
was staged to the NVMe in 121 s (103 GiB). 16k did not finish in 900 s. Gate + up as one node: 53.0 vs 52.1 tok/s decode, prefill equal within noise.
Per 1024 tokens (3 layers): attention 10889 ms (92%), grouped q8 matrix 314, experts 228, reads 102, all else 303. Per decoded token: attention 12.5 of 21 ms.
Cause: one shared key head of width 512 with 64 query heads is outside fa.cpp's shapes: generic loop, one query x key at a time.
New: namespace mqa in fa.cpp (visible keys only, GEMM-like kernels; decode split over all threads), q8_0 with a matrix per group. In s003.
dsBP rebuilds ~/llama-pipe so that p055 (14 nodes, waiting) runs with both.

### s003 dsD3: the new attention and grouped q8 matrices (12-26 21:00)
test-fa 109 OK, test-sdot groups 61 OK at 1-48 threads.
3 layers, one node, 2k: prefill 85.9 -> 1257.4 tok/s, decode 53.0 -> 149.3 (6.70 ms). 6 layers, two nodes: 38.2 -> 854.4 (2k, too short to fill the pipeline),
1304.8 at 32k; decode 27.0 -> 96.1 (10.41 ms), 83.9 at 32k. Attention per 1024 tokens (3 layers): 10889 -> 62 ms.
Projection, 14 stages, one user: 6.70 + 12 x 3.71 + 1.2 = 52.5 ms, 19 tok/s without drafts; prefill about 1300 tok/s once the pipeline is full.
A stage's 1024 tokens take ~680 ms at 32k: experts gate + up 58 + 15 wait per layer, down 24, attention 37 + 5-15 wait, q 16, output 12 + 11, shared expert 10.
p055 waits (estimate 12-27 11:52); ~/llama-pipe was rebuilt at 20:55 with these kernels.
s004 dsD4: key chunk 48-256 (12 threads' buffers overflowed the L2), token embedding mapped at load, decode-only profile.

### p055 dsD1: DeepSeek V4.1 Flash complete on 14 nodes (12-26 21:53-22:51)
The answers make sense (capital of Japan; a correct Fibonacci function): the stage split and the kernels hold on the real model.
2k: prefill 138.5 tok/s end to end (2 chunks through 14 stages), decode 60.6 ms (16.5 tok/s). 32k: 794 tok/s, decode 73.4 ms. Chat: 19.0 and 18.9 tok/s.
Stages compute 21.6-28.8 s of the 41.3 s at 32k; slowest stage 4 (second n-gram layer), then 3 (its link was busy 16.9 s for 3.1 GB: 0.18 GB/s, others 7).
Loading takes ~380 s (22 GB per node from the home file system). RssAnon 22 GB per full stage.
### s004 dsD4
Keys per chunk 48 / 96 / 144 / 192 / 256: 90 / 91 / 90 / 106 / 102 ms (means of 2): 96 stays the default. 3 layers 2k: 1355 / 168.1 tok/s; 6 layers 32k: 1356 / 87.8.
Decode per layer (stage 1): grouped output matrix 150 us (240 GB/s), q_a 5120 x 1280 101 + 16 (70 GB/s: why?), attention 85, softplus + sqrt 34, clamped GLU 14.
New (s005): groups in one pass, attention output cut by cache lines, SVE softplus / sqrt, one-row GLU on all threads; timers and variants for q_a.
Next: p056 dsD6 (14 nodes: one user, 14 users, chat).

### s005 dsD5: DeepSeek decode fixes (12-26 23:40)
1k prompt, 400 tokens. 3 layers: 183.5 tok/s (5.45 ms); groups one by one 175.7; input prefetch 177.3; whole tiles below 4000 blocks per CMG 188.2.
6 layers: 9.94 (s004, 2k) -> 9.08 ms, 110.2 tok/s. Per layer: grouped matrix 150 -> 63+13 us, softplus 26 -> 5, sqrt 7 -> 2, clamped GLU 13 -> 1; attention unchanged (87).
q_a 5120 x 1280: 14 us quantize + 12 us waiting for partial sums + 16 us kernel: whole tiles there now (q8, a tile per thread or more, < 4000 blocks).
DSpark drafter (8.5 GB) approved 12-27: f008.

- **p056 (dsD6, 14 nodes, DeepSeek V4.1 Flash complete):** one user, 2k: prefill 148 tok/s end to end (two chunks walking through 14 stages), decode
  18.7 tok/s (53.5 ms per token); 14 users: prefill 877, decode 170.9 tok/s in all (12.2 each); chat 15.2 and 20.7 tok/s, both answers right.
  The job ran into its time limit after the last chat. The slow link sat behind stages 2 and 3 again (11.2 s for 2.8 GB behind stage 3).
- **f008:** the DSpark drafter is on the cluster (8.5 GB, checksum right): 3 layers, blocks of 5, reads the inputs of layers 37, 38 and 39.
- **DSpark in pipe-node (pipe branch):** the last stage (layer 39, output head) also holds the drafter. The inputs of layers 37 and 38 travel there in the
  pipe row (`LLAMA_PIPE_FEATS=37,38`, +10,240 floats). After every result the last stage sends a block of 5 drafts to stage 0, which lets them
  in one per batch behind the newest true token; a wrong one is taken back on every stage. New for that: the compressed KV state can now be
  taken back over several earlier batches (snapshots shift from batch to batch). Tiny model: every setting gives the same tokens as without
  drafts, and the drafts are the same whether the layers are on one node or spread out. BF16 matrices per group (drafter's attn_output_a) use the
  int8 kernel: the first test showed garbage (stride of the converted groups), fixed, 24 of 24 right.
- **p057 dsD7** queued: eight settings in one load (drafts, confidence cut, block spacing, prompt chunk 256/512), 32k, op profile of the last stage.

### p057 dsD7: DSpark drafter on 14 nodes (12-27 01:29)
| 2k prompt, one user, 256 tokens | decode tok/s | drafts right |
|---|---|---|
| no drafts | 17.6 | |
| 5 drafts, a block after every token | 40.7 | 79.6 % |
| confidence cut 0.3 / 0.6 | 41.9 / 41.6 | 80.3 / 93.1 % |
| new block only when 3 or fewer are left | **47.7** | 79.7 % |
| ... 1 or fewer | 46.4 | 81.1 % |
| 3 drafts | 43.6 | 79.2 % |

Same 257 tokens in all nine rounds. 32k: 32.0 tok/s (block after every token; p055 without: 13.6), 73 % right.
Prompt chunks at 2k: 1024 -> 10.8 s, 512 -> 6.2 s, 256 -> 4.05 s (506 tok/s). One stage takes about 0.02 s + 0.69 ms per token of a chunk.
Round 7 decoded without drafts at 8.5 instead of 17.6 tok/s: stage 2 computed 42 s instead of 24 over the job. One node, cause unknown.
Drafter: 11.2 ms per block, 17.2 GB on the last stage in all. ARGMAX 2.1 ms (scalar), output head for 5 tokens 2.1, experts 1.9, GET_ROWS 0.75 (embedding pages
pushed out by loading the drafter), a 5120 x 512 int8 matvec 0.35 against 0.02 on other stages (waiting for partial sums).
Done for p058: SVE argmax, embedding locked in memory, whole tiles for short int8 matvecs, block spacing 3 by default.

### Drafts in llama-server (pipe branch)
`PIPE_DSPARK=FILE` on every stage. The front end context decodes drafts while the server waits for logits; when the server then decodes the same token at the same
position it only claims them, otherwise all stages take them back. The server code does not know about it, so sampling with temperature works too. Only while one user is
alone. Tiny model: greedy, sampled, cached, three users at once: all answers the same with and without drafts.
Found on the way: a DeepSeek stage whose shared key rows come from another node could not save its part of a cached prompt (crash at the second conversation). Fixed.
**p058 dsD8** queued: chunks 128 / 256 / 512 at 2k and 32k, decode time per stage, chat with drafts.

### p058 dsD8 (12-27 02:19)
**Chat through llama-server with drafts, one user:** 46.0, 52.9, 39.9, 40.0 tok/s for four questions (p056 without: 15.2, 20.7); a 6k-token text is read at 788 tok/s.
2k: no drafts 18.9; drafts 43.4 (first round), then 46.2, 46.2, 46.6, 45.7 tok/s: spacing 2 or 3 and the confidence cut make no difference. 32k: 32.6, 32.3, 32.6. Tokens the same in all rounds.
Prompt chunks, 2k: 1024 -> 11.0 s, 256 -> 4.07 s, 128 -> 2.91 s (704 tok/s). 32k: 1024 -> 40.7 s, 512 -> 34.1 s, 256 -> 33.1 s (990 tok/s). 256 is the default for this pipeline.
Drafter block 11.2 -> 9.8 ms. Decode compute per stage 3.3-4.9 ms (3 layers), 52.5 ms for all 14: stages 0 and 4 (n-gram reads from the SSD) about 1.3 ms above the fastest.
The job hit its time limit after the last answer (loading three times takes 20 min).
**s006 dsD9** queued: decode-only profile and one step node by node.

### s006 dsD9: one decode step, decode graphs only (two nodes, layers 0-5)
8.9 ms per token for 6 layers and the output head; keeping snapshots of 7 tokens costs nothing (8.91 / 8.94 ms). Inside the graph a layer takes 0.945 ms (layers 3-5):
experts 209 us, attention's int8 matrices 284, shared expert 91, attention 88, small f32 matrices 56, all other steps 217. Output head 877. The rest of a step,
about 0.5 ms per node, is outside the graph. The 95 us per SET_ROWS seen before came from the prompt pass (now 2.9 us).
On node 1 also: n-gram rows from the SSD 400 us, a 512 x 128 matrix 177 us (waiting for partial sums), one token embedding row 201 us (unexplained), engram matrix 245 us.
Changes: every thread quantized the whole input row itself (14-22 us per matrix): now once per CMG, shared by its 12 threads (GGML_SDOT_CMGQ); int8 gate + up + SwiGLU
of the shared expert in one step; whole tiles for very small matrices; memory preparation without a cell copy. Tests: 30 of 30 at 16 threads, tiny model exact.
**s007 dsD10** (6 layers, two nodes): a loss as it stands. 9.07 / 9.17 ms per step with the shared rows and the fused step, 8.71 ms with GGML_SDOT_CMGQ=0.

| us per call | before | s007 |
|---|---|---|
| q_a 5120x1280 | 29 | 126-131 (177 in the first layer of a stage, 10-12 in the others) |
| 8192x5120 | 92 | 79-80 |
| shared expert gate + up | 63 | 42-43 |
| experts gate / up | 121 | 111-114 |
| 6144x25600 | 245 | 233 |

Outside the graph 240-257 us per stage: memory apply 14-16, graph check 27-34, alloc 6-8, inputs 33-40, batch check 20-26, reserve and
update 15-17, init_batch 54-61, after the graph 13-32. Suspect: sched_yield every 1024 spins in the shared-row wait (hands the core away at the
start of a step). Changed: yields only after 2^20 spins with >= 48 cores (GGML_SDOT_YIELD), plan cache by graph uid.

**s008 dsD11** (6 layers, two nodes, two rounds), ms per step: new waits 9.09 / 9.33, GGML_SDOT_YIELD=1024 9.05 / 9.04, GGML_SDOT_CMGQ=0
8.60 / 8.52. So sched_yield was not the reason. pipe-node attaches no thread pool, so ggml made and freed one per graph: ~104-109 us before the first
node, and the shared rows, kept per pool, were allocated and touched anew each step (167 us in the first matrix, never freed). llama-server attaches a
pool, so chat did not pay this. Fixed: pools are kept between graphs (GGML_POOL_KEEP=0: as before). 7 of 7 token checks exact.

**s009 dsD12** (6 layers, two nodes, two rounds), ms per step: pool kept 8.17 / 8.32, GGML_POOL_KEEP=0 9.02 / 8.99, GGML_SDOT_CMGQ=0 (pool kept)
8.64 / 8.62. The first matrix takes 21 us (130 before). Kept.

Then, from the node trace: 512 gathered keys converted to f16 by one thread (92 us per stage), hc mixes 24x20480 on 12 of 48 threads (13-15 us, twice per
layer), rope table computed again for the way back (~18 us per stage), 94-131 us before the first node (graph hash). All four changed.

**p059 dsD13** (14 nodes, pool kept, shared rows, fused step): 2k with drafts 50.0 / 50.1 tok/s after a first round of 47.1 (p058 46), without drafts 20.3 / 20.9
(18.9), tokens identical in all rounds. Chat 48.2 / 57.5 / 41.7 / 42.3 (46.0 / 52.9 / 39.9 / 40.0), 6k text read at 799 tok/s.

**s010 dsD14** (6 layers, two nodes): 8.17 / 7.99 ms with the four changes, 8.57 / 7.92 without the split of the f32 rows, so that split is not shown to help (hc mixes
13-18 us either way). Gathered keys 92 -> 4 us, rope back 22 -> 7 us per stage. Still ~95 us before the first node: not the graph hash.

## 2026-12-27: Qwen4 and Muse beside the DeepSeek jobs (asked for by the user)
What earlier runs said about prefetching on Qwen4: with every weight already in L2 (GGML_ORACLE=27) an FFN half takes 47 us instead of 58 (p50, q157). Requests at the start of a node
(GGML_MIXER_PF, GGML_HC_UPF) lost, they get in the way of what runs then. Raw kernels, 48 threads from HBM: 762 GB/s with the engine's prefetch (16 lines, inside a
tile), 827 GB/s with 32 lines that go on into the next tile plus 4 lines into L1. This had not been put into the engine. Now:
GGML_SDOT_PFX=1 / 2 (into the next tile or the next expert's tile / and 4 lines into L1; int8 tiles: both lines of a block, before only the first),
GGML_HC_UPW=1 (tiles of the up matmul requested before the wait), GGML_NEXT_PF=N (the next matrix' first N lines requested at a node's end), and shared input rows in the fused
gate + up step. **q170 qwA** (tests) **qwB** (Qwen4 d0) **qwC** (8k, 32k) **mgH** (Muse) queued.

**s011 dsD15** queued: the same prefetch switches on DeepSeek, two nodes.

**q170 mgH** (Muse, 64 tokens at depth 0, three rounds, tok/s): GGML_SDOT_CMGQ=0 33.1 / 33.0 / 33.1, shared input rows (default) 36.0 / 36.3 / 35.2,
GGML_SDOT_PFX=1 35.8 / 35.9 / 35.2, 2: 35.7 / 36.2 / 36.1, GGML_NEXT_PF=32 36.0 / 35.8 / 35.9, both 35.1 / 35.3 / 36.1: the shared rows are worth 8%, the prefetch into the
next tile nothing. Only gate + up ran on the path that has it: attention and down matrices (64 / 104 tiles for 12 threads, or 624 blocks wide) take whole tiles.
**qwA**: all kernel tests pass at 48 threads with the switches on.

Run-ahead stream (the user's idea: far enough ahead that every read hits the cache; Muse reads the same weights in the same order for every token): GGML_RA=KB per
thread. Each thread lists the weight ranges of all one-token matrices of the graph and keeps that much requested ahead of its reads, across matrices, layers
and tokens. Bounds: 15.7 GB per token at 917 GB/s are 17 ms (58 tok/s); kernels with weights in L2 1093 GB/s (q156), 14 ms, plus ~5.6 ms in other nodes.
**q171 mgI**: 4 .. 384 KB per thread.

**q170 qwB** (Qwen4, depth 0, three rounds, mean tok/s): as before 100.3, PFX=1 100.0, PFX=2 100.9, PFX=2 with GGML_MOE_PFD=32 101.3 (above in every round), GGML_HC_UPW=1 101.0,
GGML_NEXT_PF=32 99.9, all together 99.9. **qwC**: all together at 8k 93.1 against 93.5, at 32k 88.7 against 89.2: nothing. q171 qwD repeats the two small gains together.

**s011 dsD15** (DeepSeek, 6 layers, two nodes, ms per step, two rounds): PFX=0 8.69 / 7.94, PFX=1 7.98 / 7.88, PFX=2 7.89 / 7.93, PFX=2 with NEXT_PF=32 8.03 / 8.04. The first number is
an outlier (239 s job step against ~110); otherwise no difference, also with both lines of the int8 blocks. The way into the graph is 28-30 us (median), not ~100: that mean
held a few plan builds of 19-52 ms. Closed.

**q171 mgI** (Muse, 64 tokens, two rounds, tok/s): default 36.0 / 36.0, GGML_SDOT_SKALL=1 (every matrix cut evenly) 37.8 / 38.2, run-ahead stream 4-32 KB 30.4, 64: 28.0 /
30.6, 128: 30.0 / 30.4, 192: 30.0, 256: 28.1, 384: 23.3. The stream as written is a loss at every distance: its cursor costs instructions on every line (output head 930 ->
1464 us even at 16 KB); from 256 KB per thread (3 MB of 8 per CMG) it also throws lines out of L2. SKALL is the default now. Second version: the kernel's own
pointer plus a distance, the next matrix only at the end. **q172 mgK**: 4-384 KB.
**q171 qwD** (Qwen4, five rounds, mean): PFX=0 100.1, PFX=2 + MOE_PFD=32 100.0, with GGML_HC_UPW=1 100.9, above in every round. UPW is the default now, the rest stays off.
**Muse prefill**: 100.0000% of its weights have one scale + minimum per 256. GGML_SDOT_PK_G256=1: four 64-blocks of SDOTs, one float step (asm mode q). Matrix products
are 89% of prefill at 11.5 of 24.55 TOPS. Estimate 218 -> 250-275 tok/s. **q172 mgJ**: speed, perplexity, KL divergence.

**q172 mgJ** (Muse prefill, tok/s, GGML_SDOT_PK_G256=0 / 1): 512 tokens 217.7, 216.9 / 249.6, 250.1; 4096 196.3, 196.9 / 217.9, 217.7; 16384 173.4 / 189.3. Perplexity (16 x 512) 5.2826 /
5.2838 (+-0.205), KL divergence 0.0019, same top token 98.5%. Kept; becomes the default once Qwen4 is checked (**q174 qwE**). Matrix products now at 12-13 of 24.55 TOPS, attention 12%
of the time at 4096.
**q172 mgK** (Muse, run-ahead v2, 64 tokens, two rounds): 0: 37.9 / 38.2, 4 KB 37.3 / 37.7, 8: 37.8 / 37.9, 16: 37.0 / 37.6, 32: 37.4 / 37.5, 64: 36.5 / 36.7, 128: 35.7 / 35.5, 192: 33.7 /
33.8, 256: 29.8 / 29.7, 384: 24.6 / 24.5. No distance gains. Matrix products take 19.8 of 27.0 ms per token, 15.7 GB at ~793 GB/s, the raw kernel's rate from HBM (762-827): the reads
already arrive at the memory's speed, so earlier requests cannot help, and long distances throw lines out of L2. Closed. Left: ~7 ms in attention, norms, adds and waits.
**q173 mgL** (Muse with drafts, today's kernels, tok/s): none 37.0 / 36.9 / 35.7 (code / prose / edit; q168 31.8 / 31.8 / 30.9), up to 7 with pause 42.6 / 35.3 / 66.9, without pause 44.0 /
31.1 / 66.9, up to 11 lower on code and prose. Edit accepted 66% (q168: 74%, another text). Drafts lose on prose.
**q174 mgM** queued: weights cut along K so that they stay in L1 (GGML_SDOT_PK_KC, now also in the fused gate + up step), prefetch variants, batches of 2048. **p060 dsD16**: DeepSeek on 14
nodes with everything since p059.

**Adaptive drafts** (asked for by the user, after the switch of the Snapdragon port): common/speculative-adapt.h. Drafts stop once they have cost the time of 3 plain tokens; while off, two
silent guesses (one drafter pass each) every 24 tokens are compared with the text, and drafts start again when these and the measured times say that they pay. New here: each draft is cut
where the drafter's own confidence (calibrated against what is accepted) says another token costs more to verify than it brings. LLAMA_SPEC_ADAPT=0 always, 1 switch, 2 switch + cut (default).
Simulated only so far. **q175 mgN**: Muse, six prompts, and the context cache with drafts.
**Context cache with drafts**, two faults fixed: the drafter's state was restored a second time from an empty buffer after an SSD restore, and the SSD files did not say which drafter had
written them (now a content sample of its file; files without drafts stay valid). Tiny model: same text with every setting, 95 of 95 drafts accepted after RAM, SSD and restart.

**q174 qwE** (Qwen4, GGML_SDOT_PK_G256=0 / 1): 512 tokens 679.6, 678.1 / 674.3, 678.2 tok/s, 4096 746.2, 744.0 / 744.3, 745.3; KL divergence 0, same perplexity: its weights have no common
scale over 256, the kernel is not used. GGML_SDOT_PK_G256 is on by default now (Muse +9-15%).

**q174 mgM** (Muse prefill, 2048 tokens, two rounds, tok/s): default 231.0 / 232.2; weights cut along K at 16 143.6 / 143.0, 32 178.1 / 180.2, 48 189.7 / 191.2, 64 198.3 / 200.0, 104 215.0 /
214.9: every cut loses, so weights that come from L2 are not what holds the kernel back (gate + up 40.0 ms per call uncut, 58.3 cut at 32). **GGML_SDOT_PK_PF=0 (no prefetch of the
activation records) 257.2 / 256.7, +11%**; 3: 233.4 / 231.3, 5: 231.7 / 229.8. Batches at 4096 tokens: 512 225.2, 1024 219.9, 2048 220.4. The record prefetch is off by default now with the
kernel of one float step per 256 weights. **q176 mgO**: all lengths, small batches, Qwen4.
**p060 dsD16** (DeepSeek, 14 nodes, everything since p059): with drafts 52.8 / 52.8 tok/s (50.1), first round 48.9, without 22.0 / 22.0 (20.3 / 20.9), tokens identical in all rounds; chat 44.2 / 59.3 /
43.1 / 45.5 (48.2 / 57.5 / 41.7 / 42.3), 6k read at 796 tok/s. p058 - p060 never ended by themselves: srun ignores one SIGINT, 14 nodes sat until the time limit. Fixed (stop_srun).

**q175 mgN** (Muse, six prompts, two rounds, tok/s; "code" = total over the five with code): no drafts code 36.5 / 36.4, prose 36.8 / 36.7; always 7: 49.2 / 49.2 and 30.4 / 30.4; switch 44.9 / 45.0 and
36.8 / 36.9; switch + cut 43.2 / 45.8 and 36.6 / 12.7 (a stall of ~20 s on the node); switch + cut with 11: 46.9 / 45.2 and 36.1 / 35.8 (edit alone 79.7 / 80.1 against 75.9). **The first adaptive version lost on
code**: it stopped 1-4 times in 400 tokens, because one round spreads by 2.2 plain tokens around a mean gain of 0.3, and it cut too much, because the first token of a draft costs ~15 ms and each
further one 3.3, not 5.5. Second version: stop after 12 lost plain tokens, keep 30 of earlier gains, times fitted from rounds with drafts only, cut to the best length or to nothing, guesses summed up.
Simulation refitted (always 7: 46 / 41 / 52 / 82 / 31 against 45 / 41 / 51 / 76 / 30 measured): code 57, prose 37. **q177 mgP**.
Context cache with drafts on Muse: works through RAM, SSD and restart, acceptance as without the cache, first token after 0.3 - 1.2 s instead of 4.6 - 6.3, 219 - 628 MiB restored in 0.09 - 0.55 s. After a restart the
RAM tier preferred an older, shorter copy from SSD (1062 of 1236 tokens): the choice asked for a larger kept share too. Now more tokens to reuse win.

**q176 mgO** (Muse prefill, tok/s, record prefetch off = default now / on): 512 273.5 / 249.7, 251.0; 4096 240.3, 241.4 / 216.7, 218.5; 16384 206.4, 206.3 / 189.6, 190.2. Small batches (4-24 tokens) keep the L2
prefetch and gain or lose nothing. Qwen4 (4096): on 812.9 / 811.3, off 800.2 / 810.4, stays on. Decode profile: 27.0 ms per token at depth 0: matrix products 19.7, attention 1.7, norms / adds / rope ~2.7, waits
2.2. At depth 8192 **attention takes 219 us per layer, 11.4 of 31-37 ms per token**: 39 GB/s, its FMAs are ~22 us; also in prompts (54 of 134 ms per layer and batch at 8192 keys, 2.5 TFLOPS).
New lane kernel for one-token attention, GGML_FA_DEC3 (default 1): **q178 mgQ**.
**q177 mgP** (Muse drafts, second adaptive version, code / prose, two rounds, tok/s): always 7 49.9 / 30.7; adaptive up to 7 45.9, 46.3 / 32.9, 32.8; up to 11 47.2, 43.5 / 33.6, 33.4; up to 15 41.6, 41.0 / 32.0, 31.7.
**Adaptive loses on code again, LLAMA_SPEC_ADAPT=0 (always) is the default.** It no longer stopped on code, but cut the drafts to ~3.5 tokens; passes of 4, 6 and 8 tokens take 52, 52 and 55 ms, so a cut saves
almost nothing. q178 writes every round to the log to fit both offline. Cache: after a restart the newer copy is taken now (1236 and 2977 tokens instead of 1062 and 2805).

**q178 mgQ**: (1) GGML_FA_DEC3 (147 OK at 48 threads, both mask kinds), op alone old / new: 256 keys 45.5 / 48.0 us, 3072 85.6 / 72.9, 8448 164.2 / 124.1, 16384 287.2 / 200.6, 8 tokens at 8448 1037.9 / 566.0;
prefetch distance 0 - 128 alike. **Decode in the model loses**: depth 0 38.0, 37.5 / 35.7, 35.6 tok/s, 2048 34.7, 34.3 / 31.9, 32.3, 8192 32.4, 32.4 / 31.2, 31.2. Off by default. The bench ran on warm caches.
(2) Fixed draft lengths, all code prompts (tok/s): 2 36.8, 3 38.8, 4 48.2, 5 47.3, 6 46.6, 7 44.8, 9 46.4, 11 43.5; pass times 2 55.9 ms, 3 60.5, 4 57.3, 5 59.8, 6 62.3, 7 64.7, 9 68.4, 11 74.6 (one token 27).
The same setting gave 49.9 in q177: another attention kernel, other rounding, other texts, so a few tok/s on six prompts are luck. The drafter is far too sure of itself (0.80 predicted, 0.51 real). Third version,
fitted on the recorded rounds: a draft is checked only where confidence^2.2 says that it pays, never fewer than 4. Replay with the controller itself: code 47.9 / 49.5 against 44.9 / 43.3 (always; the
replay gives always-7 within 3 tok/s of the measurement), prose 36.6 / 34.8 against 31.3 / 26.3. With passes 40% cheaper over a plain round always-7 would give 55. **q179 mgR + mgS**.

**q179 mgS** (Muse, ten prompts; total of nine with code / prose, two rounds, tok/s): no drafts 36.4, 36.4 / 36.5, 36.6; always 7 46.5, 46.5 / 30.7, 30.7; rule up to 7 46.3, 46.6 / 34.2, 34.6; **rule up to 11
47.6, 46.7 / 34.3, 34.1**; switch only 46.9, 47.2 / 32.0, 31.5. The rule with 11 is ahead of always 7 in both rounds on both: LLAMA_SPEC_ADAPT=2 is the default, use --spec-draft-n-max 11. On code the
gain is 1-2%, on prose 11%; prose stays 6% below no drafts. Fixed text effects: one prompt moves by up to 20% between settings.
**q179 mgR**: attention over 52 layers with K and V of their own, old / lane kernel: one token 256 keys 22.8 / 24.7 us, 3072 69.0 / 54.1, 8448 150.4 / 104.7; 8 tokens 58.1 / 47.6, 382.6 / 215.7, 997.3 / 538.5. In
the model at depth 0 it takes 43.8 us instead of 33.3 and the products around it slow down too (K=4096 29.4 -> 36.4 us, gate + up 187.6 -> 197.4); cold caches are not the reason. Passes (ms): 2 tokens
41.9, 3 48.6, 4 53.2, 5 50.4, 8 56.3, 12 64.6. From 5 to 12 tokens a token costs 2 ms, less than its arithmetic at the prompt rate: these passes wait for weights (20 ms at the one-token rate).
**q180 mgT**: distance of the weight requests, start of the next tiles.

## 2026-12-27 evening: one draft benchmark for Qwen4, Muse and Mistral (asked for by the user)
Same prompts for all: the ten of draft-chat.py (code, edits, prose) and length-chat.py (code 512 .. 64k, edit and prose at 2k / 8k / 32k). **q181** qwF, qwG (Qwen4, lengths, MTP 1-3), qwH (Qwen4, ten prompts,
always 1-3 and the adaptive rule 1-3, two rounds; the MTP head now reports its confidence to the rule, whose constants were fitted on Muse's drafter), mgU (Muse, lengths; ten prompts: q179). **p061** dsM6, dsM7
(Mistral 5 Nano, 4 and 2 nodes, none / its MTP head one token ahead, pipe-node with templated prompts, greedy, without the t = 0.7 prompt). The Qwen4 drafter is Q4_G64 made from a Q4_0 file.
Known before q181 (12-20, server): MTP 1 / 2 lose 8-9 / 10-13% of decode speed on Qwen4 (94.4 -> 86.0 / 84.7 tok/s short, 82.6 -> 76.2 / 72.1 at 2.2k).
**q180 mgT** (Muse, ms per pass of 4 / 5 / 6 / 8 / 12 / 16 tokens; cut off by the time limit after 55 min): distance 8 .. 192 x 256 B: 52.7 / 49.8 / 51.9 / 55.5 / 64.6 / 96.5 at best, longer ones slower by up to 5%;
GGML_SDOT_PK_HEAD=1 1% faster (52.3 / 49.1 / 51.4 / 55.1 / 64.6 / 95.7). **The idea is refuted: these passes do not wait for late prefetches.** Gate + up at 4 tokens: 374 us, 2.84 TOPS, half the read rate of the one-token
kernel; the time hardly depends on the tokens (4 .. 8), so it is the unpacking and bookkeeping of kern_p per weight. Next: a kernel for 2 .. 4 (8) tokens that reads as the one-token kernel does. Lane attention
kernel for several tokens at depth 8192: 4 tokens 72.7 -> 65.6 ms. The rest: **q182 mgW**.
**p061 dsM6** (Mistral, nine prompts): 4 nodes none 44.5 tok/s, MTP 55.8 (prose) .. 67.7 (edit); 2 nodes none 34 - 45 (seven of nine 40 - 44, one 34.5), MTP killed: out of memory on the second node (cut 20). **p062 dsM8**: cut 21 and 22.
Deeper drafts in the pipeline (MTP 3 ahead) first need states of several one-token batches to be taken back: the recurrent memory only gives back its last batch (LLAMA_RS_KEEP1).

**q181** (Qwen4 through llama-server, one run per point). Ten prompts, two rounds, tok/s: code none 99.4 / 96.5, always 1 94.0 / 93.7, 2 90.9 / 98.6, 3 94.4 / 93.3; prose 99.8 / 98.8, 87.9 / 87.6, 80.7 / 87.7, 76.1 / 75.1;
edit 95.4 / 89.7, 93.2 / 92.8, 96.0 / 103.8, **108.2 / 106.9**. By length (code), none (two nodes) / always 1: 512 91.6, 96.2 / 90.3; 8k 88.0, 93.1 / 80.2; 32k 75.3, 88.7 / 65.6; 64k 73.9, 83.3 / 65.3, with
80 - 86% of the drafts right: a round with one draft takes 20 ms at 512 and 28 at 32k. **The adaptive arms (rule 1 - 3, MTP-1 / 2 / 3 without "always") are void: N_SHORT = 4 let no MTP draft through**, the head ran
for nothing (70 - 82 tok/s). Fixed (drafts as long as the drafter ever gives are allowed). Head: token 1 / 2 / 3 right in 82 / 64 / 48% of 1240 rounds, confidence calibrated. Plain rounds with the rollback state
13 ms against 10.5. **q183** qwI, qwJ.
**p061 dsM7** (Mistral, code by length, 4 nodes none / MTP, 2 nodes none): 512 44.3 / 62.0 / 42.2; 8k 40.8 / 57.5 / 41.4; 32k 38.5 / 55.3 / 39.4; 64k 36.0 / 49.6 / 36.2; prefill at 64k 1200 / 974 / 598 tok/s.
**q181 mgU** (Muse by length, one run per point, none / rule-11 / always-7 tok/s): code 512 36.0 / 39.9 / 46.2, 2k 33.8 / 37.3 / 36.4, 4k 33.1 / 29.2 / 30.7, 8k 31.8 / 34.7 / 28.8, 16k 29.5 / 26.4 / 20.1, 32k 26.0 / 23.9 / 23.9;
edit 2k 33.8 / 55.5 / 57.0, 8k 31.8 / 58.7 / 59.0, 32k 26.0 / 35.9 / 38.4; prose 2k 33.8 / 33.1 / 33.2, 8k 31.8 / 29.2 / 25.8, 32k 26.0 / 23.8 / 17.6. Checking 4 tokens takes 62 ms after 650 tokens and 90 after 32k
(plain 32 -> 40), the drafter 13 -> 16 ms. An earlier stop (LOSS_OFF 4 .. 12) changes nothing in the replay. Prefill 238 (650 tokens) .. 158 tok/s (33k: 209 s).
**p062 dsM8** (Mistral on 2 nodes, nine prompts): MTP fits with 21 or 22 layers on the first node, but both nodes hold 24 - 27 GB and speeds jump: none 26.0 - 44.1 (median 43.4), MTP 36.9 - 60.0 (47.0, cut 21),
22.2 - 60.8 (45.6, cut 22); the server fell to 2.8 tok/s for four prompts. 2 nodes are too tight: 3 nodes next.
**q182 mgX** (Muse, passes of 8 / 9 / 10 / 12 / 13 / 16 / 24 tokens, ms): 55.5 / 57 / 59 / 64 / 82 / 95 / 114 with the defaults; every other shape (TG 6, 8, 10, RT 1, KC 16 - 64) is slower: defaults stay.
**mgY**: code, rule-11 48.0 / 47.0, rule-15 42.3, always-15 28.1 tok/s (none 36.5): 11 stays. DFlash-2's token i is right in 0.71 0.64 0.70 0.68 0.75 .. of the cases where the ones before are (1043 rounds).
**Muse as a pipeline** (asked for by the user): the graph runs a range of layers (each stage needs window and full attention layers), exact on a tiny model (2 stages), drafts 12 deep taken back without errors
(no recurrent state). **p064** muA, muB, muC: 2, 3, 4 nodes, speeds by length, simulated drafts right with 0.5 / 0.7 / 0.9, server. The DFlash-2 drafter in the pipeline (its layer inputs must travel) comes next.
**q182 mgW** (cut off at depth 8192): GGML_FA_DEC3=2: passes of 4 / 8 / 12 tokens at depth 2048 65.0 / 74.9 / 90.3 -> 62.1 / 69.1 / 82.0 ms, depth 0 1% slower: default 3 (several tokens and 1024 keys or more).
GGML_SDOT_PK_HEAD: nothing on Qwen4, 1% on Muse: stays off. **p063 dsM9** (Mistral, 3 nodes): none 44.8 tok/s, MTP code 62.0, edit 68.3, prose 55.4: as on 4 nodes, 15.6 - 19.4 GB per node: 3 nodes are enough.
**p064** (Muse): prefill at 512 / 2k / 8k / 32k on 2 nodes 232 / 323 / 385 / 290, 3 nodes 224 / 357 / 515 / 411, 4 nodes 218 / 373 / 606 / 524 tok/s (one node 238 / 251 / 224 / 158). Decode 2k without drafts 34.0 / 33.7 / 33.3.
Simulated drafts (right with 0.5 / 0.7 / 0.9, best depth) after 2k: 2 nodes 46.0 / 52.6 / 61.4 (1 ahead), 3 nodes 47.7 / 58.3 / 81.4 (0.5: 1, else 3 ahead), 4 nodes 54.5 / 69.7 / 102.4 (3 ahead); after 32k on 4 nodes 39.6 / 50.6 / 74.0.
More drafts than idle stages lose. Tokens as without drafts everywhere. Next: the DFlash-2 drafter on the last stage, at most stages - 1 drafts in flight.
**q183 qwI** (Qwen4, ten prompts, two rounds): code none 99.2 / 95.9; up to 3 drafts, stop below confidence 0.7 / 0.8: 87.5 / 90.2, with the switch 89.1, fixed rule-3 93.0, rule-3 + 0.8 82.1, up to 5 + 0.8 72; prose none 99,
all MTP 59 - 77; edit none 95.2 / 90.5, rule-3 104.5 / 105.5. The replay (103) was wrong again. **MTP stays off for Qwen4**; only edits gain (13%).
**p065** (longest context, cache locked, not filled; memory left on the fullest node): one node Qwen4 196608 (1.4 GB), 229376 (0.7), 262144 answers with 0.0 left; Muse 524288 (3.6), 655360 (1.7), 786432 0.0, 1048576 killed.
3 nodes Qwen4 and Muse 1048576, Mistral 786432 (1.1), 917504 0.0, 1048576 killed. 4 nodes: all three 1048576 (8.8 / 13.5 / 3.2 GB left); Mistral slows to 30.9 tok/s with a cache that long.
**p066** muD, muE, muF: Muse with its real DFlash-2 drafter in the pipeline on 4, 3, 2 nodes.

## p066, q183 qwJ, p067 (2026-12-28, 01:10)

Muse with its real DFlash-2 drafter in the pipeline (W in flight, B block, K left when a new block is drafted), tok/s, all code / edit / prose; one node with drafts 47 - 48 / 80 / 34, none 36.5:
4 nodes none 35.3; 3:7:2 49.5 / 68.6 / 39.6; 3:11:2 47.6 / 69.8 / 37.2; 3:7:1 49.6 / 68.7 / 39.6; 3:5:2 49.1 / 65.9 / 40.5; 4:7:3 45.3 / 65.7 / 35.1.
3 nodes none 35.7; 2:7:1 46.5 / 62.3 / 38.1; 2:11:1 44.7 / 61.6 / 35.6; 3:7:2 41.8 / 57.4 / 33.4.
2 nodes none 36.0; 1:7:0 43.0 / 51.7 / 36.8; 1:4:0 43.1 / 49.7 / 37.4; 2:7:1 36.8 / 48.6 / 30.2.
-> W = stages - 1 is the default for DFlash-2 drafters, B 7. Far below the simulated drafts (70 / 58 / 53 with 70% right, no drafter's time): the drafter ran once for every checked token to take in its
context rows, on the last stage. Those rows now wait for the next draft (tiny model: same tokens, 132 of 132 blocks the same). p068: with that, and fewer layers on the last stage.
Qwen4 passes (qwJ, cut off by the time limit): 1 token 10.0 ms, 2 / 3 / 4 tokens 22.0 / 25.5 / 30 ms; at 8k 10.8 and 27.3 / 31.7 / 36.5. The step from 1 to 2 tokens is what makes MTP lose: q184 qwK profiles it.
p067 pdA failed (the nodes' Python 3.6 has no socket.create_server), fixed; one server only: while a 32k prompt is read (52 s) another user's answer runs at 0.7 tok/s.

## p068, q184 (2026-12-28, 02:25)

Muse, drafter's context rows waiting for the next draft and fewer layers on the last stage (B7), all code / edit / prose, tok/s:
4 nodes 13,26,39 52.4 / 73.1 / 42.2 (p066 49.5 / 68.6 / 39.6); 14,28,41 56.2 / 78.9 / 45.4; 14,28,42 58.1 / 80.2 / 47.2; 15,30,44 60.9 / 81.2 / 50.5; K 1 and 0 with 14,28,42 56.6 and 57.4 -> K = W - 1 stays.
3 nodes 17,34 48.2 / 64.0 / 39.5; 18,36 51.4 / 68.7 / 42.1; 19,38 53.6 / 69.5 / 44.5; 18,36 K0 51.5. 2 nodes 26 44.6; 28 45.7 / 53.6 / 39.3; 30 45.4; 28 with B4 one prompt at 14 tok/s, rest as B7.
Drafter: 9.0 ms a block, 1.2 ms its context rows, 13 layers 8.2 ms; each place of a block right in 77 - 84% if those before were. The best cut is not reached on 3 and 4 nodes (p069), its price is prefill.
Qwen4, separate prefill and decode (two ordinary servers, the slot's file between them): 32k prompt: prefill 51.8 s, save 0.4, move 8.9 (TCP over the nodes' Ethernet, 117 MB/s) or 1.7 (shared folder), load 0.4 s, 1.04 GB;
decode as on one node. While a 32k prompt is read another user's answer runs at 81.9 tok/s with two servers, 0.8 with one; longest pause 0.42 and 1.84 s. Answers differ from one node with the prompt in one
go; the last token then has another split: p069 compares with the same split.
Qwen4 passes of 2 .. 4 tokens: the 22 ms of llama-bench are not what MTP pays. It clears the memory between passes (a pass of ONE token takes 14.7 ms there, 10.0 as decode) and runs without the rollback state,
so without the fused mixer node for 1 .. 4 tokens (GGML_SDOT_MIXER_RP). In the server the ratio is 1.6 / 2.0 / 2.4 of a plain token: no jump to remove, ~4 ms for each further token, over half of it its own experts.
MTP on Qwen4 stays off; closed.

## p069 (2026-12-28, 03:40)

Muse, drafter in the pipeline, fewer layers on the last stage: all code tok/s; prefill 8k / 32k tok/s; code decode after 32k:
4 nodes 13,26,39 52.4 (p068); 571 / 502; 30.3. 15,30,44 60.8; 528 / 455; 36.4. 16,31,46 60.6; 516 / 443; 36.8. 16,32,47 60.7; 511 / 440; 36.9. 17,34,50 59.7; 494 / 425; 36.7.
3 nodes 17,34 48.2 (p068); 492 / 400; 28.4. 19,38 53.7; 467 / 380; 31.7. 20,40 55.4; 448 / 367; 33.3. 21,42 54.5; 434 / 357; 34.1.
Decode levels off from 15,30,44 and 20,40 on; prefill falls with the largest stage. After a 32k prompt 15,30,44 is ahead of 13,26,39 only from ~1200 answer tokens on, after 8k from ~270.
Single slow requests (13,26,39: one prompt of 8k at 350, one of ten prompts far below; 16,32,47: one of 32k at 351), cause unknown.
pdB: the nodes accept no TCP on their IPoIB addresses (known since p005, overlooked): files now over verbs, a64fx/tools/state-send.cpp.
Matrix kernel for passes of 8 - 16 tokens (Muse): closed. 9.5 - 11.7 TOPS are 39 - 48% of peak, and the kernel alone, all data in L1, reaches 47 - 51% (dsTM): nibble unpacking. At 12 tokens nothing is left, at 8 at most ~15%;
unpacked weights (+12%) would double the 17 GB of the dense model.

## p070 (2026-12-28, 04:35)

Muse, middle split, two runs: 4 nodes 14,28,42 58.0 / 57.9 code, prefill 549 / 472 at 8k / 32k (13,26,39: 52.0, 571 / 504); 3 nodes 18,36 51.5 / 51.5, 482 / 392 (17,34: 48.4, 492 / 400). Recommended: 14,28,42 and 18,36
(FUGAKU-SERVICE.md has the others). One of the four 32k requests of 14,28,42 decoded at 9.2 instead of 33.8 tok/s: the unexplained slowness again.
pdB, state over verbs: 251 MB in 0.12 s (2.1 GB/s with files on both ends); the 128 tokens after a 2k prompt are those of one node with the same split; with the prompt in one go the first difference is at token 80 (rounding).
32k prompt: first token after 52.1 s with two servers, 52.5 with one; the other user 85.6 against 0.7 tok/s. Longer lengths missing: the test's shared folder arm spoke the wrong protocol to state-send (removed).
pd-router.py: tiny model, chat API: answers as from one server, second turn straight to D, 401 without key. pdC: the same on two nodes, and the exactness at 8k .. 64k.

## p071 pdC (2026-12-28, 05:30): prefill on one node, decode on another, behind one address

Qwen4, two nodes. Hand-over exact: 128 tokens after 8k / 32k / 64k prompts are those of one node with the same split of the prompt. Save + move + load: 0.47 / 1.30 / 2.67 s for 409 / 1039 / 1880 MB; prefill and decode as on one node.
pd-router.py through the chat API, against one node: first token 4.74 / 4.05 s at 3.1k tokens, 15.95 / 15.32 at 10.4k; second turn 0.44 - 0.48 / 0.36 - 0.47 s (18 tokens read by the decode server);
another user's answer while a prompt is read: 88.9 / 88.1 tok/s (3k / 10k words) against 2.2 / 1.0, longest pause 0.08 / 0.19 s against 1.25 / 1.65. Worked as it is; prompts of 1024 new tokens or more go through the
prefill server. Decode server on one node still 2 slots of a shared 80k cache.
Slow Muse requests: p072 muN / muO trace every stage and node.

## p072 (2026-12-28, 06:35): slow Muse requests

35 min on 4 and on 3 nodes (6 rounds of ten prompts and a 32k prompt each): no request under 75% of its median, so the cause of the 1.4 - 4 times slower ones (p068 - p070) was not caught. But the watcher itself
(node-watch.py, a look at every process once a second, 0.14 of a core; with the trace) slowed everything: 4 nodes 14,28,42 C code 56.7 -> 43.7, edit 79.9 -> 57.1, prose 47.1 -> 35.1 tok/s, 32k prefill 472 -> 435;
3 nodes prose 42.1 -> 33.2, 32k 392 -> 364. 48 threads on 48 cores wait for each other several thousand times a second: a small process on ONE core stops them all, on every stage in turn. So a passing system or
monitoring process is the likely cause; Fugaku nodes have 2 - 4 assistant cores for such work, the FX700 none. No swap, no major faults, no slow link in these runs.
PIPE_TRACE=2 (quiet: only slow seconds and the busiest processes then) stays on in the Muse and pd parts to catch the next one. node-watch.py: for hunting only.

## A pipeline as the prefill side of pd-router.py (written 2026-12-28)

Slot save on a pipeline: stage 0 writes FILE, asks the others (message 26) to write FILE.part<stage> (header LLPDPART: key of the tokens, layers) and, with PD_SEND and PD_TO=host:port, to send it to the answering
node; message 27 collects the result. llama_state_seq_load_file of a server with all layers takes FILE and its parts (llama_io_read_parts: what is common is read from all and must agree, each layer from the part that
has it). A part of another state is ignored, and the load then fails by its layer count: the answering server reads the prompt itself. No checkpoints in the parts; the answering server makes one at the last token.
Tiny Qwen4 (2, 3 stages) and Muse (4): state byte for byte the one server's, same 60 tokens, second turn reads only the new tokens. Works for the plain, iswa, recurrent and hybrid memories (not DeepSeek V4.1, Mistral).
p073: pdD Qwen4 and pdE Muse, 4 nodes read, a 5th answers.

## p073 (2026-12-28, 07:50): 4 nodes read, a 5th answers

Time to the first token (prefill + save + move + load + last token) against one node: Qwen4 8k 5.5 / 13.7 s, 32k 17.3 / 57.6, 64k 33.2 / 116.8 (2.5, 3.3, 3.5 times; the one node was 10% slower than in p071);
Muse 8k 13.8 / 36.7, 32k 61.9 / 207.0 (2.7, 3.3). Decode as on one node. Through pd-router.py: 10.4k tokens Qwen4 6.6 / 17.5 s, 9.7k Muse 17.1 / 44.9 s; the other user's answer meanwhile 86 / 0.9 tok/s (Qwen4),
34.9 / 0.4 (Muse), 29.0 / 0.5 (Muse with drafts on the answering node, which work after a hand-over: second turn 38.5 against 31.3 tok/s without).
Exact for Qwen4 at all lengths and Muse at 32k; Muse at 8k differs from token 12 on: p075 pdF compares the states layer by layer (p074: broken build). No slow second beyond the first passes.

### Next: several drafts ahead for Mistral (NemoChonk) and Qwen4 in the pipeline
The recurrent memory takes back its last one-token batch only (its input stays pending and is replayed). For K batches: K + 1 planes per state; a pass reads plane p and writes p + 1 (no copy), taking back j batches is p - j.
The graph then has other views each pass: one cached graph per plane (LLAMA_GRAPH_CACHE).

## p074, p075 pdF and the deployment test (2026-12-28, 08:30)

pdF (Muse, 4 nodes read, a 5th answers): each side repeats itself bit for bit; 2k prompts are identical; at 8k ALL layers, layer 0 included, differ from cell 3072 on. Layer 0's keys depend on the tokens only, so the
same numbers went through another kernel path there, not a wrong hand-over; size of the differences not measured yet. 
p076 pdG - pdJ (asked for by the user): Qwen4, 4 + 1 nodes and a client node; 1 .. 64 users in conversations (2 turns, pauses of 8 s on average), first prompts of 8000 tokens and answers of 512 on average at every
level, from uniform code to code / prose / edits with lengths over three decades, bursts and reused documents; windows of 262144; caching on every node's SSD (85% of the free space, at most 400 GB).
Router: several prompts at once on P, first come first served, admission by the shared 256k of the answering node, dropped conversations on its SSD (LLAMA_SLOT_CACHE=1: erase and restore save the slot first).

## s012 pdM, p076 (2026-12-28, 09:20): memory of the answering node with a window of 256k (Qwen4)

31.35 GB, 26.1 available before the start. Weights 18.78 + 0.36, cache 5.12 + 1.28, rollback state 63 MB per slot, compute buffer 0.30 (-ub 256) / 0.18 GB (-ub 64), heap ~0.5. Available after 8 answers: -ub 256 0.03 - 0.08, -ub 64 0.34;
one slot 1.09. Under ~0.1 GB single runs fall to a third (6 instead of 20 tok/s each). Decode in all: 1 answer 95, 8 answers 154 - 167 tok/s; 4 answers were 159 before: more than 4 at once gain nothing on one node.
p076 pdH, pdI, pdJ stopped at the limit of 0.6 GB (12 / 8 / 6 / 4 slots with -ub 256: 0.0 - 0.2 / 0.2 - 0.5 / 0.2 - 0.5 / 0.5 - 0.6). s013: again with -ub 64, 5 slots or fewer.

## Two answering nodes (written 2026-12-28, 09:30)

The answering side can be a pipeline too: stage 0's restore sends message 28 with the file name, every stage loads the parts that lie inside its layers from its own disk (its cuts have to be among the sender's: 20 of
10,20,30), message 27 collects. The sender's PD_TO lists all answering nodes, each gets every part. Tiny model: 60 tokens as from the same two stages alone; load test without failures. Two nodes hold 786432 tokens (p065: 4.3 GB
left), so three full windows of 256k. p077 pdN - pdQ: the load test on 4 + 2 nodes, 16 answers at once or fewer.

## p076, s013 (2026-12-28, 10:40): void beyond about two users

LLAMA_CACHE_DISK_PERSIST=0 in the parts turns the direct way to the SSD off (server_prompt_cache::direct_wanted): with --cache-ram 1 nothing was cached. The router counted dropped conversations as cached on the SSD and
sent them to the answering node, which read whole prompts in batches of 64 or 256: 25 - 45 tok/s of answers from 4 users on, follow-ups after minutes. Fixed: setting gone, checked before the clients start; requests carry
n_new_max, the answering server refuses (400) when more than that is missing, the router then goes through the pipeline and counts it ("missing there"). Still valid: one window of 250k tokens read in 156 s
(1600 tok/s), answer 55 tok/s, second turn 3 s; one user 88 - 89 tok/s, first token 4 - 5 s for 8k new tokens.

## p078 (2026-12-28, 11:03 - 12:15): valid load tests, 4 + 2 nodes, SSD cache on, windows of 256k
0 requests failed in pdN / pdO / pdP; 360 - 375 conversations per run written to SSD on the answering side, 161 - 180 read back, 1 missing in all (the router sent it through the pipeline again).
Answers in all, tok/s at 1 / 2 / 4 / 8 / 16 / 32 / 64 users: uniform 30.0 56.4 75.7 90.5 102.0 115.8 115.5; slightly mixed 25.9 39.4 67.7 75.3 94.4 111.4 118.2; mixed 30.6 57.8 71.9 86.3 96.5 103.4 102.5.
First token of a new prompt, median s: uniform 5.2 9.1 12.2 27.2 46.3 120.1 296.6; mixed 4.6 5.2 15.1 24.0 59.4 102.6 271.0. Follow-ups 0.7 - 3.5 s up to 16 users.
One full window (248k tokens): 152 s to the first token, 64 tok/s, second turn 2.2 s.
The answering side is the limit (busy 91 - 99% from 16 users) and slow: 113 - 134 tok/s while answers run, the same with 2 or 13 at once, and less than one node (~160 at 4 - 8). SSD writes 0.11 s, reads 0.3 s,
hand-over loads 0.5 s each: together about 10% of the time, not the cause. q189 pdU / pdV measures the two nodes alone (cuts, batches in flight, short prompt parts in between).

## p078 pdQ, s014 pdG / pdH, q189 (2026-12-28, 12:10 - 13:15)
4 + 2, very mixed: answers 35.3 58.7 88.2 111.4 108.6 97.8 106.8 tok/s at 1 / 2 / 4 / 8 / 16 / 32 / 64 users, 0 failed. 4 + 1: uniform 29.3 46.0 58.7 66.0 64.1 67.4 66.9, slightly mixed 25.4 37.0 57.4 63.4 64.3
68.7 61.3; follow-ups wait 47 s (uniform) and 16 s at 16 users; full window 156 s, 64.6 tok/s. 4 + 1 leaves 0.1 GB on the answering node at the end: too little for a service, 4 slots there.
q189, answers alone, 8k of context each: one node (-ub 64) 88 / 95 / 114 / 103 tok/s at 1 / 2 / 4 / 5 at once; two nodes 81 / 157 / 147 / 167 / 182 at 1 / 2 / 4 / 8 / 15. So the ~160 of one node was short contexts;
two nodes are NOT slower than one. In the load tests ~40% (one node) and ~30% (two) of that is lost: hand-over loads, short new parts read there, SSD. The arms with other cuts and batches in flight are void
(stop_srun missing in the base copy: they met the first server again), the "300 new tokens" re-read the whole 8k. Both fixed in q190. p079 pdK / pdL: the same load on six single nodes.

## p079, s014 pdJ, q190 (2026-12-28, 13:08 - 15:00): six single nodes beat 4 + 2 in throughput
Same load on six single nodes (3 answers at once each, users stay on a node), answers in all at 1 / 2 / 4 / 8 / 16 / 32 / 64 users: uniform 23.1 46.0 67.9 109.7 119.1 154.9 146.9 (4+2: 30.0 56.4 75.7 90.5 102.0
115.8 115.5), very mixed 27.7 71.2 79.2 229.0 206.0 140.0 165.7 (4+2: 35.3 58.7 88.2 111.4 108.6 97.8 106.8). New prompt, median: 15.5 s at 1 user (4+2: 5.2), 17.0 at 8 (27.2), 140 at 64 (297). Each answer 88 tok/s
up to 8 users (4+2: 31). 250k prompt 634 s (152). 0 failed. Memory at the end 0.03 - 0.35 GB left: too little, windows of 256k need 3 answers at most and -ub 64.
q190, two nodes answering: 82.6 161 139.5 167 182 at 1 / 2 / 4 / 8 / 15 at once; cuts 21, 22 and 3 or 4 batches in flight no better; 300 new tokens every 4 s in another conversation: 166 -> 96 tok/s (1.95 s each).
4+1, very mixed: 35.2 50.1 70.5 80.0 70.1 52.7 63.0.
New: pd-router.py takes several answering servers (D_URL list, order of PD_TO; file names NAME@K go to the K-th node only): a pipeline reads for N single nodes; when a prompt already waits there, a node reads
prompts under PD_LONG = 16384 new tokens itself. p080 piA / piB (4 + 2x1), piC / piD (4 + 4x1), pdK / pdL on 8 single nodes.

## s015, p080 piA (2026-12-28, 14:42 - 16:55)
VOID: pdW, pdX (6+2), pdY (4+4): every hand-over failed (HTTP 400): the cuts of the reading side did not include those of the answering side (7,14,21,28,34 without 20; 10,20,30 against 10,21,32). The answering side
read all prompts itself. Now 7,14,20,27,34 and 10,20,30, the script checks the cuts and one hand-over before the load. s016 repeats them.
4+2 with follow-ups through the readers from 256 new tokens: uniform 29.5 56.0 76.5 81.7 104.4 113.2 114.0, very mixed 34.8 59.9 82.3 110.6 107.7 100.1 112.9 tok/s: no gain in all. At 32 / 64 users each answer is
faster (uniform 17 / 14 against 9 / 8 tok/s), but a follow-up on a full window waits 18 s instead of 2.2 (the whole state is moved), 2.3 instead of 0.9 s at one user. Back to 1024, or 1/32 of the conversation.
4 + 2 single answering nodes (4 answers at once each): 26.5 57.4 77.7 106.7 85.1 86.0 82.1: best of the split layouts at 8 users (6 single nodes 109.7), worse than 4+2 as a pipeline above. 110 prompts were read by
nodes that were already full while the readers were busy 44 - 50%: a node now reads itself only when it has nothing else to do. 0.1 - 0.2 GB left on them.
Open: s014 pdJ, 3 prompts of 9k each read by the answering node: not found in the router's log.

## s016 pdW / pdX, p080 piB - pdL (2026-12-28, 16:35 - 18:33): eight nodes three ways
Uniform, answers in all at 1 / 2 / 4 / 8 / 16 / 32 / 64 users: 8 single 24.7 50.4 74.8 152.7 152.6 216.4 197.6; 4 + 4 single (router of p080) 28.6 57.1 80.6 130.3 120.0 156.2 145.7; 6+2 28.4 57.6 71.8 94.5 108.3
117.4 116.4 (4+2, six nodes: 115.8 115.5 at 32 / 64: the two answering nodes limit both). New prompt, median: 6+2 4.4 7.1 9.8 21.8 30.4 82.0 275.9 s; 8 single 12.5 14.6 13.3 13.3 23.7 30.1 78.1. One full window:
6+2 111 s (4 nodes 152, one node 544 - 634), second turn 2.1 s. Very mixed: 6+2 37.0 61.7 91.4 96.2 105.8 96.1 117.8.
Stalls: 8 single, very mixed at 16 / 32 users and 4 + 4 single, very mixed at 16: requests of 7 - 14 minutes at 0.3 - 1.4 tok/s; these nodes end with 0.00 - 0.2 GB left. Those points say nothing about the layout.
p081 pdK / pdL: at most 3 answers at once, 0.7 GB free at the start, MALLOC_ARENA_MAX=2, memory and major page faults of every node each 20 s.
4+4 crashed on the first hand-over (GGML_ASSERT(nread <= state_size): a stage that reads only later parts compared them with the size of the first file): fixed, s017.

## DFlash-2 for Mistral 5 Nano (approved by the user, 2026-12-28 20:47)
f009: TensorFold/NemoChonk-Nano-95B-A7B-DFlash2, 1.84 GB BF16 safetensors, on the cluster (~/models/nemochonk/dflash2), checksum right. 5 layers (4 with a window of 4096, the last full and WITHOUT rope), blocks of 16,
inputs "block_readout" of layers 0, 10, 19, 29, 39. Another engine tried four readings of that with this drafter: the next layer's normed read of the three streams (= its attention's input) accepts most (2.11 tokens
per step; raw 1.96, mean of the streams 2.00, head's read 1.87); after layer 39 it is the final norm's output. So: tap "attn_input" of layers 1, 11, 20, 30 and the head's input.
**Done:** LLAMA_RS_HIST=K: the last K states of the recurrent layers stay in memory cells of their own; a one-token batch writes a new cell, taking back moves a pointer (no replay, no pending rows). Graphs are cached
per cell. Tiny NemoChonk, 2 and 3 stages, 1 / 3 / 5 drafts in flight, 30 - 100% right: all tokens as without drafts.
**p082 miA / miB (2026-12-28 21:00, simulated drafts, no drafter's time; 129 of 129 tokens as without drafts everywhere), tok/s with 1 / 2 / 3 / 5 in flight:**
4 nodes, 2k: none 41.3, none with cells 31.9; drafts right 54%: 49.5 55.2 56.4 43.4; 73%: 56.2 68.1 71.7 60.2; 91%: 63.4 86.6 96.4 91.7. 16k: 39.8 / 30.7; 47.6 53.1 54.4 41.5; 53.9 65.4 (6.8: one slow node) 58.0; 61.2 83.5 93.6 89.0
3 nodes, 2k: 41.8 / 32.1; 49.0 53.6 43.6 31.5; 55.9 66.0 57.1 44.2; 63.3 84.7 79.3 69.7. 16k: 40.2 / 30.4; 47.3 51.7 42.2 30.5; 53.7 63.8 55.0 42.7; 61.2 81.9 76.7 67.2
Best depth: nodes - 1. The cells cost 7 ms per token (24 -> 31 ms): each state was copied twice (get_rows, then cpy). Now one parallel copy straight into the new cell (rs_copy_state; LLAMA_RS_COPY2=1: the old way); to be measured in p083.
**Built (21:55):** a64fx/tools/st-dflash.cpp (safetensors -> GGUF, C++; q4_g64 / q8_0 / bf16), rope off per layer was there already (rope_pattern), attention inputs as taps in NemoChonk and in the pipe rows, drafter with a layer without a
window (dflash.full_context: every context row goes in). Tiny model, 2 and 3 stages, three cuts: tokens as without the drafter, all 98 blocks of drafts the same wherever the model is cut; Muse unchanged; pe.sh exact.
**p083 miC / miD (22:00 - 22:27): the DFlash-2 drafter does not pay on Mistral.** State cells copied once: 24.0 -> 26.7 ms per token (twice: 31.1). Chat prompts, all code, tok/s: 4 nodes none 42.8; W3 39.0, W2 43.3, W3 cut 11,22,32 42.3,
drafter in q8_0 31.6, W4 34.7. 3 nodes none 43.8; W2 40.1, W1 45.4, W2 cut 15,30 43.5, W3 35.4. All 200-token checks the same as without drafts. The drafter is right 57 - 58% of the time on the first token, then about as often again
(~2.3 tokens per block with the certain one; TensorFold's reading elsewhere: 2.1, so it is built right); a block costs 11 ms, 47 ms after a 32k prompt (its layer without a window), decode there 6 tok/s against 38.
MTP head: 56 - 73% right on the same prompts at 2.2 - 2.9 ms. **So: the MTP head, several tokens ahead** (pipe-dspark.h: a file without dflash.target_layers): row p = (token p, the target's hidden state at p - 1), then on from
its own hidden state, anew with every result. Tiny model: tokens as without, drafts the same on 2 and 3 stages and with 80% right drafts. 
**p084 miE / miF (22:40 - 23:03), server, all code, tok/s:** 4 nodes none 42.8, W1 61.0, W2 cut 11,22,33 62.4, W3 54.2 (cut 10,20,30: 47.8); 3 nodes none 43.3, W1 60.6, W2 58.1 (cut 15,30), 52.9 (14,28), 59.2 (16,32). After 32k: 45 - 49 against
37 - 38. All 200-token checks the same. First draft right 69 - 71%. A pass of the head 2.2 ms, W of them with every result on the last stage: the stage becomes the slowest. And a new block that disagrees with what is in flight is not used.
The probability test (exp over 262144 logits, scalar) cost ~10 ms: now the margin to the second best. **Now:** a right draft adds one token at the end of the chain in one pass (all rows from the newest token on, hidden states renewed);
after a wrong one each draft is sent as soon as it is there. Tiny model exact. 
**p085 miE / miF (23:20 - 23:46), all code / prose, tok/s:** 4 nodes none 43.1 / 43.2; W1 61.5 / 57.0; W2 63.5 / 57.4; W3 55.7 / 49.8 (cut 11,22,33), 59.5 / 53.1 (12,23,34); margin 0.4: slower (60.7, 49.5). 3 nodes none 43.3; W1 60.9 / 56.1; W2 59.0;
W3 50.4. After 32k 46 - 51 against 37 - 38. All checks the same. Why more does not pay: the first draft is right 69% of the time with fresh hidden states, a draft made from the head's own state 57 - 63%; the simulation gives ~61 - 65 for that.
**Default: 2 in flight on 4 nodes and more, 1 on 3 or 2** (PIPE_DSPARK=the MTP file, last cut 33 / 32). DFlash-2 and deeper MTP on Mistral are done; what is left is the 2.5 ms for the state copy and the time of the stages themselves.

## s016 piA - piC, s017 pdY, p081 (2026-12-28, 18:30 - 20:20): the layouts with the corrected router
Uniform, answers in all at 1 / 2 / 4 / 8 / 16 / 32 / 64 users, 0 failed, every hand-over used: 4 + 2x1 29.5 56.5 78.7 108.6 111.2 134.9 139.0 (6 nodes); 4 + 4x1 28.7 56.4 82.9 143.7 158.7 179.8 166.4; 4 + 4 as one pipeline 27.6
57.4 80.1 108.1 126.1 144.5 138.9; 8 single with 2 answers and -ub 64 19.4 37.1 57.4 108.8 85.7 143.9 141.2 (p080, 4 answers, -ub 256: 24.7 .. 216.4 197.6). Follow-ups on 4 + 4x1 1.0 - 2.3 s at every load, on 4 + 4 0.7 - 1.3.
Very mixed: 4 + 2x1 35.9 65.2 97.0 126.6 149.2 112.0 133.9; 8 single (3 answers) 20.8 69.3 67.4 143.3 168.7 173.6 154.1.
Stalls (answers below 3 tok/s): 9 and 2 of 405 in p080 pdL / piD, down to 0.3 tok/s; one (2.9) in s016 and p081. Memory (p081): a node starts with 0.8 - 1.1 GB available and falls to 0.0 - 0.2 as anonymous memory grows by 0.35 - 0.5 GB;
major page faults rise from 3k to 27k - 216k then: the program's own pages are thrown out and read again. The kernel keeps about 2 GB free for itself. Only 4 + 4 as one pipeline ends with room (7 GB).

## s018 (22:40 - 23:52): what grows on an answering node
One server as in pdL (window 256k, -ub 64, 2 answers at once, SSD cache), 8 users very mixed (32 users: over the time limit, no figures). Available at the start / after 8 / after 32 users: as it is 0.81 / 0.35 / 0.32 GB; blocks from 256 kB on given
back to the system (MALLOC_MMAP_THRESHOLD_, MALLOC_TRIM_THRESHOLD_) 0.80 / 0.43 / 0.25; that without checkpoints 0.78 / 0.54 / 0.35. The growth is one or two mappings of 64 MB - 1 GB, +0.34 - 0.42 GB together; heap, small blocks, checkpoints: not it.
pdZ (s019): bigalloc.c, preloaded, names who asks for every block from 32 MB on.
s019 / s020 (pdZ, bigalloc.c): the cause. (1) **The cache of embedding rows** (ggml_pc_init, GGML_ROWS_CACHE_MB, 256): allocated once, its pages come in as it fills: the largest part. (2) The CPU backend's work buffer grows with the longest context
(17 -> 81 MiB needed) and doubled itself to 133 MiB, locked: now at most 16 MiB more than needed (97). (3) Checkpoints, 63 MB per slot, one more while a conversation is loaded. (4) Four arrays of the scheduler, 25 MB, cleared for splits that one backend
never has: now small. s020 with (2) and (4): 0.89 -> 0.24 GB available after 8 users, so (1) decides. Now the answering nodes get GGML_ROWS_CACHE_MB=64. **Running:** p086 piC / piD (4 + 4 single, uniform / very mixed), s021 pdV3 (rows 64 / 16, window 249k).
KV and index take 24.4 kB per token: a window 5% smaller (249088) leaves 0.31 GB more (the user's last resort for production).
**s021 pdV3 (one answering node, 8 users very mixed, 0 failed)**, GB available at the start -> at the end, answers tok/s: rows 64: 0.52 -> 0.22, 40.7; rows 16: 0.70 -> 0.51, 40.1; window 249088 with rows 256: 0.91 -> 0.43, 40.6; with rows 64: 0.93 -> 0.62,
40.5 (s020, rows 256, window 262144: 0.89 -> 0.24, 39.4). The size of the row cache does not change the speed. **Now: GGML_ROWS_CACHE_MB=16 with the full window; 249088 is the option on top.**
**p086 piD (4 reading + 4 answering nodes of their own, very mixed, rows 64, window 262144, 3 answers at once), 0 failed**, answers in all at 1 / 2 / 4 / 8 / 16 / 32 / 64 users: 35.0 64.4 92.2 168.9 193.2 166.3 213.2; first token of a new conversation, median / 95%:
3.5 / 16.8 s (1 user) .. 58.2 / 252.8 s (64); follow-ups 1.2 - 6.6 s; least memory left 0.3 - 0.4 GB (before: 0.0), no stalls. piC (uniform): did not start, the script asked for 0.7 GB at the start and it had 0.70 / 0.64: now 0.5.
**Running:** p087 piC (uniform, rows 16, full window) and piD (very mixed, rows 16, window 249088).
q191 (base branch): Inkling 2 Mini, IQ4_NL, one node, generic code: prefill 14 tok/s, answers 8 - 11.5, perplexity 4.97. No kernel for iq4_nl experts (221 of 346 s of prefill) nor for attention with a position bias (103 s): both written, q192.
**p087 (2026-12-29, 03:20 - 04:03), 4 reading + 4 answering nodes, rows 16, 3 answers at once, 0 failed**, answers in all, tok/s at 1 / 2 / 4 / 8 / 16 / 32 / 64 users: uniform, window 262144: 28.4 54.6 62.7 117.7 163.2 171.9 164.1 (0.3 - 0.7 GB left at the end; s016: 28.7 56.4 82.9
143.7 158.7 179.8 166.4, 0.0 GB); very mixed, window 249088: 35.6 64.5 87.3 168.5 191.5 204.5 225.5 (0.4 - 0.8 GB left). A full window: 241886 tokens read in 155 s, answers at 50 tok/s, follow-up after 3.5 s. No stalls; one pause of 9.8 s (uniform, 4 users).
**q192 (base branch), Inkling 2 Mini with our kernels (iq4_nl / q8_0 experts, attention with bias):** prefill 14.3 -> 363.5 tok/s at 512, 316 at 4096; answers 7.8 - 8.7 -> 33.4 at depth 0, 16.4 at 4k, 8.3 at 16k (decode attention still generic: the depth); perplexity 4.95 (4.97);
memory available at 32k / 128k / 256k: 7.4 / 4.5 / 0.43 GB. The abort of q191 was the missing --jinja. q193: decode attention with bias, f32 products of small K.
**q193 (base branch), Inkling 2 Mini, second round:** decode attention with bias, f32 products of small K (lanes = rows): prefill 417 tok/s at 512, 362 at 4096; answers 34.5 at depth 0, 29.7 at 4k, 27.2 at 16k (8.3 before), 24.0 at 32k; perplexity 4.94; available at 256k 0.48 GB.
Kernels ported to the pipe branch (sdot.cpp, fa.cpp, gemv.cpp, ops.cpp); the looped layers themselves have no pipeline yet. q194: l2_norm with SVE, out_prod clears in parallel; rgA: Qwen4 and Muse with the small K kernel off / on.
**q194 - q198 (base branch, 12-29 05:05 - 08:00), Inkling 2 Mini.** q194 (l2_norm SVE, out_prod): prefill 444.5 / 381.3 tok/s at 512 / 4096, answers 36.0 / 30.8 / 27.4 / 24.6 at depth 0 / 4k / 16k / 32k. rgA: the small K kernel leaves Qwen4 (912 against 920 at 512, 891 at 2048,
102 answers) and Muse (268, 38) as they are. **One-token ops (src/models/inkling2-one.h):** the message gate (15 ops, 96 per token) as two, the convolution with its state (6 - 18 ops, 192 per token) as one. q195, q196: slower (30.5), because src/ is not compiled for the A64FX
and the plain C fallback ran; now inkling2.cpp has -mcpu=a64fx. **q197: answers 46.6 / 38.4 / 34.0 / 29.5** (35.6 without); gate weights in memory of the thread that uses them: 47.1 against 45.1. Perplexity 4.94. Greedy texts part after 220 - 400 characters, also between two runs
of the same settings: not looked into. **q198, the NVFP4 file (approved by the user 07:03), lossless kernel (a scale per 16 values):** perplexity 4.940, answers 45.2 / 37.1 / 32.9 / 28.6, prefill 286 / 255: the experts reach 2.6 TOPS against 6.5 for iq4_nl. Next: a faster nvfp4
prefill kernel (one epilogue for both halves, 2 x 6; or an int8 panel unpacked once per tile), tried in a kernel bench first. Available at 256k: 0.42 - 0.62 GB. Not ported to the pipe branch yet: inkling2-one.h, nvfp4.
**q199 - q203 (base branch, 12-29 08:15 - 09:37), nvfp4 prefill:** kern_nv makes 5.7 TOPS in bench-nv and 2.8 as compiled in sdot.cpp (same source, other instruction order). Now a tile pair is unpacked once per expert into signed bytes (lossless; 6.0 - 7.3 TOPS). **q203: NVFP4 prefill
421 / 364 tok/s at 512 / 4096 (286 / 255 before; iq4_nl 445 / 381), answers 45.4 / 37.5 / 33.3 / 28.7, perplexity 4.941, 0.65 GB left at 256k.** iq4_nl experts: 11 tokens per group are slow (5.9 - 6.3 TOPS against 8.2 - 8.8 with 10): at most 10 now, q204. The NVFP4 file is
the one to use for Inkling. Prompts on GPUs: GPU-PREFILL-PLAN.md.

