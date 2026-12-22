# PLE table on SSD: plan (2026-12-21, user priority: SSD path matters most for Fugaku)

Constraint: the 10.7 GiB PLE table stays off RAM (RAM is for the context); only a bounded row cache (GGML_ROWS_CACHE_MB, 256 MB default).

What a token needs: 16 rows (one per PLE head, n-gram hashed, so random across the table), 72 B each (q4_g64, 128 values),
read as 4 KiB O_DIRECT blocks. Decode today: node_0 gather 445 us per token (4.2% of 10.6 ms); prefill: 16 x 1024 random reads per ubatch.

| step | part | idea | status |
|---|---|---|---|
| 1 | dsYR | device floor: bench-dio random O_DIRECT AIO reads, 512 / 4096 B, QD 1/4/16/64: batch latency + IOPS | **done**: WDC SN720, one thread: QD1 134 us, QD4 193, QD16 470, QD64 1395 us; ~39.4k IOPS (same at 512 B and 4 KiB). Decode gather (389-442 us, 16 rows) = the QD16 floor: hide or avoid it, not speed it up. Prefill: 16384 rows in 76.6 ms = ~214k IOPS with 48 threads |
| 2 | dsYP | duplicate reads: read-ahead thread and gather both read the same rows | **accepted**: GGML_ROWS_PREFETCH_DECODE=0 default, tg d0 98.13/98.76 vs 97.71/97.39, gather 415 -> 389 us |
| 3 | dsYQ | LLAMA_PLE_INLINE: AIO submitted at input time from the main thread, reaped by the gather | rejected: gather 350 us but tg 92.9/95.3 vs 97.6/97.1 (16 O_DIRECT submits serialized on the host thread) |
| 4 | dsYQ | + LLAMA_PLE_ASYNC: gather placed in the PLE layer | rejected: 93.7/94.7 (inline), 96.5/97.4 (thread) |
| 5 | dsYV | row cache on local NVMe: size sweep 0 / 64 / 256 / 1024 MB, 3.5k and 12k prompts | done: no gain on NVMe (decode 90.7/90.3 at 0 MB vs 91.3/91.7 at 256 MB); 1024 MB slows prefill (443-487 vs 680-780 tok/s); 256 MB stays default. Two unexplained stalls (MB=64: 2.19 tok/s once, 160 tok/s prefill once): watch. Under LLIO the cache matters: dsYY |
| 6 | dsYS | prefill: GGML_ROWS_AHEAD: next ubatch's rows submitted by this ubatch's gather threads (no thread), 512 B granule | **accepted** (default on): md5 equal; pp2048 909.7/908.7, pp4096 847.6/846.5, pp8192 751.1/750.6 vs 890.8/709.9, 830.0/829.4, 738.4/737.6; real-text eval 784.7/783.7 vs 756.5/510.4; gather per ubatch 76.6 -> 55.1 ms |
| 7 | dsYU, dsYW | Fugaku = LLIO node temporary area ($PJM_LOCALTMP) on the BoB SIO NVMe (1 SIO : 16 nodes, TofuD, SIO assistant core, 64 KiB direct-I/O unit), emulated by GGML_IO_EMU="LAT_US,IOPS" on every PLE direct read; bench-dio calibration matches the settings exactly | **done**, see LLIO table below |
| 8a | dsYT | decode: LLAMA_PLE_SPEC: at the end of a one-token decode, read the greedy pick's 16 rows in the host gap | rejected (left opt-in): md5 equal, but greedy eval 85.1/83.3/84.7/83.4 vs 94.0/92.6/95.5/90.1 tok/s; tg64 87.95 vs 97.56 (logits sync + argmax + reader on a compute core cost ~1.1 ms/token). Retry on Fugaku with the reader on an assistant core |
| 8b | - | MTP drafts: prefetch the draft tokens' rows one step early | later |

## LLIO emulation (dsYU, dsYW; GGML_IO_EMU = latency us, IOPS per node)

Assumptions: an SIO reads ~1.8-2.0 GB/s (R-CCS IOR, 16 MiB transfers) = ~29k 64 KiB units/s if bandwidth bound; per node 29000
(alone on its SIO), 7300 (4 nodes busy), 1800 (all 16). Small-read latency is not published: 200 us assumed, 500 us pessimistic.

| arm | QD1 / QD16 read | tg64 d0 | pp4096 (random tokens) | real text decode (3.5k prompt) |
|---|---|---|---|---|
| local NVMe | 137 / 470 us | 98.6 / 99.0 | 847 | 90.5 |
| 200 us, 29k | 200 / 718 us | 95.9 / 95.8 | 705 | 88.5 |
| 500 us, 29k | 500 / 1018 us | 93.0 / 91.9 | 706 | 86.7 |
| 200 us, 7.3k | 200 / 2255 us | 83.3 / 83.6 | 360 | 81.1 |
| 200 us, 1.8k | 555 / 8888 us | 54.7 / 54.7 | 106 | 60.4 |
| 500 us, 1.8k | 555 / 8888 us | 53.8 / 54.0 | 106 | 59.5 |

Reading: latency alone costs little (200 -> 500 us: -3 tok/s decode); the per-node read rate decides. Prefill is rate bound at
~17-20 reads per token on random tokens (7300 / 360, 1800 / 106). Decode pays 16 serialized reads per token at the rate cap
(1800 IOPS: 8.9 ms on top of 10.7 ms). Levers, in order: fewer reads per token (row cache on real text, dsYY; co-located heads
if the PLE head vocab sizes allow, dsYX metadata); issue decode reads earlier so they overlap compute (INLINE / ASYNC, dsYX);
reader on an assistant core (Fugaku has them, FX700 not); job placement: fewer PLE-reading nodes per BoB.

dsYX (early issue under LLIO): no gain. 7300 IOPS: tg64 83.0-83.6 for base / INLINE / INLINE+ASYNC / ASYNC (base 71.5 once);
real-text decode 78.1 base vs 81.7 / 81.5 / 81.0; 1800 IOPS: 54.4-54.8 all arms, text decode 59.7-60.5. Under a rate cap the
16 reads per token are serialized by the remote device's rate, not by when they are issued: issuing earlier cannot help.
Rejected (stay opt-in). PLE metadata dump failed (no numpy for gguf_dump.py on the node): gguf-keys tool, dsZE.
dsYY (row cache under LLIO 200 us, 7300 IOPS, real text): +2% at most (3.5k: 403/322 vs 389/361; 12k: 381/379 vs 373/373 tok/s
prefill at 256 MB vs 0), 1024 MB worse (318-333 prefill, one 19.6 tok/s decode stall). Hashed n-gram rows rarely repeat
within a document, so caching cannot rescue a rate-limited remote SSD. Conclusion: the per-node read rate of LLIO is the wall;
the PLE table belongs in a server node's DRAM, read by one-sided RDMA (step 9).

## Step 9: PLE table server, one-sided RDMA (user direction 2026-12-21 23:31)

Design (Fugaku): one node per BoB (16 nodes) keeps the 10.7 GiB PLE table in its HBM (32 GB) and registers it; the other
nodes read rows with one-sided RDMA GET over TofuD (0.49 us one-way put latency, 6 RDMA engines, 40.8 GB/s injection per
node). No CPU on the server per request, no SSD on the path, no PLE memory on the clients (their memory stays for context).
Load: 15 clients x ~14k rows/s at prefill rates ~= 220k GETs/s, < 60 MB/s even at 256 B per row: far below link and HBM limits.
Expected vs local NVMe: decode gather 389-442 us -> a few us (~ +4%: ~102 tok/s at d0, assumption: rest of the step unchanged);
prefill gather 55 ms per 1024-token ubatch -> < 1 ms (~ +5% at pp4096).

FX700 emulation: InfiniBand verbs RDMA_READ on RC QPs (same one-sided pattern as uTofu get).
- `ggml/src/ggml-rows-remote.c`: GGML_ROWS_REMOTE=host:port; every direct PLE read (ggml_io_setup / submit / getevents /
  pread) becomes an RDMA read into a registered bounce slot; one QP per AIO context and per pread thread. Built when
  libibverbs is found (GGML_NO_RDMA=ON to skip).
- `a64fx/tools/ple-server.cpp`: loads the PLE range into DRAM, registers it, hands out QPs over TCP, then only sleeps.
- Parts: `part@N` in autoqueue = N-node job. q097: dsZA probe (HCA, verbs, perftest loopback latency), dsZB@2 local vs remote
  (bench-dio, md5, tg64, pp2048/4096/8192, real text).
- Next: multi-client load (several client nodes on one server), then a uTofu backend for Fugaku with the same entry points.

### dsZB (q097): RDMA PLE server works (FX700, InfiniBand HDR100, ConnectX-5; server fx17, client fx16)
- ple-server: 10.73 GiB loaded in 5.1 s (from Lustre), registered in 1.8 s.
- bench-dio, remote vs local NVMe, 4 KiB reads: QD1 6.0 vs 133.5 us p50; QD16 19.9 vs 451.9 us; 1.16 M vs 40 k IOPS (one thread).
  512 B: QD1 5.0 us, QD64 1.46 M IOPS.
- greedy md5 short and long identical local / remote.
- tg64 d0: remote 98.85 / 99.00 vs local 97.91 / 98.79. pp2048 913.7 vs 908.4; pp4096 854.1 vs 843.5; pp8192 771.9 vs 727.6 (+6.1%).
- llama-completion: "endpoint setup failed" (step unknown) -> every later read retried a TCP connect: prefill 67.9 tok/s once.
  Fixed (ccb1039): per-step diagnostics with errno / memlock, a failed context falls back to kernel AIO, no retries. dsZG@4
  re-runs it and adds 3 concurrent clients on one server.

### q098 (dsZC, dsZD, dsZE)
- dsZE metadata: PLE n-gram size 3, 8 heads per n-gram, 16 heads with distinct prime vocab sizes (10000019 ... 10000339) and
  offsets 10M apart: rows of one token never share a read unit (no re-layout possible); with the RDMA server it no longer
  matters. Attention: 16 heads, 2 KV heads, head dim 256 (KV 20 KiB/token over 10 full-attention layers), indexer 4 heads x
  128, top_k 2048. Trained context 1,048,576.
- dsZC: allocation passes up to -c 524288; peak RSS 20.3 GB (32k), 22.7 (128k), 25.9 (256k), 27.9 (384k), 28.3 GB (512k, not
  all touched) on 32.9 GB total: ~24 KiB per token resident. Real fill at 256k not run (prompt 279,936 tokens > 262,140:
  3.4 chars/token, not 3.6). Practical single-node maximum ~384k tokens; to be confirmed by a real fill once PSPARSE makes
  >16k prefill fast (dense kernel falls back to stock above 16k).
- dsZD: build-rpc failed: ggml-rpc.h asserts GGML_OP_COUNT == 101, fork has 103. Fixed (proto patch 1); rerun in q099.

### q099 dsZG (RDMA, 1 server + 3 clients) and dsZF (first pass)
- Endpoint failure cause: ibv_create_qp EINVAL with max_send_wr 16384 (memlock unlimited). Fixed (762ffee): QP depth <= 4096,
  submit reaps completions to make room; completion buffer sized for the context (16384).
- With the 16384-deep prefill read-ahead context reading locally: real text eval 560 / 425 tok/s prefill, 92.0 / 89.1 decode.
- 3 clients at once: node 1 pp8192 756.8 vs 766.2 alone, tg64 98.5 vs 98.7: one server feeds 3 clients with no visible loss
  on node 1; nodes 2-3 (no staged copy, weights from Lustre) 586 / 554 and 89 / 89: solo runs on those nodes added (q100).
- dsZF: test-fa prefill with PSPARSE OK on all three mask kinds. Benchmarks failed (env quoting bug, fixed); op timeline at
  d32768 with PSPARSE: pp1024 graph 3.37 s: FA 772 ms (10 layers), SET_ROWS wait 553 ms, MUL_MAT 420, MUL_MAT_ID 346,
  GDN 296, indexer 246, CUSTOM 243 ms. Rerun with dense baseline and union sizes in q100.

### q099 dsZD / q100 (dsZF, dsZG, dsZI): partial (45-min limit hit; parts now take "+M" minutes)
- dsZF: PSPARSE test-fa OK; pp1024 at depth 4k: dense 687.2 vs PSPARSE 670.8 (union 3514 keys = 68.6%); at depth 16k: dense
  4.20 (Nkv 17408 > 16384 -> stock kernel) vs PSPARSE 569.7 tok/s (union 4987 = 28.6%). PSPARSE default on above 16k
  (4bd89c4). KLD output went to stdout (discarded): rerun in dsZJ.
- dsZD: build-rpc OK (RDMA transport auto-detected); 1 node pp4096 826.9, pp16384 621.0; pp65536 ran into the stock kernel and
  the limit. Rerun in q101 with PSPARSE default.
- dsZG: remote real text still slow (73.8 prefill / 24.4 decode tok/s) with no endpoint failure: concurrent submits from all
  gather threads to one read-ahead context raced on the endpoint's slot lists (kernel AIO allows it). Fixed with a lock per
  endpoint. llama-bench remote pp8192 884.4 tok/s, tg64 98.5. Solo nodes 2-3 (no staged copy): 551 / 569, 86 / 90.
- dsZI: llama-server continuous batching: --parallel 1: 39.0 generated tok/s aggregate (4 requests in sequence; decode 81-89
  per request); --parallel 2 / 4: 11.5 / 12.1 (decode 6.5-21 per request). Multi-sequence batches hit a slow path: dsZK
  (batched-bench + timeline of a 4-sequence decode graph).

### q101 (dsZJ, dsZK, dsZG; dsZD running)
- dsZJ PSPARSE accuracy (16k context, PSPARSE from 4k vs dense): mean KLD 0.0163 +- 0.0006 (noise floor 0.047-0.051), same
  PPL (2.6679 vs 2.6723), 99% KLD 0.243. Accepted (default on above 16k). Depth 8k: dense 586.0 vs PSPARSE 469.4 (union 47.8%),
  so the 16k threshold stays. Depth 32k: 394.5 tok/s (union 5581 = 16.5%); depth 64k: 326.6 (union 5884 = 8.8%); one
  32768-token prompt: 583.9 tok/s. Timeline at depth 32k: FA 809 ms of 3.53 s; SET_ROWS 531 ms wait with 375-441 ms of
  compute on a few threads (dsZN names it).
- dsZK multi-sequence: llama-batched-bench prefill 765.3 (1 seq) vs 163.2 (2) / 171.9 (4) tok/s; decode 80.9 / 75.6 / 94.6
  aggregate. The service slowdown is multi-sequence PREFILL. 4-sequence decode graph 42.9 ms: FA 13.1, CUSTOM 12.4 ms.
- dsZG RDMA after the lock: real text 486.0 / 541.2 prefill, 90.4 / 91.1 decode (no failure); llama-bench pp8192 770.6, tg64
  98.9; 3 clients at once: 771.3 / 98.5 (node 1) vs 770.6 / 98.9 alone; nodes 2-3 581 / 549 vs 558 / 537 alone: one server
  feeds 3 clients with no loss. Remote real-text prefill is below local (784.7 in dsYS): dsZM compares them directly.

### q101 dsZD, q102 dsZL / dsZN (dsZM running)
- dsZD RPC: 1 node pp4096 843.2, pp16384 620.8, pp65536 527.4 (PSPARSE), tg64 d0 98.7; 2 stages: pp512 16.0 tok/s, then the
  rpc-server segfaulted on prefill ("Remote RPC server crashed"): likely the GGML_OP_CUSTOM nodes (hc_mix_engine etc.) whose
  op_params hold a function pointer, meaningless in another process. Decode at depth 8k on 2 stages ran (92.2 / 91.3).
  Alloc on 2 stages: 512k OK, 1M fails (client 5 GiB CPU buffer). RPC pipeline needs the custom ops as real ggml ops or kept
  on the client: deferred; the RDMA PLE server + 1 node per user is the Fugaku service path for now.
- dsZL: 2-sequence prefill graph 6.29 s: FLASH_ATTN_EXT 5.09 s (81%), 509 ms per call: the KV cache is per stream (non-unified),
  q / k / v ne[3] = 2, and the SVE kernel required ne[3] = 1 -> stock kernel. Fixed (1d992aa): FA runs each stream in turn;
  test-fa FA_STREAMS=2 OK (prefill, decode) under the emulator. Verification + llama-server in q103 dsZO.
- dsZN: at depth 32k the cache_v / cache_idx_k SET_ROWS nodes take 20.0 or 30.0 ms on their slowest thread (mean ~5 ms): 10 ms
  quanta point at preemption or THP first-touch compaction. q103 dsZP: THP settings and vmstat, NUMA_MOVE 0, AHEAD 0 arms.

### q102 dsZM, q103 dsZO / dsZP
- dsZM: real text, same job: local 570.9 / 784.4, remote 800.1 / 501.1, remote AHEAD 0 801.3, local AHEAD 0 776.0 tok/s prompt
  eval; decode 87.5-89.8 everywhere. Remote = local; both are bimodal (~780-800 or ~500-570) run to run: the earlier "remote
  gap" was this noise. Timelines of one ubatch identical (1.16 vs 1.13 s). dsZQ chases the bimodality.
- dsZO: FA over KV streams verified (test-fa 2 streams: prefill, decode, 4-token, sparse at 17000 keys, rel_rms <= 3.1e-6).
  llama-batched-bench prefill 767.5 / 851.0 / 934.8 tok/s at 1 / 2 / 4 sequences (was 765 / 163 / 172); decode 82.0 / 100.4 /
  131.3 aggregate; -kvu the same within 3%. llama-server --parallel 1 / 2 / 4: 46.4 / 37.1 / 30.2 generated tok/s (prompts
  90-590 tok/s with 2-4 slots): split_equal (hybrid model) gave every sequence in a ubatch the smallest remaining count, so a
  prompt sharing the batch with decode steps advanced 1 token per ubatch. LLAMA_SPLIT_GROUP (3be167b) groups by remaining
  length; dsZR verifies.
- dsZP: THP is "never" (no compaction). Depth-32k pp1024 graph: 2081 ms (NUMA_MOVE 1), 1987 ms (NUMA_MOVE 0): no SET_ROWS stall
  this time; with AHEAD 0: 3614 ms with SET_ROWS 371 / GDN 258 ms waits and FA 878 vs 541 ms. The same graph was 3279 ms with
  stalls in dsZN (default settings): the stall is the run-to-run bimodality, not a setting. dsZQ.

### q104 dsZR / dsZQ
- dsZR (LLAMA_SPLIT_GROUP): llama-server 4 concurrent requests: --parallel 1 / 2 / 4: 45.8 / 47.0 / 51.2 generated tok/s,
  426.9 / 435.4 / 473.9 total (was 46.4 / 37.1 / 30.2): scales now. Per-request prompt 243-456, decode 16-28 tok/s at 4 slots.
  Greedy text differs between slot counts (batch composition changes the arithmetic order): expected, not an error.
  serve.sh default: 4 slots, 64k context, continuous batching. FUGAKU-SERVICE.md: draft service recipe.
- dsZQ: 6 identical runs: prompt eval 783.6 / 465.0 / 784.2 / 552.3 / 783.9 / 785.2 tok/s; major page faults 2801 / 14928 /
  2421 / 11164 / 2851 / 2151: slow runs fault 4-6x more pages from disk. No other process busy. dsZS: -lm none vs mlock.
- q105 dsZS (4 rounds each): -lm none pp 459 / 780 / 54 / 60, tg 86 / 89 / 10 / 13, major faults 2.4k-288k, swap in/out up to
  4.4k / 5.2k pages: the private anonymous weights (18.8 GiB) get swapped out to the 16 GB swap partition. -lm mlock pp 766-771,
  tg 87.8-88.9, faults 1.2k-3.0k in every round. -lm mmap+mlock thrashes (peak RSS 28.2 GB, 390k-447k faults, no result).
  Fix: mlock is the default (bench parts and serve.sh, commit 9266de0).
- q106 dsZT (256K unified KV, --parallel 4, cache-ram 1 GiB, SSD tier): A turn 1 (15.2k) 30.2 s cold; turns 2-3 reuse 15.3k / 16.4k
  cached tokens, 2.2 s / 1.7 s; B, C, D (15-19k each) push A out of RAM: 17,388 tokens (488 MiB, 28 KiB/token) written to SSD in
  0.23 s; A turn 4 restored from SSD in 0.58 s, processed only 1,166 new tokens, 3.95 s to first token (vs ~30 s cold).
  120k prompt: 288 s (422 tok/s), decode at 120k 62.4 tok/s. RSS 25.2-26.0 GB throughout (no mlock in this run).
