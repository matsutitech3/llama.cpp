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
