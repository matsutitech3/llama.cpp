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
| 5 | dsYV | row cache hit rate on real text (22% at 256 MB); size sweep 0 / 64 / 256 / 1024 MB, 3.5k and 12k prompts | queued |
| 6 | dsYS | prefill: GGML_ROWS_AHEAD: next ubatch's rows submitted by this ubatch's gather threads (no thread), 512 B granule | **accepted** (default on): md5 equal; pp2048 909.7/908.7, pp4096 847.6/846.5, pp8192 751.1/750.6 vs 890.8/709.9, 830.0/829.4, 738.4/737.6; real-text eval 784.7/783.7 vs 756.5/510.4; gather per ubatch 76.6 -> 55.1 ms |
| 7 | dsYU, dsYW | Fugaku = LLIO node temporary area ($PJM_LOCALTMP) on the BoB SIO node NVMe (1 SIO : 16 nodes, over TofuD, SIO assistant core, 64 KiB direct-I/O unit). Emulated in-process: GGML_IO_EMU="LAT_US,IOPS" on every direct PLE read (pread + AIO). Arms: off; 200/500 us x 29000 (alone on the SIO), 7300 (4 nodes), 1800 (16 nodes) IOPS. Latency is an assumption (not published) | queued |
| 8a | dsYT | decode: LLAMA_PLE_SPEC: at the end of a one-token decode, read the greedy pick's 16 rows in the host gap; the next gather finds them landed (exact for greedy sampling) | queued |
| 8b | - | MTP drafts: prefetch the draft tokens' rows one step early | later |
