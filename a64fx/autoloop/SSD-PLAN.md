# PLE table on SSD: plan (2026-12-21, user priority: SSD path matters most for Fugaku)

Constraint: the 10.7 GiB PLE table stays off RAM (RAM is for the context); only a bounded row cache (GGML_ROWS_CACHE_MB, 256 MB default).

What a token needs: 16 rows (one per PLE head, n-gram hashed, so random across the table), 72 B each (q4_g64, 128 values),
read as 4 KiB O_DIRECT blocks. Decode today: node_0 gather 445 us per token (4.2% of 10.6 ms); prefill: 16 x 1024 random reads per ubatch.

| step | part | idea | status |
|---|---|---|---|
| 1 | dsYR | device floor: bench-dio random O_DIRECT AIO reads, 512 / 4096 B, QD 1/4/16/64: batch latency + IOPS | queued |
| 2 | dsYP | duplicate reads: read-ahead thread and gather both read the same rows (GGML_ROWS_PREFETCH_DECODE=0 arm) | queued |
| 3 | dsYQ | LLAMA_PLE_INLINE: AIO submitted at input time from the main thread, reaped by the gather; no extra thread on a compute core | queued |
| 4 | dsYQ | + LLAMA_PLE_ASYNC: gather placed in the PLE layer, reads overlap the layers before it | queued |
| 5 | - | row cache hit rate on real text (22% at 256 MB); size sweep 64 / 256 / 1024 MB vs context memory | next |
| 6 | - | prefill: next ubatch's rows submitted inline while this one computes (no thread); 512 B granule where the device benefits | next |
| 7 | - | Fugaku: no node-local NVMe (LLIO SSD on the shelf's storage I/O node, over Tofu, shared): emulate a slower, shared device (table on Lustre without staging; QD-limited); read-ahead thread pinned to an assistant core (GGML_ROWS_THREAD_CPU) | next |
| 8 | - | speculative / MTP drafts: prefetch the draft tokens' rows one step early | later |
