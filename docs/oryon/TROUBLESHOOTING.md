# Troubleshooting

## The server aborted with `GGML_ASSERT(0) failed` in `ggml-opencl`

Earlier builds aborted the whole server when a small OpenCL allocation failed. We reproduced it: with a full prompt cache (llama.cpp's default 8 GiB) on a 48 GB laptop, free RAM sat at 1-3 GB and the model was partly paged out; after 82 requests of unique 2K-token prompts on 4 slots an allocation in the Adreno f16 GEMM failed and the process died. Server memory was flat from request 30 on (no leak).

What the package does about it:

* The build now falls back to the generic GEMM when that allocation fails (commit `32234dea0`). The patched build served 160 of 160 requests in the same test.
* `oryon-serve.ps1` uses a prompt cache sized for your RAM (1024 MiB on 48 GB; change it with `-CacheRamMiB`) and restarts the server after an abort (5 s delay) or after 3 minutes without `/health` answers.
* If it still aborts repeatedly: close other large programs, lower `-Ctx`, `-Slots` or `-CacheRamMiB`, and use a smaller `-Ub`.
* If an old console window still looks hung after an abort, press Ctrl+C in it. A dead `llama-server.exe` leaves nothing running.

## Decode is slow (below 30 tok/s)

Check, in this order: AC power (not measured on battery, but both engines are throttled there); no other copy of the model running; free RAM above 3 GB; background apps. In our runs a session with many apps open in Balanced mode decoded at 35 tok/s against 44 tok/s with the same server on a quiet machine: that gap is what the core switch removes. The power overlay itself mattered little in our A/B (server decode 44.62 Balanced vs 44.58 Best performance; llama-bench decode +3% at depth 0 and about +8% at 32K, noisy), but Best performance is still the setting we recommend. The first request after a server start is 5-10% slower than later ones (a cold-start effect, not lazy loading).

## Prefill is slow (below 150 tok/s)

The GPU path is not active: check that `OpenCL.dll` exists, that the Adreno driver is current, and that `oryon-check.ps1` prints an `ggml_opencl: ... Adreno` device line. `oryon-serve.ps1` sets `GGML_OPENCL_HYBRID=1` for you; if you start `llama-server.exe` by hand you must set it.

## OpenCL kernel build or image allocation failures at start

Happens when another copy of the model (a server, a benchmark) holds 30 GB. Stop it first.

## `oryon-setup.ps1` says NOT-RECOMMENDED

That is a remark about the chip (small GPU or few cores), not a stop. The installation goes on.

## "N MiB of weights do not fit into the memory shared with the GPU"

The GPU driver refused more memory, so part of the model went into ordinary memory. The answers are the same; reading prompts is slower. Close large programs and start again, or lower `-Ctx`.

## Writing is much slower than reading suggests, and the disk is busy

Windows is swapping: too little RAM is free. `oryon-serve.ps1` warns about this at start. Close browsers, Docker and virtual machines, or use a smaller context.

## 16 GB: writing is slow, or the disk is always busy

That is how it works: most of the model is on the SSD. Close other programs, because the free RAM at the start decides the size of the expert cache; the server prints it (`stream: ... cache 4.46 GiB (42%)`). If Windows runs out of RAM later, set a smaller cache before starting: `$env:GGML_STREAM_CACHE_MIB = '3000'`. "cannot write ...experts" means the disk is full: the first start needs 11.5 GB next to the model, or set `GGML_STREAM_FILE` to a path on another fast disk. `-Stream off` in `oryon-setup.ps1` turns it off.

## Prompt cache and multi-turn chat

Reuse works for chat prefixes and edited tails, including two interleaved chats (4 slots, unified KV): see the prompt-cache table in [RESULTS.md](RESULTS.md). Each turn re-evaluates the previous reply plus the new text (about 80 tokens more than the new text); an edit costs at least about 1000 tokens (4-5 s).
