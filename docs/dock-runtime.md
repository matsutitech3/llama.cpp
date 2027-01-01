# Qwen4-35B-A3B on a CPU with an 8 GB Radeon behind a slow link (first version, 2 January 2027)

Target: MSI laptop, Core Ultra 7 155H, 32 GB RAM, RX 7600M XT (8 GB) in an external dock at about 2.3 GB/s. File: Unsloth UD-IQ4_XS.
**Nothing here has run on that machine yet.** What was tested, and where, is at the end.

## Idea
The Snapdragon version lets the GPU read prompts and the CPU write, on one copy of the weights that both reach at full speed. Here the GPU is at the end of a thin cable, so the rule is different: **cross the cable once per token.**

| Layout | GPU visits per token (40 layers) |
|---|---|
| Before: everything on the GPU except the experts (`-ngl 99 --n-cpu-moe 38`) | about 39 |
| Expert cache on the GPU, misses on the CPU or uploaded | about 40 |
| **This version: N whole layers on the GPU, the others entirely on the CPU** | **1** |

The GPU "caches" whole layers instead of single experts: every expert of its layers is a hit, and those layers no longer need RAM (about 0.43 GB each).

## What was added to the oryon-v1 code
1. **Packed IQ4_XS kernels for x86** (`ggml-cpu/arch/x86/repack.cpp`): 8 rows at a time, AVX2 and AVX-VNNI. llama.cpp had none for this type. Same size as the file layout, exact way back. `GGML_REPACK_IQ4_XS=0` turns them off.
2. **Streaming of packed weights** (`ggml-backend.cpp`): for a large batch the GPU also computes the CPU layers; their weights are unpacked and uploaded layer by layer. `GGML_SCHED_STREAM_PACKED=0` turns it off.
3. **Gate by batch size** (`LLAMA_STREAM_MIN_TOKENS=N`): smaller batches never leave the CPU. Without it the sparse-attention layers on the CPU visited the GPU for every token.
4. **AVX2 activation quantizer** (`quantize_row_q8_K`), same bytes as the reference.
5. `llama-link-probe`: cost of one trip over the link. `scripts/dock`: tuner and launcher.

Do not combine with `--moe-cache-mib`.

## Use
```
dock-tune.bat      finds layers, threads and batch sizes; 20-30 min; writes dock.json and dock-results.txt
dock-serve.bat     http://127.0.0.1:8082/v1
```

## Tested here (Linux, 2 virtual cores, software GPU, synthetic models with random weights)
- Kernels: equal to the row-by-row code up to float rounding; packed and back gives identical bytes (IQ4_XS, IQ4_NL, Q4_0, Q4_K).
- Streamed prompt: bit-identical to all layers on the GPU (300 and 700 tokens).
- One generated token, 8-layer model: 9 GPU visits before, 1 now.
- Speed, 6 layers with the real expert shapes, CPU only, packed against plain: prompt +33 to +44%, decode +13% and +19% in two of three pairs and no gain in the third.
- Windows build: CPU path, server and tuner logic (under Wine and PowerShell 7). **Not tested: Vulkan on Windows, the AVX-VNNI code path on a real Core Ultra, the real model.**
