# A64FX phase 0: measure before changing kernels

Branch `a64fx-base` = fork commit b808239 + this directory. No kernel code is changed here.

## What the stock ggml-cpu does on A64FX (code audit, cross-build disassembly checked)

A64FX is Armv8.2-A + SVE-512 + FP16. It has **no NEON dotprod and no i8mm**; SDOT/UDOT exist
only as SVE instructions.

| path | when | what runs |
|---|---|---|
| Q4_0 repack (default) | `--repack 1` | `q4_0_4x8` layout, **NEON 128-bit `smlal` int16 MACs** (the Cortex-A53 fallback). No SVE, no SDOT, in decode and prefill. |
| Q4_0 vec_dot | `--repack 0` | SVE-512 `svdot`, but one 32-weight block per vector (half the lanes), `-8` per weight byte, 2 FP32 chains; prefill is 1 row x 1 token, no register blocking. |
| llamafile sgemm, KleidiAI | never on A64FX | gated on dotprod / i8mm / SME |
| NUMA | always | weight pages land where the loader thread touches them; decode rows are split statically per thread, so CMG-local placement is possible but not done |

Phase 0 measures how much each of these costs.

## Run on FX700 (R-CCS cloud, Slurm)

```bash
git fetch fork && git switch -c a64fx-base b808239      # then copy this a64fx/ directory in
sbatch -p <partition> --export=ALL,MODEL=/path/Qwen4-35B-A3B-Q4_0.gguf,SRC=$HOME/llama.cpp,TOOLCHAIN_SETUP="module load gcc" \
       a64fx/jobs/phase0-slurm.sh
python3 a64fx/tools/summarize.py a64fx/results/phase0-<jobid> --ghz 2.0     # FX700 SKU clock
```

Needs GCC >= 11 with SVE intrinsics and CMake >= 3.14. Optional `MODEL_DIR_FAST=<local NVMe dir>`
serves the PLE table from a local SSD; tmpfs is refused (it is HBM).
Fugaku: `pjsub -g <group> -x MODEL=...,SRC=... a64fx/jobs/phase0.sh`, then `jobs/ssd16.sh` for the
16-nodes-per-SSD contention test.

## Outputs (in `results/phase0-<jobid>/`)

| file | measures | judged against |
|---|---|---|
| `bw.csv` | read/copy/triad GB/s; placement local / interleaved / one-thread; 48, 12, 1 threads | the read-local-48 number is **the decode ceiling** |
| `peak.csv` | SDOT, indexed SDOT, UDOT, FP16 and FP32 FMLA; 1..24 chains, 1 and 48 cores | plateau = **prefill ceiling**; 1-chain rate = latency (chains needed) |
| `inventory.txt` | tensor bytes, PLE table size + file offset, HBM-resident GiB, decode bytes/token, shape list | HBM headroom for KV |
| `opbench-repack{1,0}-{threads,main}.csv` | every matmul shape, synthetic weights, cold cache: us, GB/s at n=1, TOPS at n=512 | % of read ceiling, % of SDOT peak |
| `bench-{tg,pp}-repack{1,0}.csv` | whole model, PLE table lazy (`-lzm on`), depth 0 and 8192 | |
| `opprof-*.txt` | per-op wall per token (thread 0, incl. barrier wait) | non-matmul share (GDN, attention, PLE gather) |
| `ssd-local.csv` | PLE row reads per token: p50/p99 latency, mmap faults vs O_DIRECT | per-token budget |

## Decision rule for experiment 1

- n=1 matmul GB/s well below the read ceiling **and** `repack0` (SDOT) beats or ties `repack1`
  (`smlal`) -> compute-bound: the first experiment is the SVE-512 W4A8 SDOT GEMV.
- `touch threads` much faster than `touch main` (and `bw` local >> one) -> placement-bound:
  CMG-local placement goes first.
- Both apply -> both, behind separate env switches so one same-binary A/B isolates each.

## Model format: Q4_G64 (default since 2026-12-13)

Fork-local 4-bit type `q4_g64`: 64 weights per block, fp16 scale + fp16 min (x = d·q + m), 4.5 bits per weight (same as Q4_0),
least-squares scale/min search at quantization time. On the SDOT path a 64-block is two Q4_0-layout tiles (scale in the even
slot, min in the odd), activations are quantized per 64, and the float epilogue runs once per 64 values.

| Qwen4-35B-A3B, FX700, 48 threads | Q4_0 (same BF16 source) | Q4_G64 |
|---|---|---|
| Perplexity, 32 x 512 tokens (README + docs text) | 4.9773 | 4.7807 (−3.95%) |
| pp512 tok/s (fx04, mirrored) | 526.9 | 522.6 |
| tg128 tok/s (fx08, mirrored) | 60.7 | 61.0 |

Make it from the BF16 checkpoint (login node, then a compute node):

    ~/hfenv/bin/python convert_hf_to_gguf.py <hf dir> --outtype bf16 --outfile ~/models/Qwen4-35B-A3B-BF16.gguf
    build-sdot/bin/llama-quantize ~/models/Qwen4-35B-A3B-BF16.gguf ~/models/Qwen4-35B-A3B-Q4_G64.gguf Q4_G64 48

(the Qwen4 tokenizer-compat/tokenizer_config.json names a transformers-5 class; with transformers 4.57 set its
tokenizer_class to PreTrainedTokenizerFast in a symlinked copy of the model directory). Job scripts use
~/models/Qwen4-35B-A3B-Q4_G64.gguf when present (MODEL=... overrides, Q4_0 otherwise); GGML_SDOT_G64=0 runs it on the
generic path.
