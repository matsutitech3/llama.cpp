# A64FX port of the Snapdragon CPU decode work: handoff

Branch `a64fx-threadpool` starts at `0c1606e`, the commit behind the Snapdragon X2 Elite production build
(`llama-cpu20`). Goal: run Qwen4-35B-A3B Q4_0 on A64FX (FX700 first, then FX1000 and LineShine) with this
code's CPU path, measure it, add SVE-512 kernels, measure again, and merge the best of this branch and the
existing OpenMP-based A64FX effort. Targets for one FX700 node: prefill 1000 tok/s, decode 100 tok/s.

The existing A64FX work stays on its own branch; do not rebase or overwrite it. Compare against it and
cherry-pick in either direction.

## Where the Snapdragon work stands (for calibration)

| Snapdragon X2 Elite Extreme, 12 prime cores, Qwen4-35B-A3B Q4_0 | Decode t/s |
|---|---|
| Start of the CPU work (repacked q4_0, stock threadpool) | 37.6 |
| Now, burst (first 30-60 s) | about 48 |
| Now, sustained, depth 0 / 16K / 32K / 64K | 44.5 / 41.5 / 37.5 / 35 |

Memory bandwidth there is about 135 GB/s. A64FX has about 1 TB/s of HBM2 over 4 CMGs, so 100 tok/s decode is
not bandwidth-bound on paper; synchronization across 48 cores and kernel efficiency will decide it.

Model: `Qwen4-35B-A3B-Q4_0.gguf`, 31,468,080,224 bytes,
SHA256 `9fcb064ba41c487f3496476cd2554fce8aac1f0d1419e7cd97b96213be7ae728` (made from ggml-org's Q8_0 with its
imatrix by `qwen4-q4.ps1`). The 10.7 GB PLE (n-gram) table is read on demand with `--lazy-mode on`; about 20 GB
stays resident, which fits FX700's 32 GB HBM2 with room for KV.

## Commits on this branch that matter for A64FX

All CPU-side, portable C/C++ or NEON unless noted. Every change has an environment switch, so each can be A/B
tested on A64FX without rebuilding.

| Commit | Change | Switch (default) | A64FX notes |
|---|---|---|---|
| `1cfe16f` `153407e` `06ae31e` `c4117c3` `b2accb7` | Sparse-mask decode flash attention: skips masked keys, converts K once per GQA group, prefetches K/V | `GGML_CPU_FA_DECODE` (on), `GGML_CPU_FA_PREFETCH` (on), `GGML_CPU_FA_DECODE_STATIC` | Plain C + compiler vectorization; an SVE version of the inner loops is a candidate |
| `f7f1261` `270f001` | Runs of tiny ops on thread 0 with one barrier per run | `GGML_CPU_SERIAL` (2048 elements) | Worth more at 48 threads (barriers cost more); re-sweep the threshold |
| `f8806fb` `9eb8aaf` `0c1606e` | Decode weight lookahead: idle threads prefetch the next matmul's weights | `GGML_CPU_LOOKAHEAD` (on), `_SKIPMM`, `_MAXMB`, `_KB`, `_DEPTH` | Tuned for Oryon L2/SLC; A64FX has 8 MB L2 per CMG and HBM: measure on/off first |
| `a1a4487` | Single-pass decode GATED_DELTA_NET fused with the state copy | `GGML_CPU_GDN_FAST`, `GGML_CPU_GDN_FUSE` (on) | Portable |
| `7a23241` | Two-level flag barrier; NEON bf16 dot (shift-based, no BF16 extension needed); PLE warm-up | `GGML_CPU_BARRIER=1` (off), `GGML_CPU_BARRIER_GROUP` (6) | Try the barrier with group 12 (one CMG per group); it was neutral on 12 Oryon cores |
| `3b6c2cc` | Low-power barrier wait (LDAXR + WFE) | `GGML_CPU_WFE=1` (off) | aarch64 clang only |
| `d7b761a` `810b961` | 2-4-token decode paths; draft/MTP contexts share the pinned threadpool | `GGML_CPU_FA_DECODE_MULTI` (on), `LLAMA_SPEC_OWN_THREADPOOL` | Only matters with speculative decoding |
| `235db76` `123f9fa` | hc pre-block fusion | `GGML_CPU_HC_FUSE` (off) | Leave off: PPL mismatch on ARM, unexplained |
| `ad4006b` `1a72357` `93934cb` `c758bba` | Profiling: `GGML_OP_PROF`, `GGML_OP_PROF_NAMES`, `GGML_CPU_TRACE`, `GGML_CPU_FTZ` | off | Use these first on A64FX to see where time goes |

The OpenCL commits (GPU kernels, single-copy hybrid) do nothing on A64FX. Build with `-DGGML_OPENCL=OFF`.

## Porting checklist

1. **Use ggml's own threadpool, not OpenMP.** The barrier, serial-run and lookahead code is compiled only when
   `GGML_USE_OPENMP` is undefined. Configure with `-DGGML_OPENMP=OFF`.
2. **Compiler.** Barrier and lookahead code needs GCC or Clang (`__atomic`, `__thread`); the WFE wait needs
   Clang. Fujitsu `fcc` in clang mode should work but is untested.
3. **CPU features decide the q4_0 weight layout** (`ggml_repack_get_optimal_repack_type`, repack.cpp). A64FX has
   SVE-512 but no i8mm. Check `grep -o 'asimddp' /proc/cpuinfo` on an FX700 node:
   - with NEON dot product: q4_0 is repacked to `q4_0_4x4` (NEON SDOT kernels, 128-bit);
   - without it: q4_0 falls to the `q4_0_4x8` no-dotprod path, which is slow.
   Either way the matmuls use 128-bit NEON, not SVE. SVE-512 GEMV (decode) and GEMM (prefill) kernels on a
   repack layout of our own are the main kernel work; SVE `SDOT` is in the SVE base set.
   The `q4_0_8x8` SVE path requires i8mm and a 256-bit vector length, so A64FX does not take it.
4. **Pinning.** `-C/--cpu-mask`, `--cpu-strict` and the batch variants work on Linux through
   `pthread_setaffinity_np`. A64FX has 4 CMGs of 12 cores, each with its own HBM2 stack and L2. Measure 12
   threads on one CMG, 24 on two and 48 on four, all pinned, with `numactl --membind` matching the CMGs used.
   Weights placement across CMGs (first touch) will matter at 48 threads.
5. **Cache line size.** A64FX lines are 256 bytes; the barrier flags (`struct ggml_bar_flag`, ggml-cpu.c) are
   padded to 128 bytes for Oryon. Pad to 256 before measuring the two-level barrier, and check other per-thread
   structures for false sharing.
6. **Windows-only bits:** none in the CPU commits. Lazy mmap (`--lazy-mode on`) has a POSIX implementation.
7. **Memory.** `--lazy-mode on` keeps the PLE table on SSD (FX1000: 16 nodes share one SSD). Check the FX700's
   local storage and file system before relying on it; on a network file system, `--lazy-mode off` may be
   better if RAM allows.

## First measurements (in this order)

1. Build (`-DGGML_OPENMP=OFF -DGGML_NATIVE=ON`, Release) and check correctness: wiki.test PPL, 16 x 512 tokens,
   against the OpenMP build on the same node. They should agree to about 0.1%.
2. Baseline decode and prefill with `llama-bench -p 512 -n 64 -r 3 -fa 1 -lzm on`: 12/24/48 threads pinned,
   with all switches at defaults, then with `GGML_CPU_LOOKAHEAD=0`, `GGML_CPU_SERIAL=0`, `GGML_CPU_FA_DECODE=0`,
   `GGML_CPU_BARRIER=1 GGML_CPU_BARRIER_GROUP=12`. Same runs for the OpenMP branch.
3. `GGML_OP_PROF=1` at the best thread count: split decode time into matmul, attention, barrier wait and the rest.
4. Then SVE kernels, biggest share first (expect the q4_0 MoE GEMV for decode and the MoE GEMM for prefill).

## Working conventions

- Do not push to ggml-org/llama.cpp and do not open upstream PRs; the user reviews and submits.
  Upstream commits need the `Assisted-by: Claude` trailer (AGENTS.md). Push only to the fork
  `matsutitech3/llama.cpp`.
- FX700 runs through Slurm on R-CCS Cloud. Give each procedure as one copy-pasteable command sequence, state the
  expected runtime of every job, and split runs that can use separate nodes into separate jobs submitted together.
- Every speed claim rests on a same-binary A/B with repeated runs; on Snapdragon, run-to-run noise was 0.1-0.4 t/s.

## References

- Decode optimization paper (Snapdragon): https://claude.ai/artifact/XZPodEFZYG4ZFwzh6wfm2u
- User manual (Snapdragon, GPU-only and hybrid modes): https://claude.ai/artifact/QVCtFRRZmFzyTCY4EbVsXn
