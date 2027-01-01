# Qwen4-35B-A3B on Snapdragon X Elite / X2 Elite: hybrid GPU prefill + CPU decode

This directory documents and ships a working setup for running a 35B-parameter mixture-of-experts model (Qwen4-35B-A3B, 4-bit `iq4nl-d4`, 33.7 GB) at interactive speed on a Snapdragon laptop with no discrete GPU:

* the **Adreno GPU** reads the prompt (prefill, about 260-320 tok/s) through the OpenCL backend, using the same single copy of the weights that the CPU uses;
* the **prime CPU cores** write the answer (decode, about 40 tok/s averaged over real answers, 42-47 in short benchmarks, 32 at 64K context);
* other files and models with one command: 3-bit and 2-bit Qwen4 for 32 and 24 GB, the 2-bit file from the SSD for 16 GB (experimental), a more exact 4-bit file, and **Agnes 3.1 Flash**, whose looped layers are kept in memory once;
* optional **MTP drafts** (`oryon-serve.ps1 -Code`) lift file edits and JSON to 53-58 tok/s; prose gets about 10% slower;
* settings chosen from your RAM (48 GB: 64K context and 4 parallel slots; 32 GB: 32K and one chat; up to 256K on request), a prompt cache, and a launcher that restarts the server if it aborts or hangs.

It is a fork of llama.cpp (branch `oryon-v1`). It is **not** part of upstream llama.cpp and nothing here is submitted upstream.

**Tested on exactly one machine**: Snapdragon X2 Elite Extreme (Windows reports the part as X2E-94-100), 48 GB, Windows 11 ARM64. Other Snapdragon chips are rated *expected* or *untested* in [CONFIGS.md](CONFIGS.md); please report your numbers.

## Start here

| I want to | Read |
|---|---|
| install and run it | [INSTALL.md](INSTALL.md) (5 commands) |
| know if my chip and RAM work | [CONFIGS.md](CONFIGS.md) |
| understand and edit the core switch | [CORE-SWITCH.md](CORE-SWITCH.md) |
| see the numbers and graphs | [RESULTS.md](RESULTS.md) |
| build the binaries myself | [BUILD.md](BUILD.md) |
| fix a crash, a slow run or a hang | [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| read everything in one document | [the user manual](manual/llama-snapdragon-manual.pdf) (also Word, HTML and LaTeX) |
| read how it was developed, with the negative results | [decode-analysis.pdf](decode-analysis.pdf) (source: `decode-analysis.tex`) |

## What is in `scripts/oryon/`

| file | purpose |
|---|---|
| `oryon-setup.ps1` | detects the chip, rates it, unpacks the build, writes `oryon.json` |
| `oryon-check.ps1` | 4-minute self-test: prefill and decode speed with warnings |
| `oryon-serve.ps1` | starts the server with the production flags and an auto-restart watchdog; `-Code` adds MTP drafts |
| `oryon-make-model.ps1` + `model/iq4nl-d4.txt` | builds the model file from bartowski's Q8_0 and imatrix; `-Drafter` fetches the MTP drafter |
| `oryon-tune-model.ps1` + `model/low-*.txt` | downloads Unsloth's IQ4_NL, IQ3_XXS, Q2_K_XL or IQ2_S build (`-Original`) or Agnes 3.1 Flash (`-Build Agnes`), or converts the shared layers of the low-bit files for faster writing at lower quality |
| `core-switch/` | optional GUI that keeps other programs off the prime cores (+4-5% decode), with an app picker; explained in [CORE-SWITCH.md](CORE-SWITCH.md) |
| `dev/` | maintainer tools: benchmark loop, server benchmark, soak test, prompt-cache test, profiler helper. They carry the authors' paths in places and are documented in their headers. |
| `build/` | cross-build script (zig) |

`tools/swap-tensor` (also built as `llama-swap-tensor`) replaces single tensors in a GGUF file; it was used to test quantization variants without rewriting 34 GB.

## Hard rules of the project

* The production model is **iq4nl-d4**. A Q4_0 model was measured and rejected for quality (KLD 0.208 against 0.125 in our measurement).
* A change enters only if it passes the quality rule (KLD <= base x 1.15 + 5e-4) and gains at least 1.5% end to end. [RESULTS.md](RESULTS.md) lists every rejected change with its numbers.

## License and credit

llama.cpp is MIT licensed; the fork keeps that license. The model weights belong to their authors; this package does not contain model files. The Q8_0 source files and the importance matrix come from bartowski's Hugging Face repository, the MTP drafter from Unsloth's.
The work was done by Satoshi Matsuoka together with Claude (Claude Code).
