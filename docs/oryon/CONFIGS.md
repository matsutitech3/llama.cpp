# Snapdragon configurations: what to expect and how to set each one up

The code was developed and measured on **one** machine: Snapdragon X2 Elite Extreme (Windows reports the part as **X2E-94-100**), 48 GB, Windows 11 ARM64.
Everything else below is derived from Qualcomm's published specifications and is marked **expected** or **untested**.
`oryon-setup.ps1 -ReportOnly` detects your chip and prints the tier below.

## Why the chip matters

The model (Qwen4-35B-A3B, iq4nl-d4) is 33.7 GB. The hybrid mode uses two engines on the same memory:

* **Prefill** (reading the prompt) runs on the **Adreno GPU** through OpenCL, reading the weights that the CPU already repacked, in place (`GGML_OPENCL_HYBRID=1`). One copy of the weights, no copy in GPU memory.
* **Decode** (writing the answer) runs on the **prime CPU cores**, pinned to them with an affinity mask, because decode is limited by memory bandwidth and by scheduling noise.

So four things matter: how many prime cores, how fast the memory is, which Adreno GPU, and how much RAM.

## Qualcomm's published specifications

Sources: Qualcomm product pages and launch coverage (Tom's Hardware, Notebookcheck, heise, PCWorld), December 2026.

| Chip | Part numbers | CPU cores | GPU | Memory bandwidth | Tier here |
|---|---|---|---|---|---|
| X2 Elite Extreme | X2E-94-100 | 18 (12 prime + 6 performance) | Adreno X2-90, up to 1.85 GHz | up to 228 GB/s (192-bit LPDDR5X-9523; laptops up to 48 GB) | **tested** (as reported by Windows on the authors' laptop) |
| X2 Elite Extreme | X2E-96-100 | 18 | X2-90 | 228 GB/s | expected |
| X2 Elite | X2E-90-100, X2E-88-100 | 18 (12 + 6) | X2-90, 1.70 GHz | 152 GB/s (128-bit) | expected, lower decode |
| X2 Elite | X2E-84-100, X2E-80-100, X2E-78-100 | 12 (6 prime + 6 performance) | Adreno X2-85 | 152 GB/s | untested |
| X2 Plus | X2P-64-100 | 10 (6 prime + 4 performance) | Adreno X2-45, 1.7 GHz | 152 GB/s | untested, small GPU |
| X2 Plus | X2P-42-100 | 6 prime | X2-45, 0.91 GHz | 152 GB/s | not recommended |
| X Elite (first generation) | X1E-00-1DE, X1E-84-100, X1E-80-100, X1E-78-100 | 12 identical cores | Adreno X1-85 | 135 GB/s (up to 64 GB) | untested |
| X Plus | X1P-66-100, X1P-64-100 | 10 identical | X1-85 | 135 GB/s | untested |
| X Plus / X | X1P-46-100, X1P-42-100, X1-26-100 | 8 identical | X1-45 (or X1-85 at 0.63 GHz) | 135 GB/s | not recommended |

Tier meaning: **tested** = measured by the authors. **expected** = same silicon generation and core layout, no measurement. **untested** = different core layout or GPU: the scripts run, the numbers are unknown. **not recommended** = a chip far below the tested one. No tier stops the installation; RAM is handled separately (next section).

## RAM: 48, 32, 24 and 16 GB

The setup reads the RAM size and picks the settings. It never refuses a machine. The model keeps about 20.5 GB in memory (the 11.5 GB lookup table stays on the SSD); each token of context adds about 25.6 KB.

| Installed RAM | Context | Chats at once | Batch | Prompt cache | What to expect |
|---|---|---|---|---|---|
| 64 GB | 262144 | 4 | 1024 | 4096 MiB | not measured |
| 48 GB | 65536 | 4 | 1024 | 1024 MiB | full speed (measured) |
| 32 GB | 32768 | 1 | 512 | 256 MiB | fits when about 24 GB is free at start |
| 16-24 GB | 8192 | 1 | 512 | none | starts, but Windows swaps and answers are slow; use the IQ2_S file (next section) |

The 32 GB row was measured on the 48 GB laptop with the extra memory taken away, not on a real 32 GB machine; numbers are in [RESULTS.md](RESULTS.md). `-Ctx`, `-Slots`, `-Ub` and `-CacheRamMiB` override each value.

## Which model for which RAM

| RAM | Take | Why |
|---|---|---|
| 48 GB | iq4nl-d4 (`oryon-make-model.ps1`) | writes fastest; solved as many test tasks as the more exact files |
| 48 GB, closest to the full model | `-Build IQ4_NL -Original` | same next word as the reference on 92-96% of our texts instead of 88-93%; writes more slowly |
| 48 GB, another model | `-Build Agnes` | Agnes 3.1 Flash: best code score in our test, weaker on Japanese questions, slower |
| 32 GB | `-Build IQ3_XXS -Original` | 64K of context |
| 24 GB | `-Build IQ2_S -Original` | 32K of context |
| 16 GB | `-Build IQ2_S -Original` | experimental: most of it stays on the SSD, see below |

All are fetched by `oryon-tune-model.ps1`. Scores and speeds: [RESULTS.md](RESULTS.md#which-file-is-best-1-january-2027).

### 16 GB: the experts stay on the SSD (experimental)

The IQ2_S file needs about 13 GiB and a 16 GB machine has 10-11 GiB free. The setup therefore turns on streaming below 22 GB of RAM with this file (`-Stream on|off` overrides it):

* **Reading:** the GPU works through the prompt layer by layer, and the SSD loads the next layers meanwhile. A batch of 2048 tokens takes the GPU longer than the SSD needs for all layers, so long prompts read as fast as from RAM.
* **Writing:** the most used experts stay in RAM; the missing ones, about 6% in our task run, are read from the SSD.

| IQ2_S on the 48 GB laptop | all in RAM | about 10 GiB free, from the SSD |
|---|---|---|
| 19K-token prompt | 273 tok/s | 272 tok/s |
| 5K-token prompt | 215 tok/s | 219 tok/s |
| 1K-token prompt | 225-292 tok/s | 132-135 tok/s |
| writing code answers | 34 tok/s | 21 tok/s |
| tasks solved, of 624 | 549 | 549 |

* **No real 16 GB machine was tested.** Their chips are slower, and Windows may let the GPU use less memory; with the cache cut to 2.9 GiB writing was 18-24 tok/s in short tests.
* Settings: 32K of context, one chat, no drafts (they need the memory more than they help: 12-17 tok/s).
* The first start writes `<model>.experts` (11.5 GB) next to the model. Have 40 GB free with the download.
* Short prompts read at 20-60 tok/s: a short question waits 2-5 seconds.
* Free RAM decides the writing speed. `GGML_STREAM_CACHE_MIB` sets the cache size by hand.

### Agnes 3.1 Flash

Agnes AI's model (Singapore, Apache 2.0) has the same architecture as Qwen4, with 48 layers. Layers 16-27 are one 4-layer block applied three times. The file stores that block three times; this version notices it and keeps one copy in memory (3.7 GiB less). `LLAMA_SHARE_LAYERS=0` loads every copy.

```powershell
powershell -ExecutionPolicy Bypass -File .\oryon-setup.ps1
powershell -ExecutionPolicy Bypass -File .\oryon-tune-model.ps1 -Build Agnes            # 35.8 GB, quantized by Preyazz; the checksum is verified
powershell -ExecutionPolicy Bypass -File .\oryon-setup.ps1 -Model <the file it names>
powershell -ExecutionPolicy Bypass -File .\oryon-serve.ps1 -Code                        # drafts are built in; leave out -Code to turn them off
```

It ran with 64K of context and 4 chats on the 48 GB laptop (22.3 GiB for the server, 23.6 with `-Code`). It was not tried on 32 GB. Images are not set up.

## Laptops on sale: what to expect

Only the first row was measured. All other rows are projections and should be read as rough ranges. Speeds are for the hybrid mode (GPU reads, CPU writes) at empty context without drafts, in t/s.

| Chip | RAM | Examples | Best model | Read | Write |
| --- | --- | --- | --- | --- | --- |
| X2E-94 Extreme | 48 GB | ASUS Zenbook A16 | iq4nl-d4 | 343 (measured) | 43 (measured) |
| X2E-90 | 64 GB | HP EliteBook X G2q | iq4nl-d4 | about 275 | 31–38 |
| X2E-78 | 64 GB | Surface Laptop, Surface Pro | iq4nl-d4 | 160–185 | 22–27 |
| X2E-90, X2E-88 | 32 GB | HP EliteBook X G2q, Yoga Slim 7x, ProArt PZ14 | IQ3_XXS | about 245 | 23–29 |
| X2E-84, X2E-80 | 32 GB | HP EliteBook X G2q, Yoga Slim 7x, ThinkPad T14s | IQ3_XXS | 180–210 | 18–22 |
| X2E-78 | 32 GB | Surface Laptop, Surface Pro | IQ3_XXS | 145–165 | 17–21 |
| X2P-64 | 32 GB | Surface Laptop | IQ3_XXS | 135–150 | 18–21 |
| X2P-42 | 32 GB | HP EliteBook X G2q | IQ3_XXS | 70–80 | 13–17 |
| X2E-84 | 24 GB | HP OmniBook X 16 | IQ2_S | 90–105 | 17–21 |
| X2P-42 | 24 GB | HP EliteBook X G2q | IQ2_S | 35–40 | 12–16 |

- **48 GB** was found only in the Zenbook A16, the only laptop with the Extreme chip and its 228 GB/s memory.
- **64 GB** adds capacity, not speed: longer contexts, more chats and room for Agnes 3.1 Flash, which should write at 22–27 t/s on the X2E-90 and 16–19 on the X2E-78.
- **32 GB:** the X2E-88 and X2E-90 have 12 prime cores, the other chips 6. The iq4nl-d4 file also fits with one 32K chat and should write at about 28–36 t/s on those two, but memory is tight.
- **16 GB**, a common size, runs IQ2_S from the SSD ([experimental](#16-gb-the-experts-stay-on-the-ssd-experimental)). We have no projection for these machines: the SSD matters as much as the chip.

Each row takes the chip’s range from the [user manual](manual/llama-snapdragon-manual.pdf) (chapter "Choosing a mode by Snapdragon X2 model"). The IQ3_XXS and IQ2_S rows multiply it by the speed of that file relative to iq4nl-d4 (reading 1.14 and 1.13, writing 0.81 and 0.84). They also include the slowdown measured here with memory held back: about 0.8 (reading) and 0.94 (writing) for 32 GB, 0.4 and 0.87 for 24 GB. Thin laptops and tablets may slow down further under long loads.

The list was compiled on 1 January 2027 and is not complete. Sources: [Qualcomm](https://www.qualcomm.com/laptops/products/snapdragon-x2-elite), [Notebookcheck on the EliteBook X](https://www.notebookcheck.net/HP-releases-new-14-inch-laptop-globally-with-64-GB-RAM-and-700-nit-OLED-display.1306180.0.html), [Microsoft Store](https://www.microsoft.com/en-us/store/configure/surface-laptop-13-8-inch-8th-edition/8mzbmmcjzpmf), [SurfaceTip](https://surfacetip.com/surface-pro-12/), [The Desk Brief](https://thedeskbrief.com/best-snapdragon-x2-elite-laptops-2026/). If you own one of these machines, please report your `oryon-check.ps1` numbers.

## Smaller files for 32 and 24 GB

Unsloth's 2-bit and 3-bit builds of the same model keep 14 to 17 GB in memory instead of 20.5. They read prompts faster than our 4-bit file and, in our small test, stayed closer to the full model ([numbers](RESULTS.md#low-bit-files-q2_k_xl-iq3_xxs-iq2_s)). `oryon-tune-model.ps1 -Original` downloads one:

```powershell
powershell -ExecutionPolicy Bypass -File .\oryon-setup.ps1
powershell -ExecutionPolicy Bypass -File .\oryon-tune-model.ps1 -Build IQ3_XXS -Original   # 32 GB. For 24 GB: -Build IQ2_S. 26-29 GB download
powershell -ExecutionPolicy Bypass -File .\oryon-setup.ps1 -Model <the file it names>   # picks the context for this file and your RAM
powershell -ExecutionPolicy Bypass -File .\oryon-serve.ps1
```

Without `-Original` the script converts the shared layers of IQ3_XXS or Q2_K_XL to q4_K: writing gets about 12% faster and the quality advantage is mostly lost.

**24 GB:** take IQ2_S. With 17 GiB free it ran one chat with an 11K-token prompt (137-155 read / 32 write tok/s), two such chats at once in 122-149 s (2.5-3.9 GiB still free), and two 22K-token chats in 220-247 s (2.0-2.7 GiB free). With the GPU limited to 9 GiB of weights a 22K-token prompt still read at 105-116 and wrote at 23-26 tok/s. On 624 test tasks it did as well as the 4-bit file ([numbers](RESULTS.md#low-bit-files-q2_k_xl-iq3_xxs-iq2_s)). Q2_K_XL runs too, but came down to 1-2 GiB free.

| Total context (shared by all chats) | 32 GB, Q2_K_XL (16.2 GB) | 32 GB, IQ3_XXS (17.3 GB) | 24 GB, IQ2_S (14.0 GB) | 24 GB, Q2_K_XL |
|---|---|---|---|---|
| 16K: 1 chat | fits | fits | **fits** | **tight** |
| 32K: 1 x 32K or 2 x 16K | **fits** | **fits** | **fits** | **tight** |
| 64K: 1 x 64K, 2 x 32K or 4 x 16K | **fits** | **fits** | **tight** | **very tight** |
| 128K: 2 x 64K or 4 x 32K | **fits** | **no** | no | no |
| 256K | tight | no | no | no |

Bold = run on the 48 GB laptop with memory held back (about 24.5 GiB free for "32 GB", 17 GiB for "24 GB"); the rest is computed from 1.8 GiB per 64K of context. No real 32 or 24 GB machine was tested. The IQ2_S and IQ3_XXS tests used the real files (IQ3_XXS did not start with 128K in three tries, although a look-alike file had); the 32 GB tests of Q2_K_XL used a file built here with the same tensor types, and its 64K test on 24 GB the converted file. With 16 GB none of them fits.

**Free memory decides the speed, not only whether it starts.** On the 48 GB laptop the 4-bit file read at about 300-350 tok/s in five of six runs with 30-35 GiB free at start (223 in the sixth), at 196-225 with 28 GiB free and at 154 with 24 GiB free (one run); writing was 39-44, 31-40 and 31 tok/s. Eight of twelve starts with 24-28 GiB free failed. Close large programs, WSL included, before you start the server or measure.

## What the scripts decide for you

`oryon-setup.ps1` reads Windows' own CPU-set table, takes the cores of the highest efficiency class as the prime cores, and writes into `oryon.json`:

* `threads` = number of prime cores; `decode_mask` = affinity mask of the prime cores; `other_mask` = everything else (used by the core switch).
* On a chip where Windows reports a single class (all first-generation parts), there is no prime/performance split: `threads` = logical cores - 2 and no affinity mask is applied to decode (the other cores stay for Windows).
* `ctx`, `slots`, `ub`, `cache_ram_mib` and `need_free_gb` from the RAM size (table above). llama.cpp's default 8192 MiB prompt cache pushed the 48 GB test machine into memory exhaustion, see TROUBLESHOOTING.

You can override every value: `oryon-setup.ps1 -Threads N -Mask 0x... -Ctx N -Slots N -Ub N -CacheRamMiB N`.

## Per-configuration instructions

### X2 Elite Extreme X2E-94-100, 48 GB (tested)

Reported layout on the tested laptop: performance cores = logical processors 0-5 (mask `0x3f`), prime cores = 6-17 (mask `0x3ffc0`), 12 decode threads. Run `oryon-setup.ps1`, `oryon-check.ps1`, `oryon-serve.ps1`. Windows power mode: **Best performance** and AC power. Measured numbers: [RESULTS.md](RESULTS.md).
Optional: the core switch (`scripts/oryon/core-switch`) pins Office, browsers and the Windows services to the six performance cores while the server decodes (+4-5% decode, +9-12% server prefill in our runs; run it as administrator to include services).

### X2 Elite Extreme X2E-96-100 and X2 Elite 18-core X2E-90-100 / X2E-88-100 (expected)

Same 12 + 6 layout and the same GPU (X2-90). The X2E-88/90 have a 128-bit memory bus (152 GB/s instead of 228). Decode of this model is largely memory-bound (in Part I of the development paper, GPU decode kernels of the Q4_0 model reached 102-124 GB/s against a measured 135-146 GB/s streaming ceiling; we have not measured the CPU decode path's bandwidth), so **expect lower decode than the tested chip, roughly in proportion to the bandwidth; prefill should be close**. Neither is measured. Same steps as above. RAM: 48 GB minimum, 64 GB is comfortable.

### X2 Elite 12-core, X2E-84-100 / X2E-80-100 / X2E-78-100 (untested)

6 prime + 6 performance cores, Adreno X2-85, 152 GB/s. The setup script picks 6 decode threads on the prime cores. Whether adding the performance cores helps is unknown: after setup, compare `oryon-check.ps1` with `-Threads 6` (default), `-Threads 12 -Mask <all cores>` and `-Threads 8`. Keep the best. Prefill speed depends on the X2-85 GPU, which has fewer resources than the X2-90 (check the real figure with `oryon-check.ps1`). Report your numbers (see "Reporting results" below).

### X2 Plus, X2P-64-100 / X2P-42-100 (untested)

X2-45 GPU and 6 prime cores (+4 performance on the 64). The setup works as for the 12-core Elite; the small GPU makes prefill the likely weak point. With 32 GB the compact settings above apply. With 16 GB use a smaller model.

### First-generation Snapdragon X Elite / X Plus (X1E-*, X1P-*; untested)

12 (or 10) identical Oryon cores, Adreno X1-85, 135 GB/s, up to 64 GB. Windows reports one efficiency class, so there is no prime/performance split: the scripts use cores - 2 decode threads, no affinity mask, and the core switch has nothing to pin to (skip it). The GPU path needs the Adreno OpenCL driver (the X1 generation works with upstream llama.cpp's OpenCL backend). Two things are unverified here: whether the CPU repack paths the hybrid mode relies on (i8mm for q8_0/q4_K/q5_K/q6_K, dotprod for iq4_nl) are available on your cores (the `llama-bench` system-info line shows `MATMUL_INT8 = 1` and `DOTPROD = 1` when they are), and the prefill speed of the X1-85. Run `oryon-check.ps1` and read the warnings. 32 GB machines get the compact settings above.

### X1P-46/42, X1-26 (8 cores, X1-45; not recommended)

The GPU is much smaller than the one the prefill path was tuned for, so expect slow prompt reading. The setup still installs.

## Checklist for any chip

1. Windows 11 ARM64, the current Qualcomm Adreno GPU driver (it provides `OpenCL.dll`), AC power, power mode **Best performance**.
2. RAM: 48 GB for full settings, 32 GB for compact ones; close other large programs. Check with `oryon-setup.ps1 -ReportOnly`.
3. `oryon-check.ps1` should print `pp2048` in the 300s and `tg128` in the 40s on the tested chip; the script warns when it sees something far below that.
4. Do not run two copies of the model at once (two servers, or a server and a benchmark): they do not fit.

## Reporting results

Open an issue with: the `oryon-setup.ps1 -ReportOnly` output, the `RESULT` line of `oryon-check.ps1`, Windows build, GPU driver version and the power mode. Numbers from chips other than the tested one are the most valuable thing you can contribute.
