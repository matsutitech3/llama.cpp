# Install: Qwen4-35B-A3B on a Snapdragon laptop (hybrid GPU prefill + CPU decode)

Everything runs from PowerShell on the laptop. No admin rights are needed, except for the optional core switch (see below).
Before you start, read [CONFIGS.md](CONFIGS.md) and find your chip: only the Snapdragon X2 Elite Extreme with 48 GB has been measured.

## 0. Requirements

* Windows 11 ARM64 on a Snapdragon X or X2 laptop with 48 GB RAM (full settings) or 32 GB (compact settings, chosen automatically). 24 and 16 GB use the 2-bit file, 16 GB from the SSD (experimental).
* The Qualcomm Adreno GPU driver installed (it provides `OpenCL.dll` in `C:\Windows\System32`).
* AC power. In Settings > System > Power set the mode to **Best performance**.
* About 40 GB free disk for the model, or about 100 GB if you build the model yourself (the Q8_0 source is 60 GB).
* PowerShell 5.1 (built in) or PowerShell 7.

## 1. Get the files

Download `oryon-kit-<commit>.zip` from https://github.com/matsutitech3/llama.cpp/releases and unpack it, for example to `C:\oryon-kit`. It holds the programs, the scripts, the core switch and the manual. Open PowerShell in that folder.
To build the programs yourself instead, see [BUILD.md](BUILD.md).

## 2. Look at your machine (changes nothing, 1 second)

```powershell
powershell -ExecutionPolicy Bypass -File .\oryon-setup.ps1 -ReportOnly
```

It prints the CPU, GPU, RAM, which logical processors are prime cores, and one of: TESTED, EXPECTED, UNTESTED, NOT-RECOMMENDED.
It also prints the context, number of chats and batch size it chose for your RAM. The rating is information only: nothing is refused. See [CONFIGS.md](CONFIGS.md).

## 3. Install the build and write the config

```powershell
powershell -ExecutionPolicy Bypass -File .\oryon-setup.ps1
```

The build zip next to the script is found by itself (`-BuildZip <path>` names another one).
This extracts the binaries into `%USERPROFILE%\oryon\bin` (set `ORYON_HOME` to use another folder) and writes `oryon.json`.
It also copies the core switch into `%USERPROFILE%\oryon\core-switch` (step 7); a saved app list is kept.
Nothing is downloaded and nothing outside that folder is changed, unless you ask for a desktop icon with `-SwitchShortcut` or `-AdminShortcut`.

## 4. The model

Either copy a finished `Qwen4-35B-A3B-iq4nl-d4.gguf` (33.7 GB) and tell the setup script:

```powershell
powershell -ExecutionPolicy Bypass -File .\oryon-setup.ps1 -Model D:\models\Qwen4-35B-A3B-iq4nl-d4.gguf
```

or make it from bartowski's Q8_0 (needs huggingface.co and about 100 GB free; about 10-55 minutes of download plus about 15 minutes of quantizing):

```powershell
powershell -ExecutionPolicy Bypass -File .\oryon-make-model.ps1 -DeleteSource
```

Add `-Drafter` to also fetch the 1.6 GB MTP drafter from Unsloth, needed only for `oryon-serve.ps1 -Code`. It can be run later.

For 32, 24 or 16 GB, for a more exact 4-bit file, or for Agnes 3.1 Flash use `oryon-tune-model.ps1` instead: [which model for which RAM](CONFIGS.md#which-model-for-which-ram).

**Do not substitute a Q4_0 file.** The quality is much worse (KLD 0.208 against 0.125 in our measurement). The recipe keeps some expert layers at q6_K on purpose; every cheaper variant we tried failed the quality rule ([RESULTS.md](RESULTS.md#quality-rule)).

## 5. Self-test (about 4 minutes)

```powershell
powershell -ExecutionPolicy Bypass -File .\oryon-check.ps1
```

On the tested chip it prints `pp2048` about 305-320 tok/s and `tg128` about 42-47 tok/s. It warns when a number is far lower
(typical causes: battery power, a power mode other than Best performance, no OpenCL driver, too little free RAM).

## 6. Run the server

```powershell
powershell -ExecutionPolicy Bypass -File .\oryon-serve.ps1
```

An OpenAI-compatible server and web UI start on `http://127.0.0.1:8082` (on 48 GB: 4 parallel slots, 64K context, 1 GiB prompt cache; on 32 GB: one chat, 32K context).
The window must stay open; Ctrl+C ends it. The script restarts the server if it aborts or stops answering (see TROUBLESHOOTING).
Stop a background copy with `oryon-serve.ps1 -Stop`. `-Port`, `-Ctx`, `-Slots`, `-CacheRamMiB`, `-NoThink` and `-Effort low|medium|high` change the defaults. The default is `-Effort low`; `-NoThink` answers sooner but made more mistakes in our test ([numbers](RESULTS.md#thinking-low-against-off)).

For coding, start it with drafts instead (needs the drafter from step 4, and about 1.3 GB more memory; Agnes has its own):

```powershell
powershell -ExecutionPolicy Bypass -File .\oryon-serve.ps1 -Code
```

File edits and JSON run at 53-58 tok/s instead of about 40; prose is about 10% slower.

## 7. Optional: the core switch (+4-5% decode)

```powershell
& "$env:USERPROFILE\oryon\core-switch\llama-core-switch.cmd"
# or put an icon on the desktop once (-AdminShortcut: starts as administrator)
powershell -ExecutionPolicy Bypass -File .\oryon-setup.ps1 -SwitchShortcut
```

A small window with one ON/OFF button. ON pins Word, Excel, Teams, browsers, Slack, Zoom, Spotify, Dropbox and others to the non-prime cores so the prime cores are left to the decode engine; OFF (or closing it) restores everything.
The **Apps...** button opens a picker: choose from the programs that are running now, or type a name, and save; the list is a text file you can also edit by hand. Started with **Run as administrator** it can also pin system services. It never touches `llama-*.exe`. Full explanation: [CORE-SWITCH.md](CORE-SWITCH.md).
Not useful on first-generation chips (no performance cores).

## Uninstall

Delete `%USERPROFILE%\oryon`. The scripts write nowhere else (the core switch log is next to its script).
