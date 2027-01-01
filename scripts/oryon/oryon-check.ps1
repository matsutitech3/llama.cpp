<#
  oryon-check.ps1 -- self-test: one llama-bench run in hybrid mode (prefill pp2048 on the GPU, decode tg128 on the CPU) and a verdict.
    powershell -ExecutionPolicy Bypass -File .\oryon-check.ps1                       # about 4 minutes (1 min model load + 2 repeats)
    powershell -ExecutionPolicy Bypass -File .\oryon-check.ps1 -Threads 8 -Mask 0xff0   # try another thread count / affinity
  Stop any running llama-server first (two copies do not fit in 48 GB). Run on AC power; close big apps.
  Reference on the tested chip (X2E-94-100 as Windows reports it, 48 GB, high-performance power mode, AC): pp2048 about 305-320 tok/s, tg128 about 42-47 tok/s.
#>
param([int]$Threads = 0, [string]$Mask = '', [int]$Reps = 2, [string]$Model = '')
$ErrorActionPreference = 'Continue'
. (Join-Path $PSScriptRoot 'oryon-lib.ps1')
$cfg = Read-OryonConfig; if (-not $cfg) { throw 'No oryon.json: run oryon-setup.ps1 first.' }
$mf = $(if ($Model) { $Model } else { $cfg.model }); if (-not $mf -or -not (Test-Path $mf)) { throw "Model not found: $mf" }
if (@(Get-Process llama-server -ErrorAction SilentlyContinue).Count -gt 0) { Write-Host 'A llama-server is running: stop it first (oryon-serve.ps1 -Stop).'; exit 3 }
$th = $(if ($Threads -gt 0) { $Threads } else { $cfg.threads }); $pm = $(if ($Mask) { $Mask } else { $cfg.decode_mask })
$env:GGML_OPENCL_HYBRID = '1'
$bargs = @('-m', $mf, '-ngl', '0', '-fa', '1', '-lzm', 'on', '-t', "$th", '--repack', '1', '-b', '2048', '-ub', "$(if ($cfg.ub) { $cfg.ub } else { 1024 })", '-p', '2048', '-n', '128', '-r', "$Reps", '-o', 'jsonl')
if ($cfg.stream) { $env:GGML_STREAM_EXPERTS = '1'; $bargs += '--no-warmup'; Write-Host 'Experts on the SSD: this test uses random tokens, which need far more SSD reads than real text. Real answers are faster.' }
if ($pm) { $bargs += @('-C', $pm, '--cpu-strict', '1') }
Write-Host "llama-bench: -t $th -C $pm, pp2048 + tg128, $Reps repeats ..."
$out = @(& (Join-Path $cfg.bin 'llama-bench.exe') @bargs 2>&1)
$log = ($out | Where-Object { $_ -match 'ggml_opencl|OpenCL|Adreno' } | Select-Object -First 4)
$rows = @(); foreach ($l in $out) { if ("$l" -match '^\{') { try { $rows += ($l | ConvertFrom-Json) } catch { } } }
$pp = ($rows | Where-Object { [int]$_.n_prompt -gt 0 -and [int]$_.n_gen -eq 0 } | Select-Object -First 1).avg_ts
$tg = ($rows | Where-Object { [int]$_.n_gen -gt 0 -and [int]$_.n_prompt -eq 0 } | Select-Object -First 1).avg_ts
Write-Host ''; $log | ForEach-Object { Write-Host "  $_" }
if ($null -eq $pp -or $null -eq $tg) { Write-Host 'No result. Last lines of output:'; $out | Select-Object -Last 8 | ForEach-Object { Write-Host "  $_" }; exit 1 }
Write-Host ('RESULT pp2048 = {0:N1} tok/s   tg128 = {1:N1} tok/s   (tier {2}, {3})' -f $pp, $tg, $cfg.tier, $cfg.part)
if (-not ($log -match 'Adreno|OpenCL')) { Write-Warning 'No OpenCL/Adreno device line in the output: prefill probably ran on the CPU only. Check the GPU driver.' }
if ($pp -lt 150 -and -not $cfg.stream) { Write-Warning 'Prefill is far below the tested 305-320 tok/s: the GPU path is probably not active (driver, GGML_OPENCL_HYBRID) or the laptop is on battery / Best power efficiency.' }
if ($tg -lt 30 -and -not $cfg.stream) { Write-Warning 'Decode is far below the tested 42-47 tok/s: check AC power, power mode (Settings > System > Power > Best performance), free RAM, and the thread/mask settings.' }
