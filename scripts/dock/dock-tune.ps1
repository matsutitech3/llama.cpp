<#
  dock-tune.ps1 -- finds the fastest way to run a Qwen4-35B-A3B 4-bit file on a CPU with an 8 GB Radeon behind a slow link.
    powershell -ExecutionPolicy Bypass -File .\dock-tune.ps1                 # all steps, about 20 to 30 minutes, mostly loading
    powershell -ExecutionPolicy Bypass -File .\dock-tune.ps1 -ProbeOnly      # only what one trip over the link costs, 10 seconds
  Writes dock.json (read by dock-serve.ps1) and dock-results.txt. Changes nothing else on the PC.
#>
param(
  [string]$Model = '', [string]$Device = 'Vulkan0', [int]$Ctx = 32768, [string]$GpuLayers = '6,9,11,13,15,17',
  [int]$OldNCpuMoe = 38, [int]$Gen = 96, [int]$Reps = 2, [int]$Ubatch = 4096, [switch]$ProbeOnly, [switch]$SkipOld, [switch]$Force
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'dock-lib.ps1')
$log = Join-Path $PSScriptRoot 'dock-results.txt'
$err = Join-Path $PSScriptRoot 'dock-tune.log'
"dock-tune $(Get-Date -Format 'yyyy-MM-dd HH:mm')" | Set-Content $log -Encoding ASCII
'' | Set-Content $err -Encoding ASCII
$tmp = Join-Path $PSScriptRoot 'dock-tune.tmp'
function Say([string]$s) { Write-Host $s; $s | Add-Content $log -Encoding ASCII }

# ---- 1. what a trip over the link costs ----
$probe = Get-Tool 'llama-link-probe'
$ErrorActionPreference = 'Continue'
$po = @(& $probe --device $Device --layers $OldNCpuMoe 2> $tmp | ForEach-Object { "$_" })
Get-Content $tmp -ErrorAction SilentlyContinue | Add-Content $err -Encoding ASCII
$ErrorActionPreference = 'Stop'
$po | Where-Object { $_ -and $_ -notmatch '^ggml_|^RESULT' } | ForEach-Object { Say $_ }
$r = $po | Where-Object { $_ -match '^RESULT' } | Select-Object -First 1
if (-not $r) { throw "The probe failed for $Device. See $err" }
$rt = [double]([regex]::Match($r, 'rt_idle_us=([\d.]+)').Groups[1].Value); $upg = [double]([regex]::Match($r, 'up_gbs=([\d.]+)').Groups[1].Value)
if ($ProbeOnly) { return }

# ---- checks ----
$other = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.ProcessName -match '^(llama-server|strata)' })
if ($other.Count -and -not $Force) { throw "Stop these first, they hold RAM and the GPU: $(($other | ForEach-Object ProcessName | Sort-Object -Unique) -join ', ')   (-Force to go on anyway)" }
$mf = Find-DockModel $Model
$free = Get-FreeRamGB
Say ''
Say "model    : $mf"
Say "free RAM : $free GB   (about 12 GB is needed with 13 layers on the GPU, 19 GB with none)"
if ($free -ge 0 -and $free -lt 12) { Say 'WARNING  : little free RAM. Close Docker, WSL, browsers; otherwise Windows swaps and the numbers mean nothing.' }
$sets = @(Get-ThreadSets); foreach ($s in $sets) { Say ("threads  : {0,-4} {1,2} threads, mask {2}" -f $s.Name, $s.Threads, $s.Mask) }

$bench = Get-Tool 'llama-bench'
$results = @()
# one llama-bench run = one load of the model; returns tokens per second, or 0 when it does not fit or fails
function Run-Bench([string]$name, [string[]]$a, [hashtable]$vars = @{}) {
  $old = @{}
  foreach ($k in $vars.Keys) { $old[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $vars[$k]) }
  $t0 = Get-Date
  "==== $name : $($a -join ' ')" | Add-Content $err -Encoding ASCII
  $ErrorActionPreference = 'Continue'
  $out = @(& $bench @a -o json 2> $tmp | ForEach-Object { "$_" }) -join "`n"
  $code = $LASTEXITCODE
  Get-Content $tmp -ErrorAction SilentlyContinue | Add-Content $err -Encoding ASCII
  $ErrorActionPreference = 'Stop'
  foreach ($k in $vars.Keys) { [Environment]::SetEnvironmentVariable($k, $old[$k]) }
  $ts = 0.0
  try { $j = $out | ConvertFrom-Json; $j = @($j); if ($j.Count -and $j[0].avg_ts) { $ts = [double]$j[0].avg_ts } } catch { }   # a complete result counts, whatever the exit code
  if ($code -ne 0) { "exit code $code" | Add-Content $err -Encoding ASCII }
  $line = '{0,-52} {1,8} tok/s   ({2:N0} s)' -f $name, $(if ($ts -gt 0) { '{0:N1}' -f $ts } else { 'failed' }), ((Get-Date) - $t0).TotalSeconds
  Say $line
  $script:results += [pscustomobject]@{ name = $name; tps = [math]::Round($ts, 2) }
  return $ts
}
$base  = @('-m', $mf, '--device', $Device, '-lzm', 'on', '-ot', 'per_layer_token_embd=CPU', '-fa', 'on')
$split = $base + @('-lm', 'none', '--no-host', '1')
$gate  = @{ LLAMA_STREAM_MIN_TOKENS = '256' }

# ---- 2. writing speed ----
Say ''; Say '--- writing (decode) ---'
$dec = @('-p', '0', '-n', "$Gen", '-r', "$Reps")
$set = $sets[0]
$ta = Get-ThreadArgs $set
$oldTps = 0
if (-not $SkipOld) { $oldTps = Run-Bench "before: experts of $OldNCpuMoe layers on the CPU" ($base + $dec + @('-ngl', '99', '-ncmoe', "$OldNCpuMoe", '-t', '13')) }
$best = [pscustomobject]@{ ngl = 0; tps = (Run-Bench "CPU only, threads $($set.Name)" ($split + $dec + $ta + @('-ngl', '0')) $gate) }
$fits = @(0)
foreach ($n in (@($GpuLayers -split '[,; ]+' | Where-Object { $_ } | ForEach-Object { [int]$_ }) | Sort-Object)) {
  $v = Run-Bench "$n whole layers on the GPU, threads $($set.Name)" ($split + $dec + $ta + @('-ngl', (Get-Ngl $n))) $gate
  if ($v -le 0) { break }
  $fits += $n
  if ($v -gt $best.tps) { $best = [pscustomobject]@{ ngl = $n; tps = $v } }
}
foreach ($s in ($sets | Select-Object -Skip 1)) {
  $v = Run-Bench "$($best.ngl) whole layers on the GPU, threads $($s.Name)" ($split + $dec + (Get-ThreadArgs $s) + @('-ngl', (Get-Ngl $best.ngl))) $gate
  if ($v -gt $best.tps) { $best.tps = $v; $set = $s }
}
$ta = Get-ThreadArgs $set
$null = Run-Bench "same, without the new packed IQ4_XS kernel" ($split + $dec + $ta + @('-ngl', (Get-Ngl $best.ngl))) @{ LLAMA_STREAM_MIN_TOKENS = '256'; GGML_REPACK_IQ4_XS = '0' }

# ---- 3. reading speed: streaming needs GPU memory for the work buffers, so layers are given up until it fits ----
Say ''; Say '--- reading (prompt) ---'
$n = $best.ngl; $big = 0
function Get-Less([int]$k) { $l = @($fits | Where-Object { $_ -lt $k } | Sort-Object); if ($l.Count) { return $l[-1] } else { return -1 } }
function Read-Args([int]$k) { return $split + $ta + @('-n', '0', '-r', '1', '-ngl', (Get-Ngl $k), '-b', "$Ubatch", '-ub', "$Ubatch") }
while ($true) {
  $big = Run-Bench "$Ubatch tokens at once, $n layers on the GPU, rest streamed" ((Read-Args $n) + @('-p', "$Ubatch")) $gate
  if ($big -gt 0) { break }
  $k = Get-Less $n; if ($k -lt 0) { break }; $n = $k
}
# a Windows driver moves what does not fit into system RAM instead of failing, and everything crawls: see if fewer layers read much faster
$k = Get-Less $n
if ($big -gt 0 -and $k -ge 0) {
  $v = Run-Bench "$Ubatch tokens at once, $k layers on the GPU, rest streamed" ((Read-Args $k) + @('-p', "$Ubatch")) $gate
  if ($v -gt 1.25 * $big) { $big = $v; $n = $k }
}
$min = 1000000; $half = [int]($Ubatch / 2); $ub = 512
if ($big -gt 0) {
  $mid = Run-Bench "$half tokens at once, $n layers on the GPU, rest streamed" ((Read-Args $n) + @('-p', "$half")) $gate
  $ub = $Ubatch
}
$cpu = Run-Bench "$n layers on the GPU, the CPU reads the rest" ($split + $ta + @('-n', '0', '-r', '1', '-p', '1024', '-b', '512', '-ub', '512', '-ngl', (Get-Ngl $n))) @{ LLAMA_STREAM_MIN_TOKENS = '1000000' }
if ($big -gt 0 -and $mid -gt 0 -and $cpu -gt 0) {
  # a streamed batch costs fixed seconds (the upload) plus seconds per token; it pays from the size where the CPU would take as long
  $t1 = $half / $mid; $t2 = $Ubatch / $big
  $per = [math]::Max(0, ($t2 - $t1) / $half); $fix = [math]::Max(0, $t2 - $per * $Ubatch)
  $gain = 1 / $cpu - $per
  if ($gain -gt 0) { $min = [int][math]::Max(256, [math]::Ceiling($fix / $gain / 64) * 64) }
  Say ('streaming: {0:N1} s per batch for the upload + {1:N2} ms per token; the CPU takes {2:N2} ms per token' -f $fix, ($per * 1000), (1000 / $cpu))
}
if ($min -ge $Ubatch) { $min = 1000000; $ub = 512; Say 'streaming does not pay on this PC: the CPU reads prompts' } else { Say "batches of $min tokens or more are streamed, smaller ones stay on the CPU" }

# ---- 4. result ----
$measured = $n
if ($n -gt 1) { $n-- }   # the tests ran with a short context: one layer less leaves about 0.4 GB for the real one
$cfg = [pscustomobject]@{
  model = $mf; device = $Device; gpu_layers = $n; gpu_layers_measured = $measured; threads = $set.Threads; mask = $set.Mask; ctx = $Ctx; ubatch = $ub; stream_min = $min
  decode_tps = [math]::Round($best.tps, 1); before_tps = [math]::Round($oldTps, 1); prompt_tps = [math]::Round($big, 1); round_trip_us = $rt; upload_gbs = $upg; results = $results
}
$cfg | ConvertTo-Json -Depth 5 | Set-Content $script:DockCfg -Encoding ASCII
Say ''
Say ("RESULT: {0} layers on the GPU, {1} threads ({2}), batches of {3}, streamed from {4} tokens" -f $n, $set.Threads, $set.Name, $ub, $min)
Say ("        writing {0:N1} tok/s{1}; reading up to {2:N0} tok/s" -f $best.tps, $(if ($oldTps -gt 0) { ' (before: {0:N1})' -f $oldTps } else { '' }), [math]::Max($big, $cpu))
Say "        (writing was fastest with $($best.ngl) layers; the server gets $n so that large batches and the context fit in the GPU's memory)"
Say "Saved to $($script:DockCfg). Start the server with dock-serve.bat; paste $log to Claude."
