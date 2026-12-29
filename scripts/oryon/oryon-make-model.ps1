<#
  oryon-make-model.ps1 -- make Qwen4-35B-A3B-iq4nl-d4.gguf (33.7 GB) from bartowski's Q8_0 and imatrix. This is the quality-checked recipe:
  routed experts and non-expert weights IQ4_NL, per-tensor map in model\iq4nl-d4.txt (some expert layers stay q6_K, output.weight q6_K,
  token embedding q8_0). Do NOT replace it by Q4_0: its KLD is much worse (0.208 vs 0.125 in our measurement, see docs/oryon/RESULTS.md).
    powershell -ExecutionPolicy Bypass -File .\oryon-make-model.ps1 [-DeleteSource] [-Drafter]
  -Drafter also downloads Unsloth's MTP drafter (1.6 GB) for oryon-serve.ps1 -Code.
  Needs about 100 GB free during the run and a network that can reach huggingface.co. Resumable. Runtime: download-bound
  (about 10 min at 120 MB/s, 55 min at 20 MB/s) plus about 15 min to quantize on the tested laptop.
  Uses <Home>\bin\llama-quantize.exe from the release zip.
#>
param([switch]$DeleteSource, [switch]$Drafter, [string]$WorkDir = '')
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'oryon-lib.ps1')
$h = Get-OryonHome; $cfg = Read-OryonConfig
$bin = $(if ($cfg) { $cfg.bin } else { Join-Path $h 'bin' })
$B = $(if ($WorkDir) { $WorkDir } else { Join-Path $h 'models\bartowski' }); $Dst = Join-Path $h 'models'
$Map = Join-Path $PSScriptRoot 'model\iq4nl-d4.txt'
$Out = Join-Path $Dst 'Qwen4-35B-A3B-iq4nl-d4.gguf'
New-Item -ItemType Directory -Force $B, $Dst | Out-Null
if ($Drafter) {
  $d = Join-Path $Dst 'mtp-Qwen4-35B-A3B-Q4_K.gguf'; $size = 1578429920
  for ($try = 1; $try -le 5 -and (Get-Item $d -ErrorAction SilentlyContinue).Length -ne $size; $try++) {
    curl.exe -L --fail --retry 5 --retry-delay 10 -C - -o $d 'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf'
  }
  if ((Get-Item $d -ErrorAction SilentlyContinue).Length -ne $size) { throw "download incomplete: $d (rerun to resume)" }
  if ($cfg) { $cfg | Add-Member drafter $d -Force; Save-OryonConfig $cfg }; Write-Host "drafter ready: $d"
}
if (Test-Path $Out) { Write-Host "have $Out"; return }
if (-not (Test-Path $Map)) { throw "missing $Map" }
if (-not (Test-Path (Join-Path $bin 'llama-quantize.exe'))) { throw "missing $bin\llama-quantize.exe (it is in the release zip)" }
$free = (Get-PSDrive -Name ($Dst.Substring(0, 1))).Free / 1GB
if ($free -lt 100) { Write-Warning ('Only {0:N0} GB free on the target drive; the run needs about 100 GB.' -f $free) }
$base = 'https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/main/'
$files = @(
  @{ p = 'Qwen4-35B-A3B-Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf'; size = 39776206560 }
  @{ p = 'Qwen4-35B-A3B-Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf'; size = 20220957440 }
  @{ p = 'Qwen4-35B-A3B-imatrix.gguf'; size = 389436512 }
)
foreach ($f in $files) {
  $d = Join-Path $B (Split-Path $f.p -Leaf)
  if ((Test-Path $d) -and (Get-Item $d).Length -eq $f.size) { Write-Host "have $($f.p)"; continue }
  Write-Host "$((Get-Date).ToString('HH:mm:ss')) downloading $($f.p) ($([math]::Round($f.size / 1GB, 1)) GB) ..."
  for ($try = 1; $try -le 5; $try++) {
    curl.exe -L --fail --retry 5 --retry-delay 10 -C - -o $d ($base + $f.p)
    if ((Get-Item $d -ErrorAction SilentlyContinue).Length -eq $f.size) { break }
    Start-Sleep 10
  }
  if ((Get-Item $d -ErrorAction SilentlyContinue).Length -ne $f.size) { throw "download incomplete: $d (rerun to resume)" }
}
$tmp = "$Out.partial"; Remove-Item $tmp -ErrorAction SilentlyContinue
$log = Join-Path $Dst 'quantize.log'; $err = Join-Path $Dst 'quantize.err'
$al = @('--allow-requantize', '--imatrix', (Join-Path $B 'Qwen4-35B-A3B-imatrix.gguf'), '--tensor-type-file', $Map,
        (Join-Path $B 'Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf'), $tmp, 'IQ4_NL', '18')
Write-Host "$((Get-Date).ToString('HH:mm:ss')) quantizing (about 15 min) ..."
$p = Start-Process (Join-Path $bin 'llama-quantize.exe') -PassThru -WindowStyle Hidden -WorkingDirectory $bin -RedirectStandardOutput $log -RedirectStandardError $err -ArgumentList (($al | ForEach-Object { if ($_ -match ' ') { "`"$_`"" } else { $_ } }) -join ' ')
$null = $p.Handle
$p.WaitForExit()
$ok = (Test-Path $tmp) -and (Select-String -Path $log, $err -Pattern 'total time' -Quiet)
if (-not $ok) { throw "quantize failed (see $err)" }
Move-Item $tmp $Out
Write-Host ("done: {0} ({1:N1} GB)" -f $Out, ((Get-Item $Out).Length / 1e9))
if ($cfg) { $cfg.model = $Out; Save-OryonConfig $cfg; Write-Host 'oryon.json updated with the model path.' }
if ($DeleteSource) { foreach ($f in $files) { Remove-Item (Join-Path $B (Split-Path $f.p -Leaf)) -ErrorAction SilentlyContinue }; Write-Host 'removed the Q8_0 and imatrix' }
