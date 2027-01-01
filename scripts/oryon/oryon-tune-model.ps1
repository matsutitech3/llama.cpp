<#
  oryon-tune-model.ps1 -- get a low-memory Qwen4-35B-A3B file: Unsloth's 2-bit or 3-bit build, as it is or converted for speed.
    powershell -ExecutionPolicy Bypass -File .\oryon-tune-model.ps1 -Build IQ3_XXS -Original           # recommended: download only, 29 GB
    powershell -ExecutionPolicy Bypass -File .\oryon-tune-model.ps1 -Build IQ2_S -Original             # for 24 GB of RAM, and for 16 GB from the SSD (experimental)
    powershell -ExecutionPolicy Bypass -File .\oryon-tune-model.ps1 -Build IQ4_NL -Original            # 48 GB: closest to the full model, writes slower than the default file
    powershell -ExecutionPolicy Bypass -File .\oryon-tune-model.ps1 -Build Agnes                       # Agnes 3.1 Flash, another model: 36 GB, for 48 GB of RAM
  Without -Original the attention, linear attention and shared-expert layers are converted to q4_K and the rest is copied.
  That writes 11-12% faster and loses quality (KLD 0.027 -> 0.043 for Q2_K_XL, 0.020 -> 0.037 for IQ3_XXS, see docs/oryon/RESULTS.md).
    powershell -ExecutionPolicy Bypass -File .\oryon-tune-model.ps1 -Build Q2_K_XL                     # downloads 28 GB
    powershell -ExecutionPolicy Bypass -File .\oryon-tune-model.ps1 -Build Q2_K_XL -Model D:\m\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf
  -Model: first part of a downloaded build (both parts in one folder). Needs about 56 GB free for a download, 28 GB without.
  Resumable. The conversion takes about 2 minutes on the tested laptop.
#>
param([Parameter(Mandatory = $true)][string]$Build, [string]$Model = '', [switch]$Original, [switch]$DeleteSource)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'oryon-lib.ps1')
$Agnes = $Build -like 'Agnes*'; if ($Agnes) { $Original = $true }   # downloaded as it is
$Map = Join-Path $PSScriptRoot "model\low-$Build.txt"
if (-not $Original -and -not (Test-Path $Map)) { throw "no recipe for '$Build'. Available: $((Get-ChildItem (Join-Path $PSScriptRoot 'model\low-*.txt') | ForEach-Object { $_.BaseName.Substring(4) }) -join ', '). Use -Original for the file as it is." }
$h = Get-OryonHome; $cfg = Read-OryonConfig
$bin = $(if ($cfg) { $cfg.bin } else { Join-Path $h 'bin' }); $Dst = Join-Path $h 'models'; $S = Join-Path $Dst "unsloth-$Build"
$Out = Join-Path $Dst "Qwen4-35B-A3B-$Build-oryon.gguf"
if (-not $Original -and -not (Test-Path (Join-Path $bin 'llama-quantize.exe'))) { throw "missing $bin\llama-quantize.exe (run oryon-setup.ps1 first)" }
New-Item -ItemType Directory -Force $S | Out-Null
function Get-File($url, $d) {
  $want = [int64](((curl.exe -sIL --fail $url) | Select-String '^content-length:\s*(\d+)' | Select-Object -Last 1).Matches.Groups[1].Value)
  if (-not $want) { throw "cannot reach $url" }
  for ($try = 1; $try -le 5 -and (Get-Item $d -ErrorAction SilentlyContinue).Length -ne $want; $try++) {
    Write-Host ("{0:HH:mm:ss} downloading {1} ({2:N1} GB) ..." -f (Get-Date), (Split-Path $d -Leaf), ($want / 1e9))
    curl.exe -L --fail --retry 5 --retry-delay 10 -C - -o $d $url
  }
  if ((Get-Item $d -ErrorAction SilentlyContinue).Length -ne $want) { throw "download incomplete: $d (rerun to resume)" }
}
if ($Agnes) {   # quantized by Preyazz from Agnes-AI/Agnes-3.1-Flash (Apache 2.0); this exact file was tested
  $n = 'Agnes-3.1-Flash-IQ4_XS.gguf'; $S = Join-Path $Dst 'agnes'; New-Item -ItemType Directory -Force $S | Out-Null; $Out = Join-Path $S $n
  if (-not (Test-Path $Out)) {
    Get-File "https://huggingface.co/Preyazz/Agnes-3.1-Flash-GGUF/resolve/8346791a749fdf9c5fc7b2cf7b7f92a0b287c981/$n" "$Out.partial"
    Write-Host 'checking the file (about a minute) ...'
    if ((Get-FileHash "$Out.partial" -Algorithm SHA256).Hash -ne 'e04507eab31b829b876e29d408af94ad76295edbf31cb4f303adc8ad1324e23e') { throw "wrong checksum: delete $Out.partial and run this again" }
    Move-Item "$Out.partial" $Out
  }
} elseif ($Original) {
  foreach ($i in 1, 2) { $n = "Qwen4-35B-A3B-UD-$Build-0000$i-of-00002.gguf"; Get-File "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-$Build/$n" (Join-Path $S $n) }
  $Out = Join-Path $S "Qwen4-35B-A3B-UD-$Build-00001-of-00002.gguf"
} elseif (-not (Test-Path $Out)) {
  $got = @()
  if (-not $Model) {
    foreach ($i in 1, 2) { $n = "Qwen4-35B-A3B-UD-$Build-0000$i-of-00002.gguf"; Get-File "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-$Build/$n" (Join-Path $S $n); $got += Join-Path $S $n }
    $Model = $got[0]
  }
  if (-not (Test-Path $Model)) { throw "Model not found: $Model" }
  if ($Model -notmatch "$([regex]::Escape($Build))-00001-of-00002\.gguf$") { throw "expected the first part of the $Build build, got $Model" }
  $im = Join-Path $S 'imatrix.gguf'
  if ((Get-Item $im -ErrorAction SilentlyContinue).Length -ne 389436512) { Get-File 'https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-imatrix.gguf' $im }
  $tmp = "$Out.partial"; Remove-Item $tmp -ErrorAction SilentlyContinue
  $al = @('--allow-requantize', '--imatrix', $im, '--tensor-type-file', $Map, $Model, $tmp, 'Q4_K_M', "$([Environment]::ProcessorCount)")
  Write-Host "$((Get-Date).ToString('HH:mm:ss')) converting (about 2 min) ..."
  $p = Start-Process (Join-Path $bin 'llama-quantize.exe') -PassThru -WindowStyle Hidden -WorkingDirectory $bin -RedirectStandardOutput (Join-Path $Dst 'tune.log') -RedirectStandardError (Join-Path $Dst 'tune.err') -ArgumentList (($al | ForEach-Object { if ($_ -match ' ') { "`"$_`"" } else { $_ } }) -join ' ')
  $null = $p.Handle; $p.WaitForExit()
  if ($p.ExitCode -ne 0 -or -not (Test-Path $tmp)) { throw "conversion failed (see $Dst\tune.err)" }
  Move-Item $tmp $Out
  if ($DeleteSource) { $got | ForEach-Object { Remove-Item $_ -ErrorAction SilentlyContinue } }
}
Write-Host ("ready: {0} ({1:N1} GB stay in memory)" -f $Out, (Get-OryonWeightsGB $Out))
Write-Host "Next: oryon-setup.ps1 -Model `"$Out`" (picks context and chats for this file), then oryon-serve.ps1."
