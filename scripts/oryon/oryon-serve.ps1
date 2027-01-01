<#
  oryon-serve.ps1 -- run the Qwen4-35B-A3B (or Agnes 3.1 Flash) server in hybrid mode (GPU prefill on the Adreno, CPU decode on the prime cores).
    powershell -ExecutionPolicy Bypass -File .\oryon-serve.ps1            # OpenAI-compatible server on http://127.0.0.1:8082
    powershell -ExecutionPolicy Bypass -File .\oryon-serve.ps1 -Code      # with MTP drafts: faster file edits, JSON and code, slower prose
    powershell -ExecutionPolicy Bypass -File .\oryon-serve.ps1 -Stop
    powershell -ExecutionPolicy Bypass -File .\oryon-serve.ps1 -DryRun   # print the command line, start nothing
  Supervised: if the server aborts it is restarted after 5 s; if /health stays unanswered for 3 minutes it is killed and restarted.
  Gives up after 3 failures within 2 minutes. Ctrl+C ends it. -NoRestart runs it once, unsupervised.
  Run it on AC power. Settings come from oryon.json (written by oryon-setup.ps1); flags below override them.
#>
param(
  [switch]$Stop, [switch]$NoRestart, [switch]$NoThink, [switch]$DryRun, [switch]$Code,
  [int]$Port = 0, [int]$Ctx = 0, [int]$Slots = 0, [int]$CacheRamMiB = -1, [string]$Effort = 'low',
  [string]$Model = '', [string[]]$Extra = @()
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'oryon-lib.ps1')
$cfg = Read-OryonConfig
if (-not $cfg) { throw 'No oryon.json: run oryon-setup.ps1 first.' }
# only the server of this installation counts; llama-servers of other programs are left alone
function Get-Own { @(Get-Process llama-server -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq (Join-Path $cfg.bin 'llama-server.exe') }) }
$flag = Join-Path $env:TEMP 'oryon-serve.stop'   # tells the launcher window not to restart the server
if ($Stop) { $o = Get-Own; if ($o.Count) { $null = New-Item -ItemType File -Force $flag }; $o | Stop-Process -Force; Write-Host "Stopped $($o.Count) llama-server."; return }
$exe = Join-Path $cfg.bin 'llama-server.exe'; if (-not (Test-Path $exe)) { throw "Missing $exe" }
$mf = $(if ($Model) { $Model } else { $cfg.model }); if (-not $mf -or -not (Test-Path $mf)) { throw "Model file not found ($mf). Run oryon-make-model.ps1 or oryon-tune-model.ps1, or oryon-setup.ps1 -Model <path>." }
if ($Port -le 0) { $Port = [int]$cfg.port }; if ($Ctx -le 0) { $Ctx = [int]$cfg.ctx }; if ($Slots -le 0) { $Slots = [int]$cfg.slots }; if ($CacheRamMiB -lt 0) { $CacheRamMiB = [int]$cfg.cache_ram_mib }
if (-not $DryRun -and (Get-Own).Count -gt 0) { throw 'The server is already running (oryon-serve.ps1 -Stop).' }
if (-not $DryRun -and (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)) { throw "Port $Port is used by another program: choose another one with -Port." }
try { $b = Get-CimInstance Win32_Battery -ErrorAction Stop | Select-Object -First 1; if ($b -and $b.BatteryStatus -eq 1) { Write-Warning 'On battery: decode and prefill are much slower. Plug in AC.' } } catch { }

$free = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
if ($cfg.need_free_gb -and $free -lt $cfg.need_free_gb) { Write-Warning ('{0:N1} GB of RAM is free; about {1} GB is needed for full speed. Close large programs (browsers, Docker, virtual machines), or lower -Ctx.' -f $free, $cfg.need_free_gb) }
$env:GGML_OPENCL_HYBRID = '1'
if (-not $env:GGML_OPENCL_QSA_GATHER) { $env:GGML_OPENCL_QSA_GATHER = '1' }   # fast prompt reading in long contexts; off by default in builds before 2026-12-29
$agnes = (Split-Path $mf -Leaf) -like 'Agnes-3.1-Flash*'
$a = @('-m', $mf, '--alias', $(if ($agnes) { 'agnes' } else { 'qwen4' }), '-c', "$Ctx", '-np', "$Slots", '--kv-unified', '--jinja', '--port', "$Port",
       '-ngl', '0', '-t', "$($cfg.threads)", '-tb', "$($cfg.threads)", '-fa', 'on', '-ub', "$($cfg.ub)", '--lazy-mode', 'on', '--cache-ram', "$CacheRamMiB")
Remove-Item Env:GGML_STREAM_EXPERTS -ErrorAction SilentlyContinue
if ($cfg.stream) {   # 16 GB machines: the experts are read from the SSD
  $env:GGML_STREAM_EXPERTS = '1'; $a += @('-b', '8192', '--no-warmup')
  if ($Code) { Write-Warning 'Drafts need memory that the expert cache uses better on this machine: -Code is ignored.'; $Code = $false }
}
if ($cfg.decode_mask) { $a += @('-C', $cfg.decode_mask, '--cpu-strict', '1', '-Cb', $cfg.decode_mask, '--cpu-strict-batch', '1') }
Remove-Item Env:LLAMA_MTP_VOCAB -ErrorAction SilentlyContinue
if ($Code -and $agnes) { $a += @('--spec-type', 'draft-mtp', '--spec-draft-n-max', '2') }   # the draft layer is in the model file
elseif ($Code) {   # drafts pause by themselves when they do not pay; the drafter proposes only the first 65536 tokens of the vocabulary
  $df = $cfg.drafter; if (-not $df -or -not (Test-Path $df)) { throw 'No drafter: run oryon-make-model.ps1 -Drafter (1.6 GB download) first.' }
  $env:LLAMA_MTP_VOCAB = '65536'; $a += @('-md', $df, '--spec-type', 'draft-mtp', '--spec-draft-n-max', '3', '-ngld', '0')
}
$a += @('--temp', '1.0', '--top-p', '0.95', '--top-k', '20', '--min-p', '0.01', '--presence-penalty', $(if ($agnes) { '1.0' } else { '1.5' }))
$a += @('--chat-template-kwargs', $(if ($NoThink) { Get-JsonArg '{"reasoning_effort":"off","enable_thinking":false}' } else { Get-JsonArg ('{"reasoning_effort":"' + $Effort + '"}') }))
$a += $Extra
Write-Host ("$(Split-Path $mf -Leaf) | hybrid$(if ($Code) { ' + MTP drafts' })$(if ($cfg.stream) { ', experts on the SSD' }) | ctx {0} | {1} slots | decode {2} threads mask {3} | prompt cache {4} MiB | http://127.0.0.1:{5}" -f $Ctx, $Slots, $cfg.threads, $cfg.decode_mask, $CacheRamMiB, $Port)

$argl = ($a | ForEach-Object { if ($_ -match '[\s"]') { '"' + ((($_ -replace '\\"', '"') -replace '"', '\"')) + '"' } else { $_ } }) -join ' '
if ($DryRun) { Write-Host "DRY RUN (GGML_OPENCL_HYBRID=1): $exe $argl"; return }
$quick = 0; Remove-Item $flag -ErrorAction SilentlyContinue
while ($true) {
  $t0 = Get-Date
  $p = Start-Process -FilePath $exe -ArgumentList $argl -NoNewWindow -PassThru
  $null = $p.Handle
  $up = $false; $bad = 0
  try {
    while (-not $p.HasExited) {
      Start-Sleep 10
      if ($p.HasExited) { break }
      try { $null = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 15; $up = $true; $bad = 0 } catch { if ($up) { $bad++ } }
      if ($up -and $bad -ge 12) { Write-Warning 'llama-server has not answered /health for 3 minutes: killing it'; Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue; break }
    }
    $p.WaitForExit()
  } finally { if ($p -and -not $p.HasExited) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue } }
  $code = $p.ExitCode
  if (Test-Path $flag) { Remove-Item $flag -ErrorAction SilentlyContinue; return }
  if ($NoRestart -or $code -eq 0 -or $code -eq -1073741510) { return }
  $res = $(if ($env:GGML_HYBRID_RESERVE_MB) { [int]$env:GGML_HYBRID_RESERVE_MB } else { 1024 })
  if ((-not $up -or $code -eq -1073740791) -and $res -lt 4096) {   # failed while loading, or aborted: leave the GPU driver more room for the context and work buffers, so more weights go to plain memory
    $env:GGML_HYBRID_RESERVE_MB = "$(2 * $res)"
    Write-Warning "Probably out of GPU memory: trying again with $env:GGML_HYBRID_RESERVE_MB MiB of GPU memory kept free"
  }
  if (((Get-Date) - $t0).TotalSeconds -lt 120) { $quick++ } else { $quick = 0 }
  if ($quick -ge 3) { Write-Warning "llama-server failed 3 times in a row within 2 minutes (exit $code); giving up. Check free RAM and the Adreno driver."; return }
  Write-Warning ("llama-server exited with code {0} after {1:N0} min; restarting in 5 s (Ctrl+C to cancel)" -f $code, (((Get-Date) - $t0).TotalMinutes))
  Start-Sleep 5
}
