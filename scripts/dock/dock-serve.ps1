<#
  dock-serve.ps1 -- OpenAI-compatible server with the settings that dock-tune.ps1 found.
    .\dock-serve.bat                         # http://127.0.0.1:8082/v1, this PC only
    .\dock-serve.bat -External -ApiKey KEY   # also from other PCs (open the port once with open-firewall.bat, as administrator)
    .\dock-serve.bat -Draft                  # one MTP draft token per step; faster only if most drafts are accepted
    .\dock-serve.bat -DryRun                 # print the command, start nothing
#>
param([int]$Port = 8082, [int]$Ctx = 0, [int]$Layers = -1, [switch]$External, [string]$ApiKey = '', [switch]$Draft, [switch]$DryRun, [string[]]$Extra = @())
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'dock-lib.ps1')
if (-not (Test-Path $script:DockCfg)) { throw 'No dock.json: run dock-tune.bat first.' }
$c = Get-Content $script:DockCfg -Raw | ConvertFrom-Json
if (-not (Test-Path $c.model)) { throw "Model file not found: $($c.model)" }
if ($External -and -not $ApiKey) { throw 'With -External give an -ApiKey: anybody on the network could use the server otherwise.' }
if ($Ctx -le 0) { $Ctx = [int]$c.ctx }; if ($Layers -lt 0) { $Layers = [int]$c.gpu_layers }
$bind = $(if ($External) { '0.0.0.0' } else { '127.0.0.1' })
$a = @('-m', $c.model, '--alias', 'qwen4-35b-a3b', '--no-mmproj', '--device', $c.device, '-ngl', (Get-Ngl $Layers), '--fit', 'off', '--no-host', '-lm', 'none',
       '--lazy-mode', 'on', '-ot', 'per_layer_token_embd=CPU', '-fa', 'on', '-c', "$Ctx", '-np', '1', '-b', "$($c.ubatch)", '-ub', "$($c.ubatch)",
       '-t', "$($c.threads)", '-tb', "$($c.threads)", '--cache-ram', '256', '--jinja', '--host', $bind, '--port', "$Port")
if ($c.mask) { $a += @('-C', $c.mask, '--cpu-strict', '1', '-Cb', $c.mask, '--cpu-strict-batch', '1') }
if ($Draft) { $a += @('--spec-type', 'draft-mtp', '--spec-draft-n-max', '1') }
if ($ApiKey) { $a += @('--api-key', $ApiKey) }
$a += $Extra
$a = [System.Collections.ArrayList]@($a)
$exe = Get-Tool 'llama-server'
$env:LLAMA_STREAM_MIN_TOKENS = "$($c.stream_min)"
$shown = ($a | ForEach-Object { if ($_ -eq $ApiKey -and $ApiKey) { '***' } elseif ($_ -match '\s') { "`"$_`"" } else { $_ } }) -join ' '
Write-Host "LLAMA_STREAM_MIN_TOKENS=$($c.stream_min)"; Write-Host "$exe $shown"
if ($DryRun) { return }
if (Get-Command Get-NetTCPConnection -ErrorAction SilentlyContinue) {
  if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) { throw "Port $Port is in use. Stop the other server or pass -Port." }
}
$ErrorActionPreference = 'Continue'
while ($true) {
  $t0 = Get-Date
  $argv = [string[]]$a.ToArray(); & $exe @argv
  $code = $LASTEXITCODE
  # failed while loading: most likely GPU memory. Give up two layers and try again; Ctrl+C and later failures end it
  if ($code -eq 0 -or $code -eq -1073741510 -or ((Get-Date) - $t0).TotalMinutes -gt 5 -or $Layers -le 0) { break }
  $Layers = [math]::Max(0, $Layers - 2)
  $a[$a.IndexOf('-ngl') + 1] = Get-Ngl $Layers
  Write-Warning "The server ended with code $code while starting. Trying again with $Layers layers on the GPU."
  Start-Sleep 2
}
if ($code -ne 0) { Write-Warning "The server ended with code $code." }
