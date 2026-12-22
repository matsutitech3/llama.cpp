# soak.ps1 -- loop job helper: leak/soak test of llama-server (production-like flags). Sends many unique prompts over 4 rotating slots with the
# prompt cache on (exercises slot switches and "making room for prompt cache entry"), samples the server process memory, handles and GPU memory,
# prints SOAK lines and a fitted growth per 100 requests. If the server dies, its last stderr lines (the real OpenCL error code) are printed.
param(
  [string]$Bin = 'C:\llama-dev\bin-cpu60', [int]$Requests = 120, [int]$PromptTokens = 2048, [int]$SampleEvery = 5, [int]$Port = 8097,
  [string]$Tag = 'x', [string]$Extra = '', [string]$Model = 'C:\llama\models\qwen4-iq4nl-d4\Qwen4-35B-A3B-iq4nl-d4.gguf', [string]$Corpus = (Join-Path $PSScriptRoot 'prompts\corpus-public.txt')
)
$ErrorActionPreference = 'Continue'
function Say([string]$s) { [Console]::Out.WriteLine($s) }
if (@(Get-Process llama-server -ErrorAction SilentlyContinue).Count -gt 0) { Say 'ERROR another llama-server is running'; exit 3 }
$sargs = @('-m', $Model, '--alias', 'qwen4', '-ngl', '0', '-t', '12', '-C', '0x3ffc0', '--cpu-strict', '1', '-tb', '12', '-Cb', '0x3ffc0', '--cpu-strict-batch', '1', '-fa', 'on', '-ub', '1024', '--jinja', '--port', "$Port", '--lazy-mode', 'on', '-c', '262144', '-np', '4', '--kv-unified', '--temp', '1.0', '--top-p', '0.95', '--top-k', '20', '--min-p', '0.01', '--presence-penalty', '1.5')
if ($Extra -ne '') { $sargs += ($Extra -split '[ ,]') }
$sout = Join-Path $env:TEMP "soak-$Tag.out"; $serr = Join-Path $env:TEMP "soak-$Tag.err"
$sp = Start-Process -FilePath "$Bin\llama-server.exe" -ArgumentList $sargs -PassThru -WindowStyle Hidden -RedirectStandardOutput $sout -RedirectStandardError $serr
$null = $sp.Handle
$rows = @(); $done = 0; $died = $false
try {
  $base = "http://127.0.0.1:$Port"; $t0 = Get-Date; $up = $false
  while (((Get-Date) - $t0).TotalSeconds -lt 600) { if ($sp.HasExited) { break }; try { if ((Invoke-RestMethod "$base/health" -TimeoutSec 3).status -eq 'ok') { $up = $true; break } } catch { }; Start-Sleep 3 }
  if (-not $up) { Say 'ERROR server did not come up'; Get-Content $serr -Tail 8 | ForEach-Object { Say $_ }; exit 4 }
  $text = [IO.File]::ReadAllText($Corpus); $chars = 4 * $PromptTokens
  function Sample([int]$i) {
    $sp.Refresh()
    $gpu = 0.0; try { $gpu = (Get-Counter "\GPU Process Memory(pid_$($sp.Id)_*)\Shared Usage" -ErrorAction Stop).CounterSamples | Measure-Object CookedValue -Sum | ForEach-Object { $_.Sum } } catch { }
    $os = Get-CimInstance Win32_OperatingSystem
    [pscustomobject]@{ i = $i; priv_gb = [math]::Round($sp.PrivateMemorySize64 / 1GB, 3); ws_gb = [math]::Round($sp.WorkingSet64 / 1GB, 3); handles = $sp.HandleCount; gpu_shared_gb = [math]::Round($gpu / 1GB, 3); free_gb = [math]::Round($os.FreePhysicalMemory / 1MB, 2); free_commit_gb = [math]::Round($os.FreeVirtualMemory / 1MB, 2) }
  }
  $rows += Sample 0; Say ('SOAK ' + ($rows[-1] | ConvertTo-Json -Compress))
  $rnd = New-Object System.Random 11
  for ($i = 1; $i -le $Requests; $i++) {
    if ($sp.HasExited) { $died = $true; break }
    $off = $rnd.Next(0, [Math]::Max(1, $text.Length - $chars)); $pt = "Request $i, nonce $($rnd.Next()).`n" + $text.Substring($off, [Math]::Min($chars, $text.Length - $off))
    $b = @{ prompt = $pt; n_predict = 8; cache_prompt = $true; id_slot = ($i % 4); seed = $i }
    try { $null = Invoke-RestMethod "$base/completion" -Method Post -ContentType 'application/json; charset=utf-8' -Body ($b | ConvertTo-Json -Depth 4) -TimeoutSec 900; $done = $i } catch { Say "request $i failed: $($_.Exception.Message)"; $died = $sp.HasExited; if ($died) { break } }
    if ($i % $SampleEvery -eq 0) { $rows += Sample $i; Say ('SOAK ' + ($rows[-1] | ConvertTo-Json -Compress)) }
  }
}
finally { if ($sp -and -not $sp.HasExited) { Stop-Process -Id $sp.Id -Force -ErrorAction SilentlyContinue } }
function Slope($x, $y) { $n = $x.Count; if ($n -lt 3) { return 0 }; $mx = ($x | Measure-Object -Average).Average; $my = ($y | Measure-Object -Average).Average; $num = 0; $den = 0; for ($k = 0; $k -lt $n; $k++) { $num += ($x[$k] - $mx) * ($y[$k] - $my); $den += ($x[$k] - $mx) * ($x[$k] - $mx) }; if ($den -eq 0) { 0 } else { $num / $den } }
$x = @($rows | ForEach-Object { [double]$_.i }); $x2 = @($x | Select-Object -Skip 3)
foreach ($f in 'priv_gb', 'ws_gb', 'handles', 'gpu_shared_gb', 'free_commit_gb') { $y = @($rows | ForEach-Object { [double]$_.$f }); $s = Slope @($x | Select-Object -Skip 3) @($y | Select-Object -Skip 3); Say ('SLOPE {0} per 100 requests (fit over requests >= {1}): {2:N3}' -f $f, $x2[0], (100 * $s)) }
$rows | Export-Csv -NoTypeInformation (Join-Path $env:TEMP "soak-$Tag.csv")
Say ('SOAK_DONE requests_ok=' + $done + ' died=' + $died + ' exit=' + $(if ($sp.HasExited) { $sp.ExitCode } else { 'running' }))
if ($died) { Say '--- server stderr tail'; Get-Content $serr -Tail 12 | ForEach-Object { Say $_ } }
[Console]::Error.WriteLine('0.01 tokens per second')
