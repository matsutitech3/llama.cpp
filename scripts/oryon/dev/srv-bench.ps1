# srv-bench.ps1 -- loop job helper: real llama-server (production flags) vs llama-bench, same model, same build.
# Prints one JSON line "SRV {...}" on stdout; the headline decode t/s goes to stderr as "<x> tokens per second" for the loop parser.
# Presets (one deployment difference each, relative to the production llmx qwen4q4 command):
#   prod    : -c 262144 -np 4 --kv-unified, sampling flags of llmx (temp 1.0, top-p 0.95, top-k 20, min-p 0.01, presence 1.5)
#   np1     : -np 1 (no unified KV)           c32k  : -c 32768
#   nosamp  : prod flags, but each request is greedy (temp 0, top-k 1, presence 0): isolates the sampler cost
#   prio    : prod + --prio 2                 bs    : prod + --backend-sampling (skipped when the build has no such flag)
#   poll    : prod + --poll 100
# Uses port 8099, so it never touches a production server on 8082; it refuses to run while another llama-server is up.
param(
  [string]$Preset = 'prod',
  [string]$Bin = 'C:\llama-dev\bin-cpu58',
  [string]$Model = 'C:\llama\models\qwen4-iq4nl-d4\Qwen4-35B-A3B-iq4nl-d4.gguf',
  [string]$Corpus = (Join-Path $PSScriptRoot 'prompts\corpus-public.txt'),
  [int]$Port = 8099, [int]$PromptTokens = 2048, [int]$N = 192, [int]$Reps = 3, [switch]$NoBench, [switch]$DeepDecode, [switch]$Recover, [int]$Warm = 0, [string]$SrvExtra = ''
)
$ErrorActionPreference = 'Continue'
function Say([string]$s) { [Console]::Out.WriteLine($s) }
function Med([double[]]$v) { if (-not $v -or $v.Count -eq 0) { return 0.0 }; $s = @($v | Sort-Object); $m = [int][Math]::Floor($s.Count / 2); if ($s.Count % 2) { return [double]$s[$m] } else { return ([double]$s[$m - 1] + [double]$s[$m]) / 2 } }
function Kill-Mine { Get-CimInstance Win32_Process -Filter "Name='llama-server.exe'" -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -match "--port $Port(\s|$)" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue } }
Kill-Mine; Start-Sleep 2
$other = @(Get-Process llama-server -ErrorAction SilentlyContinue)
if ($other.Count -gt 0) { Say "ERROR another llama-server is running (pid $($other[0].Id)); stop it first"; exit 3 }
$res = [ordered]@{ preset = $Preset; model = (Split-Path $Model -Leaf) }

# ---- llama-bench reference, same flags as the loop's bench jobs (pp and tg at depth 0)
if (-not $NoBench) {
  $bargs = @('-m', $Model, '-ngl', '0', '-fa', '1', '-lzm', 'on', '-t', '12', '-C', '0x3ffc0', '--cpu-strict', '1', '--repack', '1', '-b', '2048', '-ub', '1024', '-p', "$PromptTokens", '-n', '128', '-r', '3', '-o', 'jsonl')
  $rows = @()
  foreach ($l in @(& "$Bin\llama-bench.exe" @bargs 2>$null)) { if ($l -match '^\{') { try { $rows += ($l | ConvertFrom-Json) } catch { } } }
  foreach ($r in $rows) { if ([int]$r.n_prompt -gt 0 -and [int]$r.n_gen -eq 0) { $res.pp_bench = [math]::Round([double]$r.avg_ts, 2) } elseif ([int]$r.n_gen -gt 0 -and [int]$r.n_prompt -eq 0) { $res.tg_bench = [math]::Round([double]$r.avg_ts, 2) } }
  Say ("bench rows: " + $rows.Count)
}

# ---- server
$samp = @('--temp', '1.0', '--top-p', '0.95', '--top-k', '20', '--min-p', '0.01', '--presence-penalty', '1.5')
$sargs = @('-m', $Model, '--alias', 'qwen4', '-ngl', '0', '-t', '12', '-C', '0x3ffc0', '--cpu-strict', '1', '-tb', '12', '-Cb', '0x3ffc0', '--cpu-strict-batch', '1', '-fa', 'on', '-ub', '1024', '--jinja', '--port', "$Port", '--lazy-mode', 'on')
switch ($Preset) {
  'np1'  { $sargs += @('-c', '262144', '-np', '1') }
  'c32k' { $sargs += @('-c', '32768', '-np', '4', '--kv-unified') }
  default { $sargs += @('-c', '262144', '-np', '4', '--kv-unified') }
}
$sargs += $samp
if ($SrvExtra -ne '') { $sargs += ($SrvExtra -split '[ ,]') }
if ($Preset -eq 'prio') { $sargs += @('--prio', '2') }
if ($Preset -eq 'poll') { $sargs += @('--poll', '100') }
if ($Preset -eq 'bs') {
  $help = (& "$Bin\llama-server.exe" --help 2>&1 | Out-String)
  if ($help -match '--backend-sampling') { $sargs += '--backend-sampling' } elseif ($help -match '(^|\s)-bs[,\s]') { $sargs += '-bs' } else { Say 'SKIP this build has no backend sampling flag'; $res.skipped = 'no backend sampling flag'; Say ('SRV ' + ($res | ConvertTo-Json -Compress)); [Console]::Error.WriteLine('0.01 tokens per second'); exit 0 }
}
$sout = Join-Path $env:TEMP "srv-$Preset.out"; $serr = Join-Path $env:TEMP "srv-$Preset.err"
$sp = Start-Process -FilePath "$Bin\llama-server.exe" -ArgumentList $sargs -PassThru -WindowStyle Hidden -RedirectStandardOutput $sout -RedirectStandardError $serr
try {
  $base = "http://127.0.0.1:$Port"; $t0 = Get-Date; $up = $false
  while (((Get-Date) - $t0).TotalSeconds -lt 600) {
    if ($sp.HasExited) { break }
    try { if ((Invoke-RestMethod "$base/health" -TimeoutSec 3).status -eq 'ok') { $up = $true; break } } catch { }
    Start-Sleep 3
  }
  if (-not $up) { Say "ERROR server did not come up (exit $($sp.HasExited)); see $serr"; Get-Content $serr -Tail 8 | ForEach-Object { Say $_ }; exit 4 }
  $res.load_s = [math]::Round(((Get-Date) - $t0).TotalSeconds, 0)
  function Post($b) { Invoke-RestMethod "$base/completion" -Method Post -ContentType 'application/json; charset=utf-8' -Body ($b | ConvertTo-Json -Depth 5) -TimeoutSec 900 }
  $greedy = ($Preset -eq 'nosamp')
  function Req($prompt, $n, [bool]$cache = $false) {
    $b = @{ prompt = $prompt; n_predict = $n; ignore_eos = $true; cache_prompt = $cache; seed = 7 }
    if ($greedy) { $b.temperature = 0.0; $b.top_k = 1; $b.top_p = 1.0; $b.min_p = 0.0; $b.presence_penalty = 0.0 }
    return (Post $b)
  }
  # prompt of about PromptTokens tokens from the corpus
  $text = [IO.File]::ReadAllText($Corpus); $len = [Math]::Min($text.Length, 4 * $PromptTokens)
  for ($i = 0; $i -lt 3; $i++) {
    $pt = $text.Substring(0, $len)
    $cnt = @((Invoke-RestMethod "$base/tokenize" -Method Post -ContentType 'application/json; charset=utf-8' -Body (@{ content = $pt } | ConvertTo-Json) -TimeoutSec 60).tokens).Count
    if ([Math]::Abs($cnt - $PromptTokens) -le [int]($PromptTokens * 0.03)) { break }
    $len = [Math]::Min($text.Length, [int]($len * $PromptTokens / [Math]::Max(1, $cnt)))
  }
  $res.prompt_tokens = $cnt
  $short = 'Write a detailed technical essay on how operating systems schedule threads on heterogeneous (big.LITTLE) CPUs, covering run queues, load balancing, energy-aware scheduling, thread priorities, and core parking.'
  $null = Req $short 24; $null = Req ($pt.Substring(0, [Math]::Min($pt.Length, 2000))) 1   # warm-up, discarded
  $wt = @(); for ($w = 0; $w -lt $Warm; $w++) { $a = Req $pt 1; $b = Req $short 64; $wt += ('{0:N0}/{1:N1}' -f [double]$a.timings.prompt_per_second, [double]$b.timings.predicted_per_second) }
  if ($Warm -gt 0) { $res.warm_rounds = $wt }
  if ($Recover) {
    # decode speed right after a GPU prefill: 3 rounds of [prefill, then 6 back-to-back decodes of 64 tokens], 60 s apart
    $rec = @()
    for ($r = 0; $r -lt 3; $r++) {
      $a = Req $pt 1
      $row = @([math]::Round([double]$a.timings.prompt_per_second, 1))
      for ($d = 0; $d -lt 6; $d++) { $b = Req $short 64; $row += [math]::Round([double]$b.timings.predicted_per_second, 1) }
      $rec += ,$row
      Start-Sleep 60
    }
    $idle = @(); for ($d = 0; $d -lt 3; $d++) { $b = Req $short 64; $idle += [math]::Round([double]$b.timings.predicted_per_second, 1) }
    $res.recover = $rec; $res.idle_tg = $idle
    $res.tg_server = [math]::Round((Med @($rec | ForEach-Object { $_[1] })), 2)
    Say ('SRV ' + ($res | ConvertTo-Json -Compress -Depth 4)); [Console]::Error.WriteLine(('{0:N2} tokens per second' -f [double]$res.tg_server)); return
  }
  $pp = @(); $tg = @(); $tgms = @()
  for ($r = 0; $r -lt $Reps; $r++) {
    $a = Req $pt 1; $pp += [double]$a.timings.prompt_per_second
    Start-Sleep 3
    if ($DeepDecode) { $b = Req $pt $N $true } else { $b = Req $short $N }
    $tg += [double]$b.timings.predicted_per_second; $tgms += [double]$b.timings.predicted_ms / [Math]::Max(1, [double]$b.timings.predicted_n)
    Start-Sleep 3
  }
  $res.pp_server = [math]::Round((Med $pp), 2); $res.tg_server = [math]::Round((Med $tg), 2); $res.ms_per_tok_server = [math]::Round((Med $tgms), 2)
  $res.pp_all = @($pp | ForEach-Object { [math]::Round($_, 1) }); $res.tg_all = @($tg | ForEach-Object { [math]::Round($_, 1) })
  if ($res.pp_bench -and $res.pp_server) { $res.pp_gap_pct = [math]::Round(100 * ($res.pp_server / $res.pp_bench - 1), 1) }
  if ($res.tg_bench -and $res.tg_server) { $res.tg_gap_pct = [math]::Round(100 * ($res.tg_server / $res.tg_bench - 1), 1) }
}
finally { if ($sp -and -not $sp.HasExited) { Stop-Process -Id $sp.Id -Force -ErrorAction SilentlyContinue }; Kill-Mine }
Say ('SRV ' + ($res | ConvertTo-Json -Compress))
[Console]::Error.WriteLine(('{0:N2} tokens per second' -f [double]$res.tg_server))
