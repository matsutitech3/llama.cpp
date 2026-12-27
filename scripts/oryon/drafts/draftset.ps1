# Draft benchmarks on the production model, two mirrored rounds each. Estimated times:
#   main 25 min: MTP head, copy drafts, both, pausing      vocab 25 min: draft head over part of the vocabulary
#   depth 25 min: 1 to 5 drafts     copy 15 min: copy length     gpu 15 min: drafter on the GPU
#   long 25 min: 30K-token document     users 15 min: 1, 2 and 4 chats at once
#   dense 40 min: a large dense model (-Model muse, qwen38): processor, drafts, cheaper weight reads
# -Smoke: the same script on a tiny random model, one round, 2 slow cores (tests the script, not the speed)
param([string]$Set = 'main', [string]$Model = 'qwen38', [switch]$Smoke, [int]$Vocab = 65536, [int]$Port = 8097,
  [string]$Root = 'C:\llama-dev', [string]$Exe = "$Root\bin-drafts\llama-server.exe", [switch]$NoGuard)
$ErrorActionPreference = 'Stop'
$sets = 'main', 'vocab', 'depth', 'copy', 'gpu', 'long', 'users', 'dense'
if ($Set -notin $sets) { "unknown set $Set"; exit 0 }
$out = Join-Path $Root "loop/drafts-$Set$(if ($Set -eq 'dense') { "-$Model" })$(if ($Smoke) { '-smoke' })"; $heatFile = Join-Path $Root 'loop/HEAT'
$m = 'C:\llama\models\qwen4-iq4nl-d4\Qwen4-35B-A3B-iq4nl-d4.gguf'; $md = 'C:\llama\models\qwen4-q4\mtp-unsloth\mtp-Qwen4-35B-A3B-Q4_K.gguf'
if ($Set -eq 'dense') {
  $D = 'C:\llama\models'; $known = @{
    qwen38 = "$D\Qwen3.8-27B-Q4_0.gguf", "$D\Qwen3.8-27B-DFlash2-Q8_0.gguf"
    muse   = "$D\muse-glimmer15\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "$D\muse-glimmer15\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" }
  if (-not $known.ContainsKey($Model)) { "unknown model $Model"; exit 0 }
  $m, $md = $known[$Model]; if (-not $Smoke) { foreach ($f in $m, $md) { if (-not (Test-Path $f)) { "MISSING $f"; exit 0 } } }
}
$ntok = 128; $thr = '12'; $mask = '0x3ffc0'; $rounds = 1, 2
if ($Smoke) { $m = Join-Path $Root 'bin-drafts/tiny-mtp.gguf'; $ntok = 32; $thr = '2'; $mask = '0x3'; $rounds = @(1) }
if (Test-Path $heatFile) { "REFUSED: an earlier benchmark stopped for heat: $(Get-Content $heatFile)"; exit 0 }
if (-not $Smoke -and @(Get-Process llama-server, llama-bench -ErrorAction SilentlyContinue).Count) { 'REFUSED: a llama process is running'; exit 0 }

function Mtp([int]$n, [string]$ngld = '0') { $a = @('--spec-type', 'draft-mtp', '--spec-draft-n-max', "$n"); if (-not $Smoke) { $a += @('-md', $md, '-ngld', $ngld) }; $a }
function Cpy([int]$n, [int]$k) { '--spec-type', 'ngram-simple', '--spec-ngram-simple-size-n', "$n", '--spec-ngram-simple-size-m', "$k" }
function Cfg([string]$n, $a = @(), $e = @{}, [string]$mode = 'hybrid') { [pscustomobject]@{ n = $n; a = @($a); e = $e; mode = $mode } }
function Dfl([int]$n, [string]$ngld = '0') { if ($Smoke) { Mtp $n } else { '--spec-type', 'draft-dflash2', '--spec-draft-n-max', "$n", '-md', $md, '-ngld', $ngld } }
$cut = @{ LLAMA_MTP_VOCAB = "$Vocab" }
$both = @(Mtp 3) + @(Cpy 8 7 | Select-Object -Skip 2); $both[1] = 'ngram-simple,draft-mtp'
$cfg = @(Cfg 'none')
switch ($Set) {
  'main'  { $cfg += (Cfg 'mtp3-always' (Mtp 3) @{ LLAMA_SPEC_ADAPT = '0' }), (Cfg 'mtp3-pause' (Mtp 3)), (Cfg 'copy-pause' (Cpy 8 7)), (Cfg 'copy+mtp3-pause' $both) }
  'vocab' { $cfg += Cfg 'mtp3-full' (Mtp 3); foreach ($x in 131072, 65536, 32768) { $cfg += Cfg "mtp3-$($x / 1024)k" (Mtp 3) @{ LLAMA_MTP_VOCAB = "$x" } } }
  'depth' { foreach ($d in 1, 2, 3, 5) { $cfg += Cfg "mtp$d" (Mtp $d) $cut } }
  'copy'  { $cfg += (Cfg 'copy-8-7' (Cpy 8 7)), (Cfg 'copy-8-15' (Cpy 8 15)), (Cfg 'copy-4-7' (Cpy 4 7)) }
  'gpu'   { $cfg += (Cfg 'mtp3-cpu' (Mtp 3)), (Cfg 'mtp3-gpu' (Mtp 3 '99')) }
  'dense' {
    $rd1 = @{ GGML_REPACK_SLICE = '128' }; $rd2 = @{ GGML_REPACK_SLICE = '128'; GGML_CPU_LOOKAHEAD_COLS = '8' }
    $cfg += (Cfg 'draft3' (Dfl 3)), (Cfg 'draft7' (Dfl 7)), (Cfg 'draft7-slice' (Dfl 7) $rd1), (Cfg 'draft7-slice-ahead' (Dfl 7) $rd2), (Cfg 'gpu-none' @() @{} 'gpu'), (Cfg 'gpu-draft7' (Dfl 7 '99') @{} 'gpu')
  }
  default { $cfg += (Cfg 'mtp3' (Mtp 3) $cut), (Cfg 'copy' (Cpy 8 7)) }
}

$code = foreach ($k in 'temperature', 'pressure', 'humidity', 'voltage') { @"
def load_$k(path):
    """Read $k samples from a CSV file and return a list of (time, value)."""
    rows = []
    with open(path) as handle:
        for line in handle:
            stamp, value = line.strip().split(",")
            rows.append((float(stamp), float(value)))
    return rows

def mean_$k(rows, start, end):
    """Average $k between two times."""
    values = [v for t, v in rows if start <= t < end]
    if not values:
        raise ValueError("no $k samples in range")
    return sum(values) / len(values)

"@ }
$code = $code -join "`n"
function Text([string[]]$f, [int]$n) { $t = ($f | ForEach-Object { [IO.File]::ReadAllText((Join-Path $Root "loop/prompts/$_")) }) -join "`n"; if ($Smoke) { $n = 400 }; $t.Substring(0, [Math]::Min($n, $t.Length)) }
function Q([string]$n, [string]$p, [bool]$hot = $false) { [pscustomobject]@{ n = $n; p = $p; hot = $hot } }
$lru = 'Write a Python class for an LRU cache with get, put and a time limit per entry, with tests.'
if ($Set -eq 'long') {
  $doc = Text 'prompt-nat.txt', 'kld-corpus.txt' 120000
  $q = (Q 'summary' "Read this text and then list its main points.`n`n$doc"), (Q 'quote' "Read this text, then copy its first 200 words exactly.`n`n$doc"), (Q 'code' "$doc`n`nIgnore the text above. $lru")
} else {
  $q = (Q 'prose' 'Summarize the main causes and consequences of the 1997 Asian financial crisis in about 300 words.'),
    (Q 'code' 'Write a Python function that parses a CSV file of timestamps and values, resamples it to 1-minute bins, and plots the result. Include docstrings.'),
    (Q 'edit' "Rename the variable rows to samples everywhere in this file. Return the whole file and nothing else.`n`n$code"),
    (Q 'text2k' "Read this text and then list its main points.`n`n$(Text 'prompt-nat.txt' 8000)"),
    (Q 'code-t1' $lru $true), (Q 'prose-t1' 'Explain how a CPU cache hierarchy reduces average memory latency, with a worked example.' $true)
  if ($Set -eq 'copy') { $q = $q[1..3] } elseif ($Set -in 'gpu', 'dense') { $q = $q[0, 1, 2, 4] } elseif ($Set -eq 'users') { $q = $q[0, 1, 2, 4] }
}

$null = New-Item -ItemType Directory -Force $out; $temps = Join-Path $out 'temps.csv'; Remove-Item $temps, "$temps.stop" -ErrorAction SilentlyContinue
$script:hotC = 0; $script:tz37 = 0
if (-not $NoGuard) { $null = Start-Process powershell "-NoProfile -ExecutionPolicy Bypass -File $Root\bin-cpu58\heatguard.ps1 -Port $Port -Parent $PID -Log $temps" -WindowStyle Hidden }
function Heat {   # heatguard.ps1 watches every 2 s and kills the test server at 93 C; this reads its verdict
  if ($NoGuard) { return }
  if (Test-Path "$temps.stop") { $h = "$(Get-Date) set $Set $(Get-Content "$temps.stop")"; Set-Content $heatFile $h; throw "STOPPED FOR HEAT $h" }
  $z = Get-CimInstance Win32_PerfFormattedData_Counters_ThermalZoneInformation
  $script:hotC = ($z | Where-Object { $_.Name -notlike '*TZ37' } | Measure-Object HighPrecisionTemperature -Maximum).Maximum / 10 - 273.15
  $script:tz37 = ($z | Where-Object { $_.Name -like '*TZ37' } | Select-Object -First 1).HighPrecisionTemperature / 10 - 273.15
}
# waits before every request: 10 s idle and the live sensors down to 45 C (TZ37 keeps old values at idle, only the 93 C stop uses it)
function Cool([int]$max = 60) { Heat; if ($Smoke -or $NoGuard) { return }; $t = Get-Date; Start-Sleep 10; do { Start-Sleep 2; Heat } while ($hotC -gt 45 -and ((Get-Date) - $t).TotalSeconds -lt $max) }
function Body($x, [int]$n) {
  $b = @{ messages = @(@{ role = 'user'; content = $x.p }); max_tokens = $n; seed = 42; cache_prompt = $false; ignore_eos = $true; temperature = 0; chat_template_kwargs = @{ reasoning_effort = 'off'; enable_thinking = $false } }
  if ($x.hot) { $b.temperature = 1.0; $b.top_p = 0.95; $b.top_k = 20; $b.min_p = 0.01; $b.presence_penalty = 1.5 }
  $b | ConvertTo-Json -Depth 5 -Compress
}
Add-Type -AssemblyName System.Net.Http
$http = New-Object Net.Http.HttpClient; $http.Timeout = [TimeSpan]::FromMinutes(10)
function Ask($xs, [int]$n) {   # sends all requests at once, returns the parsed answers
  $t = @($xs | ForEach-Object { $http.PostAsync("http://127.0.0.1:$Port/v1/chat/completions", (New-Object Net.Http.StringContent((Body $_ $n), [Text.Encoding]::UTF8, 'application/json'))) })
  $t | ForEach-Object { $r = $_.GetAwaiter().GetResult(); $s = $r.Content.ReadAsStringAsync().GetAwaiter().GetResult(); if (-not $r.IsSuccessStatusCode) { throw "HTTP $([int]$r.StatusCode) $($s.Substring(0, [Math]::Min(200, $s.Length)))" }; $s | ConvertFrom-Json }
}
function Same([string]$a, [string]$b) { $z = 0; while ($z -lt $a.Length -and $z -lt $b.Length -and $a[$z] -ceq $b[$z]) { $z++ }; [int](100 * $z / [Math]::Max(1, $a.Length)) }

$ref = @{}; $csv = Join-Path $out 'result.csv'; Set-Content $csv 'round,cfg,prompt,tg,pp,prompt_n,drafted,accepted,same_text_pct,hottest'
$fmt = '{0},{1},{2},{3:0.0},{4:0},{5},{6},{7},{8},{9:0}'
$ctx = $(if ($Smoke) { '8192' } elseif ($Set -eq 'long') { '49152' } else { '16384' })
foreach ($rd in $rounds) {
  $list = @($cfg); if ($rd -eq 2) { [array]::Reverse($list) }
  foreach ($c in $list) {
    Cool
    foreach ($x in 'LLAMA_SPEC_ADAPT', 'LLAMA_MTP_VOCAB', 'GGML_REPACK_SLICE', 'GGML_CPU_LOOKAHEAD_COLS', 'GGML_OPENCL_HYBRID', 'GGML_OPENCL_QSA_GATHER') { Remove-Item "Env:$x" -ErrorAction SilentlyContinue }
    if (-not $Smoke -and $c.mode -eq 'hybrid') { $env:GGML_OPENCL_HYBRID = '1'; $env:GGML_OPENCL_QSA_GATHER = '1' }
    foreach ($x in $c.e.Keys) { Set-Item "Env:$x" $c.e[$x] }
    $e = Join-Path $out "$rd-$($c.n).err"
    $a = @('-m', $m, '-c', $ctx, '-np', '4', '--kv-unified', '--port', "$Port", '-ngl', $(if ($c.mode -eq 'gpu' -and -not $Smoke) { '99' } else { '0' }), '-t', $thr, '-C', $mask, '--cpu-strict', '1', '-tb', $thr, '-Cb', $mask, '--cpu-strict-batch', '1', '-fa', 'on', '-ub', '1024', '--lazy-mode', 'on', '--cache-ram', '0') + $c.a
    $p = Start-Process $Exe -ArgumentList $a -PassThru -RedirectStandardError $e -RedirectStandardOutput "$e.out" -NoNewWindow; $null = $p.Handle
    try {
      $t = Get-Date; $ok = $false
      while (((Get-Date) - $t).TotalSeconds -lt 400 -and -not $p.HasExited) { try { if ((Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2).status -eq 'ok') { $ok = $true; break } } catch { }; Start-Sleep 1 }
      "  $rd $($c.n) ready $ok after $([int]((Get-Date) - $t).TotalSeconds) s"
      if (-not $ok) { Heat; "$rd $($c.n): did not start"; Get-Content $e -Tail 4; continue }
      $null = Ask (Q 'warm' 'Hello') 48
      if ($Set -eq 'users') {
        foreach ($u in 1, 2, 4) {
          Cool; $w = Get-Date; $n = [Math]::Min(128, $ntok); $s = @((Ask $q[0..($u - 1)] $n).timings); $sec = ((Get-Date) - $w).TotalSeconds
          # tg = average per chat, pp column = total tokens per second over all chats, prompts included
          $fmt -f $rd, $c.n, "$u-users", ($s | Measure-Object predicted_per_second -Average).Average, ($u * $n / $sec), $u, ($s | Measure-Object draft_n -Sum).Sum, ($s | Measure-Object draft_n_accepted -Sum).Sum, '', $hotC | Tee-Object $csv -Append
        }
      } else {
        foreach ($x in $q) {
          Cool; $r = Ask $x $ntok; $s = $r.timings; $txt = [string]$r.choices[0].message.content; $same = ''
          if (-not $x.hot) { if (-not $ref.ContainsKey($x.n)) { $ref[$x.n] = $txt }; $same = Same $ref[$x.n] $txt }
          $fmt -f $rd, $c.n, $x.n, $s.predicted_per_second, $s.prompt_per_second, $s.prompt_n, $s.draft_n, $s.draft_n_accepted, $same, $hotC | Tee-Object $csv -Append
        }
      }
      if ($Set -eq 'gpu' -and -not $Smoke) { "  GPU memory of the server: {0:0.0} GB" -f ((Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory | Where-Object { $_.Name -like "pid_$($p.Id)_*" } | Measure-Object TotalCommitted -Sum).Sum / 1GB) }
    } catch {
      if ("$_" -like 'STOPPED FOR HEAT*') { throw }
      Start-Sleep 3; Heat; "$rd $($c.n) FAILED: $_"; if (Test-Path $e) { Get-Content $e -Tail 3 }
    } finally { if (-not $p.HasExited) { $p.Kill(); $null = $p.WaitForExit(20000) } }
  }
}
"FINISHED $Set"
