# dev-loop.ps1 -- resumable benchmark loop for the QSA gather attention work (Windows PowerShell 5.1 or 7)
#   * runs the jobs of <Root>\queue.json one by one; every finished job is recorded in <Root>\state.jsonl
#   * stop and resume at any time: run the same command again and finished jobs are skipped
#       graceful stop (finish the running job, then exit):  New-Item <Root>\STOP -Force
#       stop now (the running job is killed and will be rerun):  New-Item <Root>\STOPNOW -Force   (or press Ctrl+C)
#   * progress: open <Root>\progress.html in a browser (refreshes itself); also progress.json and loop.log
#   * queue.json is re-read before every job, so jobs can be appended while the loop runs
# Usage:  powershell -ExecutionPolicy Bypass -File C:\llama\dev-loop.ps1
param(
  [string]$Root = 'C:\llama-dev\loop',
  [string]$Bin  = 'C:\llama-dev\bin-cpu58',
  [string]$Zip  = 'C:\llama\llama-cpu58-win-arm64.zip',
  [string]$IQ   = 'C:\llama\models\qwen4-iq4nl-d4\Qwen4-35B-A3B-iq4nl-d4.gguf',
  [string]$ScriptsDir = 'C:\llama',
  [int]$IdleWaitMin = 0,   # 0 = never exit when idle: wait for new jobs forever
  [switch]$Reset
)
$ErrorActionPreference = 'Continue'
$IsWin = ($env:OS -eq 'Windows_NT')
$Utf8 = New-Object System.Text.UTF8Encoding($false)
$OutDir = Join-Path $Root 'out'
$PromptDir = Join-Path $Root 'prompts'
$QueueF = Join-Path $Root 'queue.json'
$StateF = Join-Path $Root 'state.jsonl'
$LogF   = Join-Path $Root 'loop.log'
$ProgF  = Join-Path $Root 'progress.json'
$HtmlF  = Join-Path $Root 'progress.html'
$RunF   = Join-Path $Root 'running.json'
$LockF  = Join-Path $Root 'runner.lock'
$StopF  = Join-Path $Root 'STOP'
$StopNowF = Join-Path $Root 'STOPNOW'
$OffF   = Join-Path $Root 'OFF'          # switch: loop holds while this exists (content 'now' = also kill the running job)
$BattF  = Join-Path $Root 'BATTERY-OK'   # switch: explicit opt-in to run on battery
$BattGraceSec = 10
foreach ($d in @($Root, $OutDir, $PromptDir)) { New-Item -ItemType Directory -Force $d | Out-Null }
$script:Child = $null
$script:Current = $null
$script:LogTail = New-Object System.Collections.ArrayList
$script:LastHtml = [DateTime]::MinValue

function Log([string]$m) {
  $line = '{0} {1}' -f (Get-Date).ToString('yyyy-MM-dd HH:mm:ss'), $m
  Write-Host $line
  [IO.File]::AppendAllText($LogF, $line + "`n", $Utf8)
  [void]$script:LogTail.Add($line)
  while ($script:LogTail.Count -gt 40) { $script:LogTail.RemoveAt(0) }
}
function Clean-Env { foreach ($k in @(Get-ChildItem Env: | Where-Object { $_.Name -like 'GGML_*' -or $_.Name -like 'LLAMA_*' } | ForEach-Object { $_.Name })) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue } }
function Test-PidAlive([int]$id) { return [bool](Get-Process -Id $id -ErrorAction SilentlyContinue) }

# ---------- on/off switch and battery guard ----------
$script:PwrApi = $false
if ($IsWin) { try {
  if (-not ('LlamaPwr' -as [type])) { Add-Type -TypeDefinition @'
using System.Runtime.InteropServices;
public static class LlamaPwr {
  [StructLayout(LayoutKind.Sequential)] public struct SPS { public byte AC; public byte Flag; public byte Pct; public byte Sav; public int Life; public int Full; }
  [DllImport("kernel32.dll")] static extern bool GetSystemPowerStatus(out SPS s);
  public static int Ac() { SPS s; return GetSystemPowerStatus(out s) ? s.AC : 255; }
}
'@ }
  $script:PwrApi = $true
} catch { } }
function Get-OnBattery {
  if (-not $IsWin) { return $false }
  try { if ($script:PwrApi) { return ([LlamaPwr]::Ac() -eq 0) } } catch { }
  try { $b = Get-CimInstance Win32_Battery -ErrorAction Stop | Select-Object -First 1; if ($b) { return ($b.BatteryStatus -eq 1) } } catch { }
  return $false
}
$script:BattSince = $null
# returns '' when the loop may run, else the reason it must hold. $starting: a new job may not start on battery at all.
function Get-PauseReason([bool]$starting) {
  if (Test-Path $OffF) { return 'switch is OFF' }
  if ((Get-OnBattery) -and -not (Test-Path $BattF)) {
    if ($null -eq $script:BattSince) { $script:BattSince = Get-Date }
    if ($starting -or ((Get-Date) - $script:BattSince).TotalSeconds -ge $BattGraceSec) { return 'on battery (loop-switch battery on to allow)' }
    return ''
  }
  $script:BattSince = $null
  return ''
}
$script:PausedWhy = $null

# ---------- single instance, stale child ----------
if (Test-Path $LockF) {
  $old = 0; try { $old = [int](Get-Content $LockF -Raw) } catch { }
  if ($old -gt 0 -and $old -ne $PID -and (Test-PidAlive $old)) { Write-Host "Another loop runner is active (pid $old). Stop it first (New-Item $StopNowF -Force)."; return }
}
[IO.File]::WriteAllText($LockF, [string]$PID, $Utf8)
if (Test-Path $RunF) {
  try {
    $r = Get-Content $RunF -Raw | ConvertFrom-Json
    if ($r.pid -and (Test-PidAlive ([int]$r.pid))) { Log "killing leftover job process $($r.pid) of '$($r.id)' from an interrupted run"; Stop-Process -Id ([int]$r.pid) -Force -ErrorAction SilentlyContinue; Start-Sleep 3 }
  } catch { }
  Remove-Item $RunF -ErrorAction SilentlyContinue
}
Remove-Item $StopF, $StopNowF -ErrorAction SilentlyContinue
if (Get-Process llama-server -ErrorAction SilentlyContinue) {
  Write-Host 'A llama-server is running (probably started elevated). Stop it from an administrator PowerShell, then run this script again:'
  Write-Host '  Get-Process llama-server | Stop-Process -Force'
  Remove-Item $LockF -ErrorAction SilentlyContinue
  return
}
if ($Reset -and (Test-Path $StateF)) { Move-Item $StateF (Join-Path $Root ('state.{0}.jsonl' -f (Get-Date).ToString('yyyyMMdd-HHmmss'))) }

# ---------- binaries and prompts ----------
if (-not (Test-Path (Join-Path $Bin 'llama-bench.exe'))) {
  if (Test-Path $Zip) { Log "unpacking $Zip to $Bin"; Expand-Archive -Force $Zip $Bin } else { Log "ERROR: $Bin has no llama-bench.exe and $Zip does not exist"; Remove-Item $LockF -ErrorAction SilentlyContinue; return }
}
$PromptLog = Join-Path $PromptDir 'prompt-log.txt'
$PromptNat = Join-Path $PromptDir 'prompt-nat.txt'
if (-not (Test-Path $PromptLog)) {
  $sb = New-Object System.Text.StringBuilder
  foreach ($i in 1..450) { [void]$sb.Append("Entry $i of the log: the quick brown fox jumps over the lazy dog while the supercomputer schedules job $($i * 7) on node $($i % 13) and reports status $($i * 31 % 97). ") }
  [IO.File]::WriteAllText($PromptLog, $sb.ToString(), $Utf8)
}
if (-not (Test-Path $PromptNat)) {
  $sb = New-Object System.Text.StringBuilder
  foreach ($f in @(Get-ChildItem (Join-Path $ScriptsDir '*.ps1') -ErrorAction SilentlyContinue | Where-Object { $_.Name -ne 'dev-loop.ps1' } | Sort-Object Name | Select-Object -First 60)) {
    if ($sb.Length -gt 50000) { break }
    [void]$sb.Append((Get-Content $f.FullName -Raw))
  }
  [void]$sb.Append("`n`nQuestion: summarize in three sentences what the scripts above do and which benchmark they run.`nAnswer:")
  [IO.File]::WriteAllText($PromptNat, $sb.ToString(), $Utf8)
}

# ---------- default queue ----------
function New-Job([string]$id, [string]$label, [string]$group, [string]$kind, [string]$exe, [string[]]$a, [hashtable]$envs, [int]$timeoutS, [int]$est, [string]$parse, [int]$depth, [string]$variant, [int]$round) {
  return @{ id = $id; label = $label; group = $group; kind = $kind; exe = $exe; args = @($a); env = $envs; timeoutS = $timeoutS; est = $est; parse = $parse; depth = $depth; variant = $variant; round = $round }
}
function New-DefaultQueue {
  $jobs = New-Object System.Collections.ArrayList
  [void]$jobs.Add((New-Job 'gate-tests' 'FA tests (sparse GQA 4/8), gather on' 'gate' 'run' 'test-backend-ops.exe' @('test', '-o', 'FLASH_ATTN_EXT', '-p', '"nr23=.(8|4),1."') @{ GGML_OPENCL_QSA_GATHER = '1' } 1500 150 'tests' 0 '' 0))
  foreach ($pn in @('log', 'nat')) {
    foreach ($v in @('0', '1')) {
      $a = @('-m', '{IQ}', '-ngl', '0', '-fa', 'on', '-lzm', 'on', '-t', '12', '-C', '0x3ffc0', '--cpu-strict', '1', '-b', '2048', '-ub', '1024', '-c', '32768', '-np', '1', '-f', "{PROMPT_$pn}", '-n', '80', '--temp', '0', '-s', '1', '-no-cnv', '--no-display-prompt')
      [void]$jobs.Add((New-Job "gen-$pn-g$v" "greedy text, $pn prompt, gather $v" 'gate' 'run' 'llama-completion.exe' $a @{ GGML_OPENCL_HYBRID = '1'; GGML_OPENCL_QSA_GATHER = $v } 1800 200 'gen' 0 $v 0))
    }
    $c = New-Job "cmp-$pn" "compare text, $pn prompt (gather 0 vs 1)" 'gate' 'compare' '' @() @{} 60 2 'compare' 0 '' 0
    $c.a = "gen-$pn-g0"; $c.b = "gen-$pn-g1"
    [void]$jobs.Add($c)
  }
  $depths = @(8192, 16384, 32768)
  $est = @{ 8192 = 80; 16384 = 160; 32768 = 330; 65536 = 400 }
  foreach ($round in 1..2) {
    $order = $(if ($round % 2 -eq 1) { @('0', '1') } else { @('1', '0') })
    foreach ($d in $depths) {
      foreach ($v in $order) {
        $a = @('-m', '{IQ}', '-ngl', '0', '-fa', '1', '-lzm', 'on', '-t', '12', '-C', '0x3ffc0', '--cpu-strict', '1', '--repack', '1', '-b', '2048', '-ub', '1024', '-p', '2048', '-n', '0', '-d', [string]$d, '-r', '2', '-o', 'jsonl')
        [void]$jobs.Add((New-Job "bench-d$d-g$v-r$round" "pp2048 depth $d gather $v round $round" 'bench' 'run' 'llama-bench.exe' $a @{ GGML_OPENCL_HYBRID = '1'; GGML_OPENCL_QSA_GATHER = $v } 3000 $est[$d] 'bench' $d $v $round))
      }
    }
  }
  foreach ($v in @('0', '1')) {
    $a = @('-m', '{IQ}', '-ngl', '0', '-fa', '1', '-lzm', 'on', '-t', '12', '-C', '0x3ffc0', '--cpu-strict', '1', '--repack', '1', '-b', '2048', '-ub', '1024', '-p', '2048', '-n', '0', '-d', '65536', '-r', '1', '-o', 'jsonl')
    [void]$jobs.Add((New-Job "bench-d65536-g$v-r1" "pp2048 depth 65536 gather $v" 'bench' 'run' 'llama-bench.exe' $a @{ GGML_OPENCL_HYBRID = '1'; GGML_OPENCL_QSA_GATHER = $v } 3600 400 'bench' 65536 $v 1))
  }
  return @($jobs)
}
if (-not (Test-Path $QueueF)) {
  $q = New-DefaultQueue
  [IO.File]::WriteAllText($QueueF, (ConvertTo-Json -InputObject @($q) -Depth 6), $Utf8)
  Log "wrote default queue: $($q.Count) jobs ($QueueF)"
}

# ---------- state ----------
function Read-Queue { try { return @(Get-Content $QueueF -Raw | ConvertFrom-Json) } catch { Log "queue.json unreadable: $_"; return @() } }
function Read-State {
  $rows = New-Object System.Collections.ArrayList
  if (Test-Path $StateF) { foreach ($l in @(Get-Content $StateF)) { if ($l.StartsWith('{')) { try { [void]$rows.Add(($l | ConvertFrom-Json)) } catch { } } } }
  return @($rows)
}
function Add-State($rec) { [IO.File]::AppendAllText($StateF, ((ConvertTo-Json -InputObject $rec -Depth 6 -Compress) + "`n"), $Utf8) }

# ---------- metrics ----------
function Read-Text([string]$f) { if (Test-Path $f) { $t = Get-Content $f -Raw -ErrorAction SilentlyContinue; if ($t) { return $t } }; return '' }
function Parse-Metrics($job, [string]$outF, [string]$errF, [int]$exitCode) {
  $m = @{}; $ok = $false; $note = ''
  $out = Read-Text $outF; $err = Read-Text $errF
  switch ($job.parse) {
    'bench' {
      $rows = @()
      foreach ($l in @(Get-Content $outF -ErrorAction SilentlyContinue)) { if ($l.StartsWith('{')) { try { $rows += ($l | ConvertFrom-Json) } catch { } } }
      $rows = @($rows | Where-Object { [int]$_.n_prompt -gt 0 })
      if ($rows.Count -gt 0) { $m.tps = [double]$rows[0].avg_ts; $m.std = [double]$rows[0].stddev_ts; $m.depth = [int]$rows[0].n_depth; $ok = $true } else { $note = 'no benchmark row in output' }
      $m.gather_seen = [bool]($err -match 'QSA gather')
    }
    'tests' {
      if ($out -match '(\d+)/(\d+) tests passed') { $m.passed = [int]$Matches[1]; $m.total = [int]$Matches[2]; $ok = ($m.passed -eq $m.total) ; if (-not $ok) { $note = 'some tests failed' } } else { $note = 'no test summary' }
      $m.gather_seen = [bool]($err -match 'QSA gather')
      if (-not $m.gather_seen) { $note = ($note + ' NO "QSA gather" line: tests did not use the gather path').Trim() }
    }
    'gen' {
      $m.chars = $out.Length
      $ok = ($out.Trim().Length -gt 0)
      if (-not $ok) { $note = 'empty output' }
      if ($err -match '([\d.]+) tokens per second') { $m.prompt_tps = [double]$Matches[1] }
      $m.gather_seen = [bool]($err -match 'QSA gather')
      $m.head = $out.Trim().Substring(0, [Math]::Min(160, $out.Trim().Length))
    }
  }
  if ($exitCode -ne 0 -and $exitCode -ne -1) { if ($job.parse -ne 'tests') { $ok = $false }; $note = ($note + " exit code $exitCode").Trim() }
  return @{ ok = $ok; metrics = $m; note = $note }
}

# ---------- progress ----------
$HtmlTemplate = @'
<!DOCTYPE html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="10"><title>QSA gather benchmark loop</title>
<style>
body{font-family:Segoe UI,Arial,sans-serif;margin:18px;color:#1d2330;background:#f6f7f9}
h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:18px 0 6px}
.bar{height:22px;background:#dde1e8;border-radius:5px;overflow:hidden}.bar>div{height:100%;background:#2f7de1}
.card{background:#fff;border:1px solid #dde1e8;border-radius:8px;padding:10px 14px;margin-top:10px}
table{border-collapse:collapse;width:100%;font-size:12.5px}td,th{padding:3px 7px;border-bottom:1px solid #eceef2;text-align:left}
.ok{color:#17803d}.fail{color:#c0392b}.run{color:#b26a00;font-weight:600}.pend{color:#8a93a3}.warn{color:#b26a00}
pre{font-size:11.5px;background:#10151f;color:#cfe3ff;padding:8px;border-radius:6px;overflow:auto;max-height:230px;margin:0}
.k{display:inline-block;margin-right:22px}.k b{font-size:17px}
</style></head><body>
<h1>QSA gather attention - benchmark loop</h1><div id="sub" style="color:#667"></div>
<div class="card"><div class="bar"><div id="pb"></div></div><div style="margin-top:8px" id="kp"></div><div id="cur" style="margin-top:6px"></div></div>
<div class="card"><h2 style="margin-top:0">pp2048 prefill speed by KV depth (tok/s)</h2><canvas id="cv" width="900" height="300" style="max-width:100%"></canvas><div id="sp"></div></div>
<div class="card"><h2 style="margin-top:0">Correctness gates</h2><div id="gates"></div></div>
<div class="card"><h2 style="margin-top:0">Jobs</h2><table id="jt"></table></div>
<div class="card"><h2 style="margin-top:0">Log</h2><pre id="lg"></pre></div>
<script>
var D = /*DATA*/null;
function el(i){return document.getElementById(i)}
function fmt(s){s=Math.max(0,Math.round(s));var h=Math.floor(s/3600),m=Math.floor(s%3600/60);return (h?h+' h ':'')+m+' min'}
var S=D.summary;
el('sub').textContent='updated '+D.updated+'   state: '+D.state;
el('pb').style.width=S.pct+'%';
el('kp').innerHTML='<span class="k"><b>'+S.done+' / '+S.total+'</b> jobs done ('+S.pct.toFixed(0)+'%)</span><span class="k"><b>'+S.failed+'</b> failed</span><span class="k">elapsed in jobs <b>'+fmt(S.spent)+'</b></span><span class="k">estimated remaining <b>'+fmt(S.eta)+'</b></span>';
el('cur').innerHTML=D.current?('<span class="run">running: '+D.current.label+'</span> - '+fmt(D.current.elapsed)+' of about '+fmt(D.current.est)):'<span class="pend">no job running</span>';
// chart
var B=D.bench,depths=[],i,j;
for(i=0;i<B.length;i++){if(depths.indexOf(B[i].depth)<0)depths.push(B[i].depth)}
depths.sort(function(a,b){return a-b});
function avg(d,v){var a=[];for(var k=0;k<B.length;k++){if(B[k].depth==d&&B[k].variant==v)a.push(B[k].tps)}return a}
var c=el('cv'),x=c.getContext('2d'),W=c.width,H=c.height,L=60,R=20,T=24,Bt=46;
x.clearRect(0,0,W,H);x.font='12px Segoe UI,Arial';
var mx=0;for(i=0;i<B.length;i++){if(B[i].tps>mx)mx=B[i].tps}mx=Math.ceil((mx||100)/50)*50;
x.strokeStyle='#e3e6ec';x.fillStyle='#667';x.textAlign='right';
for(i=0;i<=5;i++){var yy=T+(H-T-Bt)*(1-i/5);x.beginPath();x.moveTo(L,yy);x.lineTo(W-R,yy);x.stroke();x.fillText(Math.round(mx*i/5),L-6,yy+4)}
var gw=(W-L-R)/Math.max(1,depths.length),cols={'0':'#8a93a3','1':'#2f7de1'},sp='';
x.textAlign='center';
for(i=0;i<depths.length;i++){
  var d=depths[i],gx=L+gw*i+gw/2,av={};
  for(j=0;j<2;j++){var v=String(j),a=avg(d,v),bx=gx+(j-1)*52+2,bw=48;
    if(a.length){var m=a.reduce(function(p,q){return p+q},0)/a.length,h=(H-T-Bt)*m/mx;av[v]=m;
      x.fillStyle=cols[v];x.fillRect(bx,H-Bt-h,bw,h);x.fillStyle='#1d2330';x.fillText(m.toFixed(1),bx+bw/2,H-Bt-h-5);
      x.fillStyle='#fff';for(var k=0;k<a.length;k++){var hy=H-Bt-(H-T-Bt)*a[k]/mx;x.beginPath();x.arc(bx+bw/2,hy,3,0,6.3);x.fill();x.strokeStyle='#1d2330';x.stroke()}}}
  x.fillStyle='#1d2330';x.fillText('depth '+d,gx,H-Bt+18);
  if(av['0']&&av['1']){var pc=(av['1']/av['0']-1)*100;sp+='<span class="k">depth '+d+': <b class="'+(pc>=0?'ok':'fail')+'">'+(pc>=0?'+':'')+pc.toFixed(1)+'%</b></span>'}
}
x.fillStyle=cols['0'];x.fillRect(W-230,6,12,12);x.fillStyle='#1d2330';x.textAlign='left';x.fillText('gather off (dense)',W-214,16);
x.fillStyle=cols['1'];x.fillRect(W-110,6,12,12);x.fillStyle='#1d2330';x.fillText('gather on',W-94,16);
el('sp').innerHTML=sp?('Speedup of gather over dense: '+sp+' <span style="color:#667">(bars: mean of finished rounds; dots: single rounds)</span>'):'<span class="pend">no benchmark result yet</span>';
// gates
var g='';for(i=0;i<D.gates.length;i++){var e=D.gates[i];g+='<div class="'+e.cls+'"><b>'+e.title+'</b> - '+e.text+'</div>'}
el('gates').innerHTML=g||'<span class="pend">no gate finished yet</span>';
// jobs
var t='<tr><th>job</th><th>status</th><th>time</th><th>result</th></tr>';
for(i=0;i<D.jobs.length;i++){var q=D.jobs[i];t+='<tr><td>'+q.label+'</td><td class="'+q.cls+'">'+q.status+'</td><td>'+(q.secs?fmt(q.secs):'')+'</td><td>'+q.text+'</td></tr>'}
el('jt').innerHTML=t;
el('lg').textContent=D.log.join('\n');el('lg').scrollTop=el('lg').scrollHeight;
</script></body></html>
'@
function Fmt-Metric($j, $rec) {
  if (-not $rec) { return '' }
  $m = $rec.metrics; if (-not $m) { return [string]$rec.note }
  switch ($j.parse) {
    'bench' { return ('{0:N1} tok/s (sd {1:N1})' -f [double]$m.tps, [double]$m.std) }
    'tests' { return ('{0}/{1} passed; gather path seen: {2}' -f $m.passed, $m.total, $m.gather_seen) }
    'gen'   { return ('{0} chars; prompt {1:N1} tok/s; gather seen: {2}' -f $m.chars, [double]$m.prompt_tps, $m.gather_seen) }
    'compare' { return ('identical: {0}' -f $m.identical) }
  }
  return ''
}
function Write-Progress-Files([string]$state) {
  $queue = Read-Queue; $st = Read-State
  $byId = @{}; foreach ($r in $st) { if ($r.status -eq 'ok') { $byId[$r.id] = $r } }
  $fails = @{}; foreach ($r in $st) { if ($r.status -ne 'ok') { $fails[$r.id] = 1 + [int]$fails[$r.id] } }
  $jobsOut = @(); $bench = @(); $gates = @(); $done = 0; $failedJobs = 0; $spent = 0.0; $estDone = 0.0; $estLeft = 0.0
  foreach ($j in $queue) {
    $rec = $byId[$j.id]; $status = 'pending'; $cls = 'pend'
    if ($rec) { $status = 'done'; $cls = 'ok'; $done++; $spent += [double]$rec.secs; $estDone += [double]$j.est }
    elseif ($script:Current -and $script:Current.id -eq $j.id) { $status = 'running'; $cls = 'run' }
    elseif ($fails[$j.id] -ge 2) { $status = 'gave up'; $cls = 'fail'; $failedJobs++ }
    elseif ($fails[$j.id] -ge 1) { $status = 'retry'; $cls = 'warn' }
    if (-not $rec -and $status -ne 'gave up' -and $status -ne 'running') { $estLeft += [double]$j.est }
    $txt = $(if ($rec) { Fmt-Metric $j $rec } else { '' })
    if ($rec -and $rec.note) { $txt = ($txt + ' ' + $rec.note).Trim() }
    $jobsOut += @{ label = $j.label; status = $status; cls = $cls; secs = $(if ($rec) { [double]$rec.secs } else { 0 }); text = $txt }
    if ($rec -and $j.parse -eq 'bench') { $bench += @{ depth = [int]$j.depth; variant = [string]$j.variant; round = [int]$j.round; tps = [double]$rec.metrics.tps } }
    if ($rec -and $j.parse -eq 'tests') {
      $okg = ($rec.metrics.gather_seen -eq $true -and $rec.metrics.passed -eq $rec.metrics.total)
      $gates += @{ title = 'Flash-attention tests'; cls = $(if ($okg) { 'ok' } else { 'fail' }); text = ('{0}/{1} passed; gather path used in tests: {2}' -f $rec.metrics.passed, $rec.metrics.total, $rec.metrics.gather_seen) }
    }
    if ($rec -and $j.parse -eq 'compare') {
      $mm = $rec.metrics
      $gates += @{ title = ('Greedy text, ' + $j.id.Substring(4) + ' prompt'); cls = $(if ($mm.identical) { 'ok' } else { 'warn' }); text = $(if ($mm.identical) { 'identical with and without gather' } else { ('DIFFERENT from character ' + $mm.first_diff + '. dense: "' + $mm.head_a + '"  gather: "' + $mm.head_b + '"') }) }
    }
  }
  # remaining estimate scaled by how the finished jobs compared with their estimates
  $ratio = 1.0; if ($estDone -gt 0 -and $spent -gt 0) { $ratio = [Math]::Min(3.0, [Math]::Max(0.3, $spent / $estDone)) }
  $cur = $null; $eta = $estLeft * $ratio
  if ($script:Current) {
    $el = ((Get-Date) - $script:Current.start).TotalSeconds
    $cur = @{ label = $script:Current.label; elapsed = $el; est = [double]$script:Current.est * $ratio }
    $eta += [Math]::Max(0, $cur.est - $el)
  }
  $total = @($queue).Count
  $data = @{ updated = (Get-Date).ToString('yyyy-MM-dd HH:mm:ss'); state = $state; summary = @{ total = $total; done = $done; failed = $failedJobs; spent = $spent; eta = $eta; pct = $(if ($total) { 100.0 * $done / $total } else { 0 }) }; current = $cur; jobs = $jobsOut; bench = $bench; gates = $gates; log = @($script:LogTail) }
  $json = ConvertTo-Json -InputObject $data -Depth 8 -Compress
  [IO.File]::WriteAllText($ProgF, $json, $Utf8)
  $html = $HtmlTemplate.Replace('/*DATA*/null', $json.Replace('</', '<\/'))
  [IO.File]::WriteAllText($HtmlF, $html, $Utf8)
}

# ---------- run one job ----------
function Resolve-Arg([string]$a) {
  return $a.Replace('{IQ}', $IQ).Replace('{PROMPT_log}', $PromptLog).Replace('{PROMPT_nat}', $PromptNat)
}
function Run-Job($job) {
  $outF = Join-Path $OutDir ($job.id + '.out'); $errF = Join-Path $OutDir ($job.id + '.err')
  $script:Current = @{ id = $job.id; label = $job.label; est = [double]$job.est; start = (Get-Date) }
  $sw = [Diagnostics.Stopwatch]::StartNew()
  $status = 'ok'; $metrics = @{}; $note = ''
  if ($job.kind -eq 'compare') {
    $ta = Read-Text (Join-Path $OutDir ($job.a + '.out')); $tb = Read-Text (Join-Path $OutDir ($job.b + '.out'))
    $metrics.identical = ($ta -ceq $tb)
    $n = [Math]::Min($ta.Length, $tb.Length); $fd = -1
    for ($i = 0; $i -lt $n; $i++) { if ($ta[$i] -ne $tb[$i]) { $fd = $i; break } }
    if ($fd -lt 0 -and $ta.Length -ne $tb.Length) { $fd = $n }
    $metrics.first_diff = $fd
    $metrics.head_a = $ta.Trim().Substring(0, [Math]::Min(120, $ta.Trim().Length)).Replace("`r", ' ').Replace("`n", ' ')
    $metrics.head_b = $tb.Trim().Substring(0, [Math]::Min(120, $tb.Trim().Length)).Replace("`r", ' ').Replace("`n", ' ')
    if ($ta.Length -eq 0 -or $tb.Length -eq 0) { $status = 'fail'; $note = 'an input text is empty' }
    $script:Current = $null
    return @{ status = $status; secs = $sw.Elapsed.TotalSeconds; metrics = $metrics; note = $note }
  }
  Clean-Env
  foreach ($p in $job.env.PSObject.Properties) { Set-Item ("Env:" + $p.Name) ([string]$p.Value) }
  $args2 = @(); foreach ($a in @($job.args)) { $args2 += (Resolve-Arg ([string]$a)) }
  $exe = Join-Path $Bin $job.exe
  Log "START $($job.id): $($job.label)"
  $sp = @{ FilePath = $exe; PassThru = $true; WorkingDirectory = $Bin; RedirectStandardOutput = $outF; RedirectStandardError = $errF; ArgumentList = $args2 }
  if ($IsWin) { $sp.WindowStyle = 'Hidden' }
  $p = $null
  try { $p = Start-Process @sp } catch { $status = 'fail'; $note = "cannot start: $_" }
  Clean-Env
  $exit = -1
  if ($p) {
    $script:Child = $p; $null = $p.Handle
    [IO.File]::WriteAllText($RunF, (ConvertTo-Json -Compress -InputObject @{ id = $job.id; pid = $p.Id; start = (Get-Date).ToString('o') }), $Utf8)
    $killed = ''
    while (-not $p.WaitForExit(2000)) {
      if (Test-Path $StopNowF) { $killed = 'stop-now'; break }
      if ((Test-Path $OffF) -and ((Get-Content $OffF -Raw -ErrorAction SilentlyContinue) -match 'now')) { $killed = 'paused'; $script:PauseNote = 'switch OFF now'; break }
      if ((Get-OnBattery) -and -not (Test-Path $BattF)) { $why = Get-PauseReason $false; if ($why) { $killed = 'paused'; $script:PauseNote = $why; break } } else { $script:BattSince = $null }
      if ($sw.Elapsed.TotalSeconds -gt [double]$job.timeoutS) { $killed = 'timeout'; break }
      if (((Get-Date) - $script:LastHtml).TotalSeconds -ge 10) { Write-Progress-Files 'running'; $script:LastHtml = Get-Date }
    }
    if ($killed) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue; Start-Sleep 2 }
    else { $exit = $p.ExitCode }
    $script:Child = $null
    Remove-Item $RunF -ErrorAction SilentlyContinue
    if ($killed -eq 'stop-now') { $script:Current = $null; return @{ status = 'stopped' } }
    if ($killed -eq 'paused') { $script:Current = $null; return @{ status = 'paused'; note = $script:PauseNote } }
    if ($killed -eq 'timeout') { $status = 'fail'; $note = "timeout after $($job.timeoutS) s" }
    else {
      $r = Parse-Metrics $job $outF $errF $exit
      $metrics = $r.metrics; $note = $r.note
      if (-not $r.ok) { $status = 'fail' }
    }
  }
  $script:Current = $null
  return @{ status = $status; secs = $sw.Elapsed.TotalSeconds; metrics = $metrics; note = $note }
}

# ---------- main loop ----------
Log "loop started (Root $Root, Bin $Bin). Stop after the running job: New-Item $StopF -Force   stop now: New-Item $StopNowF -Force"
$idleSince = $null
try {
  while ($true) {
    if (Test-Path $StopF) { Log 'STOP file found: exiting after the last finished job'; break }
    if (Test-Path $StopNowF) { Log 'STOPNOW file found: exiting'; break }
    $why = Get-PauseReason $true
    if ($why) {
      if ($script:PausedWhy -ne $why) { Log "PAUSED: $why (STOP exits, loop-switch on resumes)"; $script:PausedWhy = $why }
      Write-Progress-Files "paused: $why"; Start-Sleep 5; continue
    } elseif ($script:PausedWhy) { Log 'RESUMED'; $script:PausedWhy = $null; $idleSince = $null }
    $queue = Read-Queue; $st = Read-State
    $done = @{}; $fails = @{}
    foreach ($r in $st) { if ($r.status -eq 'ok') { $done[$r.id] = 1 } else { $fails[$r.id] = 1 + [int]$fails[$r.id] } }
    $next = $null
    foreach ($j in $queue) { if (-not $done[$j.id] -and -not $fails[$j.id]) { $next = $j; break } }
    if (-not $next) { foreach ($j in $queue) { if (-not $done[$j.id] -and $fails[$j.id] -lt 2) { $next = $j; break } } }
    if (-not $next) {
      if ($null -eq $idleSince) { $idleSince = Get-Date; $w = if ($IdleWaitMin -gt 0) { "up to $IdleWaitMin min" } else { 'indefinitely' }; Log "queue finished. Waiting $w for new jobs in queue.json (create $StopF to exit now)" }
      Write-Progress-Files 'idle: queue finished'
      if ($IdleWaitMin -gt 0 -and ((Get-Date) - $idleSince).TotalMinutes -ge $IdleWaitMin) { Log 'idle limit reached: exiting'; break }
      Start-Sleep 15; continue
    }
    $idleSince = $null
    Write-Progress-Files 'running'; $script:LastHtml = Get-Date
    $res = Run-Job $next
    if ($res.status -eq 'paused') { Log "PAUSED: '$($next.id)' was stopped ($($res.note)); it will be rerun when the loop resumes"; continue }
    if ($res.status -eq 'stopped') { Log "STOPNOW: '$($next.id)' was killed and will be rerun on the next start"; break }
    $rec = @{ id = $next.id; status = $res.status; secs = [Math]::Round($res.secs, 1); end = (Get-Date).ToString('o'); metrics = $res.metrics; note = $res.note }
    Add-State $rec
    if ($res.status -eq 'ok') { Log ("DONE  $($next.id) in {0:N0} s  {1}" -f $res.secs, (Fmt-Metric $next ([pscustomobject]$rec))) }
    else { Log ("FAIL  $($next.id) after {0:N0} s: {1}" -f $res.secs, $res.note) }
    Write-Progress-Files 'running'; $script:LastHtml = Get-Date
  }
}
finally {
  if ($script:Child -and -not $script:Child.HasExited) { Log 'interrupted: killing the running job process (it will be rerun on the next start)'; Stop-Process -Id $script:Child.Id -Force -ErrorAction SilentlyContinue }
  Clean-Env
  Remove-Item $RunF, $LockF -ErrorAction SilentlyContinue
  $script:Current = $null
  Write-Progress-Files 'stopped (run the same command to resume)'
  Log "loop exited. Progress: $HtmlF"
}
