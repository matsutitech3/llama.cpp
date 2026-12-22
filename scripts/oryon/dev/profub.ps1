# profub.ps1 -- loop job helper: OpenCL kernel timing of pp2048 at a given -ub (profiling build), csv kept in C:\llama-dev\prof3\ub<N>.
param([int]$Ub = 1024, [string]$Exe = 'C:\llama-dev\bin-cpu58\llama-bench-prof3.exe',
      [string]$Model = 'C:\llama\models\qwen4-iq4nl-d4\Qwen4-35B-A3B-iq4nl-d4.gguf')
$ErrorActionPreference = 'Continue'
$wd = "C:\llama-dev\prof3\ub$Ub"; New-Item -ItemType Directory -Force $wd | Out-Null
Remove-Item "$wd\cl_profiling.csv" -ErrorAction SilentlyContinue
$env:GGML_OPENCL_HYBRID = '1'; $env:GGML_OPENCL_QSA_GATHER = '1'
$a = @('-m', $Model, '-ngl', '0', '-fa', '1', '-lzm', 'on', '-t', '12', '-C', '0x3ffc0', '--cpu-strict', '1', '--repack', '1', '-b', '2048', '-ub', "$Ub", '-p', '2048', '-n', '0', '-r', '1', '-o', 'jsonl')
$p = Start-Process $Exe -ArgumentList $a -WorkingDirectory $wd -PassThru -WindowStyle Hidden -RedirectStandardOutput "$wd\out.json" -RedirectStandardError "$wd\err.txt"
$null = $p.Handle
if (-not $p.WaitForExit(1200000)) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue }
$tps = 0.0
foreach ($l in (Get-Content "$wd\out.json" -ErrorAction SilentlyContinue)) { if ($l -match '^\{') { try { $r = $l | ConvertFrom-Json; if ([int]$r.n_prompt -gt 0) { $tps = [double]$r.avg_ts } } catch { } } }
[Console]::Out.WriteLine(('PROFUB ub={0} pp={1:N1} csv={2}' -f $Ub, $tps, (Test-Path "$wd\cl_profiling.csv")))
[Console]::Error.WriteLine(('{0:N2} tokens per second' -f $tps))
