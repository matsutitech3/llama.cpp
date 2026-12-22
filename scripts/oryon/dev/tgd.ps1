# tgd.ps1 -- loop job helper: decode (tg) speed of llama-bench at a given context depth, production hybrid flags.
# Prints "TGD depth=<d> tg=<t/s> sd=<s>" on stdout and "<t/s> tokens per second" on stderr for the loop parser.
param(
  [int]$Depth = 0, [int]$N = 128, [int]$Reps = 2,
  [string]$Bin = 'C:\llama-dev\bin-cpu58', [string]$Exe = 'llama-bench.exe',
  [string]$Model = 'C:\llama\models\qwen4-iq4nl-d4\Qwen4-35B-A3B-iq4nl-d4.gguf',
  [int]$Ub = 1024, [string]$Extra = '', [string]$Kv = '', [switch]$Prof
)
$ErrorActionPreference = 'Continue'
$a = @('-m', $Model, '-ngl', '0', '-fa', '1', '-lzm', 'on', '-t', '12', '-C', '0x3ffc0', '--cpu-strict', '1', '--repack', '1', '-b', '2048', '-ub', "$Ub", '-p', '0', '-n', "$N", '-d', "$Depth", '-r', "$Reps", '-o', 'jsonl')
if ($Kv -ne '') { $a += @('-ctk', $Kv, '-ctv', $Kv) }
if ($Extra -ne '') { $a += ($Extra -split ' ') }
$tps = 0.0; $sd = 0.0
$errTarget = $(if ($Prof) { '2>&1' } else { '2>$null' })
$lines = @(if ($Prof) { & "$Bin\$Exe" @a 2>&1 } else { & "$Bin\$Exe" @a 2>$null })
foreach ($l in $lines) {
  if ($Prof -and -not ([string]$l).StartsWith('{')) { [Console]::Out.WriteLine([string]$l) }
  $l = [string]$l
  if ($l -match '^\{') { try { $r = $l | ConvertFrom-Json; if ([int]$r.n_gen -gt 0) { $tps = [double]$r.avg_ts; $sd = [double]$r.stddev_ts } } catch { } }
}
[Console]::Out.WriteLine(('TGD depth={0} tg={1:N2} sd={2:N2}' -f $Depth, $tps, $sd))
[Console]::Error.WriteLine(('{0:N2} tokens per second' -f $tps))
