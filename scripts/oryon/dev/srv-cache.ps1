# srv-cache.ps1 -- client test: does the running llama-server reuse the prompt across chat turns (context caching)?
# Start the server exactly as in production first (.\llmx qwen4q4, port 8082), then run this in another window. Nothing is launched or stopped here,
# so the test uses the real deployment flags (-np 4 --kv-unified, -ub 1024, ...). To compare settings, restart llmx with the changed flag and rerun.
# Hybrid (gated-delta-net) models cannot drop the tail of the KV like a plain transformer; the server reuses a prefix only from a context checkpoint
# (made 4 and ub+4 tokens before the end of each prompt, at least --checkpoint-min-step=8192 tokens apart, up to --ctx-checkpoints=32 per slot).
# Scenario A: one conversation grows by TurnTokens per turn (prefix extension). Healthy: from turn 2 on, prompt_n is about TurnTokens, cache_n the rest.
# Scenario B: two conversations interleaved (A1 B1 A2 B2): checks slot affinity with -np 4 --kv-unified and the host prompt cache (--cache-ram).
# Scenario C: turn 2 of conversation A repeated after B finished with the SAME prefix but a changed last 50 tokens (edited message): reuse falls back to
# the newest checkpoint at or before the divergence.
# Control request: unique random words, evaluated cold. A healthy server shows prompt_ms near prompt_n / 300 s there.
# Per request: prompt_n (tokens evaluated), cache_n (tokens reused), prompt_ms, pp, tg. Also working set and free RAM before and after.
# Prints one "CACHE {json}" line, and "<x> tokens per second" (decode of the last request) on stderr for the loop parser.
# Expected runtime: about 5 min at TurnTokens 4000 (default), about 20 min at 16000. Needs the machine idle.
# Usage: powershell -ExecutionPolicy Bypass -File C:\llama\srv-cache.ps1 [-Port 8082] [-TurnTokens 4000] [-Turns 3] [-Label prod]
param(
  [int]$Port = 8082, [int]$TurnTokens = 4000, [int]$Turns = 3, [int]$N = 32, [string]$Label = 'prod',
  [string]$Corpus = (Join-Path $PSScriptRoot 'prompts\corpus-public.txt')
)
$ErrorActionPreference = 'Continue'
function Say([string]$s) { [Console]::Out.WriteLine($s) }
function FreeGB { [Math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 2) }
$base = "http://127.0.0.1:$Port"
try { $h = Invoke-RestMethod "$base/health" -TimeoutSec 5 } catch { Say "ERROR no server on port $Port; start .\llmx qwen4q4 first"; exit 3 }
if (-not (Test-Path $Corpus)) { Say "ERROR corpus not found: $Corpus"; exit 2 }
$text = [IO.File]::ReadAllText($Corpus)
$cpt = 4   # characters per token, rough; the real counts come back in the response
$nonce = [Guid]::NewGuid().ToString('N')   # unique per run: no earlier cached prompt can match, so cache_n=0 on first sight is real
function Slice([int]$off, [int]$tokens) { $n = $tokens * $cpt; $o = $off % [Math]::Max(1, $text.Length - $cpt * $TurnTokens * [Math]::Max(2, $Turns) - 1); return ('[run ' + $nonce + ' conv ' + $off + ']' + [Environment]::NewLine + $text.Substring($o, $n)) }
function Req([string]$prompt) {
  $b = @{ prompt = $prompt; n_predict = $N; temperature = 0; top_k = 1; cache_prompt = $true; stream = $false } | ConvertTo-Json -Compress
  $bytes = [Text.Encoding]::UTF8.GetBytes($b)
  $sw = [Diagnostics.Stopwatch]::StartNew()
  $r = Invoke-RestMethod "$base/completion" -Method Post -Body $bytes -ContentType 'application/json; charset=utf-8' -TimeoutSec 1800
  $sw.Stop()
  $t = $r.timings
  return [ordered]@{ prompt_n = [int]$t.prompt_n; cache_n = [int]$t.cache_n; prompt_ms = [Math]::Round([double]$t.prompt_ms, 0); pp = [Math]::Round([double]$t.prompt_per_second, 1); tg = [Math]::Round([double]$t.predicted_per_second, 2); wall_s = [Math]::Round($sw.Elapsed.TotalSeconds, 1) }
}
$res = [ordered]@{ label = $Label; port = $Port; turn_tokens = $TurnTokens; free_gb_before = (FreeGB) }
try { $res.props = (Invoke-RestMethod "$base/props" -TimeoutSec 5 | Select-Object total_slots, default_generation_settings | ConvertTo-Json -Compress -Depth 3) } catch { }
$sp = Get-Process llama-server -ErrorAction SilentlyContinue | Select-Object -First 1
if ($sp) { $res.server_ws_gb_before = [Math]::Round($sp.WorkingSet64 / 1GB, 2) }
$null = Req (Slice 0 64)   # warm-up, discarded
# Control: a cold prompt of unique random words. Expected prefill is the production rate (about 300 tok/s); if this is fast too, the timings fields are not what they seem.
$rw = New-Object Random; $words = 1..(1500) | ForEach-Object { -join ((1..6) | ForEach-Object { [char](97 + $rw.Next(26)) }) }
$res.control_cold = Req ($nonce + ' ' + ($words -join ' '))
$a = @(); for ($k = 1; $k -le $Turns; $k++) { $a += , (Req (Slice 1000 ($TurnTokens * $k))) }
$res.scenario_a = $a
$b = @()
$b += , (Req (Slice 500000 $TurnTokens)); $b += , (Req (Slice 900000 $TurnTokens))
$b += , (Req (Slice 500000 ($TurnTokens * 2))); $b += , (Req (Slice 900000 ($TurnTokens * 2)))
$res.scenario_b = $b
# Scenario C: same conversation A as turn 2 of scenario A, but the last 200 characters replaced
$p = Slice 1000 ($TurnTokens * 2)
$res.scenario_c = Req ($p.Substring(0, $p.Length - 200) + ('edited tail ' * 16))
$res.free_gb_after = (FreeGB)
$sp = Get-Process llama-server -ErrorAction SilentlyContinue | Select-Object -First 1
if ($sp) { $res.server_ws_gb_after = [Math]::Round($sp.WorkingSet64 / 1GB, 2) }
Say ('CACHE ' + ($res | ConvertTo-Json -Compress -Depth 6))
[Console]::Error.WriteLine(('{0:N2} tokens per second' -f [double]$res.scenario_c.tg))
