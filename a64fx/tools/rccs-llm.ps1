# Qwen4-35B-A3B on one FX700 node of R-CCS Cloud as an OpenAI-compatible API on this PC.
#   rccs-llm start [-Hours 2] [-WebUI]   submit the server job, wait for a node, open the SSH tunnel, print the address; keep the window open
#   rccs-llm status                      the server job
#   rccs-llm stop                        end the server job
#   rccs-llm key                         set the API key (typed hidden; just Enter makes a random one)
#   rccs-llm copykey                     put the API key on the clipboard
#   rccs-llm install                     make "rccs-llm" a command in every terminal
# API key, in this order: -KeyFile <file> (first line), the environment variable RCCS_LLM_API_KEY, the key saved earlier.
# The first start makes a random key if there is none. The key is kept only on the cluster (~/.srv-qwen4.key, readable by you alone)
# and stays the same for every later server.
param(
  [ValidateSet('start','status','stop','key','copykey','install')][string]$Action = 'start',
  [ValidateRange(1,168)][int]$Hours = 2,
  [string]$KeyFile = '',
  [switch]$WebUI,
  [string]$SshKey = 'C:\.ssh\rccs_cloud',
  [string]$Login = 'satoshi.matsuoka@login.cloud.r-ccs.riken.jp',
  [int]$LocalPort = 8090,
  [int]$WebPort = 3001
)
$ErrorActionPreference = 'Stop'
$Name = 'open-webui-demo'
$Model = 'qwen4-35b-a3b'

if ($Action -eq 'install') {
  $dir = Join-Path $env:LOCALAPPDATA 'rccs-llm'
  $null = New-Item -ItemType Directory -Force $dir
  if ($PSCommandPath -ne (Join-Path $dir 'rccs-llm.ps1')) { Copy-Item $PSCommandPath (Join-Path $dir 'rccs-llm.ps1') -Force }
  $bin = Join-Path $env:LOCALAPPDATA 'Microsoft\WindowsApps'      # already on the PATH of every Windows user
  Set-Content (Join-Path $bin 'rccs-llm.cmd') -Encoding ASCII -Value "@powershell -NoProfile -ExecutionPolicy Bypass -File `"%LOCALAPPDATA%\rccs-llm\rccs-llm.ps1`" %*"
  Write-Host 'Installed. From any terminal: rccs-llm start'
  return
}

if (-not (Test-Path $SshKey)) { throw "SSH key $SshKey not found. Pass the right path: -SshKey C:\path\to\key" }
$SshOpt = @('-i', $SshKey, '-o', 'IdentitiesOnly=yes', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=4')
$Remote = 'bash -l ~/llama-sdot/a64fx/jobs/demo.sh'

function Save-Key([string]$k) {
  if ($k -notmatch '^[A-Za-z0-9._-]{16,200}$') { throw 'The API key needs 16 to 200 characters, only letters, digits and . _ -' }
  # through standard input: the key is on no command line
  $k | & ssh @SshOpt $Login "umask 077; tr -cd 'A-Za-z0-9._-' > ~/.srv-qwen4.key && chmod 600 ~/.srv-qwen4.key"
  if ($LASTEXITCODE -ne 0) { throw 'The key could not be saved on the cluster.' }
}
function Get-SavedKey {
  $k = & ssh @SshOpt $Login 'cat ~/.srv-qwen4.key 2>/dev/null; true'
  if ($LASTEXITCODE -ne 0) { throw 'No SSH connection to the cluster.' }
  "$($k | Select-Object -First 1)".Trim()
}
function New-Key {
  $b = New-Object byte[] 24
  $g = [Security.Cryptography.RandomNumberGenerator]::Create(); $g.GetBytes($b); $g.Dispose()
  'rccs-' + (($b | ForEach-Object { $_.ToString('x2') }) -join '')
}

switch ($Action) {
  'status' { & ssh @SshOpt $Login "$Remote status"; return }
  'stop'   { & ssh @SshOpt $Login "$Remote stop"; Write-Host 'Server stopped.'; return }
  'copykey' {
    $k = Get-SavedKey
    if (-not $k) { throw 'No key saved yet: run "rccs-llm key" or "rccs-llm start".' }
    Set-Clipboard $k; Write-Host 'API key copied to the clipboard.'; return
  }
  'key' {
    if ($KeyFile) { $k = "$(Get-Content $KeyFile -TotalCount 1)".Trim() }
    else {
      $s = Read-Host 'API key (hidden; just Enter makes a random one)' -AsSecureString
      $k = (New-Object Net.NetworkCredential('', $s)).Password.Trim()
    }
    if (-not $k) { $k = New-Key }
    Save-Key $k
    Write-Host 'Saved on the cluster. It holds from the next server on; one that is already running keeps its key.'
    Write-Host '"rccs-llm copykey" puts it on the clipboard.'
    return
  }
}
if ($Action -ne 'start') { return }

# start: local problems first, before a node is taken
$busy = Get-NetTCPConnection -LocalPort $LocalPort -State Listen -ErrorAction SilentlyContinue
if ($busy) { throw "Port $LocalPort is in use, perhaps by another rccs-llm or demo.ps1 window. Close that one, or pass -LocalPort 8091." }
if ($WebUI) {
  & docker version --format '{{.Server.Version}}' | Out-Null
  if ($LASTEXITCODE -ne 0) { throw 'Docker is not running. Start Docker Desktop and run this again.' }
}
if ($KeyFile) { $Want = "$(Get-Content $KeyFile -TotalCount 1)".Trim(); Save-Key $Want }
elseif ($env:RCCS_LLM_API_KEY) { $Want = $env:RCCS_LLM_API_KEY.Trim(); Save-Key $Want }
else {
  $Want = Get-SavedKey
  if (-not $Want) { $Want = New-Key; Save-Key $Want; Write-Host 'Made a new API key; it stays the same from now on.' }
}

Write-Host "[1/3] Requesting an FX700 node for $Hours h. Waits until it is granted and the model is loaded."
Write-Host '      Ctrl+C stops only the waiting; the request stays in the queue ("rccs-llm stop" withdraws it).'
$line = & ssh @SshOpt $Login "$Remote start $Hours" | Where-Object { $_ -like 'DEMO *' } | Select-Object -Last 1
if (-not $line) { throw 'The server did not start; see the messages above.' }
$null, $Addr, $Port, $Key, $Job, $End = $line.Trim() -split ' '
Write-Host "      granted: job $Job, runs until about $End (cluster time)"

function Start-Tunnel {
  $a = @('-i', "`"$SshKey`"") + $SshOpt[2..($SshOpt.Count - 1)] + @('-o', 'ExitOnForwardFailure=yes', '-N', '-L', "127.0.0.1:${LocalPort}:${Addr}:${Port}", $Login)
  Start-Process ssh -ArgumentList $a -NoNewWindow -PassThru
}
function Test-Server {
  try { $null = Invoke-RestMethod "http://127.0.0.1:$LocalPort/health" -TimeoutSec 5; $true } catch { $false }
}
function Test-JobEnded {   # true only if the cluster answers and no longer lists the job
  $q = & ssh @SshOpt $Login "echo OK; squeue -h -j $Job -o %T 2>/dev/null; true"
  ("$q" -match 'OK') -and ("$q" -notmatch 'RUNNING|COMPLETING|CONFIGURING|PENDING')
}

Write-Host '[2/3] SSH tunnel'
$tunnel = Start-Tunnel
try {
  for ($i = 0; $i -lt 60 -and -not (Test-Server); $i++) {
    if ($tunnel.HasExited) { throw "The tunnel ended. Is port $LocalPort in use? Try -LocalPort 8091" }
    Start-Sleep 1
  }
  if (-not (Test-Server)) { throw 'No answer from the server through the tunnel.' }

  Write-Host '[3/3] Test request'
  $body = @{ model = $Model; max_tokens = 64; messages = @(@{ role = 'user'; content = 'Say hello in one sentence.' }) } | ConvertTo-Json -Depth 5
  $r = Invoke-RestMethod "http://127.0.0.1:$LocalPort/v1/chat/completions" -Method Post -ContentType 'application/json' -Headers @{ Authorization = "Bearer $Key" } -Body $body -TimeoutSec 120
  if ($r.timings) { Write-Host ('      {0:N0} tokens per second' -f $r.timings.predicted_per_second) } else { Write-Host '      answered' }

  if ($WebUI) {
    $Image = & docker ps -a --filter 'name=^open-webui$' --format '{{.Image}}'
    if (-not $Image) { $Image = 'ghcr.io/open-webui/open-webui:main' }
    Write-Host "      starting Open WebUI ($Image)"
    $old = & docker ps -aq --filter "name=^$Name$"
    if ($old) { & docker rm -f $Name | Out-Null }
    $env:OPENAI_API_KEY = $Key      # passed by name, so the key is not on a command line
    $run = @('run', '-d', '--name', $Name, '-p', "127.0.0.1:${WebPort}:8080", '--add-host=host.docker.internal:host-gateway',
      '-v', "${Name}:/app/backend/data", '-e', 'OPENAI_API_KEY', '-e', "OPENAI_API_BASE_URL=http://host.docker.internal:$LocalPort/v1")
    foreach ($v in 'OFFLINE_MODE=True', 'RAG_EMBEDDING_ENGINE=openai', 'BYPASS_EMBEDDING_AND_RETRIEVAL=True', 'WEBUI_AUTH=False', 'ENABLE_PERSISTENT_CONFIG=False',
      'ENABLE_OLLAMA_API=False', "DEFAULT_MODELS=$Model", 'ENABLE_TITLE_GENERATION=False', 'ENABLE_TAGS_GENERATION=False', 'ENABLE_FOLLOW_UP_GENERATION=False',
      'ENABLE_AUTOCOMPLETE_GENERATION=False') { $run += '-e', $v }
    $run += $Image
    & docker @run | Out-Null
    $code = $LASTEXITCODE
    Remove-Item Env:OPENAI_API_KEY
    if ($code -ne 0) { throw 'docker run failed.' }
    $up = $false
    for ($i = 0; $i -lt 120 -and -not $up; $i++) {
      try { $null = Invoke-RestMethod "http://localhost:$WebPort/api/version" -TimeoutSec 3; $up = $true } catch { Start-Sleep 2 }
    }
    if ($up) { Start-Process "http://localhost:$WebPort" } else { Write-Warning "Open WebUI does not answer (docker logs $Name). The API below works." }
  }

  Write-Host ''
  Write-Host "READY until about $End (cluster time). Keep this window open."
  Write-Host "  Base URL, from Docker (Open WebUI, Resmat):  http://host.docker.internal:$LocalPort/v1"
  Write-Host "  Base URL, from this PC:                      http://127.0.0.1:$LocalPort/v1"
  Write-Host "  Model:                                       $Model"
  if ($Key -eq $Want) { Write-Host '  API key:                                     rccs-llm copykey   (same key every time)' }
  else { Write-Warning 'This server was already running with another API key. To use yours: Ctrl+C, "rccs-llm stop", then "rccs-llm start".' }
  if ($WebUI) { Write-Host "  Open WebUI:                                  http://localhost:$WebPort" }
  Write-Host 'Ctrl+C closes the tunnel only; "rccs-llm stop" gives the node back.'
  try { [Console]::Beep(880, 300) } catch { }

  $n = 0
  while ($true) {
    Start-Sleep 5
    $n++
    if (-not $tunnel.HasExited -and $n % 6) { continue }        # every 30 s, or at once when the tunnel is gone
    if (-not $tunnel.HasExited -and (Test-Server)) { continue }
    if (Test-JobEnded) { Write-Host "$(Get-Date -Format HH:mm:ss) The server job has ended. Run rccs-llm start for a new one."; break }
    if ($tunnel.HasExited) { Write-Host "$(Get-Date -Format HH:mm:ss) tunnel lost, reconnecting"; $tunnel = Start-Tunnel }
  }
}
finally { if ($tunnel -and -not $tunnel.HasExited) { $tunnel.Kill() } }
