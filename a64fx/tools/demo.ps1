# Demo: llama-server (Qwen4-35B-A3B) on one FX700 node behind Open WebUI on this laptop.
#   .\demo.ps1 start [-Hours 8]    server job, SSH tunnel, a separate Open WebUI at http://localhost:3001; keep the window open
#   .\demo.ps1 status              the server job
#   .\demo.ps1 stop                ends the server job and removes the demo container (its chats are kept in a volume)
# Running "start" again picks up the running server. Your usual Open WebUI (port 3000) is not touched.
param(
  [ValidateSet('start','status','stop')][string]$Action = 'start',
  [int]$Hours = 8,
  [string]$SshKey = 'C:\.ssh\rccs_cloud',
  [string]$Login = 'satoshi.matsuoka@login.cloud.r-ccs.riken.jp',
  [int]$LocalPort = 8090,
  [int]$WebPort = 3001
)
$ErrorActionPreference = 'Stop'
$Name = 'open-webui-demo'
if (-not (Test-Path $SshKey)) { throw "SSH key $SshKey not found. Pass the right path: -SshKey C:\path\to\key" }
$SshOpt = @('-i', $SshKey, '-o', 'IdentitiesOnly=yes', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=4')
$Remote = 'bash -l ~/llama-sdot/a64fx/jobs/demo.sh'

if ($Action -eq 'status') { & ssh @SshOpt $Login "$Remote status"; return }
if ($Action -eq 'stop') {
  & ssh @SshOpt $Login "$Remote stop"
  & docker rm -f $Name | Out-Null
  Write-Host 'Demo stopped.'; return
}

# fail on local problems before a node is taken
& docker version --format '{{.Server.Version}}' | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Docker is not running. Start Docker Desktop and run this again.' }
$Image = & docker ps -a --filter 'name=^open-webui$' --format '{{.Image}}'
if (-not $Image) { $Image = 'ghcr.io/open-webui/open-webui:main' }

Write-Host "[1/4] Server on an FX700 node ($Hours h). Waits for a free node, then loads the model."
$line = & ssh @SshOpt $Login "$Remote start $Hours" | Where-Object { $_ -like 'DEMO *' } | Select-Object -Last 1
if (-not $line) { throw 'The server did not start; see the messages above.' }
$null, $Addr, $Port, $Key, $Job, $End = $line.Trim() -split ' '
Write-Host "      job $Job, runs until about $End (cluster time)"

function Start-Tunnel {
  $a = $SshOpt + @('-o', 'ExitOnForwardFailure=yes', '-N', '-L', "127.0.0.1:${LocalPort}:${Addr}:${Port}", $Login)
  Start-Process ssh -ArgumentList $a -NoNewWindow -PassThru
}
function Test-Server {
  try { $null = Invoke-RestMethod "http://127.0.0.1:$LocalPort/health" -TimeoutSec 5; $true } catch { $false }
}

Write-Host '[2/4] SSH tunnel'
$tunnel = Start-Tunnel
try {
  for ($i = 0; $i -lt 60 -and -not (Test-Server); $i++) {
    if ($tunnel.HasExited) { throw "The tunnel ended. Is port $LocalPort in use? Try -LocalPort 8091" }
    Start-Sleep 1
  }
  if (-not (Test-Server)) { throw 'No answer from the server through the tunnel.' }

  Write-Host '[3/4] Test request'
  $body = @{ model = 'qwen4-35b-a3b'; max_tokens = 64; messages = @(@{ role = 'user'; content = 'Say hello in one sentence.' }) } | ConvertTo-Json -Depth 5
  $r = Invoke-RestMethod "http://127.0.0.1:$LocalPort/v1/chat/completions" -Method Post -ContentType 'application/json' -Headers @{ Authorization = "Bearer $Key" } -Body $body -TimeoutSec 120
  if ($r.timings) { Write-Host ('      {0:N0} tokens per second' -f $r.timings.predicted_per_second) } else { Write-Host '      answered' }

  Write-Host "[4/4] Open WebUI ($Image)"
  $old = & docker ps -aq --filter "name=^$Name$"
  if ($old) { & docker rm -f $Name | Out-Null }
  $env:OPENAI_API_KEY = $Key      # passed by name, so the key is not on a command line
  $run = @('run', '-d', '--name', $Name, '-p', "127.0.0.1:${WebPort}:8080", '--add-host=host.docker.internal:host-gateway',
    '-v', "${Name}:/app/backend/data", '-e', 'OPENAI_API_KEY', '-e', "OPENAI_API_BASE_URL=http://host.docker.internal:$LocalPort/v1",
    '-e', 'OFFLINE_MODE=True', '-e', 'RAG_EMBEDDING_ENGINE=openai', '-e', 'BYPASS_EMBEDDING_AND_RETRIEVAL=True', '-e', 'WEBUI_AUTH=False', '-e', 'ENABLE_PERSISTENT_CONFIG=False', '-e', 'ENABLE_OLLAMA_API=False', '-e', 'DEFAULT_MODELS=qwen4-35b-a3b',
    '-e', 'ENABLE_TITLE_GENERATION=False', '-e', 'ENABLE_TAGS_GENERATION=False', '-e', 'ENABLE_FOLLOW_UP_GENERATION=False',
    '-e', 'ENABLE_AUTOCOMPLETE_GENERATION=False', $Image)
  & docker @run | Out-Null
  $code = $LASTEXITCODE
  Remove-Item Env:OPENAI_API_KEY
  if ($code -ne 0) { throw 'docker run failed.' }
  $up = $false
  for ($i = 0; $i -lt 120 -and -not $up; $i++) {
    try { $null = Invoke-RestMethod "http://localhost:$WebPort/api/version" -TimeoutSec 3; $up = $true } catch { Start-Sleep 2 }
  }
  if (-not $up) { throw "Open WebUI does not answer. See: docker logs $Name" }
  Start-Process "http://localhost:$WebPort"
  Write-Host ''
  Write-Host "READY: http://localhost:$WebPort   Keep this window open. Ctrl+C closes the tunnel; '.\demo.ps1 stop' ends the server."

  while ($true) {
    Start-Sleep 3
    if ($tunnel.HasExited) {
      Write-Host "$(Get-Date -Format HH:mm:ss) tunnel lost, reconnecting"
      $tunnel = Start-Tunnel
      Start-Sleep 5
    }
  }
}
finally { if ($tunnel -and -not $tunnel.HasExited) { $tunnel.Kill() } }
