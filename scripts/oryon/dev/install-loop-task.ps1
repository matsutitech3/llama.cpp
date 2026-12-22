# install-loop-task.ps1 -- run once (normal PowerShell, no admin needed): makes dev-loop.ps1 start at every logon and restart if it dies
$ErrorActionPreference = 'Stop'
$name = 'LlamaDevLoop'
$ps = (Get-Command powershell.exe).Source
$arg = '-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File C:\llama\dev-loop.ps1'
$action = New-ScheduledTaskAction -Execute $ps -Argument $arg -WorkingDirectory 'C:\llama'
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings -Force | Out-Null
Start-ScheduledTask -TaskName $name
Write-Host "Task $name installed and started. Loop log: C:\llama-dev\loop\loop.log"
Write-Host "Pause: New-Item C:\llama-dev\loop\STOP -Force   (then Disable-ScheduledTask -TaskName $name to keep it off after logon)"
Write-Host "Remove: Unregister-ScheduledTask -TaskName $name -Confirm:`$false"
