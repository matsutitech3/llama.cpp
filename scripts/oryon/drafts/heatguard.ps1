# Kills the test server (by its port) as soon as a sensor nears the point where Windows forces a shutdown. Ends with its parent.
param([int]$Port, [int]$Parent, [string]$Log)
while (Get-Process -Id $Parent -ErrorAction SilentlyContinue) {
  $z = @{}; Get-CimInstance Win32_PerfFormattedData_Counters_ThermalZoneInformation | ForEach-Object { $z[($_.Name -replace '.*\.', '')] = $_.HighPrecisionTemperature / 10 - 273.15 }
  $o = ($z.GetEnumerator() | Where-Object { $_.Key -notin 'TZ37', 'TZ33' } | Measure-Object Value -Maximum).Maximum
  [IO.File]::AppendAllText($Log, ("{0:HH:mm:ss},{1:n1},{2:n1},{3:n1}`r`n" -f (Get-Date), $z.TZ37, $z.TZ33, $o))
  if ($z.TZ37 -ge 93 -or $z.TZ33 -ge 93 -or $o -ge 103) {
    [IO.File]::WriteAllText("$Log.stop", ('TZ37 {0:n1} TZ33 {1:n1} others {2:n1}' -f $z.TZ37, $z.TZ33, $o))
    Get-CimInstance Win32_Process -Filter "Name='llama-server.exe'" | Where-Object { $_.CommandLine -match "--port $Port( |$)" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
  }
  Start-Sleep 2
}
