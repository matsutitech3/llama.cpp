# llama-core-switch.ps1 -- small window with one big ON/OFF button. ON: Word, Excel, Chrome, ... are pinned to the 6 slow cores
# (mask 0x3f) so the 12 prime cores are left to the decode engine; OFF (or closing the window): everything is restored.
# Drag the window edges to make it as small as you like (down to a tiny ON/OFF square). Minimize hides it in the tray (double-click the tray icon to bring it back, right-click for Toggle / Exit).
# Start it with llama-core-switch.cmd. Only your own processes are touched; llama-*.exe never.
# The 'Apps...' button (or tray menu > Edit app list) opens a picker: choose from the programs running now, or type a name or a wildcard (Dropbox*), and save.
# The list lives in llama-core-switch-apps.txt next to this script and is re-read every 3 s. See docs/oryon/CORE-SWITCH.md.
param(
  [string]$Mask = '0x3f',
  [switch]$StartOn,
  [string[]]$Apps = @('WINWORD','EXCEL','POWERPNT','OUTLOOK','ONENOTE','olk','Teams','ms-teams','chrome','msedge','firefox','Code','Slack','Zoom','AcroRd32','Acrobat','Notion','Spotify')
)
# default mask = the non-prime (performance) cores written by oryon-setup.ps1; falls back to 0x3f (cores 0-5, the tested X2 Elite Extreme)
if (-not $PSBoundParameters.ContainsKey('Mask')) { try { $cp = Join-Path $(if ($env:ORYON_HOME) { $env:ORYON_HOME } else { Join-Path $env:USERPROFILE 'oryon' }) 'oryon.json'; if (Test-Path $cp) { $c = Get-Content $cp -Raw | ConvertFrom-Json; if ($c.other_mask) { $Mask = $c.other_mask } } } catch { } }
$logFile = Join-Path $PSScriptRoot 'llama-core-switch.log'
function Log($m) { try { Add-Content -Path $logFile -Value ('{0} [{1}] {2}' -f (Get-Date -Format 'MM-dd HH:mm:ss'), $PID, $m) } catch { } }
Log 'start'
trap { Log ('ERROR: ' + $_.Exception.Message + ' (line ' + $_.InvocationInfo.ScriptLineNumber + ')'); continue }
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
[System.Windows.Forms.Application]::SetUnhandledExceptionMode([System.Windows.Forms.UnhandledExceptionMode]::CatchException)
[System.Windows.Forms.Application]::add_ThreadException({ param($s, $e) Log ('UI ERROR: ' + $e.Exception.Message) })
[System.Windows.Forms.Application]::EnableVisualStyles()
$slow = [IntPtr][Convert]::ToInt64($Mask, 16)
$slowL = $slow.ToInt64()
$orig = @{}
$appsFile = Join-Path $PSScriptRoot 'llama-core-switch-apps.txt'
function Get-Apps {
  if (Test-Path $appsFile) {
    $l = @(Get-Content $appsFile -ErrorAction SilentlyContinue | ForEach-Object { $_.Trim() } | Where-Object { $_ -and -not $_.StartsWith('#') })
    if ($l.Count) { return $l }
  }
  return $Apps
}
# A previous instance (for example one hidden in the tray) is replaced, so relaunching always brings the window back.
foreach ($o in @(Get-CimInstance Win32_Process -Filter "Name='powershell.exe'" | Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -like '*llama-core-switch.ps1*' })) {
  Log ('replacing old instance ' + $o.ProcessId)
  Stop-Process -Id $o.ProcessId -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Milliseconds 700
# free any app that a replaced instance left pinned to the slow cores
$allMask = [int64]([Math]::Pow(2, [Environment]::ProcessorCount) - 1)
foreach ($p in @(Get-Process -Name (Get-Apps) -ErrorAction SilentlyContinue)) {
  try { if ($p.ProcessorAffinity.ToInt64() -eq $slowL) { $p.ProcessorAffinity = [IntPtr]$allMask; $p.PriorityClass = 'Normal' } } catch { }
}
# the switch itself runs on the slow cores at low priority, whether ON or OFF
try { $me = [System.Diagnostics.Process]::GetCurrentProcess(); $me.ProcessorAffinity = $slow; $me.PriorityClass = 'BelowNormal'; Log ('own affinity ' + $me.ProcessorAffinity) } catch { Log ('own affinity error: ' + $_.Exception.Message) }
$script:on = $false
$script:n = 0
$script:logged = @{}

function Push-Apps {
  $c = 0
  # an app removed from the list while the switch is ON goes back to all cores
  $names = @(Get-Apps)
  foreach ($k in @($orig.Keys)) {
    try {
      $q = Get-Process -Id $k -ErrorAction Stop; $keep = $false
      foreach ($n in $names) { if ($q.Name -like $n) { $keep = $true; break } }
      if (-not $keep) { $q.ProcessorAffinity = $orig[$k]; $q.PriorityClass = 'Normal'; [void]$orig.Remove($k); Log ('released ' + $q.Name + ' (removed from the list)') }
    } catch { [void]$orig.Remove($k) }
  }
  foreach ($p in @(Get-Process -Name (Get-Apps) -ErrorAction SilentlyContinue)) {
    try {
      if (-not $orig.ContainsKey($p.Id)) { $orig[$p.Id] = $p.ProcessorAffinity }
      if ($p.ProcessorAffinity.ToInt64() -ne $slowL) { $p.ProcessorAffinity = $slow; $p.PriorityClass = 'BelowNormal' }
      $c++
      if (-not $script:logged.ContainsKey($p.Name)) { $script:logged[$p.Name] = 1; Log ('pinned ' + $p.Name + ' (' + $p.Id + ') now 0x' + $p.ProcessorAffinity.ToInt64().ToString('x')) }
    } catch {
      if (-not $script:logged.ContainsKey($p.Name)) { $script:logged[$p.Name] = 1; Log ('CANNOT pin ' + $p.Name + ' (' + $p.Id + '): ' + $_.Exception.Message) }
    }
  }
  $script:n = $c
}
function Restore-Apps {
  foreach ($k in @($orig.Keys)) {
    try { $p = Get-Process -Id $k -ErrorAction Stop; $p.ProcessorAffinity = $orig[$k]; $p.PriorityClass = 'Normal' } catch { }
  }
  $orig.Clear(); $script:n = 0
}
function Llama-Running { [bool](Get-Process llama-server, llama-bench, llama-perplexity, llama-completion -ErrorAction SilentlyContinue) }

function Get-AppsHeader {
  $h = @()
  if (Test-Path $appsFile) { $h = @(Get-Content $appsFile -ErrorAction SilentlyContinue | Where-Object { $_.Trim().StartsWith('#') }) }
  if (-not $h.Count) { $h = @('# llama-core-switch app list: one process name per line (no .exe), wildcards allowed. Edited with the Apps... button; re-read every 3 s while the switch is ON.') }
  return $h
}
function Fill-Running {
  $d = $script:dl
  $d.lv.BeginUpdate(); $d.lv.Items.Clear()
  $groups = @(Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Id -ne $PID -and $_.Id -ne 0 -and $_.Id -ne 4 -and $_.Name -notlike 'llama-*' } | Group-Object Name)
  $rows = foreach ($g in $groups) {
    $t = ($g.Group | Where-Object { $_.MainWindowTitle } | Select-Object -First 1).MainWindowTitle
    [pscustomobject]@{ Name = $g.Name; N = $g.Count; Title = [string]$t; Win = [bool]$t; MB = [int](($g.Group | Measure-Object WorkingSet64 -Sum).Sum / 1MB) }
  }
  $f = $d.filter.Text.Trim()
  $rows = @($rows | Where-Object { ($d.bg.Checked -or $_.Win) -and (-not $f -or $_.Name -like "*$f*" -or $_.Title -like "*$f*") } | Sort-Object @{ Expression = 'Win'; Descending = $true }, @{ Expression = 'MB'; Descending = $true })
  foreach ($r in $rows) {
    $it = New-Object System.Windows.Forms.ListViewItem($r.Name)
    [void]$it.SubItems.Add([string]$r.N); [void]$it.SubItems.Add([string]$r.MB); [void]$it.SubItems.Add($r.Title)
    [void]$d.lv.Items.Add($it)
  }
  $d.lv.EndUpdate()
}
function Add-ToList([string]$name) {
  $n = $name.Trim(); if ($n -match '\.exe$') { $n = $n.Substring(0, $n.Length - 4) }
  if (-not $n) { return }
  foreach ($e in $script:dl.list.Items) { if ([string]$e -ieq $n) { return } }
  [void]$script:dl.list.Items.Add($n)
}
function Edit-AppList {
  if ($script:dl -and $script:dl.form -and -not $script:dl.form.IsDisposed) { $script:dl.form.Activate(); return }
  $f = New-Object System.Windows.Forms.Form
  $f.Text = 'Apps pinned to the slow cores'; $f.ClientSize = New-Object System.Drawing.Size(900, 540); $f.MinimumSize = New-Object System.Drawing.Size(720, 420)
  $f.StartPosition = 'CenterScreen'; $f.TopMost = $true
  $font = New-Object System.Drawing.Font('Segoe UI', 9); $f.Font = $font
  $d = @{ form = $f }; $script:dl = $d
  $lbl1 = New-Object System.Windows.Forms.Label; $lbl1.Text = 'Running now (programs with a window first). Select and press Add, or double-click:'; $lbl1.SetBounds(10, 8, 520, 20)
  $d.filter = New-Object System.Windows.Forms.TextBox; $d.filter.SetBounds(10, 32, 200, 24)
  $d.bg = New-Object System.Windows.Forms.CheckBox; $d.bg.Text = 'include background processes'; $d.bg.SetBounds(220, 33, 220, 22)
  $btnRef = New-Object System.Windows.Forms.Button; $btnRef.Text = 'Refresh'; $btnRef.SetBounds(450, 31, 80, 26)
  $d.lv = New-Object System.Windows.Forms.ListView; $d.lv.View = 'Details'; $d.lv.FullRowSelect = $true; $d.lv.MultiSelect = $true; $d.lv.HideSelection = $false
  [void]$d.lv.Columns.Add('Process', 130); [void]$d.lv.Columns.Add('Count', 48); [void]$d.lv.Columns.Add('MB', 56); [void]$d.lv.Columns.Add('Window title', 250)
  $d.lv.SetBounds(10, 62, 520, 400)
  $btnAdd = New-Object System.Windows.Forms.Button; $btnAdd.Text = 'Add >'; $btnAdd.SetBounds(540, 180, 70, 30)
  $btnDel = New-Object System.Windows.Forms.Button; $btnDel.Text = '< Remove'; $btnDel.SetBounds(540, 220, 70, 30)
  $lbl2 = New-Object System.Windows.Forms.Label; $lbl2.Text = 'Pinned list (process names, wildcards allowed):'; $lbl2.SetBounds(620, 8, 270, 20)
  $d.list = New-Object System.Windows.Forms.ListBox; $d.list.SelectionMode = 'MultiExtended'; $d.list.SetBounds(620, 32, 270, 394)
  $d.manual = New-Object System.Windows.Forms.TextBox; $d.manual.SetBounds(620, 436, 190, 24)
  $btnMan = New-Object System.Windows.Forms.Button; $btnMan.Text = 'Add name'; $btnMan.SetBounds(815, 435, 75, 26)
  $btnSave = New-Object System.Windows.Forms.Button; $btnSave.Text = 'Save'; $btnSave.SetBounds(620, 490, 80, 30)
  $btnCancel = New-Object System.Windows.Forms.Button; $btnCancel.Text = 'Cancel'; $btnCancel.SetBounds(710, 490, 80, 30)
  $btnOpen = New-Object System.Windows.Forms.Button; $btnOpen.Text = 'Open file'; $btnOpen.SetBounds(800, 490, 90, 30)
  $note = New-Object System.Windows.Forms.Label; $note.SetBounds(10, 470, 600, 52)
  $note.Text = "Saved changes apply within 3 seconds. Programs that show no Window title run in the background. Windows services and other users' programs can only be pinned when this tool runs as administrator. llama-*.exe is never touched."
  foreach ($c in @($lbl1, $d.filter, $d.bg, $btnRef, $d.lv, $btnAdd, $btnDel, $lbl2, $d.list, $d.manual, $btnMan, $btnSave, $btnCancel, $btnOpen, $note)) { $f.Controls.Add($c) }
  # anchors so the dialog can be resized
  $d.lv.Anchor = 'Top,Bottom,Left'; $d.list.Anchor = 'Top,Bottom,Right'; $lbl2.Anchor = 'Top,Right'; $d.manual.Anchor = 'Bottom,Right'; $btnMan.Anchor = 'Bottom,Right'
  foreach ($c in @($btnSave, $btnCancel, $btnOpen)) { $c.Anchor = 'Bottom,Right' }; $note.Anchor = 'Bottom,Left'; $btnAdd.Anchor = 'Right'; $btnDel.Anchor = 'Right'
  foreach ($a in @(Get-Apps)) { [void]$d.list.Items.Add($a) }
  $addSel = { foreach ($it in @($script:dl.lv.SelectedItems)) { Add-ToList $it.Text } }
  $btnAdd.Add_Click($addSel); $d.lv.Add_DoubleClick($addSel)
  $btnDel.Add_Click({ foreach ($e in @($script:dl.list.SelectedItems)) { $script:dl.list.Items.Remove($e) } })
  $btnMan.Add_Click({ Add-ToList $script:dl.manual.Text; $script:dl.manual.Text = '' })
  $d.manual.Add_KeyDown({ param($s, $e) if ($e.KeyCode -eq 'Return') { Add-ToList $script:dl.manual.Text; $script:dl.manual.Text = ''; $e.SuppressKeyPress = $true } })
  $btnRef.Add_Click({ Fill-Running }); $d.bg.Add_CheckedChanged({ Fill-Running }); $d.filter.Add_TextChanged({ Fill-Running })
  $btnCancel.Add_Click({ $script:dl.form.Close() })
  $btnOpen.Add_Click({ if (-not (Test-Path $appsFile)) { Set-Content -Path $appsFile -Value (Get-AppsHeader) }; Start-Process notepad.exe $appsFile })
  $btnSave.Add_Click({
    try {
      $lines = @(Get-AppsHeader) + @($script:dl.list.Items | ForEach-Object { [string]$_ })
      Set-Content -Path $appsFile -Value $lines -Encoding ASCII
      Log ('app list saved: ' + (($script:dl.list.Items | ForEach-Object { [string]$_ }) -join ','))
      $script:dl.form.Close(); Tick
    } catch { [System.Windows.Forms.MessageBox]::Show('Could not save: ' + $_.Exception.Message) | Out-Null; Log ('save error: ' + $_.Exception.Message) }
  })
  Fill-Running
  [void]$f.Show()
}

$form = New-Object System.Windows.Forms.Form
$form.Text = 'llama cores'; $form.ClientSize = New-Object System.Drawing.Size(220, 140)
$form.MinimumSize = New-Object System.Drawing.Size(60, 40)
$form.StartPosition = 'CenterScreen'; $form.TopMost = $true; $form.FormBorderStyle = 'SizableToolWindow'
$btn = New-Object System.Windows.Forms.Button
$btn.Dock = 'Fill'; $btn.FlatStyle = 'Flat'; $btn.FlatAppearance.BorderSize = 0
$lbl = New-Object System.Windows.Forms.Label
$lbl.Dock = 'Bottom'; $lbl.Height = 22; $lbl.TextAlign = 'MiddleCenter'
$lbl.Font = New-Object System.Drawing.Font('Segoe UI', 8)
$chk = New-Object System.Windows.Forms.CheckBox
$chk.Dock = 'Bottom'; $chk.Height = 22; $chk.Text = 'only while llama is running'
$chk.Font = New-Object System.Drawing.Font('Segoe UI', 8)
$btnApps = New-Object System.Windows.Forms.Button
$btnApps.Dock = 'Bottom'; $btnApps.Height = 24; $btnApps.Text = 'Apps...  (edit / pick)'
$btnApps.Font = New-Object System.Drawing.Font('Segoe UI', 8)
$form.Controls.Add($btn); $form.Controls.Add($lbl); $form.Controls.Add($chk); $form.Controls.Add($btnApps)
function Fit-Ui {
  # below about 120 px of height only the button is shown; the button text scales with the window
  $big = $form.ClientSize.Height -ge 120 -and $form.ClientSize.Width -ge 150
  $lbl.Visible = $big; $chk.Visible = $big; $btnApps.Visible = $big
  $h = [Math]::Max(1, $form.ClientSize.Height - $(if ($big) { 68 } else { 0 }))
  $sz = [Math]::Max(6, [Math]::Min([Math]::Min($h * 0.45, $form.ClientSize.Width * 0.3), 60))
  $btn.Font = New-Object System.Drawing.Font('Segoe UI', [single]$sz, [System.Drawing.FontStyle]::Bold)
}

$tray = New-Object System.Windows.Forms.NotifyIcon
$tray.Icon = [System.Drawing.SystemIcons]::Application; $tray.Visible = $true
$menu = New-Object System.Windows.Forms.ContextMenuStrip
$miToggle = $menu.Items.Add('Toggle'); $miApps = $menu.Items.Add('Edit app list...'); $miReset = $menu.Items.Add('Reset window (size and position)'); $miExit = $menu.Items.Add('Exit')
$tray.ContextMenuStrip = $menu

function Update-Ui {
  if ($script:on) {
    $btn.Text = 'ON'; $btn.BackColor = [System.Drawing.Color]::FromArgb(60, 170, 80); $btn.ForeColor = [System.Drawing.Color]::White
    if ($chk.Checked -and -not (Llama-Running)) { $lbl.Text = 'armed: waiting for llama to start' }
    else { $lbl.Text = "$($script:n) app process(es) on cores 0-5 ($Mask)" }
  } else {
    $btn.Text = 'OFF'; $btn.BackColor = [System.Drawing.Color]::FromArgb(200, 200, 200); $btn.ForeColor = [System.Drawing.Color]::Black
    $lbl.Text = 'apps run on all cores'
  }
  $form.Text = "llama cores: $($btn.Text)"
  $tray.Text = "llama core switch: $($btn.Text)"
}
function Tick {
  if ($script:on) {
    if ($chk.Checked -and -not (Llama-Running)) { if ($orig.Count) { Restore-Apps } }
    else { Push-Apps }
  }
  Update-Ui
}
function Toggle {
  $script:on = -not $script:on; $script:logged = @{}; Log ('switch ' + $(if ($script:on) { 'ON' } else { 'OFF' }) + ' elevated=' + ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator))
  if ($script:on) { Push-Apps } else { Restore-Apps }
  Tick
}
$btn.Add_Click({ if ($script:dragged) { $script:dragged = $false } else { Toggle } })
# drag the window by the button or the label: hold the right mouse button (or the left one and move more than 6 px) and move
$script:dragStart = $null; $script:dragged = $false
$dragDown = { param($s, $e) try { $script:dragStart = $s.PointToScreen($e.Location); $script:formStart = $form.Location; $script:dragged = $false; Log ('down ' + $e.Button) } catch { Log ('down error: ' + $_) } }
$dragMove = {
  param($s, $e)
  try {
  if ($null -eq $script:dragStart) { return }
  $p = $s.PointToScreen($e.Location)
  $dx = $p.X - $script:dragStart.X; $dy = $p.Y - $script:dragStart.Y
  if ($e.Button -eq [System.Windows.Forms.MouseButtons]::Right -or ($e.Button -eq [System.Windows.Forms.MouseButtons]::Left -and ([Math]::Abs($dx) + [Math]::Abs($dy)) -gt 6)) {
    if (-not $script:dragged) { Log ('drag start ' + $e.Button) }
    $script:dragged = $true
    $form.Location = [System.Drawing.Point]::new($script:formStart.X + $dx, $script:formStart.Y + $dy)
  }
  } catch { Log ('move error: ' + $_) }
}
$dragUp = { $script:dragStart = $null }
foreach ($c in @($btn, $lbl)) { $c.Add_MouseDown($dragDown); $c.Add_MouseMove($dragMove); $c.Add_MouseUp($dragUp) }
$resetWin = { $form.WindowState = 'Normal'; $form.ClientSize = New-Object System.Drawing.Size(220, 140); $form.StartPosition = 'Manual'; $form.Location = [System.Drawing.Point]::new(200, 200); $form.Show(); $form.Activate() }
$miReset.Add_Click($resetWin)
$miToggle.Add_Click({ Toggle })
$miApps.Add_Click({ Edit-AppList })
$btnApps.Add_Click({ Edit-AppList })
$tray.Add_DoubleClick({ $form.Show(); $form.WindowState = 'Normal'; $form.Activate() })
$form.Add_Resize({ if ($form.WindowState -eq 'Minimized') { $form.Hide() } else { Fit-Ui } })
$chk.Add_CheckedChanged({ Tick })
$timer = New-Object System.Windows.Forms.Timer
$timer.Interval = 3000
$timer.Add_Tick({ Tick })
$exit = { Restore-Apps; $tray.Visible = $false; $tray.Dispose(); $timer.Stop(); [System.Windows.Forms.Application]::Exit() }
$miExit.Add_Click($exit)
$form.Add_FormClosing({ try { Restore-Apps; $tray.Visible = $false; $tray.Dispose() } catch { Log ('close error: ' + $_.Exception.Message) } })

if ($StartOn) { $script:on = $true; Push-Apps }
Fit-Ui
Update-Ui
$timer.Start()
Log 'window up'
[System.Windows.Forms.Application]::Run($form)
Log 'exit'
[Environment]::Exit(0)
