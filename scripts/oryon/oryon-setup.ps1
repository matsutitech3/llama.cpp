<#
  oryon-setup.ps1 -- detect the laptop, say whether this setup suits it, and write the config the other oryon-* scripts use.
    powershell -ExecutionPolicy Bypass -File .\oryon-setup.ps1 -ReportOnly                 # detect and report, change nothing (1 second)
    powershell -ExecutionPolicy Bypass -File .\oryon-setup.ps1 -BuildZip C:\dl\oryon-win-arm64.zip -Model D:\models\Qwen4-35B-A3B-iq4nl-d4.gguf
  Writes <Home>\oryon.json, extracts the build into <Home>\bin and copies the core switch into <Home>\core-switch. <Home> is $env:ORYON_HOME, default %USERPROFILE%\oryon.
  Nothing is downloaded. The install kit holds the build zip next to this script, where it is found by itself; get the model
  with oryon-make-model.ps1 (or copy a finished Qwen4-35B-A3B-iq4nl-d4.gguf).
#>
param(
  [switch]$ReportOnly,
  [string]$BuildZip = '',
  [string]$Model = '',
  [int]$Threads = 0,            # decode threads; default = number of prime cores
  [string]$Mask = '',           # decode affinity mask; default = prime cores
  [int]$Port = 8082,
  [string]$Drafter = '',        # MTP drafter for oryon-serve.ps1 -Code
  [int]$Ctx = 0,                # context, slots, batch and prompt cache: default = chosen from the RAM size
  [int]$Slots = 0,
  [int]$Ub = 0,
  [int]$CacheRamMiB = -1,
  [ValidateSet('auto', 'on', 'off')][string]$Stream = 'auto',   # experts on the SSD: auto = on below 22 GB of RAM (IQ2_S file)
  [switch]$SwitchShortcut,      # put a 'llama cores' shortcut for the core switch on the desktop
  [switch]$AdminShortcut,       # the same, started as administrator (can also move system services)
  [switch]$Force                # no longer needed: nothing is refused
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'oryon-lib.ps1')
$hw = Get-OryonHardware
$t = Get-OryonTier $hw
Write-Host ''
Write-Host "CPU    : $($hw.CpuName)  [part $($hw.Part), family $($hw.Family), $($hw.Logical) logical processors]"
Write-Host "GPU    : $($hw.GpuName)  [$($hw.GpuPart)]"
Write-Host "RAM    : $($hw.RamGB) GB"
if ($hw.SameClass) { Write-Host "Cores  : all $($hw.Logical) processors report one efficiency class (no prime/performance split)" }
else {
  Write-Host ("Prime  : {0} cores  cpus {1}  mask {2}" -f $hw.PrimeCpus.Count, ($hw.PrimeCpus -join ','), $hw.PrimeMask)
  Write-Host ("Other  : {0} cores  cpus {1}  mask {2}" -f $hw.OtherCpus.Count, ($hw.OtherCpus -join ','), $hw.OtherMask)
}
Write-Host ''
Write-Host "Support: $($t.Tier.ToUpper())"
foreach ($n in $t.Notes) { Write-Host "  - $n" }
Write-Host ''
if (-not (Test-Path "$env:SystemRoot\System32\OpenCL.dll")) { Write-Warning 'OpenCL.dll is not in System32: install the Qualcomm Adreno GPU driver (or the OpenCL and Vulkan Compatibility Pack from the Microsoft Store) before running.' }
$pm = $(if ($Mask) { $Mask } else { $hw.PrimeMask })
$th = $(if ($Threads -gt 0) { $Threads } elseif ($hw.SameClass) { [math]::Max(1, $hw.Logical - 2) } else { $hw.PrimeCpus.Count })
Write-Host "Decode : -t $th -C $pm --cpu-strict 1  (change with -Threads / -Mask)"
$fit = Get-OryonFit $(if ($Stream -eq 'on') { 16 } else { $hw.RamGB }) (Get-OryonWeightsGB $Model)
$useStream = ($Stream -ne 'off') -and [bool]$fit.Stream
if ($Stream -eq 'on' -and -not $useStream) { Write-Warning 'Streaming from the SSD works with the IQ2_S file only (oryon-tune-model.ps1 -Build IQ2_S -Original): left off.'; $fit = Get-OryonFit $hw.RamGB (Get-OryonWeightsGB $Model) }
if ($Ctx -le 0) { $Ctx = $fit.Ctx }; if ($Slots -le 0) { $Slots = $fit.Slots }; if ($Ub -le 0) { $Ub = $fit.Ub }; if ($CacheRamMiB -lt 0) { $CacheRamMiB = $fit.CacheRamMiB }
Write-Host "Memory : context $Ctx, $Slots chat(s) at once, batch $Ub, prompt cache $CacheRamMiB MiB"
Write-Host "  - $($fit.Note)"
if ($ReportOnly) { return }

$home_ = Get-OryonHome
New-Item -ItemType Directory -Force -Path $home_, (Join-Path $home_ 'bin'), (Join-Path $home_ 'models') | Out-Null
if (-not $BuildZip) { $BuildZip = "$((Get-ChildItem (Join-Path $PSScriptRoot 'oryon-win-arm64-*.zip') -ErrorAction SilentlyContinue | Select-Object -First 1).FullName)" }   # the kit has it next to this script
if ($BuildZip) {
  if (-not (Test-Path $BuildZip)) { throw "Build zip not found: $BuildZip" }
  Expand-Archive -Path $BuildZip -DestinationPath (Join-Path $home_ 'bin') -Force
  Write-Host ('SHA256 llama-server.exe: ' + (Get-FileHash (Join-Path $home_ 'bin\llama-server.exe')).Hash)
}
# the core switch: moves other programs to the non-prime cores. An existing app list is kept.
$sw = Join-Path $home_ 'core-switch'; $swSrc = Join-Path $PSScriptRoot 'core-switch'
if ($hw.SameClass) { Write-Host 'Core switch: not installed (this chip has no separate prime cores).' }
elseif (Test-Path $swSrc) {
  New-Item -ItemType Directory -Force -Path $sw | Out-Null
  foreach ($f in 'llama-core-switch.ps1', 'llama-core-switch.cmd', 'llama-core-switch.ico') { Copy-Item (Join-Path $swSrc $f) $sw -Force }
  if (-not (Test-Path (Join-Path $sw 'llama-core-switch-apps.txt'))) { Copy-Item (Join-Path $swSrc 'llama-core-switch-apps.txt') $sw }
  if ($SwitchShortcut -or $AdminShortcut) {
    $lnk = Join-Path ([Environment]::GetFolderPath('Desktop')) 'llama cores.lnk'
    $l = (New-Object -ComObject WScript.Shell).CreateShortcut($lnk)
    $l.TargetPath = "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe"
    $l.Arguments = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$sw\llama-core-switch.ps1`""
    $l.WorkingDirectory = $sw; $l.IconLocation = "$sw\llama-core-switch.ico"; $l.Save()
    if ($AdminShortcut) { $by = [IO.File]::ReadAllBytes($lnk); $by[0x15] = $by[0x15] -bor 0x20; [IO.File]::WriteAllBytes($lnk, $by) }   # 'run as administrator' flag
    Write-Host "Core switch: $sw, shortcut: $lnk"
  } else { Write-Host "Core switch: $sw\llama-core-switch.cmd (add -SwitchShortcut for a desktop icon)" }
}
if ($Model -and -not (Test-Path $Model)) { throw "Model not found: $Model" }
if (-not $Model) { $cand = Join-Path $home_ 'models\Qwen4-35B-A3B-iq4nl-d4.gguf'; if (Test-Path $cand) { $Model = $cand } }
if (-not $Drafter) { $cand = Join-Path $home_ 'models\mtp-Qwen4-35B-A3B-Q4_K.gguf'; if (Test-Path $cand) { $Drafter = $cand } }
$cfg = [ordered]@{
  tier = $t.Tier; cpu = $hw.CpuName; part = $hw.Part; gpu = $hw.GpuName; ram_gb = $hw.RamGB
  prime_cpus = $hw.PrimeCpus; prime_mask = $hw.PrimeMask; other_cpus = $hw.OtherCpus; other_mask = $hw.OtherMask
  decode_mask = $pm; threads = $th
  bin = (Join-Path $home_ 'bin'); model = $Model; drafter = $Drafter; port = $Port; ctx = $Ctx; slots = $Slots; ub = $Ub; need_free_gb = $fit.NeedFreeGB; cache_ram_mib = $CacheRamMiB; stream = $useStream
}
Save-OryonConfig $cfg
Write-Host "Config written: $(Join-Path $home_ 'oryon.json')"
if (-not (Test-Path (Join-Path $home_ 'bin\llama-server.exe'))) { Write-Host 'Next: re-run with -BuildZip <the build zip from the install kit>.' }
if (-not $Model) { Write-Host 'Next: build the model with oryon-make-model.ps1, or re-run with -Model <path to Qwen4-35B-A3B-iq4nl-d4.gguf>.' }
Write-Host 'Then: oryon-check.ps1 (about 4 minutes) and oryon-serve.ps1.'
