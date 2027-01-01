# oryon-lib.ps1 -- shared helpers for the oryon-* scripts (dot-sourced; changes nothing by itself).
# Hardware detection for Snapdragon X / X2 laptops, the support tier of the detected chip, and the oryon.json config.
$script:OryonHome = $(if ($env:ORYON_HOME) { $env:ORYON_HOME } else { Join-Path $env:USERPROFILE 'oryon' })
$script:OryonCfgPath = Join-Path $script:OryonHome 'oryon.json'

function Get-OryonHome { $script:OryonHome }

# Windows' own CPU-set table: efficiency class, core and cluster of every logical processor.
function Get-CpuSetRows {
  if (-not ('OryonCpuSets' -as [type])) {
    Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class OryonCpuSets {
  [DllImport("kernel32.dll", SetLastError = true)]
  static extern bool GetSystemCpuSetInformation(IntPtr info, uint len, out uint ret, IntPtr proc, uint flags);
  public static byte[] Get() {
    uint n; GetSystemCpuSetInformation(IntPtr.Zero, 0, out n, IntPtr.Zero, 0);
    IntPtr p = Marshal.AllocHGlobal((int)n);
    try {
      if (!GetSystemCpuSetInformation(p, n, out n, IntPtr.Zero, 0)) throw new System.ComponentModel.Win32Exception();
      byte[] b = new byte[n]; Marshal.Copy(p, b, 0, (int)n); return b;
    } finally { Marshal.FreeHGlobal(p); }
  }
}
'@
  }
  $b = [OryonCpuSets]::Get(); $rows = @(); $o = 0
  while ($o -lt $b.Length) {
    $size = [BitConverter]::ToUInt32($b, $o)
    if ($size -eq 0) { break }
    if ([BitConverter]::ToUInt32($b, $o + 4) -eq 0) {
      $rows += [pscustomobject]@{ Cpu = [int]$b[$o + 14]; Core = [int]$b[$o + 15]; Cluster = [int]$b[$o + 16]; Class = [int]$b[$o + 18] }
    }
    $o += $size
  }
  return @($rows | Sort-Object Cpu)
}

function ConvertTo-MaskHex($cpus) { $m = [uint64]0; foreach ($c in $cpus) { $m = $m -bor ([uint64]1 -shl [int]$c) }; return ('0x{0:x}' -f $m) }

function Get-OryonHardware {
  $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
  $gpu = @(Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'Adreno|Qualcomm' } | Select-Object -First 1)
  $ramGB = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
  # Windows reports the part without dashes ("X2E94100"); normalize to X2E-94-100
  $part = ''; if ($cpu.Name -match '\b(X[12][EP]?)-?(\d{2})-?([0-9A-Z]{3})\b') { $part = '{0}-{1}-{2}' -f $Matches[1], $Matches[2], $Matches[3] }
  $family = 'unknown'
  if ($part -match '^X2E') { $family = 'X2E' } elseif ($part -match '^X2P') { $family = 'X2P' } elseif ($part -match '^X1E') { $family = 'X1E' } elseif ($part -match '^X1P') { $family = 'X1P' } elseif ($part -match '^X1-') { $family = 'X1' }
  $gpuName = $(if ($gpu.Count -gt 0 -and $gpu[0]) { $gpu[0].Name } else { '' })
  $gpuPart = ''; if ($gpuName -match '(X[12]-\d{2})') { $gpuPart = $Matches[1] }
  $rows = @(Get-CpuSetRows)
  $top = ($rows | Measure-Object Class -Maximum).Maximum; $low = ($rows | Measure-Object Class -Minimum).Minimum
  $same = ($top -eq $low)
  if ($same) { $prime = $rows; $other = @() } else { $prime = @($rows | Where-Object { $_.Class -eq $top }); $other = @($rows | Where-Object { $_.Class -ne $top }) }
  [pscustomobject]@{
    CpuName = $cpu.Name.Trim(); Part = $part; Family = $family; Logical = $rows.Count
    GpuName = $gpuName; GpuPart = $gpuPart; RamGB = $ramGB
    SameClass = $same
    PrimeCpus = @($prime | ForEach-Object Cpu); OtherCpus = @($other | ForEach-Object Cpu)
    PrimeMask = (ConvertTo-MaskHex ($prime | ForEach-Object Cpu)); OtherMask = $(if ($other.Count) { ConvertTo-MaskHex ($other | ForEach-Object Cpu) } else { '' })
    Rows = $rows
  }
}

# Support tier of the detected chip for the Qwen4-35B-A3B iq4nl-d4 hybrid setup (33.7 GB model).
#   tested          measured by the authors (Snapdragon X2 Elite Extreme, reported by Windows as X2E-94-100, 48 GB)
#   expected        same silicon generation, same core layout; not measured here
#   untested        different core layout or GPU; the scripts run it but numbers are unknown
# The RAM does not change the tier: Get-OryonFit picks settings for it. Nothing is refused.
function Get-OryonTier($hw) {
  $notes = @()
  if ($hw.Family -eq 'X2E' -and $hw.Part -match 'X2E-94') { return [pscustomobject]@{ Tier = 'tested'; Notes = @('This is the tested chip (18 cores: 12 prime + 6 performance, Adreno X2-90, 228 GB/s).') } }
  if ($hw.Family -eq 'X2E' -and $hw.Logical -eq 18) {
    if ($hw.Part -match 'X2E-96') { $notes += 'X2 Elite Extreme like the tested X2E-94-100 (18 cores, 228 GB/s per Qualcomm); not measured here.' } else { $notes += 'Same 18-core layout as the tested chip but a 128-bit memory bus (152 GB/s instead of 228 GB/s): decode is bandwidth-bound, expect lower decode speed. Prefill should be close.' }
    return [pscustomobject]@{ Tier = 'expected'; Notes = $notes }
  }
  if ($hw.Family -eq 'X2E') { return [pscustomobject]@{ Tier = 'untested'; Notes = @("12-core X2 Elite (6 prime + 6 performance, Adreno X2-85, 152 GB/s). The scripts use $($hw.PrimeCpus.Count) decode threads on the prime cores; try more with oryon-check -Threads.") } }
  if ($hw.Family -eq 'X2P') { return [pscustomobject]@{ Tier = 'untested'; Notes = @('X2 Plus (Adreno X2-45, 152 GB/s, 6 prime cores + up to 4 performance).') } }
  if ($hw.Family -in 'X1E', 'X1P', 'X1') { return [pscustomobject]@{ Tier = 'untested'; Notes = @('First-generation Snapdragon X: all cores are the same class (no prime/performance split), Adreno X1-85/X1-45, 135 GB/s. The hybrid path has not been run on it.') } }
  return [pscustomobject]@{ Tier = 'untested'; Notes = @('Chip not recognized as a Snapdragon X part.') }
}

# Settings by RAM. The model keeps about 20.5 GB in memory; the rest is context (25.6 KB per token) and work buffers.
# $weightsGB: weights that stay in memory, for the smaller 2-bit and 3-bit files (see Get-OryonWeightsGB); 0 = the 4-bit model.
function Get-OryonFit([double]$ramGB, [double]$weightsGB = 0) {
  if ($weightsGB -gt 0 -and $weightsGB -lt 20 -and $ramGB -lt 44) {
    if ($ramGB -ge 28)            { $c = 65536; $s = 4; $u = 1024; $r = 512; $n = 'Low-bit model: 64K of context shared by 4 chats. -Ctx 131072 also fits with files up to 16.5 GB.' }
    elseif ($ramGB -lt 22 -and $weightsGB -le 15) {   # the experts stay on the SSD, the most used ones are kept in RAM
      return [pscustomobject]@{ Ctx = 32768; Slots = 1; Ub = 2048; CacheRamMiB = 0; NeedFreeGB = 9; Stream = $true; Note = 'Experimental: most of the model stays on the SSD (11.5 GB extra file, written at the first start). 32K context, one chat. Close other programs: the more RAM is free, the faster it writes.' } }
    elseif ($ramGB -lt 22)        { $c = 8192;  $s = 1; $u = 512;  $r = 0;   $n = "This model needs more memory than a $ramGB GB machine has free: Windows will swap." }
    elseif ($weightsGB -le 15)    { $c = 32768; $s = 2; $u = 512;  $r = 0;   $n = 'Low-bit model: 32K of context shared by 2 chats. Close other large programs first.' }
    elseif ($weightsGB -le 16.5)  { $c = 16384; $s = 1; $u = 512;  $r = 0;   $n = 'Tight: 16K of context and one chat. Close everything else first, or use the IQ2_S file.' }
    else                          { $c = 8192;  $s = 1; $u = 512;  $r = 0;   $n = 'This file is too large for the machine: use Q2_K_XL or IQ2_S.' }
    return [pscustomobject]@{ Ctx = $c; Slots = $s; Ub = $u; CacheRamMiB = $r; NeedFreeGB = [Math]::Ceiling($weightsGB / 1.0737 + $c * 28e-6 + 2); Note = $n }
  }
  if ($ramGB -ge 60) { return [pscustomobject]@{ Ctx = 262144; Slots = 4; Ub = 1024; CacheRamMiB = 4096; NeedFreeGB = 29; Note = 'Full settings.' } }
  if ($ramGB -ge 44) { return [pscustomobject]@{ Ctx = 65536; Slots = 4; Ub = 1024; CacheRamMiB = 1024; NeedFreeGB = 25; Note = 'The tested size.' } }
  if ($ramGB -ge 28) { return [pscustomobject]@{ Ctx = 32768; Slots = 1; Ub = 512; CacheRamMiB = 256; NeedFreeGB = 24; Note = 'Compact settings: 32K context and one chat at a time. Close large programs first: about 24 GB must be free when the model starts.' } }
  return [pscustomobject]@{ Ctx = 8192; Slots = 1; Ub = 512; CacheRamMiB = 0; NeedFreeGB = 22; Note = "The model needs about 21 GB and this machine has $ramGB GB, so Windows will swap and answers will be slow. A smaller model is the better choice: pass any GGUF file with -Model." }
}

# Weights in memory (GB) of a split file like Unsloth's, where the second part is the lookup table that stays on the SSD. 0 = not such a file.
function Get-OryonWeightsGB([string]$model) {
  if (-not $model -or -not (Test-Path $model)) { return 0 }
  if ($model -match 'Agnes-3\.1-Flash[^\\/]*\.gguf$') { return [Math]::Round(((Get-Item $model).Length - 11520258240 - 3820000000) / 1e9, 1) }   # one file, table included; the repeated layers are kept once
  if ($model -match '-oryon\.gguf$') { return [Math]::Round(((Get-Item $model).Length - 11520258240) / 1e9, 1) }   # oryon-tune-model.ps1: one file, table included
  if ($model -notmatch '-00001-of-00002\.gguf$') { return 0 }
  return [Math]::Round((Get-Item $model).Length / 1e9, 1)
}

function Read-OryonConfig { if (Test-Path $script:OryonCfgPath) { return (Get-Content $script:OryonCfgPath -Raw -Encoding UTF8 | ConvertFrom-Json) } else { return $null } }
function Save-OryonConfig($cfg) { New-Item -ItemType Directory -Force -Path (Split-Path $script:OryonCfgPath) | Out-Null; ($cfg | ConvertTo-Json -Depth 5) | Set-Content -Path $script:OryonCfgPath -Encoding UTF8 }

function Get-JsonArg([string]$json) {
  $v = $PSVersionTable.PSVersion
  if (($v.Major -lt 7) -or ($v.Major -eq 7 -and $v.Minor -lt 3)) { return $json.Replace('"', '\"') }
  return $json
}
