# dock-lib.ps1 -- shared by dock-tune.ps1 and dock-serve.ps1 (Windows PowerShell 5.1 and later, ASCII only)
$script:DockDir = $PSScriptRoot
$script:DockCfg = Join-Path $PSScriptRoot 'dock.json'
$script:Ext = $(if ($env:OS -eq 'Windows_NT') { '.exe' } else { '' })

function ConvertTo-MaskHex($cpus) { $m = [uint64]0; foreach ($c in $cpus) { $m = $m -bor ([uint64]1 -shl [int]$c) }; return ('0x{0:x}' -f $m) }

# one row per logical processor: number, core, efficiency class (the highest class = performance cores)
function Get-CpuSetRows {
  if (-not ('DockCpuSets' -as [type])) {
    Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class DockCpuSets {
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
  $b = [DockCpuSets]::Get(); $rows = @(); $o = 0
  while ($o -lt $b.Length) {
    $size = [BitConverter]::ToUInt32($b, $o)
    if ($size -eq 0) { break }
    if ([BitConverter]::ToUInt32($b, $o + 4) -eq 0) { $rows += [pscustomobject]@{ Cpu = [int]$b[$o + 14]; Core = [int]$b[$o + 15]; Class = [int]$b[$o + 18] } }
    $o += $size
  }
  return @($rows | Sort-Object Cpu)
}

# named thread sets to try: one thread per performance core; performance + efficiency cores, one thread each
function Get-ThreadSets {
  try { $rows = @(Get-CpuSetRows) } catch {
    $n = [math]::Max(1, [Environment]::ProcessorCount)
    return @([pscustomobject]@{ Name = 'all'; Threads = $n; Mask = '' })
  }
  $top = ($rows | Measure-Object Class -Maximum).Maximum
  $p = @($rows | Where-Object { $_.Class -eq $top } | Group-Object Core | ForEach-Object { ($_.Group | Sort-Object Cpu | Select-Object -First 1).Cpu })
  $sets = @([pscustomobject]@{ Name = 'P'; Threads = $p.Count; Mask = (ConvertTo-MaskHex $p) })
  # the lowest class of a Core Ultra includes the two slow cores of the SoC tile; they hold everybody up, so they are left out
  # where Windows gives them a class of their own
  $classes = @($rows | ForEach-Object Class | Sort-Object -Unique)
  if ($classes.Count -ge 2) {
    $min = $(if ($classes.Count -ge 3) { $classes[1] } else { $classes[0] })
    $pe = @($rows | Where-Object { $_.Class -ge $min } | Group-Object Core | ForEach-Object { ($_.Group | Sort-Object Cpu | Select-Object -First 1).Cpu })
    if ($pe.Count -gt $p.Count) { $sets += [pscustomobject]@{ Name = 'P+E'; Threads = $pe.Count; Mask = (ConvertTo-MaskHex $pe) } }
  }
  return $sets
}

function Get-FreeRamGB { try { return [math]::Round((Get-CimInstance Win32_OperatingSystem -ErrorAction Stop).FreePhysicalMemory / 1MB, 1) } catch { return -1 } }

function Find-DockModel([string]$given) {
  if ($given) { if (Test-Path $given) { return (Resolve-Path $given).Path } else { throw "Model file not found: $given" } }
  $base = Split-Path $script:DockDir -Parent
  foreach ($pat in '*UD-IQ4_XS*00001-of-*.gguf', '*IQ4_XS*.gguf', '*IQ4_NL*.gguf', '*iq4nl*.gguf') {
    $f = Get-ChildItem -Path $base -Recurse -Filter $pat -ErrorAction SilentlyContinue | Where-Object { $_.Name -notmatch '-0000[2-9]-of-' } | Select-Object -First 1
    if ($f) { return $f.FullName }
  }
  throw "No IQ4_XS or IQ4_NL model found below $base. Pass -Model <file.gguf> (first part of a split file)."
}

function Get-Tool([string]$name) {
  foreach ($d in @((Join-Path $script:DockDir 'bin'), $script:DockDir, $env:DOCK_BIN)) {
    if ($d) { $f = Join-Path $d ($name + $script:Ext); if (Test-Path $f) { return $f } }
  }
  throw "Missing $name$($script:Ext) in $(Join-Path $script:DockDir 'bin')"
}

# -ngl counts the output layer: N whole layers on the GPU = N + 1. None at all = 0
function Get-Ngl([int]$n) { return "$(if ($n -gt 0) { $n + 1 } else { 0 })" }

function Get-ThreadArgs($set) {
  $a = @('-t', "$($set.Threads)")
  if ($set.Mask) { $a += @('-C', $set.Mask, '--cpu-strict', '1') }
  return $a
}
