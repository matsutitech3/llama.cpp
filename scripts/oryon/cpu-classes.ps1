# cpu-classes.ps1 -- show which logical processors are prime cores, and print the affinity masks for Mode B:
# decode threads on the prime cores, everything else on the other cores. Uses Windows' own CPU set information
# (efficiency class and last-level cache per processor). Changes nothing. Runs in about a second.
# Usage:  powershell -ExecutionPolicy Bypass -File C:\llama\cpu-classes.ps1
Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class CpuSets {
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
$b = [CpuSets]::Get(); $rows = @(); $o = 0
while ($o -lt $b.Length) {
  $size = [BitConverter]::ToUInt32($b, $o)
  if ($size -eq 0) { break }
  if ([BitConverter]::ToUInt32($b, $o + 4) -eq 0) {   # CpuSetInformation
    $rows += [pscustomobject]@{ Cpu = [int]$b[$o + 14]; Core = [int]$b[$o + 15]; Cluster = [int]$b[$o + 16]; Class = [int]$b[$o + 18] }
  }
  $o += $size
}
$rows = @($rows | Sort-Object Cpu)
$rows | Format-Table -AutoSize | Out-String | Write-Host
function Mask($r) { $m = [uint64]0; foreach ($x in $r) { $m = $m -bor ([uint64]1 -shl $x.Cpu) }; '0x{0:x}' -f $m }
$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name
Write-Host "CPU: $cpu"
$top = ($rows | Measure-Object Class -Maximum).Maximum
$prime = @($rows | Where-Object { $_.Class -eq $top }); $other = @($rows | Where-Object { $_.Class -ne $top })
if ($other.Count -eq 0) { Write-Host 'All processors report the same efficiency class: tell prime from other cores by the Cluster column.'; return }
$pm = Mask $prime; $om = Mask $other
Write-Host ("prime cores ({0}): {1}   mask {2}" -f $prime.Count, (($prime | ForEach-Object Cpu) -join ','), $pm)
Write-Host ("other cores ({0}): {1}   mask {2}" -f $other.Count, (($other | ForEach-Object Cpu) -join ','), $om)
Write-Host ''
Write-Host "Mode B decode flags:   -t $($prime.Count) -C $pm --cpu-strict 1 -tb $($prime.Count) -Cb $pm --cpu-strict-batch 1"
Write-Host "Everything else:       start /affinity $($om.Substring(2)) <program>"
if ($other.Count -lt 2) { Write-Host 'Fewer than 2 other cores: Mode B would leave Windows almost nothing; use one thread fewer than the prime core count, or Mode A.' }
