# Pause or resume the running placement worker(s) without losing progress (suspends the python processes of solvers/sensor_placement.py).
#   powershell -File pause_resume.ps1 -Action pause
#   powershell -File pause_resume.ps1 -Action resume
param([ValidateSet("pause", "resume")][string]$Action = "pause")
Add-Type -Namespace Win -Name Ntdll -MemberDefinition '[DllImport("ntdll.dll")] public static extern int NtSuspendProcess(System.IntPtr h); [DllImport("ntdll.dll")] public static extern int NtResumeProcess(System.IntPtr h);'
$p = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq "python.exe" -and $_.CommandLine -match "sensor_placement" }
if (-not $p) { "no sensor_placement process found"; exit 1 }
foreach ($x in $p) {
    $h = (Get-Process -Id $x.ProcessId).Handle
    $r = if ($Action -eq "pause") { [Win.Ntdll]::NtSuspendProcess($h) } else { [Win.Ntdll]::NtResumeProcess($h) }
    "$Action pid $($x.ProcessId) status $r"
}
