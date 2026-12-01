$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
"scratch baseline started $(Get-Date)" | Out-File "$repo\solvers\runs\case1_scratch\STATUS.txt" -Append -Encoding ascii
$cfgs = @(@("C1-G5-25","gaussian","0.05","25"), @("C1-G5-50","gaussian","0.05","50"))
$chunks = @(@(1,3), @(4,7), @(8,10))
foreach ($c in $cfgs) { foreach ($k in $chunks) {
  Start-Process -FilePath powershell.exe -WindowStyle Hidden -ArgumentList @("-NoProfile","-ExecutionPolicy","Bypass","-File","`"$repo\solvers\runs\case1_scratch\run_chunk.ps1`"","-Id",$c[0],"-Noise",$c[1],"-Level",$c[2],"-N",$c[3],"-First",$k[0],"-Last",$k[1])
} }
