$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
"cpu batch 2 (cases 21-40 + Laplace) started $(Get-Date)" | Out-File "$repo\solvers\runs\case1_grid\STATUS.txt" -Append -Encoding ascii
$cfgs = @(@("C1-G5-25","gaussian","0.05","25"), @("C1-G2-25","gaussian","0.02","25"), @("C1-G2-50","gaussian","0.02","50"), @("C1-G5-50","gaussian","0.05","50"))
foreach ($c in $cfgs) {
  Start-Process -FilePath powershell.exe -WindowStyle Hidden -ArgumentList @("-NoProfile","-ExecutionPolicy","Bypass","-File","`"$repo\solvers\runs\case1_grid\run_cases21_40.ps1`"","-Id",$c[0],"-Noise",$c[1],"-Level",$c[2],"-N",$c[3])
}
Start-Process -FilePath powershell.exe -WindowStyle Hidden -ArgumentList @("-NoProfile","-ExecutionPolicy","Bypass","-File","`"$repo\solvers\runs\case1_grid\run_laplace_case1.ps1`"")
