$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
$st = "$repo\solvers\runs\case1_grid\STATUS.txt"
"case1 grid started $(Get-Date)" | Out-File $st -Append -Encoding ascii
$cfgs = @(
 @("C1-G5-25","gaussian","0.05","25","data\noisy\case1\case1_gaussian_n05_obs25.npz"),
 @("C1-G2-25","gaussian","0.02","25","data\noisy\case1\case1_gaussian_n02_obs25.npz"),
 @("C1-G2-50","gaussian","0.02","50","data\noisy\case1\case1_gaussian_n02_obs50.npz"),
 @("C1-G5-50","gaussian","0.05","50","data\noisy\case1\case1_gaussian_n05_obs50.npz"))
foreach ($c in $cfgs) {
  Start-Process -FilePath powershell.exe -WindowStyle Hidden -ArgumentList @("-NoProfile","-ExecutionPolicy","Bypass","-File","`"$repo\solvers\runs\case1_grid\run_cfg.ps1`"","-Id",$c[0],"-Noise",$c[1],"-Level",$c[2],"-N",$c[3],"-File",$c[4])
}
