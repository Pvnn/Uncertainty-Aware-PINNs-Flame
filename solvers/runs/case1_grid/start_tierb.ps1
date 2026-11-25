$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
"tier B started $(Get-Date) (4 workers x 2 configurations)" | Out-File "$repo\solvers\runs\case1_grid\STATUS.txt" -Append -Encoding ascii
$d = "data\noisy\case1"
$workers = @(
  "C1-G1-25|gaussian|0.01|25|$d\case1_gaussian_n01_obs25.npz;C1-G10-25|gaussian|0.10|25|$d\case1_gaussian_n10_obs25.npz",
  "C1-G1-50|gaussian|0.01|50|$d\case1_gaussian_n01_obs50.npz;C1-G10-50|gaussian|0.10|50|$d\case1_gaussian_n10_obs50.npz",
  "C1-G1-15|gaussian|0.01|15|$d\case1_gaussian_n01_obs15.npz;C1-G10-15|gaussian|0.10|15|$d\case1_gaussian_n10_obs15.npz",
  "C1-L5-25|laplace|0.05|25|$d\case1_laplace_n05_obs25.npz;C1-L5-50|laplace|0.05|50|$d\case1_laplace_n05_obs50.npz"
)
foreach ($w in $workers) {
  Start-Process -FilePath powershell.exe -WindowStyle Hidden -ArgumentList @("-NoProfile","-ExecutionPolicy","Bypass","-File","`"$repo\solvers\runs\case1_grid\run_tierb_worker.ps1`"","-Cfgs","`"$w`"")
}
