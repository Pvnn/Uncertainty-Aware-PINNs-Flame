$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:DDE_BACKEND = "pytorch"; $env:CUDA_VISIBLE_DEVICES = "0"
$out = "solvers\runs\tier12_case3_pilot"; $st = "$out\STATUS.txt"; $data = "$out\data\case3_gaussian_n02_obs16.npz"
"started $(Get-Date) git $(git describe --always --dirty) data case3_gaussian_n02_obs16.npz" | Out-File $st -Append -Encoding ascii
function Run-One($name, $argsList) {
    python solvers/fast_pinn.py @argsList 2>&1 | Out-File "$out\logs\$name.log"
    if ($LASTEXITCODE -ne 0) { "FAILED $name $LASTEXITCODE" | Out-File $st -Append -Encoding ascii } else { "ok $name $(Get-Date -Format HH:mm:ss)" | Out-File $st -Append -Encoding ascii }
}
$common = @("--case","case3","--engine","v1","--optimizer","hybrid","--n-domain","1000","--out-root",$out,"--data-file",$data)
Run-One "anchor_noisy" ($common + @("--seed","42","--adam-steps","500","--lbfgs-maxiter","5000","--iter-per-step","50","--tag","anchor"))
$anchor = (Get-ChildItem "$out\case3_v1_hybrid_seed42_anchor*\models\final-*.pt" | Select-Object -First 1).FullName
if (-not $anchor) { "FAILED no anchor checkpoint $(Get-Date)" | Out-File $st -Append -Encoding ascii; exit 1 }
foreach ($seed in 301..308) {
    Run-One "warm_s$seed" ($common + @("--seed","$seed","--adam-steps","200","--lbfgs-maxiter","1000","--iter-per-step","50","--adam-lr","3e-4","--init-from",$anchor,"--tag","warm"))
}
"warm done $(Get-Date)" | Out-File $st -Append -Encoding ascii
Run-One "control_clean" ($common + @("--data-clean","--seed","42","--adam-steps","500","--lbfgs-maxiter","5000","--iter-per-step","50","--tag","clean"))
"ALL DONE $(Get-Date)" | Out-File $st -Append -Encoding ascii
