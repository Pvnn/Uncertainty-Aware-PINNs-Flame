# Gate D2 pilot (adaptive collocation), Case 3, GPU, about 30 min. NOT started automatically: run when the GPU is free.
# Data: the clean-sensor control (noise-free values at the 25 sensors of the Gaussian 5 % file), so the comparison measures the
# collocation points, not the noise. Reference: the guarded control with 1,000 uniform points
# (solvers/runs/case3_grid/control_clean/C3-G5-25: Lambda 0.04 %, E_a 0.77 %, fresh-point objective 0.019, 23 min).
# Gate D2: same E_a error with at most 50 % of the collocation points (500 vs 1,000), or 20 % fewer steps.
#   A  uniform 500 points (budget-matched control)
#   B  RAR: 250 random + 250 adaptive anchors (25 added every 50 Adam steps, pool 5,000)
#   C  RAD: same budget, points drawn with probability proportional to the residual
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:DDE_BACKEND = "pytorch"; $env:CUDA_VISIBLE_DEVICES = "0"
$g = "solvers\runs\adaptive_pilot"; $st = "$g\STATUS.txt"
"adaptive pilot started $(Get-Date) git $(git describe --always --dirty)" | Out-File $st -Append -Encoding ascii
$f = "data\noisy\case3\case3_gaussian_n05_obs25.npz"
$runs = @(
  @{id="A_uniform500"; nd="500"; extra=@()},
  @{id="B_rar250+250"; nd="250"; extra=@("--adaptive","rar","--adaptive-period","50","--adaptive-add","25","--adaptive-max","250")},
  @{id="C_rad250+250"; nd="250"; extra=@("--adaptive","rad","--adaptive-period","50","--adaptive-add","25","--adaptive-max","250")}
)
foreach ($r in $runs) {
    python solvers/fast_pinn.py --case case3 --engine v1 --optimizer hybrid --n-domain $r.nd --seed 42 --adam-steps 500 --lbfgs-maxiter 5000 --iter-per-step 50 --fresh-guard --data-file $f --data-clean @($r.extra) --out-root "$g\$($r.id)" --tag pilot 2>&1 | Out-File "$g\logs\$($r.id).log"
    if ($LASTEXITCODE -ne 0) { "FAILED $($r.id) $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok $($r.id) $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii }
}
"ADAPTIVE PILOT DONE $(Get-Date)" | Out-File $st -Append -Encoding ascii
