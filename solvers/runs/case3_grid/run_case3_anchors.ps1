# Anchors only (three; the Gaussian 2 %, 16-sensor anchor is reused from Tier 12). The coverage grid is NOT started here
# (run_case3_grid.ps1 does that when told to; it skips anchors that already exist).
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:DDE_BACKEND = "pytorch"; $env:CUDA_VISIBLE_DEVICES = "0"
$g = "solvers\runs\case3_grid"; $st = "$g\STATUS.txt"
$cfgs = @(
  @{id="C3-G5-25"; file="data\noisy\case3\case3_gaussian_n05_obs25.npz"},
  @{id="C3-G10-50"; file="data\noisy\case3\case3_gaussian_n10_obs50.npz"},
  @{id="C3-L5-25";  file="data\noisy\case3\case3_laplace_n05_obs25.npz"}
)
foreach ($c in $cfgs) {
    $out = "$g\anchors\$($c.id)"
    python solvers/fast_pinn.py --case case3 --engine v1 --optimizer hybrid --n-domain 1000 --seed 42 --adam-steps 500 --lbfgs-maxiter 5000 --iter-per-step 50 --data-file $c.file --out-root $out --tag anchor 2>&1 | Out-File "$g\logs\anchor_$($c.id).log"
    if ($LASTEXITCODE -ne 0) { "FAILED anchor_$($c.id) $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok anchor_$($c.id) $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii }
}
"ANCHORS DONE $(Get-Date)" | Out-File $st -Append -Encoding ascii
