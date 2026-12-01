# Guarded anchors (fresh-point guard on) for the Case 3 grid, plus a clean-sensor control for the 5 %/25-sensor setup.
# The Gaussian 5 %/25 guarded anchor already exists: solvers/runs/guard_test/G5-25/case3_v1_hybrid_seed42_guard.
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:DDE_BACKEND = "pytorch"; $env:CUDA_VISIBLE_DEVICES = "0"
$g = "solvers\runs\case3_grid"; $st = "$g\STATUS.txt"
"guard anchors started $(Get-Date) git $(git describe --always --dirty)" | Out-File $st -Append -Encoding ascii
$cfgs = @(
  @{id="C3-G10-50"; file="data\noisy\case3\case3_gaussian_n10_obs50.npz"},
  @{id="C3-L5-25";  file="data\noisy\case3\case3_laplace_n05_obs25.npz"},
  @{id="C3-G2-16";  file="data\noisy\case3\case3_gaussian_n02_obs16.npz"}
)
foreach ($c in $cfgs) {
    $out = "$g\anchors_guard\$($c.id)"
    python solvers/fast_pinn.py --case case3 --engine v1 --optimizer hybrid --n-domain 1000 --seed 42 --adam-steps 500 --lbfgs-maxiter 5000 --iter-per-step 50 --fresh-guard --data-file $c.file --out-root $out --tag guard 2>&1 | Out-File "$g\logs\guard_anchor_$($c.id).log"
    if ($LASTEXITCODE -ne 0) { "FAILED guard_anchor_$($c.id) $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok guard_anchor_$($c.id) $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii }
}
# clean-sensor control: same sensors as Gaussian 5 %/25, noise-free values
python solvers/fast_pinn.py --case case3 --engine v1 --optimizer hybrid --n-domain 1000 --seed 42 --adam-steps 500 --lbfgs-maxiter 5000 --iter-per-step 50 --fresh-guard --data-file data\noisy\case3\case3_gaussian_n05_obs25.npz --data-clean --out-root "$g\control_clean\C3-G5-25" --tag guard_clean 2>&1 | Out-File "$g\logs\control_clean_C3-G5-25.log"
if ($LASTEXITCODE -ne 0) { "FAILED control_clean $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok control_clean_C3-G5-25 $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii }
"GUARD ANCHORS DONE $(Get-Date)" | Out-File $st -Append -Encoding ascii
