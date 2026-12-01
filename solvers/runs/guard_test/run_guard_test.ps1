$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:DDE_BACKEND = "pytorch"; $env:CUDA_VISIBLE_DEVICES = "0"
$g = "solvers\runs\guard_test"; $st = "$g\STATUS.txt"
"started $(Get-Date) git $(git describe --always --dirty)" | Out-File $st -Append -Encoding ascii
python solvers/fast_pinn.py --case case3 --engine v1 --optimizer hybrid --n-domain 1000 --seed 42 --adam-steps 500 --lbfgs-maxiter 5000 --iter-per-step 50 --fresh-guard --data-file data\noisy\case3\case3_gaussian_n05_obs25.npz --out-root "$g\G5-25" --tag guard 2>&1 | Out-File "$g\logs\guard_G5-25.log"
if ($LASTEXITCODE -ne 0) { "FAILED guard_G5-25 $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok guard_G5-25 $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii }
"ALL DONE $(Get-Date)" | Out-File $st -Append -Encoding ascii
