# Re-run of the two steps of queue 2 that failed on the GPU (Laplace last-layer on Case 3's weight-normalised layers; dropout mask
# generator on a CUDA default device; both fixed and tested). Waits for queue 2 (the scratch ensemble) to finish, so the GPU is not shared.
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:DDE_BACKEND = "pytorch"; $env:CUDA_VISIBLE_DEVICES = "0"
$g = "solvers\runs\gpu_queue2"; $st = "$g\STATUS.txt"
function Mark($name) { if ($LASTEXITCODE -ne 0) { "FAILED $name $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok $name $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } }
"queue2b waiting for queue2 $(Get-Date)" | Out-File $st -Append -Encoding ascii
while (-not (Select-String -Path $st -Pattern "QUEUE2 DONE" -Quiet)) { Start-Sleep -Seconds 60 }
"queue2b started $(Get-Date) git $(git describe --always --dirty)" | Out-File $st -Append -Encoding ascii
python solvers/laplace_baseline.py --case case3 --noise gaussian --level 0.05 --n-obs 25 --seeds 1 6 --anchor "solvers/runs/guard_test/G5-25/case3_v1_hybrid_seed42_guard/models/final-*.pt" --study case3_laplace --config-id C3-G5-25 2>&1 | Out-File "$g\logs\laplace_case3_b.log"
Mark "laplace_case3_b"
python solvers/mc_dropout_baseline.py --case case3 --noise gaussian --level 0.05 --n-obs 25 --seeds 1 6 --dropout 0.1 --anchor "solvers/runs/dropout/anchor/C3-G5-25/*/models/final-*.pt" --study case3_dropout --config-id C3-G5-25 2>&1 | Out-File "$g\logs\dropout_cases_b.log"
Mark "dropout_cases_b"
"QUEUE2B DONE $(Get-Date)" | Out-File $st -Append -Encoding ascii
