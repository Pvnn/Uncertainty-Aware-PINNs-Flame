# First coverage-grid block only: C3-G5-25, cases 1-20 (K=8, boot, guarded anchor and members). Resumable.
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:DDE_BACKEND = "pytorch"; $env:CUDA_VISIBLE_DEVICES = "0"
$g = "solvers\runs\case3_grid"; $st = "$g\STATUS.txt"
"G5-25 block started $(Get-Date) git $(git describe --always --dirty)" | Out-File $st -Append -Encoding ascii
python solvers/run_study.py --case case3 --noise gaussian --level 0.05 --n-obs 25 --seeds 1 20 --method boot --k 8 --anchor "solvers/runs/guard_test/G5-25/case3_v1_hybrid_seed42_guard/models/final-*.pt" --study case3_grid --config-id C3-G5-25 2>&1 | Out-File "$g\logs\grid_C3-G5-25_1-20.log"
if ($LASTEXITCODE -ne 0) { "FAILED grid_C3-G5-25_1-20 $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok grid_C3-G5-25_1-20 $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii }
"G5-25 BLOCK DONE $(Get-Date)" | Out-File $st -Append -Encoding ascii
