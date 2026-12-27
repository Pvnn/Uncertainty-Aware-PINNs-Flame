# Random-parameter test, one worker (CPU, one thread): every dataset has its own true parameters. Started by start_random_truth.ps1. Resumable.
param([int]$First, [int]$Last)
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"; $env:CUDA_VISIBLE_DEVICES = "-1"; $env:DDE_BACKEND = "pytorch"
$d = "solvers\runs\case1_random_truth"; $st = "$d\STATUS.txt"; New-Item -ItemType Directory -Force "$d\logs" | Out-Null
$anchor = "solvers/runs/case1_grid/anchors/C1-G5-25/*/models/final-*.pt"
python solvers/run_study.py --case case1 --noise gaussian --level 0.05 --n-obs 25 --seeds $First $Last --method boot --k 8 --random-truth 0.30 0.10 --anchor $anchor --draws-dir data/draws_random_truth --records "data/records/_random_truth_parts/w$First" --study case1_random_truth --config-id "C1-G5-25-random" --drop-checkpoints 2>&1 | Out-File "$d\logs\random_$First-$Last.log"
if ($LASTEXITCODE -ne 0) { "FAILED random $First-$Last $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok random $First-$Last $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii }
