# Model-error test, one worker (CPU, one thread). Data: reaction order $Nu; PINN: 1.6. Started by start_model_error.ps1. Resumable.
param([string]$Nu, [int]$First, [int]$Last)
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"; $env:CUDA_VISIBLE_DEVICES = "-1"; $env:DDE_BACKEND = "pytorch"
$d = "solvers\runs\case1_model_error"; $st = "$d\STATUS.txt"; New-Item -ItemType Directory -Force "$d\logs" | Out-Null
$anchor = "solvers/runs/case1_grid/anchors/C1-G5-25/*/models/final-*.pt"
python solvers/run_study.py --case case1 --noise gaussian --level 0.05 --n-obs 25 --seeds $First $Last --method boot --k 8 --nu $Nu --anchor $anchor --draws-dir data/draws_model_error --records "data/records/_model_error_parts/w$First" --study case1_model_error --config-id "C1-G5-25-nu$Nu" --drop-checkpoints 2>&1 | Out-File "$d\logs\nu${Nu}_$First-$Last.log"
if ($LASTEXITCODE -ne 0) { "FAILED nu$Nu $First-$Last $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok nu$Nu $First-$Last $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii }
