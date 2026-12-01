# Fresh-seed coverage test (Amritha's request): Case 1 G5-25 and G5-50, cases 41-60, K = 8 warm boot members, CPU, one thread per job.
# 8 workers: 4 per configuration, 5 cases each. Records go to data/records/_fresh_parts/<Id>_<First>; merge into data/records/case1_fresh/<Id>.csv afterwards.
param([string]$Id, [string]$N, [int]$First, [int]$Last)
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"; $env:CUDA_VISIBLE_DEVICES = "-1"; $env:DDE_BACKEND = "pytorch"
$d = "solvers\runs\case1_fresh"; $st = "$d\STATUS.txt"; New-Item -ItemType Directory -Force "$d\logs" | Out-Null
$anchor = "solvers/runs/case1_grid/anchors/$Id/*/models/final-*.pt"
python solvers/run_study.py --case case1 --noise gaussian --level 0.05 --n-obs $N --seeds $First $Last --method boot --k 8 --anchor $anchor --records "data/records/_fresh_parts/${Id}_$First" --study case1_fresh --config-id $Id --drop-checkpoints 2>&1 | Out-File "$d\logs\${Id}_$First-$Last.log"
if ($LASTEXITCODE -ne 0) { "FAILED $Id $First-$Last $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok $Id $First-$Last $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii }
