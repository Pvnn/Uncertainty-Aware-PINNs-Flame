# Case 1 Tier A, cases 21-40 of one configuration (CPU): K=8 boot members, warm from the configuration's existing anchor. Resumable.
param([string]$Id, [string]$Noise, [string]$Level, [string]$N)
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"; $env:CUDA_VISIBLE_DEVICES = "-1"; $env:DDE_BACKEND = "pytorch"
$g = "solvers\runs\case1_grid"; $st = "$g\STATUS.txt"
$anchor = "solvers/runs/case1_grid/anchors/$Id/*/models/final-*.pt"
python solvers/run_study.py --case case1 --noise $Noise --level $Level --n-obs $N --seeds 21 40 --method boot --k 8 --anchor $anchor --study case1_grid --config-id $Id 2>&1 | Out-File "$g\logs\grid_${Id}_21-40.log"
if ($LASTEXITCODE -ne 0) { "FAILED grid_${Id}_21-40 $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok grid_${Id}_21-40 $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii }
