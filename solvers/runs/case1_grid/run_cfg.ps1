# One Case 1 grid configuration, CPU: scratch anchor on the official (seed 0) file, then cases 1-20 with K=8 boot members. Resumable.
param([string]$Id, [string]$Noise, [string]$Level, [string]$N, [string]$File)
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"; $env:CUDA_VISIBLE_DEVICES = "-1"; $env:DDE_BACKEND = "pytorch"
$g = "solvers\runs\case1_grid"; $st = "$g\STATUS.txt"
$anchor = "solvers/runs/case1_grid/anchors/$Id/*/models/final-*.pt"
if (-not (Get-ChildItem "solvers\runs\case1_grid\anchors\$Id\*\models\final-*.pt" -ErrorAction SilentlyContinue)) {
    python solvers/noisy_data.py --file $File --seed 42 --n-iter 30000 --out-root "solvers/runs/case1_grid/anchors/$Id" --tag anchor 2>&1 | Out-File "$g\logs\anchor_$Id.log"
    if ($LASTEXITCODE -ne 0) { "FAILED anchor_$Id $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii; exit 1 }
    "ok anchor_$Id $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii
}
python solvers/run_study.py --case case1 --noise $Noise --level $Level --n-obs $N --seeds 1 20 --method boot --k 8 --anchor $anchor --study case1_grid --config-id $Id 2>&1 | Out-File "$g\logs\grid_$Id.log"
if ($LASTEXITCODE -ne 0) { "FAILED grid_$Id $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok grid_$Id $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii }
