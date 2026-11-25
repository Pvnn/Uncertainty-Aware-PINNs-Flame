# Case 1 Tier B worker (CPU). Cfgs = "Id|noise|level|n_obs|file" entries separated by ';', run one after the other.
# Per configuration: scratch anchor on the official (seed 0) file if missing, then cases 1-40, K=8 boot members, warm from the anchor. Resumable.
param([string]$Cfgs)
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"; $env:CUDA_VISIBLE_DEVICES = "-1"; $env:DDE_BACKEND = "pytorch"
$g = "solvers\runs\case1_grid"; $st = "$g\STATUS.txt"
foreach ($c in ($Cfgs -split ";")) {
    $f = $c -split "\|"
    $Id = $f[0]; $Noise = $f[1]; $Level = $f[2]; $N = $f[3]; $File = $f[4]
    if (-not (Get-ChildItem "solvers\runs\case1_grid\anchors\$Id\*\models\final-*.pt" -ErrorAction SilentlyContinue)) {
        python solvers/noisy_data.py --file $File --seed 42 --n-iter 30000 --out-root "solvers/runs/case1_grid/anchors/$Id" --tag anchor 2>&1 | Out-File "$g\logs\anchor_$Id.log"
        if ($LASTEXITCODE -ne 0) { "FAILED anchor_$Id $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii; continue }
        "ok anchor_$Id $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii
    }
    python solvers/run_study.py --case case1 --noise $Noise --level $Level --n-obs $N --seeds 1 40 --method boot --k 8 --anchor "solvers/runs/case1_grid/anchors/$Id/*/models/final-*.pt" --study case1_grid --config-id $Id 2>&1 | Out-File "$g\logs\grid_${Id}_1-40.log"
    if ($LASTEXITCODE -ne 0) { "FAILED grid_${Id}_1-40 $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok grid_${Id}_1-40 $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii }
}
