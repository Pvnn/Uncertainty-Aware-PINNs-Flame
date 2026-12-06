# Partial observability CONTROL, Case 1, config G5-25 with u hidden (only T observed), CPU, one thread per job.
#   -Job anchor : train the u-only anchor on the stripped official file (30,000 Adam steps)
#   -Job worker -First a -Last b : warm-started K = 8 boot ensembles for cases a..b (waits for the anchor)
param([string]$Job, [int]$First = 1, [int]$Last = 5)
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"; $env:CUDA_VISIBLE_DEVICES = "-1"; $env:DDE_BACKEND = "pytorch"
$d = "solvers\runs\partial_obs"; $st = "$d\STATUS_u.txt"; New-Item -ItemType Directory -Force "$d\logs" | Out-Null
$anchorDir = "$d\anchor_G5-25_hideu"
$glob = "solvers/runs/partial_obs/anchor_G5-25_hideu/*/models/final-*.pt"
if ($Job -eq "anchor") {
    python solvers/noisy_data.py --file data/draws_partial/anchor_case1_gaussian_n05_obs25_hideu.npz --seed 42 --n-iter 30000 --out-root $anchorDir --tag anchor 2>&1 | Out-File "$d\logs\anchor_u.log"
    if ($LASTEXITCODE -ne 0) { "FAILED anchor $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok anchor $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii }
} else {
    while (-not (Get-ChildItem "$anchorDir\*\models\final-*.pt" -ErrorAction SilentlyContinue)) { Start-Sleep 30 }
    python solvers/run_study.py --case case1 --noise gaussian --level 0.05 --n-obs 25 --seeds $First $Last --method boot --k 8 --anchor $glob --hide u --draws-dir data/draws_partial --records "data/records/_partial_u_parts/w$First" --study partial_obs_u --config-id C1-G5-25-hideu 2>&1 | Out-File "$d\logs\workeru_$First-$Last.log"
    if ($LASTEXITCODE -ne 0) { "FAILED worker $First-$Last $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok worker $First-$Last $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii }
}
