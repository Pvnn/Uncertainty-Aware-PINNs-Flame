# CPU extras (single thread each, no GPU): job = pde (PDE-only fresh ratio, Case 3 G5-25) | sigma0_15 | sigma0_25 | sigma0_50 (clean-sensor control, Case 1, K=8)
param([string]$Job)
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"; $env:CUDA_VISIBLE_DEVICES = "-1"; $env:DDE_BACKEND = "pytorch"
$d = "solvers\runs\cpu_extra"; $st = "$d\STATUS.txt"; New-Item -ItemType Directory -Force "$d\logs" | Out-Null
if ($Job -eq "pde") {
    python solvers/pde_ratio_batch.py data/records/case3_grid/C3-G5-25.csv --seeds 1 40 --out data/records/pde_ratio/C3-G5-25.csv 2>&1 | Out-File "$d\logs\pde.log"
} else {
    $n = $Job.Substring(7)
    $id = @{ "15" = "C1-G1-15"; "25" = "C1-G5-25"; "50" = "C1-G5-50" }[$n]
    $anchor = "solvers/runs/case1_grid/anchors/$id/*/models/final-*.pt"
    python solvers/run_study.py --case case1 --noise gaussian --level 0.0 --n-obs $n --seeds 1 1 --method boot --k 8 --anchor $anchor --study sigma0_control --config-id "S0-$n" --drop-checkpoints 2>&1 | Out-File "$d\logs\$Job.log"
}
if ($LASTEXITCODE -ne 0) { "FAILED $Job $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok $Job $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii }
