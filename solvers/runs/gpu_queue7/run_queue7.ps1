# GPU queue 6 (Case 3): calibrate-at-theta0, test-at-perturbed-Ea. NOT STARTED automatically; the user starts it.
# Data from solvers/case3_perturbed.py (Cantera counterflow flame at Ea x 0.95 and x 1.05, Lambda follows from Ea), Gaussian 5 %, 25 sensors,
# K = 8 warm boot members from the unchanged G5-25 anchor (guard_test), recipe of the grid (200 Adam + L-BFGS up to 1,000, fresh-point guard),
# member checkpoints dropped. About 284 s per member: 8 members x 10 cases x 2 corners = about 12.6 h (6 cases per corner: about 7.6 h; pass -Last 6).
# Records: data/records/case3_perturbed/C3-G5-25-<corner>.csv. Test with: python solvers/perturbed_coverage.py case3_perturbed   (after adding Case 3 parameters there)
param([int]$First = 1, [int]$Last = 10)
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:DDE_BACKEND = "pytorch"; $env:CUDA_VISIBLE_DEVICES = "0"
$g = "solvers\runs\gpu_queue7"; $st = "$g\STATUS.txt"; New-Item -ItemType Directory -Force "$g\logs" | Out-Null
function Mark($name) { if ($LASTEXITCODE -ne 0) { "FAILED $name $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok $name $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } }
$f = [math]::Round((Get-PSDrive E).Free / 1GB, 1)
if ($f -lt 4) { "STOPPED: only $f GB free on E: $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii; exit 2 }
"queue7 started $(Get-Date -Format 'MM-dd HH:mm:ss') cases $First-$Last disk $f GB git $(git describe --always --dirty)" | Out-File $st -Append -Encoding ascii
$anchor = "solvers/runs/guard_test/G5-25/case3_v1_hybrid_seed42_guard/models/final-*.pt"
foreach ($c in @(@("em","0.90"), @("ep","1.10"))) {
    python solvers/run_study.py --case case3 --noise gaussian --level 0.05 --n-obs 25 --seeds $First $Last --method boot --k 8 --anchor $anchor --perturb 1.0 $c[1] --draws-dir data/draws_perturbed --study case3_perturbed_large --config-id "C3-G5-25-$($c[0])" --drop-checkpoints 2>&1 | Out-File "$g\logs\perturbed_$($c[0]).log"
    Mark "perturbed_$($c[0])"
}
"QUEUE6 DONE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii
