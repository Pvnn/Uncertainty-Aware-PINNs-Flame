# GPU queue 3 (Case 3). Disk is checked before every block; the queue stops cleanly (and says so in STATUS.txt) if E: runs low.
#  1. Baseline follow-up on G5-25, cases 7-20 (cases 1-6 exist): Laplace (params + last layer), then MC dropout        about 3.7 h
#  2. Case 3 coverage grid, pass 2: cases 21-40 for G5-25, G2-16, G10-50, L5-25 (8 boot members, guarded anchors)    about 37-50 h
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:DDE_BACKEND = "pytorch"; $env:CUDA_VISIBLE_DEVICES = "0"
$g = "solvers\runs\gpu_queue3"; $st = "$g\STATUS.txt"
function Mark($name) { if ($LASTEXITCODE -ne 0) { "FAILED $name $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok $name $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } }
function FreeGB { [math]::Round((Get-PSDrive E).Free / 1GB, 1) }
function Need-Disk($gb, $what) {
    $f = FreeGB
    if ($f -lt $gb) { "STOPPED before $what : only $f GB free on E: (need $gb GB) $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii; exit 2 }
    "disk ok before $what : $f GB free (need $gb) $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii
}
"queue3 started $(Get-Date) git $(git describe --always --dirty)" | Out-File $st -Append -Encoding ascii

Need-Disk 6 "baseline follow-up"
python solvers/laplace_baseline.py --case case3 --noise gaussian --level 0.05 --n-obs 25 --seeds 7 20 --anchor "solvers/runs/guard_test/G5-25/case3_v1_hybrid_seed42_guard/models/final-*.pt" --study case3_laplace --config-id C3-G5-25 2>&1 | Out-File "$g\logs\laplace_7-20.log"
Mark "laplace_cases_7-20"
python solvers/mc_dropout_baseline.py --case case3 --noise gaussian --level 0.05 --n-obs 25 --seeds 7 20 --dropout 0.1 --anchor "solvers/runs/dropout/anchor/C3-G5-25/*/models/final-*.pt" --study case3_dropout --config-id C3-G5-25 2>&1 | Out-File "$g\logs\dropout_7-20.log"
Mark "dropout_cases_7-20"

$cfgs = @(
  @{id="C3-G5-25";  noise="gaussian"; level="0.05"; n="25"; anchor="solvers/runs/guard_test/G5-25/case3_v1_hybrid_seed42_guard/models/final-*.pt"},
  @{id="C3-G2-16";  noise="gaussian"; level="0.02"; n="16"; anchor="solvers/runs/case3_grid/anchors_guard/C3-G2-16/case3_v1_hybrid_seed42_guard/models/final-*.pt"},
  @{id="C3-G10-50"; noise="gaussian"; level="0.10"; n="50"; anchor="solvers/runs/case3_grid/anchors_guard/C3-G10-50/case3_v1_hybrid_seed42_guard/models/final-*.pt"},
  @{id="C3-L5-25";  noise="laplace";  level="0.05"; n="25"; anchor="solvers/runs/case3_grid/anchors_guard/C3-L5-25/case3_v1_hybrid_seed42_guard/models/final-*.pt"}
)
foreach ($c in $cfgs) {
    Need-Disk 10 "pass2 $($c.id)"   # one configuration writes about 5.8 GB
    python solvers/run_study.py --case case3 --noise $c.noise --level $c.level --n-obs $c.n --seeds 21 40 --method boot --k 8 --anchor $c.anchor --study case3_grid --config-id $c.id 2>&1 | Out-File "$g\logs\grid_$($c.id)_21-40.log"
    Mark "grid_$($c.id)_21-40"
}
"QUEUE3 DONE $(Get-Date)" | Out-File $st -Append -Encoding ascii
