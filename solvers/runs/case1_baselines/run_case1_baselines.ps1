# Case 1 baselines to 20 cases (CPU, one process): Laplace for G5-25 and G5-50 (cases 11-20 are new; 1-10 exist), then a dropout anchor
# (p = 0.1, 30,000 Adam steps from scratch, about 16 min) and the MC-dropout baseline (cases 1-20) for each configuration.
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"; $env:CUDA_VISIBLE_DEVICES = "-1"; $env:DDE_BACKEND = "pytorch"
$g = "solvers\runs\case1_baselines"; $st = "$g\STATUS.txt"
function Mark($name) { if ($LASTEXITCODE -ne 0) { "FAILED $name $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok $name $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } }
"case1 baselines started $(Get-Date) git $(git describe --always --dirty)" | Out-File $st -Append -Encoding ascii
foreach ($c in @(@("C1-G5-25","25"), @("C1-G5-50","50"))) {
    $id = $c[0]; $n = $c[1]; $file = "data\noisy\case1\case1_gaussian_n05_obs$n.npz"
    python solvers/laplace_baseline.py --case case1 --noise gaussian --level 0.05 --n-obs $n --seeds 1 20 --anchor "solvers/runs/case1_grid/anchors/$id/*/models/final-*.pt" --study case1_laplace --config-id $id 2>&1 | Out-File "$g\logs\laplace_$id.log"
    Mark "laplace_$id"
    python solvers/fast_pinn.py --case case1 --engine orig --optimizer adam --n-iter 30000 --seed 42 --dropout 0.1 --data-file $file --out-root "solvers\runs\dropout\anchor\$id" --tag dropout_anchor 2>&1 | Out-File "$g\logs\dropout_anchor_$id.log"
    Mark "dropout_anchor_$id"
    python solvers/mc_dropout_baseline.py --case case1 --noise gaussian --level 0.05 --n-obs $n --seeds 1 20 --dropout 0.1 --anchor "solvers/runs/dropout/anchor/$id/*/models/final-*.pt" --study case1_dropout --config-id $id 2>&1 | Out-File "$g\logs\dropout_$id.log"
    Mark "dropout_$id"
}
"CASE1 BASELINES DONE $(Get-Date)" | Out-File $st -Append -Encoding ascii
