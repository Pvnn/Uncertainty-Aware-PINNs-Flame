# GPU queue 4 (Case 3). Disk is checked before every block; the queue stops cleanly if E: runs low.
#  1. Baselines after calibration on a second configuration, G10-50 (Gaussian 10 %, 50 sensors), cases 1-20:
#     dropout anchor (about 20 min), Laplace (params + last layer, about 2 h), MC dropout (about 3.3 h)
#  2. Fine-tune length ablation on G5-25, cases 1-6, 8 boot members, three settings (Adam steps / L-BFGS iterations): 50/500, 100/1000, 200/2000
#     (the default 200/1000 already exists in case3_grid). Member checkpoints are deleted after each member (only records and summaries are needed).
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:DDE_BACKEND = "pytorch"; $env:CUDA_VISIBLE_DEVICES = "0"
$g = "solvers\runs\gpu_queue4"; $st = "$g\STATUS.txt"
function Mark($name) { if ($LASTEXITCODE -ne 0) { "FAILED $name $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok $name $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } }
function Need-Disk($gb, $what) {
    $f = [math]::Round((Get-PSDrive E).Free / 1GB, 1)
    if ($f -lt $gb) { "STOPPED before $what : only $f GB free on E: (need $gb GB) $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii; exit 2 }
    "disk ok before $what : $f GB free (need $gb) $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii
}
"queue4 started $(Get-Date) git $(git describe --always --dirty)" | Out-File $st -Append -Encoding ascii

Need-Disk 5 "G10-50 baselines"
$f10 = "data\noisy\case3\case3_gaussian_n10_obs50.npz"
$guard10 = "solvers/runs/case3_grid/anchors_guard/C3-G10-50/case3_v1_hybrid_seed42_guard/models/final-*.pt"
python solvers/fast_pinn.py --case case3 --engine v1 --optimizer hybrid --n-domain 1000 --seed 42 --adam-steps 500 --lbfgs-maxiter 5000 --iter-per-step 50 --fresh-guard --dropout 0.1 --data-file $f10 --out-root "solvers\runs\dropout\anchor\C3-G10-50" --tag dropout_anchor 2>&1 | Out-File "$g\logs\dropout_anchor_G10-50.log"
Mark "dropout_anchor_G10-50"
python solvers/laplace_baseline.py --case case3 --noise gaussian --level 0.10 --n-obs 50 --seeds 1 20 --anchor $guard10 --study case3_laplace --config-id C3-G10-50 2>&1 | Out-File "$g\logs\laplace_G10-50.log"
Mark "laplace_G10-50_cases_1-20"
python solvers/mc_dropout_baseline.py --case case3 --noise gaussian --level 0.10 --n-obs 50 --seeds 1 20 --dropout 0.1 --anchor "solvers/runs/dropout/anchor/C3-G10-50/*/models/final-*.pt" --study case3_dropout --config-id C3-G10-50 2>&1 | Out-File "$g\logs\dropout_G10-50.log"
Mark "dropout_G10-50_cases_1-20"

Need-Disk 5 "ablation"
$anchor525 = "solvers/runs/guard_test/G5-25/case3_v1_hybrid_seed42_guard/models/final-*.pt"
foreach ($s in @(@(50,500), @(100,1000), @(200,2000))) {
    $id = "C3-G5-25-a$($s[0])l$($s[1])"
    python solvers/run_study.py --case case3 --noise gaussian --level 0.05 --n-obs 25 --seeds 1 6 --method boot --k 8 --anchor $anchor525 --study case3_ablation --config-id $id --adam-steps $s[0] --lbfgs-maxiter $s[1] --drop-checkpoints 2>&1 | Out-File "$g\logs\ablation_$id.log"
    Mark "ablation_$id"
}
"QUEUE4 DONE $(Get-Date)" | Out-File $st -Append -Encoding ascii
