# GPU queue 2 (Case 3, configuration G5-25, cases 1-6), in this order; a failed step is logged and the queue continues.
#  1. Laplace baseline (params + last layer), one warm fine-tune per case                       about 1 h
#  2. MC-dropout baseline: dropout anchor (p = 0.1), then one warm fine-tune + 30 masks per case  about 1-2 h
#  3. From-scratch ensemble, K = 5 members per case (anchor recipe, Stage 1 + Adam + L-BFGS, guard)  about 10 h
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:DDE_BACKEND = "pytorch"; $env:CUDA_VISIBLE_DEVICES = "0"
$g = "solvers\runs\gpu_queue2"; $st = "$g\STATUS.txt"
function Mark($name) { if ($LASTEXITCODE -ne 0) { "FAILED $name $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok $name $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } }
"queue2 started $(Get-Date) git $(git describe --always --dirty)" | Out-File $st -Append -Encoding ascii
$official = "data\noisy\case3\case3_gaussian_n05_obs25.npz"
$guard_anchor = "solvers/runs/guard_test/G5-25/case3_v1_hybrid_seed42_guard/models/final-*.pt"

python solvers/laplace_baseline.py --case case3 --noise gaussian --level 0.05 --n-obs 25 --seeds 1 6 --anchor $guard_anchor --study case3_laplace --config-id C3-G5-25 2>&1 | Out-File "$g\logs\laplace_case3.log"
Mark "laplace_case3"

python solvers/fast_pinn.py --case case3 --engine v1 --optimizer hybrid --n-domain 1000 --seed 42 --adam-steps 500 --lbfgs-maxiter 5000 --iter-per-step 50 --fresh-guard --dropout 0.1 --data-file $official --out-root "solvers\runs\dropout\anchor\C3-G5-25" --tag dropout_anchor 2>&1 | Out-File "$g\logs\dropout_anchor.log"
Mark "dropout_anchor"
python solvers/mc_dropout_baseline.py --case case3 --noise gaussian --level 0.05 --n-obs 25 --seeds 1 6 --dropout 0.1 --anchor "solvers/runs/dropout/anchor/C3-G5-25/*/models/final-*.pt" --study case3_dropout --config-id C3-G5-25 2>&1 | Out-File "$g\logs\dropout_cases.log"
Mark "dropout_cases"

python solvers/run_study.py --case case3 --noise gaussian --level 0.05 --n-obs 25 --seeds 1 6 --method boot --k 5 --scratch --study case3_scratch --config-id C3-G5-25 2>&1 | Out-File "$g\logs\scratch_case3.log"
Mark "scratch_case3"
"QUEUE2 DONE $(Get-Date)" | Out-File $st -Append -Encoding ascii
