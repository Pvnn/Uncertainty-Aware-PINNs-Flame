$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:DDE_BACKEND = "pytorch"; $env:CUDA_VISIBLE_DEVICES = "0"
$q = "solvers\runs\tier13_queue"; $st = "$q\STATUS.txt"
$data = "solvers\runs\tier12_case3_pilot\data\case3_gaussian_n02_obs16.npz"
"started $(Get-Date) git $(git describe --always --dirty)" | Out-File $st -Append -Encoding ascii
function Mark($name) { if ($LASTEXITCODE -ne 0) { "FAILED $name $LASTEXITCODE $(Get-Date -Format HH:mm:ss)" | Out-File $st -Append -Encoding ascii } else { "ok $name $(Get-Date -Format HH:mm:ss)" | Out-File $st -Append -Encoding ascii } }

# 1-2: loss-balancing pilots, same protocol as Tier 12 (anchor seed 42 from scratch + warm members seeds 301-308, same data file)
function Run-Variant($tag, $extra) {
    $out = "$q\$tag"
    $common = @("--case","case3","--engine","v1","--optimizer","hybrid","--n-domain","1000","--out-root",$out,"--data-file",$data) + $extra
    python solvers/fast_pinn.py @($common + @("--seed","42","--adam-steps","500","--lbfgs-maxiter","5000","--iter-per-step","50","--tag","anchor")) 2>&1 | Out-File "$q\logs\${tag}_anchor.log"
    Mark "${tag}_anchor"
    $ck = (Get-ChildItem "$out\case3_v1_hybrid_seed42_anchor*\models\final-*.pt" | Select-Object -First 1).FullName
    if (-not $ck) { "FAILED ${tag}: no anchor checkpoint" | Out-File $st -Append -Encoding ascii; return }
    foreach ($seed in 301..308) {
        python solvers/fast_pinn.py @($common + @("--seed","$seed","--adam-steps","200","--lbfgs-maxiter","1000","--iter-per-step","50","--adam-lr","3e-4","--init-from",$ck,"--tag","warm")) 2>&1 | Out-File "$q\logs\${tag}_warm_s$seed.log"
        Mark "${tag}_warm_s$seed"
    }
}
Run-Variant "balance_mean" @("--balance","anneal-mean","--balance-period","50","--balance-alpha","0.9")
Run-Variant "fixed1000" @("--data-weight","1000")

# 3: speed table seeds, v1 + Adam 50k (about 2.4 h each)
python solvers/benchmark.py run --case case3 --seeds 43 44 --configs v1_adam --n-iter 50000 --out-root "$q\adam50k" 2>&1 | Out-File "$q\logs\adam50k.log"
Mark "adam50k_s43_s44"

# 4: Phase 1 baseline, seeds 43 then 44 (about 7.75 h each); separate results roots so folders cannot collide
foreach ($seed in 43,44) {
    $root = "$repo\$q\baseline_s$seed"
    New-Item -ItemType Directory -Force $root | Out-Null
    Set-Location "$repo\counterflow_prem\src"
    python main_ctf_pre_inv.py --n_iter_s1 5000 --n_iter 50000 --seed $seed --ckpt_period 0 --results_root $root 2>&1 | Out-File "$repo\$q\logs\baseline_s$seed.log"
    Set-Location $repo
    Mark "baseline_s$seed"
}
"ALL DONE $(Get-Date)" | Out-File $st -Append -Encoding ascii
