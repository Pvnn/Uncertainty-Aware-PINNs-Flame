$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:DDE_BACKEND = "pytorch"; $env:CUDA_VISIBLE_DEVICES = "0"
$g = "solvers\runs\case3_grid"; $st = "$g\STATUS.txt"
"started $(Get-Date) git $(git describe --always --dirty)" | Out-File $st -Append -Encoding ascii
function Mark($name) { if ($LASTEXITCODE -ne 0) { "FAILED $name $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok $name $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } }

# configurations: id, noise type, level, n_obs, official (seed 0) file for the anchor
$cfgs = @(
  @{id="C3-G5-25";  noise="gaussian"; level="0.05"; n="25"; file="data\noisy\case3\case3_gaussian_n05_obs25.npz"},
  @{id="C3-G2-16";  noise="gaussian"; level="0.02"; n="16"; file="data\noisy\case3\case3_gaussian_n02_obs16.npz"},
  @{id="C3-G10-50"; noise="gaussian"; level="0.10"; n="50"; file="data\noisy\case3\case3_gaussian_n10_obs50.npz"},
  @{id="C3-L5-25";  noise="laplace";  level="0.05"; n="25"; file="data\noisy\case3\case3_laplace_n05_obs25.npz"}
)
# anchors: from scratch on the official (seed 0) file, same recipe as Tier 12 (G2-16 reuses the Tier 12 anchor)
foreach ($c in $cfgs) {
    $out = "$g\anchors\$($c.id)"
    if ($c.id -eq "C3-G2-16") { continue }
    if (Get-ChildItem "$out\case3_v1_hybrid_seed42_anchor*\models\final-*.pt" -ErrorAction SilentlyContinue) { continue }
    python solvers/fast_pinn.py --case case3 --engine v1 --optimizer hybrid --n-domain 1000 --seed 42 --adam-steps 500 --lbfgs-maxiter 5000 --iter-per-step 50 --data-file $c.file --out-root $out --tag anchor 2>&1 | Out-File "$g\logs\anchor_$($c.id).log"
    Mark "anchor_$($c.id)"
}
function Anchor-Path($id) {
    if ($id -eq "C3-G2-16") { return "solvers/runs/tier12_case3_pilot/case3_v1_hybrid_seed42_anchor/models/final-*.pt" }
    return "solvers/runs/case3_grid/anchors/$id/case3_v1_hybrid_seed42_anchor/models/final-*.pt"
}
# coverage grid: pass 1 = cases 1-20 of every configuration, pass 2 = cases 21-40 (resumable; a re-run replaces a case's rows)
foreach ($pass in @(@(1,20), @(21,40))) {
    foreach ($c in $cfgs) {
        python solvers/run_study.py --case case3 --noise $c.noise --level $c.level --n-obs $c.n --seeds $pass[0] $pass[1] --method boot --k 8 --anchor (Anchor-Path $c.id) --study case3_grid --config-id $c.id 2>&1 | Out-File "$g\logs\grid_$($c.id)_$($pass[0])-$($pass[1]).log"
        Mark "grid_$($c.id)_cases_$($pass[0])-$($pass[1])"
    }
}
"ALL DONE $(Get-Date)" | Out-File $st -Append -Encoding ascii
