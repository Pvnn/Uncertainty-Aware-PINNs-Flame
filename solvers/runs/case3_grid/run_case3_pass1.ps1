# Case 3 coverage grid, pass 1 remainder: cases 1-20 for G2-16, G10-50, L5-25 (G5-25 done by run_case3_g525.ps1). Resumable.
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:DDE_BACKEND = "pytorch"; $env:CUDA_VISIBLE_DEVICES = "0"
$g = "solvers\runs\case3_grid"; $st = "$g\STATUS.txt"
"pass1 remainder started $(Get-Date) git $(git describe --always --dirty)" | Out-File $st -Append -Encoding ascii
$cfgs = @(
  @{id="C3-G10-50"; noise="gaussian"; level="0.10"; n="50"},
  @{id="C3-L5-25";  noise="laplace";  level="0.05"; n="25"},
  @{id="C3-G2-16";  noise="gaussian"; level="0.02"; n="16"}
)
foreach ($c in $cfgs) {
    $anchor = "solvers/runs/case3_grid/anchors_guard/$($c.id)/case3_v1_hybrid_seed42_guard/models/final-*.pt"
    if (-not (Get-ChildItem $anchor -ErrorAction SilentlyContinue)) { "FAILED missing anchor $($c.id)" | Out-File $st -Append -Encoding ascii; continue }
    python solvers/run_study.py --case case3 --noise $c.noise --level $c.level --n-obs $c.n --seeds 1 20 --method boot --k 8 --anchor $anchor --study case3_grid --config-id $c.id 2>&1 | Out-File "$g\logs\grid_$($c.id)_1-20.log"
    if ($LASTEXITCODE -ne 0) { "FAILED grid_$($c.id)_1-20 $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok grid_$($c.id)_1-20 $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii }
}
"PASS1 DONE $(Get-Date)" | Out-File $st -Append -Encoding ascii
