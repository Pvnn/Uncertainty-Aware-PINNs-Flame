# Case 1 Laplace baseline (CPU): G5-25 then G5-50, cases 1-10, one warm fine-tune per case + Gauss-Newton Laplace (params, last_layer).
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"; $env:CUDA_VISIBLE_DEVICES = "-1"; $env:DDE_BACKEND = "pytorch"
$g = "solvers\runs\case1_grid"; $st = "$g\STATUS.txt"
foreach ($c in @(@("C1-G5-25","25"), @("C1-G5-50","50"))) {
    $id = $c[0]
    python solvers/laplace_baseline.py --case case1 --noise gaussian --level 0.05 --n-obs $c[1] --seeds 1 10 --anchor "solvers/runs/case1_grid/anchors/$id/*/models/final-*.pt" --study case1_laplace --config-id $id 2>&1 | Out-File "$g\logs\laplace_$id.log"
    if ($LASTEXITCODE -ne 0) { "FAILED laplace_$id $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok laplace_$id $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii }
}
