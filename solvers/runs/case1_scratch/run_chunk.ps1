# Independent from-scratch ensemble baseline, Case 1, CPU: cases First..Last of one configuration, K=8 boot members trained from scratch
# (30,000 Adam steps each) on the same bootstrapped data as the warm members of the grid. Records go to a per-chunk directory (merge later).
param([string]$Id, [string]$Noise, [string]$Level, [string]$N, [int]$First, [int]$Last)
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"; $env:CUDA_VISIBLE_DEVICES = "-1"; $env:DDE_BACKEND = "pytorch"
$g = "solvers\runs\case1_scratch"; $st = "$g\STATUS.txt"
$tag = "${Id}_${First}-${Last}"
python solvers/run_study.py --case case1 --noise $Noise --level $Level --n-obs $N --seeds $First $Last --method boot --k 8 --scratch --study case1_scratch --config-id $Id --records "data/records/_scratch_parts/$tag" 2>&1 | Out-File "$g\logs\$tag.log"
if ($LASTEXITCODE -ne 0) { "FAILED $tag $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok $tag $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii }
