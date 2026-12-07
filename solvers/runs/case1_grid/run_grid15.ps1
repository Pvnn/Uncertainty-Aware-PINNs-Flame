# Case 1 grid at 15 sensors: C1-G5-15 and C1-G2-15 (CPU, one thread per job, 3 workers, R6 in PENDING_RUNS.md).
#   -Worker 1: anchor G5-15, then cases 1-26 of G5-15
#   -Worker 2: anchor G2-15, then cases 1-26 of G2-15
#   -Worker 3: waits for both anchors, then cases 27-40 of G5-15 and of G2-15
# Records go to data/records/_grid15_parts/w<N>_<config>/ and are merged afterwards into data/records/case1_grid/C1-G5-15.csv and C1-G2-15.csv.
param([int]$Worker)
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"; $env:CUDA_VISIBLE_DEVICES = "-1"; $env:DDE_BACKEND = "pytorch"
$g = "solvers\runs\case1_grid"; $st = "$g\STATUS_15.txt"; New-Item -ItemType Directory -Force "$g\logs" | Out-Null
$f = [math]::Round((Get-PSDrive E).Free / 1GB, 1)
if ($f -lt 2) { "STOPPED worker $Worker : only $f GB free on E: $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii; exit 2 }
function Mark($name) { if ($LASTEXITCODE -ne 0) { "FAILED $name $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok $name $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } }
function HasAnchor($id) { [bool](Get-ChildItem "solvers\runs\case1_grid\anchors\$id\*\models\final-*.pt" -ErrorAction SilentlyContinue) }
function Anchor($id, $file) {
    if (-not (HasAnchor $id)) {
        python solvers/noisy_data.py --file $file --seed 42 --n-iter 30000 --out-root "solvers/runs/case1_grid/anchors/$id" --tag anchor 2>&1 | Out-File "$g\logs\anchor_$id.log"
        Mark "anchor_$id"
    }
}
function Cases($id, $noise, $level, $first, $last) {
    while (-not (HasAnchor $id)) { Start-Sleep 30 }
    $anchor = "solvers/runs/case1_grid/anchors/$id/*/models/final-*.pt"
    python solvers/run_study.py --case case1 --noise $noise --level $level --n-obs 15 --seeds $first $last --method boot --k 8 --anchor $anchor --study case1_grid --config-id $id --records "data/records/_grid15_parts/w${Worker}_${id}_${first}-${last}" 2>&1 | Out-File "$g\logs\grid15_${id}_${first}-${last}.log"
    Mark "grid15_${id}_${first}-${last}"
}
"worker $Worker started $(Get-Date -Format 'MM-dd HH:mm:ss') disk $f GB" | Out-File $st -Append -Encoding ascii
$f5 = "data\noisy\case1\case1_gaussian_n05_obs15.npz"; $f2 = "data\noisy\case1\case1_gaussian_n02_obs15.npz"
if ($Worker -eq 1) { Anchor "C1-G5-15" $f5; Cases "C1-G5-15" "gaussian" "0.05" 1 26 }
elseif ($Worker -eq 2) { Anchor "C1-G2-15" $f2; Cases "C1-G2-15" "gaussian" "0.02" 1 26 }
else { Cases "C1-G5-15" "gaussian" "0.05" 27 40; Cases "C1-G2-15" "gaussian" "0.02" 27 40 }
"worker $Worker DONE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii
