# GPU queue 5 (Case 3): from-scratch ensemble, cases 7-10 of C3-G5-25 (K = 5 members, same recipe as cases 1-6); appends to data/records/case3_scratch/C3-G5-25.csv.
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:DDE_BACKEND = "pytorch"; $env:CUDA_VISIBLE_DEVICES = "0"
$g = "solvers\runs\gpu_queue5"; $st = "$g\STATUS.txt"; New-Item -ItemType Directory -Force "$g\logs" | Out-Null
$f = [math]::Round((Get-PSDrive E).Free / 1GB, 1)
if ($f -lt 4) { "STOPPED: only $f GB free on E: $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii; exit 2 }
"queue5 started $(Get-Date -Format 'MM-dd HH:mm:ss') disk $f GB git $(git describe --always --dirty)" | Out-File $st -Append -Encoding ascii
python solvers/run_study.py --case case3 --noise gaussian --level 0.05 --n-obs 25 --seeds 7 10 --method boot --k 5 --scratch --study case3_scratch --config-id C3-G5-25 --drop-checkpoints 2>&1 | Out-File "$g\logs\scratch_7-10.log"
if ($LASTEXITCODE -ne 0) { "FAILED scratch_7-10 $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok scratch_7-10 $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii }
"QUEUE5 DONE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii
