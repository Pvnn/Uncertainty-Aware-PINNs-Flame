# Sensor placement worker (CPU): the listed replicates one after the other, all four strategies each (see solvers/sensor_placement.py).
param([string]$Reps)
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"; $env:CUDA_VISIBLE_DEVICES = "-1"; $env:DDE_BACKEND = "pytorch"
$g = "solvers\runs\placement"; $st = "$g\STATUS.txt"
$tag = ($Reps -replace " ", "_")
python solvers/sensor_placement.py --replicates ($Reps -split " ") --noise gaussian --level 0.05 --k 6 --n0 10 --n-final 25 2>&1 | Out-File "$g\logs\worker_$tag.log"
if ($LASTEXITCODE -ne 0) { "FAILED worker $Reps $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok worker $Reps $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii }
