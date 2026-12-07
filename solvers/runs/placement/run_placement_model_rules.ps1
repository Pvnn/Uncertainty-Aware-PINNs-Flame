# Model-based placement rules (D-optimal and Laplace-variance), CPU, one worker = the listed replicates one after the other. NOT STARTED automatically.
#   powershell -File run_placement_model_rules.ps1 -Reps "0 1"        (one worker; start 5 workers for replicates 0-9)
# Each (replicate, rule) trajectory is about 84 min (15 steps, K = 6 members, measured on the four existing rules); a worker with two replicates and
# two rules takes about 5.6 h, 5 workers share the 10 replicates. Appends to data/records/placement/C1-G5.csv next to the four rules already there
# (same replicates, same noise and starting sensors, so the comparison is paired). Interrupted trajectories are redone from the start.
param([string]$Reps = "0 1")
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"; $env:CUDA_VISIBLE_DEVICES = "-1"; $env:DDE_BACKEND = "pytorch"
$g = "solvers\runs\placement"; $st = "$g\STATUS.txt"; $tag = ($Reps -replace " ", "_")
python solvers/sensor_placement.py --replicates ($Reps -split " ") --noise gaussian --level 0.05 --k 6 --n0 10 --n-final 25 --strategies doptimal laplace 2>&1 | Out-File "$g\logs\model_rules_$tag.log"
if ($LASTEXITCODE -ne 0) { "FAILED model rules $Reps $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii } else { "ok model rules $Reps $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii }
