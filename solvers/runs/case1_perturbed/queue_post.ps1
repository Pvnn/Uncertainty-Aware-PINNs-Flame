# Waits for the perturbed-parameter workers to finish (run_perturbed.ps1), then merges the records and runs the two coverage tests (post_run.py). Nothing else runs meanwhile.
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
. "$repo\env\Scripts\Activate.ps1"
$st = "solvers\runs\case1_perturbed\STATUS.txt"
"post-run queued $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii
while ($true) {
    $running = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "run_perturbed.ps1" -or $_.CommandLine -match "queue_perturbed.ps1" -or $_.CommandLine -match "run_fresh.ps1" }
    if (-not $running) { break }
    Start-Sleep 60
}
python solvers/runs/case1_perturbed/post_run.py 2>&1 | Out-File "solvers\runs\case1_perturbed\post_run_console.txt"
"POST-RUN DONE $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii
