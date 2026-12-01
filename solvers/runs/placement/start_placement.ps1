$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
"placement started $(Get-Date) (3 workers; replicates 0-4; strategies uniform random gradient variance; K=6, 10 to 25 sensors, Gaussian 5 %)" | Out-File "$repo\solvers\runs\placement\STATUS.txt" -Append -Encoding ascii
foreach ($w in @("0 3", "1 4", "2")) {
  Start-Process -FilePath powershell.exe -WindowStyle Hidden -ArgumentList @("-NoProfile","-ExecutionPolicy","Bypass","-File","`"$repo\solvers\runs\placement\run_placement_worker.ps1`"","-Reps","`"$w`"")
}
