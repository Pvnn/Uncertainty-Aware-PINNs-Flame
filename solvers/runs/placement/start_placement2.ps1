$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
"placement batch 2 started $(Get-Date) (replicates 5-9, 3 workers)" | Out-File "$repo\solvers\runs\placement\STATUS.txt" -Append -Encoding ascii
foreach ($w in @("5 8", "6 9", "7")) {
  Start-Process -FilePath powershell.exe -WindowStyle Hidden -ArgumentList @("-NoProfile","-ExecutionPolicy","Bypass","-File","`"$repo\solvers\runs\placement\run_placement_worker.ps1`"","-Reps","`"$w`"")
}
Start-Process -FilePath powershell.exe -WindowStyle Hidden -ArgumentList @("-NoProfile","-ExecutionPolicy","Bypass","-File","`"$repo\solvers\runs\case1_baselines\run_case1_baselines.ps1`"")
