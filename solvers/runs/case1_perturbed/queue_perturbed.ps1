# Waits until the fresh-seed run (solvers/runs/case1_fresh) has finished, then starts the perturbed-parameter run with 4 workers (one per corner, cases 1-10; RAM is tight).
$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
$d = "solvers\runs\case1_perturbed"; $st = "$d\STATUS.txt"; New-Item -ItemType Directory -Force "$d\logs" | Out-Null
"queued $(Get-Date -Format 'MM-dd HH:mm:ss'), waiting for the fresh-seed run" | Out-File $st -Append -Encoding ascii
while ($true) {
    $running = Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "run_fresh.ps1" }
    if (-not $running) { break }
    Start-Sleep 60
}
"fresh-seed run finished, starting workers $(Get-Date -Format 'MM-dd HH:mm:ss')" | Out-File $st -Append -Encoding ascii
$s = "$repo\$d\run_perturbed.ps1"
foreach ($c in @(@("lp_ep","1.15","1.05"),@("lp_em","1.15","0.95"),@("lm_ep","0.85","1.05"),@("lm_em","0.85","0.95"))) {
    Start-Process powershell.exe -ArgumentList "-NoProfile","-ExecutionPolicy","Bypass","-File","`"$s`"","-Tag",$c[0],"-FLam",$c[1],"-FEa",$c[2],"-First","1","-Last","10"
}
