# Starts the random-parameter test: 4 workers with 10 datasets each. Run it in a normal PowerShell window; the workers continue when it closes.
$s = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference\solvers\runs\case1_random_truth\run_random_truth.ps1"
foreach ($c in @(@("101","110"),@("111","120"),@("121","130"),@("131","140"))) {
    Start-Process powershell.exe -WindowStyle Minimized -ArgumentList "-NoProfile","-ExecutionPolicy","Bypass","-File","`"$s`"","-First",$c[0],"-Last",$c[1]
}
