# Starts the model-error test: 4 workers with 10 datasets each. Run it in a normal PowerShell window; the workers continue when it closes.
$s = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference\solvers\runs\case1_model_error\run_model_error.ps1"
foreach ($c in @(@("1.55","61","70"),@("1.55","71","80"),@("1.65","81","90"),@("1.65","91","100"))) {
    Start-Process powershell.exe -WindowStyle Minimized -ArgumentList "-NoProfile","-ExecutionPolicy","Bypass","-File","`"$s`"","-Nu",$c[0],"-First",$c[1],"-Last",$c[2]
}
