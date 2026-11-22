$repo = "E:\Pvn\CS\Projects\Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference"
Set-Location $repo
$env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"; $env:CUDA_VISIBLE_DEVICES = "-1"; $env:DDE_BACKEND = "pytorch"
$py = "$repo\env\Scripts\python.exe"
foreach ($m in "boot","param","init") {
    Start-Process -FilePath $py -WorkingDirectory $repo -NoNewWindow -RedirectStandardOutput "$repo\solvers\runs\pilot_$m.log" -RedirectStandardError "$repo\solvers\runs\pilot_${m}_err.log" -ArgumentList @(
        "solvers/run_study.py","--case","case1","--noise","gaussian","--level","0.05","--n-obs","25","--seeds","1","20",
        "--method",$m,"--k","8","--anchor","solvers/runs/anchors/case1_orig_adam_seed42_G5_25/models/final-*.pt",
        "--study","pilot_interval","--config-id","G5-25-$m")
}
