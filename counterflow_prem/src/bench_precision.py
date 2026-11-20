"""Quick FP32 vs FP64 timing check for the Case 3 inverse run (Module 2 diagnostic).

Usage (from counterflow_prem/src, DDE_BACKEND=pytorch):
    python bench_precision.py

Part A: raw GPU matmul throughput, FP32 vs FP64 (hardware ratio).
Part B: short real Stage 2 run (default 100 warmup + 150 ODE steps) in each precision, in a
        subprocess so no state leaks. main_ctf_pre_inv.py is NOT modified; the FP32 child patches
        the module-level `dtype` globals and neuters the forced set_float64() call.

This is a timing diagnostic only. FP32 accuracy is not evaluated here.
Each child run creates a results folder; the parent lists them so they can be deleted.
"""
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.abspath(os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MAIN = os.path.join(HERE, "main_ctf_pre_inv.py")
S1, S2 = 100, 150


def child(dtype_name):
    import torch
    import deepxde as dde
    sys.path.insert(0, ROOT)
    sys.path.insert(0, HERE)
    if dtype_name == "float32":
        dde.config.real.set_float64 = dde.config.real.set_float32  # neuter forced fp64
        torch.set_default_dtype(torch.float32)
        import utils.gas1d as g
        import configs.case_ctf_pre as c
        import configs.maps_ctf_pre as m
        g.dtype = c.dtype = m.dtype = torch.float32
    import runpy
    sys.argv = [MAIN, "--n_iter_s1", str(S1), "--n_iter", str(S2)]
    runpy.run_path(MAIN, run_name="__main__")


def matmul_bench():
    import torch
    if not torch.cuda.is_available():
        print("CUDA not available; skipping Part A")
        return
    print("Part A: GPU matmul throughput (4096x4096)")
    for dt in (torch.float32, torch.float64):
        a = torch.randn(4096, 4096, device="cuda", dtype=dt)
        b = torch.randn(4096, 4096, device="cuda", dtype=dt)
        for _ in range(3):
            a @ b
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n = 10
        for _ in range(n):
            a @ b
        torch.cuda.synchronize()
        dt_s = (time.perf_counter() - t0) / n
        print(f"  {str(dt):15s} {2 * 4096 ** 3 / dt_s / 1e12:8.3f} TFLOPS")


def newest_profile(since):
    files = [f for f in glob.glob(os.path.join(ROOT, "counterflow_prem", "results", "**", "profiling_metrics.json"),
                                  recursive=True)
             if "inverse" in f and os.path.getmtime(f) >= since]
    return max(files, key=os.path.getmtime) if files else None


if __name__ == "__main__":
    if "--child" in sys.argv:
        child(sys.argv[sys.argv.index("--child") + 1])
        sys.exit(0)

    matmul_bench()
    print(f"\nPart B: {S1} warmup + {S2} ODE steps per precision")
    results = {}
    for dt in ("float64", "float32"):
        t_start = time.time()
        env = dict(os.environ, DDE_BACKEND="pytorch")
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", dt], cwd=HERE, env=env,
                           capture_output=True, text=True)
        f = newest_profile(t_start)
        if p.returncode != 0 or f is None:
            print(f"  {dt}: FAILED (returncode {p.returncode})\n{p.stderr[-1500:]}")
            continue
        d = json.load(open(f))
        st2 = d["timing"]["stages"]["Stage 2 (Physics ODE + Data)"]
        results[dt] = st2["ms_per_step"]
        print(f"  {dt}: Stage 2 = {st2['ms_per_step']:.1f} ms/step, final loss = "
              f"{d['optimization']['final_loss']:.3e}, run dir = {os.path.dirname(f)}")
    if len(results) == 2:
        print(f"\nFP64/FP32 step-latency ratio: {results['float64'] / results['float32']:.2f}x")
    print("\nNOTE: delete the run folders listed above so the real 50k run lands in a clean /N/ folder.")
