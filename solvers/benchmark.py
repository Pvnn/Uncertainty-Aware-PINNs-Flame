"""Benchmark runner and report generator for Module 2 (vectorized autodiff + hybrid L-BFGS).

    python solvers/benchmark.py run    --case case3 --seeds 42 43 --out-root solvers/runs/bench1 \
                                       --n-iter 50000 --lbfgs-maxiter 5000
    python solvers/benchmark.py report --root solvers/runs/bench1

``run`` executes the configurations as separate ``fast_pinn.py`` processes (crash isolation, clean GPU memory):
    case3: baseline = orig+adam, v1_adam = v1+adam (effect of 2.1 alone), v1_hybrid = v1+hybrid (2.1 + 2.2)
    case1: baseline = orig+adam, orig_hybrid = orig+hybrid
The configuration order is rotated per seed so that thermal throttling on a laptop GPU cannot consistently favour one
configuration. On a GPU it refuses to start while another training process (``main_ctf_pre_inv.py`` or
``fast_pinn.py``) is running, because concurrent GPU use corrupts both timings (override with ``--force``).
A CPU-only machine (no visible CUDA device) needs ``--allow-cpu`` and the report flags such runs as NOT GPU numbers.

``report`` reads the run folders (summary.json, run_config.json, progress.csv) and writes
``BENCHMARK_REPORT.md`` (tables to paste into ``solvers/SOLVER_BENCHMARK.md``), ``benchmark_summary.json`` and
``benchmark_error_curves.png``. "Cost to reach an error threshold" uses the first logged row after which the error
stays at or below the threshold (a transient dip does not count).
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FAST_PINN = os.path.join(ROOT, "solvers", "fast_pinn.py")

CONFIGS = {
    "case3": [("baseline", "orig", "adam"), ("v1_adam", "v1", "adam"), ("v1_hybrid", "v1", "hybrid")],
    "case1": [("baseline", "orig", "adam"), ("orig_hybrid", "orig", "hybrid")],
}
THRESHOLDS = (10.0, 5.0, 3.0)  # percent error levels for the cost-to-accuracy table
LATENCY_TARGET_MS = 200.0      # Task Assignment 2, Case 3


# ================================================================================================== run
def _gpu_visible():
    import torch
    return torch.cuda.is_available() and torch.cuda.device_count() > 0


def _competing_processes():
    import psutil
    me, found = os.getpid(), []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmd = " ".join(p.info["cmdline"] or [])
        except Exception:
            continue
        if p.info["pid"] != me and ("main_ctf_pre_inv.py" in cmd or "fast_pinn.py" in cmd) and "python" in cmd.lower():
            found.append((p.info["pid"], cmd[:120]))
    return found


def command_for(case, engine, optimizer, seed, out_root, a):
    cmd = [sys.executable, FAST_PINN, "--case", case, "--engine", engine, "--optimizer", optimizer,
           "--seed", str(seed), "--out-root", out_root]
    if optimizer == "adam" and a.n_iter is not None:
        cmd += ["--n-iter", str(a.n_iter)]
    if a.stage1_steps is not None:
        cmd += ["--stage1-steps", str(a.stage1_steps)]
    if getattr(a, "n_domain", None) is not None:
        cmd += ["--n-domain", str(a.n_domain)]
    if getattr(a, "legacy_pressure", False) and case == "case3":
        cmd += ["--legacy-pressure"]
    if optimizer == "hybrid":
        cmd += ["--adam-steps", str(a.adam_steps), "--lbfgs-maxiter", str(a.lbfgs_maxiter),
                "--iter-per-step", str(a.iter_per_step)]
    return cmd


def cmd_run(a):
    gpu = _gpu_visible()
    if not gpu and not a.allow_cpu:
        sys.exit("No CUDA device visible. Benchmark numbers must come from the GPU; use --allow-cpu for a smoke run.")
    if gpu and not a.force:
        busy = _competing_processes()
        if busy:
            sys.exit("Another training process is running on this machine; GPU timings would be corrupted:\n  " +
                     "\n  ".join(f"pid {p}: {c}" for p, c in busy) + "\nWait for it, or pass --force.")
    os.makedirs(os.path.join(a.out_root, "logs"), exist_ok=True)
    base = CONFIGS[a.case]
    if a.configs:
        known = [n for n, _, _ in base]
        bad = [n for n in a.configs if n not in known]
        if bad:
            sys.exit(f"unknown config(s) {bad} for {a.case}; choose from {known}")
        base = [c for c in base if c[0] in a.configs]
    plan = []
    for i, seed in enumerate(a.seeds):
        k = i % len(base)
        for name, engine, opt in base[k:] + base[:k]:  # rotated order per seed
            plan.append((name, engine, opt, seed))
    for name, engine, opt, seed in plan:
        cmd = command_for(a.case, engine, opt, seed, a.out_root, a)
        log = os.path.join(a.out_root, "logs", f"{a.case}_{name}_seed{seed}.log")
        print(f"[{time.strftime('%H:%M:%S')}] {a.case} {name} seed {seed} -> {log}", flush=True)
        if a.dry_run:
            print("   " + " ".join(cmd))
            continue
        with open(log, "w") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT).returncode
        if rc != 0:
            print(f"   FAILED (return code {rc}); see {log}", flush=True)
            if not a.keep_going:
                sys.exit(1)
    print("done. Next: python solvers/benchmark.py report --root " + a.out_root)


# ================================================================================================== report
def load_runs(root):
    runs = []
    for d, _, files in os.walk(root):
        if "summary.json" in files and "run_config.json" in files:
            s = json.load(open(os.path.join(d, "summary.json")))
            c = json.load(open(os.path.join(d, "run_config.json")))
            prog = None
            if "progress.csv" in files:
                with open(os.path.join(d, "progress.csv"), newline="") as f:
                    rows = list(csv.reader(f))
                prog = {"cols": rows[0], "data": np.array([[float(v) for v in r] for r in rows[1:]])}
            cfgd = c["config"]
            runs.append({"dir": d, "summary": s, "config": cfgd, "git": c.get("git", {}), "device": c.get("device"),
                         "torch": c.get("torch"), "progress": prog, "case": cfgd["case"], "engine": cfgd["engine"],
                         "optimizer": cfgd["optimizer"], "seed": cfgd["seed"]})
    return sorted(runs, key=lambda r: (r["case"], r["engine"], r["optimizer"], r["seed"]))


def config_name(r):
    for case, lst in CONFIGS.items():
        for name, engine, opt in lst:
            if case == r["case"] and engine == r["engine"] and opt == r["optimizer"]:
                return name
    return f"{r['engine']}_{r['optimizer']}"


def adam_ms_per_step(r):
    a = r["summary"]["adam"]
    return a["wall_s"] / a["steps"] * 1000.0


def param_errors(r):
    """DataFrame-like dict: column name -> array of percent error per progress row."""
    s, p = r["summary"], r["progress"]
    out = {}
    for col, true in zip(s["param_columns"], s["param_true"]):
        if true is None or p is None or col not in p["cols"]:
            continue
        v = p["data"][:, p["cols"].index(col)]
        out[col] = np.abs((v - true) / true) * 100.0
    return out


def cost_to_threshold(r, col, tau):
    """First logged row after which the error stays <= tau. Returns (step, wall_s, pde_calls) or None."""
    p, err = r["progress"], param_errors(r).get(col)
    if err is None or len(err) == 0:
        return None
    ok = err <= tau
    if not ok[-1]:
        return None
    k = len(ok) - 1
    while k > 0 and ok[k - 1]:
        k -= 1
    d = p["data"][k]
    return float(d[0]), float(d[1]), float(d[2])


def _fmt(v, nd=1):
    return "n/a" if v is None else f"{v:.{nd}f}"


def _agg(vals, nd=1):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "n/a"
    if len(vals) == 1:
        return f"{vals[0]:.{nd}f}"
    return f"{np.median(vals):.{nd}f} ({min(vals):.{nd}f} to {max(vals):.{nd}f})"


def build_report(root):
    runs = load_runs(root)
    if not runs:
        raise SystemExit(f"no run folders (summary.json + run_config.json) under {root}")
    groups = {}
    for r in runs:
        groups.setdefault((r["case"], config_name(r)), []).append(r)
    md, js, warnings = [], {"groups": {}}, []

    cpu = sorted({r["dir"] for r in runs if r["device"] == "CPU"})
    if cpu:
        warnings.append(f"{len(cpu)} run(s) executed on CPU: latency numbers below are NOT GPU numbers.")
    dirty = sorted({r["git"].get("describe") for r in runs if (r["git"].get("describe") or "").endswith("-dirty")})
    if dirty:
        warnings.append("code was uncommitted (dirty) for: " + ", ".join(dirty) + ". Commit before quoting results.")
    for key, rs in groups.items():
        if len({x["seed"] for x in rs}) == 1:
            warnings.append(f"{key[0]}/{key[1]}: a single seed, so no variance estimate.")
    devs = sorted({str(r["device"]) for r in runs})
    gits = sorted({str(r["git"].get("describe")) for r in runs})

    md += ["# Module 2 benchmark report (generated by `solvers/benchmark.py`)", "",
           f"Root: `{root}`. Runs: {len(runs)}. Device(s): {', '.join(devs)}. torch: "
           f"{', '.join(sorted({str(r['torch']) for r in runs}))}. Code version(s): {', '.join(gits)}.", ""]
    if warnings:
        md += ["**Warnings**", ""] + [f"- {w}" for w in warnings] + [""]

    md += ["## Runs", "", "| case | config | seed | run folder |", "| :--- | :--- | :--- | :--- |"]
    for r in runs:
        md.append(f"| {r['case']} | {config_name(r)} | {r['seed']} | `{os.path.relpath(r['dir'], root)}` |")

    # ------------------------------------------------------------ latency
    md += ["", "## Step latency (Adam phase; includes DeepXDE's periodic test evaluations, as in the Phase 1 baseline)", "",
           "| case | config | engine | optimizer | ms/step median (min to max) | speedup vs baseline | < "
           f"{LATENCY_TARGET_MS:.0f} ms |", "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |"]
    for (case, name), rs in groups.items():
        lat = [adam_ms_per_step(r) for r in rs]
        base = groups.get((case, "baseline"))
        sp = None
        if base and name != "baseline":
            sp = np.median([adam_ms_per_step(b) for b in base]) / np.median(lat)
        verdict = "yes" if np.median(lat) < LATENCY_TARGET_MS else "no"
        if case != "case3":
            verdict = "n/a (Case 1)"
        md.append(f"| {case} | {name} | {rs[0]['engine']} | {rs[0]['optimizer']} | {_agg(lat)} | "
                  f"{'n/a' if sp is None else f'{sp:.2f}x'} | {verdict} |")
        js["groups"].setdefault(f"{case}/{name}", {})["ms_per_step"] = lat

    # ------------------------------------------------------------ L-BFGS phase cost
    hy = [(k, rs) for k, rs in groups.items() if rs[0]["summary"].get("lbfgs")]
    if hy:
        md += ["", "## L-BFGS phase cost", "",
               "| case | config | iterations | wall s | PDE calls | PDE calls / iteration | ms / iteration |",
               "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |"]
        for (case, name), rs in hy:
            L = [r["summary"]["lbfgs"] for r in rs]
            md.append(f"| {case} | {name} | {_agg([l['iterations'] for l in L], 0)} | {_agg([l['wall_s'] for l in L])} | "
                      f"{_agg([l['pde_calls'] for l in L], 0)} | "
                      f"{_agg([l['pde_calls'] / max(l['iterations'], 1) for l in L], 2)} | "
                      f"{_agg([l['wall_s'] / max(l['iterations'], 1) * 1000 for l in L])} |")
        md.append("")
        md.append("One L-BFGS iteration can cost several PDE evaluations (line search), so compare cost in wall-clock "
                  "and PDE calls, not iterations.")

    # ------------------------------------------------------------ final accuracy
    md += ["", "## Final accuracy (final iterate, percent error vs reference)", ""]
    for case in sorted({k[0] for k in groups}):
        names = None
        rows = []
        for (c, name), rs in groups.items():
            if c != case:
                continue
            ip = [r["summary"]["inferred_params"] for r in rs]
            names = names or list(ip[0].keys())
            rows.append((name, [_agg([p[n]["error_percent"] for p in ip], 2) for n in names]))
        md += [f"**{case}**", "", "| config | " + " | ".join(names) + " |", "| :--- |" + " :--- |" * len(names)]
        md += [f"| {n} | " + " | ".join(v) + " |" for n, v in rows] + [""]

    # ------------------------------------------------------------ cost to accuracy
    md += ["## Cost to reach an error level and stay there (from `progress.csv`)", "",
           "Values are median over seeds of (step / wall-clock s / PDE calls); 'not reached' if any seed never "
           "settles at or below the level.", ""]
    for case in sorted({k[0] for k in groups}):
        cols = [c for c in groups[next(k for k in groups if k[0] == case)][0]["summary"]["param_columns"]
                if c.startswith("Ea") or c in ("pCurv", "sL")]
        for col in cols:
            md += [f"**{case}, parameter `{col}`**", "",
                   "| config | " + " | ".join(f"<= {t:g} %" for t in THRESHOLDS) + " |",
                   "| :--- |" + " :--- |" * len(THRESHOLDS)]
            for (c, name), rs in groups.items():
                if c != case:
                    continue
                cells = []
                for tau in THRESHOLDS:
                    res = [cost_to_threshold(r, col, tau) for r in rs]
                    if any(x is None for x in res):
                        cells.append("not reached")
                    else:
                        m = np.median(np.array(res), axis=0)
                        cells.append(f"{m[0]:.0f} / {m[1]:.1f} s / {m[2]:.0f}")
                md.append(f"| {name} | " + " | ".join(cells) + " |")
            md.append("")

    # ------------------------------------------------------------ plot
    png = os.path.join(root, "benchmark_error_curves.png")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for case in sorted({k[0] for k in groups}):
            cols = [c for c in groups[next(k for k in groups if k[0] == case)][0]["summary"]["param_columns"]
                    if c.startswith("Ea") or c in ("pCurv", "sL")]
            fig, axes = plt.subplots(len(cols), 3, figsize=(15, 3.6 * len(cols)), squeeze=False)
            colors = {n: f"C{i}" for i, (c, n) in enumerate(k for k in groups if k[0] == case)}
            for i, col in enumerate(cols):
                for j, (xi, xl) in enumerate(((0, "step"), (1, "wall-clock (s)"), (2, "PDE calls"))):
                    ax = axes[i][j]
                    for (c, name), rs in groups.items():
                        if c != case:
                            continue
                        for r in rs:
                            e = param_errors(r).get(col)
                            if e is None:
                                continue
                            ax.plot(r["progress"]["data"][:, xi], e, color=colors[name], alpha=0.8, lw=1.2,
                                    label=name if r is rs[0] else None)
                    ax.set_yscale("log")
                    ax.set_xlabel(xl)
                    ax.set_ylabel(f"{col} error (%)")
                    ax.grid(alpha=0.3)
                    if i == 0 and j == 0:
                        ax.legend()
            fig.suptitle(f"{case}: parameter error vs cost")
            fig.tight_layout()
            fig.savefig(png if len({k[0] for k in groups}) == 1 else png.replace(".png", f"_{case}.png"), dpi=130)
            plt.close(fig)
        md += ["", f"Curves: `{os.path.basename(png)}` (error vs step, wall-clock and PDE calls).", ""]
    except Exception as e:  # plotting must never block the tables
        md += ["", f"(plot skipped: {e})", ""]

    md += ["## Caveats", "",
           "- Latency is the Adam-phase wall-clock per step; it includes DeepXDE's periodic test evaluations and "
           "callbacks, identically for every configuration.",
           "- Few seeds: treat ranges as indicative, not as confidence intervals.",
           "- All runs are seeded with deterministic algorithms requested; compare only runs from this report with each "
           "other, not with the unseeded Phase 1 run.", ""]
    path = os.path.join(root, "BENCHMARK_REPORT.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    with open(os.path.join(root, "benchmark_summary.json"), "w") as f:
        json.dump({"warnings": warnings, **js}, f, indent=2, default=float)
    return path, warnings


def cmd_report(a):
    path, warnings = build_report(a.root)
    print("wrote", path)
    for w in warnings:
        print("WARNING:", w)


# ================================================================================================== CLI
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--case", default="case3", choices=list(CONFIGS))
    r.add_argument("--seeds", type=int, nargs="+", default=[42])
    r.add_argument("--out-root", required=True)
    r.add_argument("--n-iter", type=int, default=None, help="Stage 2 Adam steps for the adam configs")
    r.add_argument("--stage1-steps", type=int, default=None)
    r.add_argument("--legacy-pressure", action="store_true", help="case3: Phase 1 behaviour (gas left at 1.14 atm after Case.__init__); default is the fixed 1 atm")
    r.add_argument("--n-domain", type=int, default=None, help="PDE collocation points (fast_pinn default 100)")
    r.add_argument("--adam-steps", type=int, default=500)
    r.add_argument("--lbfgs-maxiter", type=int, default=5000)
    r.add_argument("--iter-per-step", type=int, default=50)
    r.add_argument("--force", action="store_true", help="run even if another training process is active")
    r.add_argument("--allow-cpu", action="store_true")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--keep-going", action="store_true")
    r.add_argument("--configs", nargs="+", default=None,
                   help="run only these configurations (names as in the report, e.g. baseline v1_adam); default all")
    r.set_defaults(fn=cmd_run)
    q = sub.add_parser("report")
    q.add_argument("--root", required=True)
    q.set_defaults(fn=cmd_report)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
