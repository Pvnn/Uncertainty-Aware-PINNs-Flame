"""Generalisation check for a trained Case 3 model (run folder written by solvers/fast_pinn.py).

A model is trusted only if it also holds where it was not trained. Three checks, all on the CPU (set CUDA_VISIBLE_DEVICES=-1):

 1. Fresh-point PDE residual: the mean squared residual of each equation on N new random points (several draws) against the
    training PDE loss recorded in losses_history.csv. A ratio near 1 means the physics holds off the collocation points; a ratio
    in the thousands means the network fitted its frozen points (see solvers/SOLVER_BENCHMARK.md section 5b-4).
 2. Field error on the 4,001-point Cantera solution (8x finer than the 501-point reference used for training and for the usual
    error metrics), over all points and over the 3,500 points that are NOT on the 501-point grid (the "unseen" points).
 3. Parameter errors against the exact values.

Usage:  python solvers/generalization.py <run_dir> [<run_dir> ...] [--legacy-pressure] [--draws 5] [--n 1000] [--out file.json]
"""
import argparse
import csv
import glob
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from solvers.case3_setup import build_case3  # noqa: E402
from solvers.fast_pinn import _warm_start  # noqa: E402
from solvers.lambda_floor import solve  # noqa: E402
from solvers.vectorized_ad import make_ode  # noqa: E402
from utils import harness as H  # noqa: E402

N_EQ = 8  # continuity, momentum, energy, 5 species


def _train_pde_loss(run_dir):
    """Sum of the PDE terms in the last row of losses_history.csv (or None)."""
    p = os.path.join(run_dir, "losses_history.csv")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        rows = list(csv.reader(f))
    last = [float(v) for v in rows[-1][1:1 + N_EQ]]
    return float(sum(last)), last


def l2re(pred, ref):
    return float(np.linalg.norm(pred - ref) / np.linalg.norm(ref) * 100.0)


def _load_baseline(ck, run_dir, built, scales, step=None):
    """Phase 1 checkpoints (DeepXDE's own files) hold only the network; the inferred parameters are in the last row of
    parameters_history.csv (physical values; the step must match the checkpoint)."""
    H.load_checkpoint(ck, built.net)
    with open(os.path.join(run_dir, "parameters_history.csv")) as f:
        rows = [r for r in csv.reader(f) if r and not r[0].lstrip().startswith(("#", "e", "s"))]
    if step is not None:  # parameters at an intermediate step (e.g. the end of the Adam phase of a hybrid run)
        sel = [r for r in rows if int(float(r[0])) == int(step)]
        if not sel:
            raise ValueError(f"no parameters row for step {step}")
        rows = sel
    step, lam, ea = (float(v) for v in rows[-1][:3])
    stem = os.path.basename(ck)
    assert str(int(step)) in stem, f"parameters row is step {int(step)} but the checkpoint is {stem}"
    with torch.no_grad():
        built.para_dict["pCurv"].fill_(lam * scales["pCurv"])
        built.para_dict["Ea1"].fill_(ea * scales["Ea1"])


def check(run_dir, legacy_pressure=False, draws=5, n=1000, sim_cache={}, checkpoint=None, step=None):
    ck = checkpoint or H.latest_checkpoint(run_dir, "final") or sorted(glob.glob(os.path.join(run_dir, "models", "final-*.pt")))[-1]
    args, case, net = build_case3(n_ob=16, noise_level=0.0)
    if not legacy_pressure:
        args.gas.TP = args.gas.T, args.p
    built = SimpleNamespace(net=net, para_dict={"pCurv": case.pCurv_infe_s, "Ea1": case.Eas_infe_s[0]}, scales=args.scales)
    if (torch.load(ck, map_location="cpu").get("extra") or {}).get("external_variables"):
        _warm_start(ck, built)
    else:
        _load_baseline(ck, run_dir, built, args.scales, step)
    net.eval()
    ode = make_ode(case, net, "v1")

    # 1. fresh-point residual
    torch.manual_seed(12345)
    np.random.seed(12345)
    fresh = []
    for d in range(draws):
        x = case.geom.random_points(n, random="pseudo")
        xt = torch.tensor(x, dtype=torch.float64, requires_grad=True)
        res = ode(xt, net(xt))
        fresh.append([float(torch.mean(r ** 2)) for r in res[:N_EQ]])
    fresh = np.array(fresh)
    f_tot = fresh.sum(axis=1)
    tr = _train_pde_loss(run_dir)

    # 2. fields on the fine reference (4,001 points; every 8th point is a 501-grid point)
    if 4001 not in sim_cache:
        sim_cache[4001] = solve(4001)[0]
    sim = sim_cache[4001]
    xg = np.asarray(sim.grid)
    with torch.no_grad():
        out = net(torch.tensor(xg[:, None], dtype=torch.float64)).numpy()
    refs = {"u": np.asarray(sim.velocity), "V": np.asarray(sim.spread_rate), "T": np.asarray(sim.T)}
    preds = {"u": out[:, 0], "V": out[:, 1], "T": out[:, 2]}
    for k, nm in enumerate(args.gas.species_names):
        refs["Y_" + nm] = np.asarray(sim.Y)[k]
        preds["Y_" + nm] = out[:, 3 + k]
    off = np.ones(len(xg), dtype=bool)
    off[::8] = False
    fields = {k: {"all_pct": l2re(preds[k], refs[k]), "unseen_pct": l2re(preds[k][off], refs[k][off])} for k in refs}

    # the training data come from the 501-point solution; its own distance to the 4,001-point solution is a floor for the above
    if 501 not in sim_cache:
        sim_cache[501] = solve(501)[0]
    s5 = sim_cache[501]
    x5 = np.asarray(s5.grid)
    with torch.no_grad():
        o5 = net(torch.tensor(x5[:, None], dtype=torch.float64)).numpy()
    r5 = {"u": np.asarray(s5.velocity), "V": np.asarray(s5.spread_rate), "T": np.asarray(s5.T)}
    p5 = {"u": o5[:, 0], "V": o5[:, 1], "T": o5[:, 2]}
    for k, nm in enumerate(args.gas.species_names):
        r5["Y_" + nm] = np.asarray(s5.Y)[k]
        p5["Y_" + nm] = o5[:, 3 + k]
    ref501_vs_4001 = {k: l2re(r5[k], refs[k][::8]) for k in refs}  # 501-grid points are every 8th point of the 4,001 grid
    fields501 = {k: l2re(p5[k], r5[k]) for k in r5}

    lam = float(case.pCurv_infe_s.item() / args.scales["pCurv"])
    ea = float(case.Eas_infe_s[0].item() / args.scales["Ea1"])
    ea_true = float(args.gas1d.AbEs[0, 2].cpu().numpy().item())
    return {
        "run_dir": run_dir, "checkpoint": ck, "gas_pressure_Pa": float(args.gas.P),
        "Lambda": {"inferred": lam, "true": float(case.pCurv_refe), "error_pct": abs(lam - case.pCurv_refe) / abs(case.pCurv_refe) * 100},
        "Ea": {"inferred": ea, "true": ea_true, "error_pct": abs(ea - ea_true) / ea_true * 100},
        "fresh_point_pde_loss": {"mean": float(f_tot.mean()), "min": float(f_tot.min()), "max": float(f_tot.max()),
                                 "n_points": n, "draws": draws, "per_equation_mean": fresh.mean(axis=0).tolist()},
        "train_pde_loss": tr[0] if tr else None,
        "fresh_over_train": float(f_tot.mean() / tr[0]) if tr else None,
        "fields_vs_4001pt_cantera": fields,
        "fields_vs_501pt_cantera_on_its_grid_pct": fields501,
        "reference_501_vs_4001_pct": ref501_vs_4001,
        "fields_worst_unseen_pct": max(v["unseen_pct"] for v in fields.values()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--legacy-pressure", action="store_true")
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--checkpoint", default=None, help="checkpoint to load (default: final-*.pt of the run); one per run folder")
    ap.add_argument("--step", type=int, default=None, help="with a model_last-N.pt checkpoint: the parameters row N to use")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = []
    for r in a.runs:
        s = check(r.rstrip("/\\"), a.legacy_pressure, a.draws, a.n, checkpoint=a.checkpoint, step=a.step)
        out.append(s)
        fp = s["fresh_point_pde_loss"]
        print(f"{os.path.basename(r.rstrip('/'))}: Lambda {s['Lambda']['error_pct']:.3f} %  Ea {s['Ea']['error_pct']:.3f} %  "
              f"fresh PDE loss {fp['mean']:.3g} (train {s['train_pde_loss']}, ratio {s['fresh_over_train']})  "
              f"worst unseen-field L2RE {s['fields_worst_unseen_pct']:.3f} %", flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
