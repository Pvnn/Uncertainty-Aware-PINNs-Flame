"""Is Lambda identifiable from the Case 3 observations, and where does the loss want it?

Part A (``scan``): hold a trained network fixed (and E_a at its trained value), vary Lambda, evaluate the exact weighted
training loss of the PINN (DeepXDE's own, same points, same weights). Fast, CPU is enough. It shows the sensitivity of the
residual to Lambda at the trained fields, but the fields cannot adapt, so it is an upper envelope of the true profile.

Part B (``profile``): for each fixed Lambda, restart from the same trained network, refit the network and E_a with the hybrid
trainer (collocation points frozen, so every Lambda sees the same points), and record the final loss. The minimum of this
profile is the Lambda that the loss itself prefers. A flat profile means weak identifiability; a sharp minimum away from the
Cantera Lambda means the PINN's equations and Cantera's disagree.

    python solvers/lambda_profile.py scan    --ckpt <final-*.pt> --out <dir>
    python solvers/lambda_profile.py profile --ckpt <final-*.pt> --out <dir>
"""
import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("DDE_BACKEND", "pytorch")

import deepxde as dde  # noqa: E402

dde.config.real.set_float64()

from solvers.fast_pinn import FastPinnConfig, _build_case3, _warm_start  # noqa: E402
from solvers.hybrid_lbfgs import EvalCounter, HybridConfig, train_hybrid  # noqa: E402
from utils.seed import set_seed  # noqa: E402

LAMBDA_CANTERA = -13646.100527594539  # Phase 1 reference (501-point grid); the 4,001-point value is -13575.25


def build(ckpt, seed, n_domain):
    cfg = FastPinnConfig(case="case3", engine="v1", optimizer="adam", seed=seed, n_domain=n_domain)
    set_seed(seed)
    run_dir = tempfile.mkdtemp() + "/"
    os.makedirs(run_dir + "models")
    built = _build_case3(cfg, run_dir, EvalCounter())
    info = _warm_start(ckpt, built)
    return cfg, built, info


def set_lambda(built, value):
    with torch.no_grad():
        built.para_dict["pCurv"].fill_(value * built.scales["pCurv"])


def scan(a):
    cfg, built, info = build(a.ckpt, a.seed, a.n_domain)
    model = built.model
    model.compile("adam", 1e-3, loss_weights=built.loss_weights, external_trainable_variables=built.ext_vars)
    set_seed(a.seed)
    X, y, aux = built.data.train_next_batch()
    n_eq = len(built.case.names["equations"])
    trained = info["anchor_parameters"]["pCurv"]
    grid = sorted(set(np.round(np.linspace(a.lo, a.hi, a.n), 3).tolist() + [LAMBDA_CANTERA, -13575.25, trained]))
    rows = []
    for lam in grid:
        set_lambda(built, lam)
        _, losses = model._outputs_losses(True, X, y, aux)
        losses = np.asarray(losses)
        rows.append({"Lambda": lam, "total": float(losses.sum()), "pde": float(losses[:n_eq].sum()),
                     "data_and_bc": float(losses[n_eq:].sum())})
        print(json.dumps(rows[-1]), flush=True)
    return {"mode": "scan", "ckpt": os.path.abspath(a.ckpt), "trained_Lambda": trained, "rows": rows}


def profile(a):
    rows = []
    for lam in a.lambdas:
        cfg, built, info = build(a.ckpt, a.seed, a.n_domain)
        set_lambda(built, lam)
        other_vars = [v for k, v in built.para_dict.items() if k != "pCurv"]  # E_a trainable, Lambda frozen
        hyb = HybridConfig(adam_steps=a.adam_steps, adam_lr=a.adam_lr, lbfgs_maxiter=a.lbfgs_maxiter,
                           lbfgs_iter_per_step=50)
        t0 = time.perf_counter()
        s = train_hybrid(built.model, hyb, loss_weights=built.loss_weights, external_trainable_variables=other_vars,
                         callbacks=[], run_lbfgs=True)
        ea = float(built.para_dict["Ea1"].detach().item()) / built.scales["Ea1"]
        r = {"Lambda": lam, "loss_train": s["lbfgs"]["loss_train"], "loss_test": s["lbfgs"]["loss_test"],
             "Ea": ea, "wall_s": time.perf_counter() - t0}
        rows.append(r)
        print(json.dumps(r), flush=True)
    return {"mode": "profile", "ckpt": os.path.abspath(a.ckpt), "trained_Lambda": info["anchor_parameters"]["pCurv"],
            "hybrid": vars(hyb) if hasattr(hyb, "__dict__") else str(hyb), "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["scan", "profile"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-domain", type=int, default=1000)
    ap.add_argument("--lo", type=float, default=-20000.0)
    ap.add_argument("--hi", type=float, default=-8000.0)
    ap.add_argument("--n", type=int, default=49)
    ap.add_argument("--lambdas", type=float, nargs="+",
                    default=[-12000.0, LAMBDA_CANTERA, -14600.0, -15560.0, -16500.0, -18000.0])
    ap.add_argument("--adam-steps", type=int, default=200)
    ap.add_argument("--adam-lr", type=float, default=3e-4)
    ap.add_argument("--lbfgs-maxiter", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = (scan if a.mode == "scan" else profile)(a)
    with open(os.path.join(a.out, f"lambda_{a.mode}.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
