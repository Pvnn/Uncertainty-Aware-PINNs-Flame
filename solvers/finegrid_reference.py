"""Observation hook for fast_pinn (Case 3): take the observations, and the reference used for the error metrics, from a
finer Cantera solution than the Phase 1 501-point one.

Only the data change: loss scales, network, collocation points and seeds stay as built, so a run with this hook and a run
without it are directly comparable. Used to test whether the Lambda error of the inverse problem comes from the grid error
of the reference data (solvers/SOLVER_BENCHMARK.md section 5b-7).
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.interpolate import interp1d

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def make_hook(n_grid=4001):
    from solvers.lambda_floor import solve

    def hook(case, args):
        sim, _ = solve(n_grid)
        x = np.asarray(sim.grid)
        case.func_u_interp = interp1d(x, np.asarray(sim.velocity), kind="linear")
        case.func_V_interp = interp1d(x, np.asarray(sim.spread_rate), kind="linear")
        case.func_T_interp = interp1d(x, np.asarray(sim.T), kind="linear")
        case.func_Ys_interp = interp1d(x, np.asarray(sim.Y), kind="linear")
        case.func_rho_interp = interp1d(x, np.asarray(sim.density), kind="linear", fill_value="extrapolate")
        case.pCurv_refe = float(sim.L[0])
        # rebuild the observation constraints (last 3 + n_species entries) at the same locations, same loss scales
        n_spe = args.gas.n_species
        ob_x = case.ob_x
        case.ob_u, case.ob_V, case.ob_T = case.func_u(ob_x), case.func_V(ob_x), case.func_T(ob_x)
        case.ob_Ys = case.func_Ys(ob_x)
        cls = type(case.icbcocs[-1])
        new = [cls(ob_x, case.ob_u, component=0, scale=args.scales["u"]),
               cls(ob_x, case.ob_V, component=1, scale=args.scales["V"]),
               cls(ob_x, case.ob_T, component=2, scale=args.scales["T"])]
        new += [cls(ob_x, case.ob_Ys[:, k:k + 1], component=k + 3, scale=args.scales["Ys"][k]) for k in range(n_spe)]
        case.icbcocs[-(3 + n_spe):] = new
        print(f"[finegrid_reference] observations and reference taken from the {n_grid}-point solution, "
              f"Lambda_ref = {case.pCurv_refe:.2f}", flush=True)

    return hook


def main():
    from solvers.fast_pinn import FastPinnConfig, run
    from solvers.hybrid_lbfgs import HybridConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=4001)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-domain", type=int, default=1000)
    ap.add_argument("--stage1-steps", type=int, default=5000)
    ap.add_argument("--adam-steps", type=int, default=500)
    ap.add_argument("--lbfgs-maxiter", type=int, default=5000)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    cfg = FastPinnConfig(case="case3", engine="v1", optimizer="hybrid", seed=a.seed, out_root=a.out_root,
                         tag=a.tag or f"grid{a.grid}", n_domain=a.n_domain, stage1_steps=a.stage1_steps,
                         observation_hook=make_hook(a.grid),
                         hybrid=HybridConfig(adam_steps=a.adam_steps, lbfgs_maxiter=a.lbfgs_maxiter, lbfgs_iter_per_step=50))
    s = run(cfg)
    print(json.dumps({k: s[k] for k in ("run_dir", "inferred_params", "total_wall_s")}, indent=2))


if __name__ == "__main__":
    main()
