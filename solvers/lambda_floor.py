"""Grid-convergence study of the Case 3 reference (Cantera counterflow premixed flame, mechanism 1S_CH4_MP1).

The Phase 1 reference (counterflow_prem/ref_solution/ref_ctf_pre.py) is solved on a fixed uniform 501-point grid with
refinement switched off; the "true" Lambda (pressure curvature) is sim.L[0] of that solution. This script re-solves the same
problem on finer grids with identical settings and reports how Lambda and the main profiles change, to see how much of the
PINN's Lambda error (about 14 %) is a discretisation property of the reference rather than of the optimiser.

Run from the repository root (the mechanism file is read from there):  python solvers/lambda_floor.py
CPU only, no GPU needed.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

import cantera as ct

ct.use_legacy_rate_constants(False)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def solve(n_grid=None, refine=False, length=0.02, phi=0.8, mech="1S_CH4_MP1.yaml"):
    gas = ct.Solution(os.path.join(ROOT, mech))
    gas.TP = 300.0, ct.one_atm
    gas.set_equivalence_ratio(phi, "CH4:1.0", "O2:1.0, N2:3.76")
    grid = np.linspace(0, length, n_grid) if n_grid else None
    sim = (ct.CounterflowPremixedFlame(gas, grid=grid) if grid is not None
           else ct.CounterflowPremixedFlame(gas, width=length))
    sim.reactants.mdot = 1.0
    sim.reactants.T = 300.0
    sim.reactants.X = gas.X
    sim.products.mdot = 1.0
    sim.products.T = 300.0
    sim.products.X = "N2:1"
    sim.boundary_emissivities = 0.0, 0.0
    sim.radiation_enabled = False
    sim.set_initial_guess(equilibrate=False)
    sim.set_refine_criteria(ratio=4, slope=0.2, curve=0.3, prune=0.04)
    t0 = time.perf_counter()
    if refine:
        sim.solve(0, auto=True)
    else:
        sim.solve(0, refine_grid=False)
    return sim, time.perf_counter() - t0


def summary(sim):
    T = np.asarray(sim.T)
    return {"n_points": int(len(sim.grid)), "Lambda": float(sim.L[0]), "T_max": float(T.max()),
            "x_at_Tmax": float(sim.grid[int(T.argmax())]), "u_max": float(np.max(sim.velocity)),
            "V_max": float(np.max(sim.spread_rate))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grids", type=int, nargs="+", default=[251, 501, 1001, 2001, 4001])
    ap.add_argument("--refined", action="store_true", help="also solve with Cantera's automatic grid refinement")
    ap.add_argument("--out", default=os.path.join(ROOT, "solvers", "runs", "lambda_floor"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    stored = os.path.join(ROOT, "counterflow_prem", "ref_solution", "results", "1S_CH4_MP1", "p1.00_phi0.80", "data", "pCurv.npy")
    rows = []
    for n in a.grids:
        try:
            sim, dt = solve(n)
            r = summary(sim) | {"mode": "uniform, no refinement", "solve_s": round(dt, 1)}
            np.savez(os.path.join(a.out, f"profile_uniform_{n}.npz"), x=sim.grid, T=sim.T, u=sim.velocity, V=sim.spread_rate)
        except Exception as e:  # report convergence failures instead of hiding them
            r = {"n_points": n, "mode": "uniform, no refinement", "error": repr(e)[:200]}
        rows.append(r)
        print(json.dumps(r), flush=True)
    if a.refined:
        sim, dt = solve(None, refine=True)
        r = summary(sim) | {"mode": "auto refinement", "solve_s": round(dt, 1)}
        np.savez(os.path.join(a.out, "profile_auto.npz"), x=sim.grid, T=sim.T, u=sim.velocity, V=sim.spread_rate)
        rows.append(r)
        print(json.dumps(r), flush=True)
    out = {"stored_Lambda_Phase1": float(np.load(stored).item()) if os.path.exists(stored) else None,
           "cantera": ct.__version__, "runs": rows}
    with open(os.path.join(a.out, "lambda_floor.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
