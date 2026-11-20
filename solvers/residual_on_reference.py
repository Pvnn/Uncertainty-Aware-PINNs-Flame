"""Evaluate the PINN's physics residual (Case 3, counterflow, `Case.ode`) on the Cantera reference fields themselves.

The Cantera solution (uniform grid, no refinement, as in Phase 1) is turned into a differentiable function of x with
a cubic spline, so no network is involved and the residual's derivatives are exact derivatives of the spline. Lambda
(pressure curvature) enters only the radial-momentum residual, linearly, so for every point the value of Lambda that
would make that residual zero ("implied Lambda") follows from two evaluations. If the PINN's equations were consistent
with Cantera's discretised equations, the implied Lambda would be constant in x and equal to Cantera's own Lambda.

    python solvers/residual_on_reference.py --grid 4001 --out solvers/runs/residual_on_reference
CPU only.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.interpolate import CubicSpline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("DDE_BACKEND", "pytorch")

from solvers.case3_setup import build_case3  # noqa: E402
from solvers.lambda_floor import solve  # noqa: E402


class SplineFields(torch.nn.Module):
    """x (n,1) -> [u, V, T, Y_1..Y_5] (n, 8), a differentiable cubic spline through the reference solution."""

    def __init__(self, x, cols):
        super().__init__()
        cs = CubicSpline(x, cols, axis=0)
        self.register_buffer("knots", torch.tensor(cs.x, dtype=torch.float64))
        self.register_buffer("c", torch.tensor(cs.c, dtype=torch.float64))  # (4, n-1, ncols)

    def forward(self, x):
        idx = (torch.bucketize(x[:, 0].detach(), self.knots) - 1).clamp(0, self.c.shape[1] - 1)
        dx = x - self.knots[idx][:, None]
        c = self.c[:, idx, :]  # (4, n, ncols)
        return ((c[0] * dx + c[1]) * dx + c[2]) * dx + c[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=4001)
    ap.add_argument("--n-points", type=int, default=4000)
    ap.add_argument("--margin", type=float, default=0.0005, help="m cut from each end of the domain")
    ap.add_argument("--fix-pressure", action="store_true",
                    help="reset the Cantera gas to 1 atm after the Case is built (Case.__init__ leaves it at about 1.14 atm)")
    ap.add_argument("--ea", type=float, default=None, help="set the activation energy (J/kmol) used by the residual; "
                    "default keeps the initial guess of the inverse problem (1e8), the reference value is 8.368e7")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    args, case, net = build_case3(n_ob=16, noise_level=0.0)
    p_after_case = float(args.gas.P)
    if a.fix_pressure:
        args.gas.TP = args.gas.T, args.p
    if a.ea is not None:
        with torch.no_grad():
            case.Eas_infe_s[0].fill_(a.ea * args.scales["Ea1"])
    sim, _ = solve(a.grid)
    x_ref = np.asarray(sim.grid)
    cols = np.column_stack([sim.velocity, sim.spread_rate, sim.T, np.asarray(sim.Y).T])
    model = SplineFields(x_ref, cols)
    lam_cantera = float(sim.L[0])

    x = torch.tensor(np.linspace(a.margin, 0.02 - a.margin, a.n_points)[:, None], dtype=torch.float64, requires_grad=True)

    def residuals(lam):
        with torch.no_grad():
            case.pCurv_infe_s.fill_(lam * args.scales["pCurv"])
        y = model(x)
        res = case.ode(x, y)
        return [r.detach().numpy()[:, 0] for r in res]

    r0 = residuals(0.0)
    r1 = residuals(1.0)
    names = case.names["equations"]
    k = r1[1] - r0[1]  # d(momentum residual)/d(Lambda), constant in x up to scaling
    implied = -r0[1] / k
    xs = x.detach().numpy()[:, 0]
    rc = residuals(lam_cantera)
    rp = residuals(-15564.5)

    def msq(rs):
        return {n: float(np.mean(r ** 2)) for n, r in zip(names, rs)}

    lam_ls = float(-np.sum(r0[1] * k) / np.sum(k * k))
    T = np.asarray(sim.T)
    xT = float(x_ref[int(np.argmax(np.gradient(T, x_ref)))])  # position of the steepest temperature rise
    zone = {"preheat (x < xT - 1 mm)": xs < xT - 0.001, "flame (|x - xT| <= 1 mm)": np.abs(xs - xT) <= 0.001,
            "burnt (x > xT + 1 mm)": xs > xT + 0.001}
    out = {"fix_pressure": a.fix_pressure, "Ea_used": float(case.Eas_infe_s[0].item() / args.scales["Ea1"]), "gas_pressure_after_Case_Pa": p_after_case, "gas_pressure_used_Pa": float(args.gas.P),
           "grid": a.grid, "lambda_cantera": lam_cantera, "lambda_pinn_loss_minimum": -15564.5,
           "implied_lambda": {"least_squares_all": lam_ls, "mean": float(implied.mean()), "median": float(np.median(implied)),
                              "std": float(implied.std()), "min": float(implied.min()), "max": float(implied.max())},
           "implied_lambda_by_zone": {z: {"mean": float(implied[m].mean()), "std": float(implied[m].std()), "n": int(m.sum())}
                                      for z, m in zone.items()},
           "x_steepest_T": xT, "mean_square_residuals_at_cantera_lambda": msq(rc),
           "mean_square_residuals_at_pinn_lambda": msq(rp)}
    tag = ("_fixedP" if a.fix_pressure else "") + ("_trueEa" if a.ea is not None else "")
    with open(os.path.join(a.out, f"residual_on_reference_{a.grid}{tag}.json"), "w") as f:
        json.dump(out, f, indent=2)
    np.savez(os.path.join(a.out, f"implied_lambda_{a.grid}{tag}.npz"), x=xs, implied=implied,
             **{f"res_{n}": r for n, r in zip(names, rc)})
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
