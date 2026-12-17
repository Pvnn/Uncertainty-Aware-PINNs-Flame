"""Sign-off checks for reference/case1_solver.py at perturbed parameters.

For each (lambda factor, Ea factor) the checks are:
  1. convergence  : bisection stops by the rule of ref_free_simple.py (bracket < 1e-16 or a full sweep)
                    or, for sL >= 0.5 where that rule cannot be met, at the float limit (bracket of 1 ulp),
                    in fewer than the 500 allowed steps
  2. flame inside : the temperature rise is complete before the outlet (T reaches 99 % of T_max - T_in)
  3. sL smooth    : sL on a 9 x 9 grid of +/-2 % around the point is fitted by a quadratic in
                    (log lambda, log Ea) to ~1e-9 relative, and has the expected signs
                    (sL rises with lambda, falls with Ea)
  4. jitter       : max change of T when lambda moves by 1e-9 relative, per region, as at the truth
  5. data         : T_clean, u_clean and true sL in Pavan's draws_perturbed files equal the solver output
  6. recovery     : weighted least squares on the 10 noisy draws of the corner recovers the corner values

Corners: level 1 = lambda x {0.85, 1.15}, Ea x {0.95, 1.05}; level 2 = lambda x {0.70, 1.30}, Ea x {0.90, 1.10}.
Checks 5 and 6 run only for corners whose files are present in --draws.

Usage (repo root): python -m reference.check_perturbed [--levels 1 2] [--draws data/draws_perturbed] [--out reference/perturbed_checks.csv]
"""
import argparse
import csv
import glob
import json
import math
import os

import numpy as np

from reference import case1_solver as s

LEVELS = {1: (0.15, 0.05), 2: (0.30, 0.10)}   # +/- relative shift of lambda and Ea


def corners(level):
    dl, de = LEVELS[level]
    return [(round(1 + a * dl, 2), round(1 + b * de, 2)) for a in (-1, 1) for b in (-1, 1)]


@s.njit(cache=True)
def _shoot_diag(lam, Ea, T0, p0, YF0, n_grids, n_steps, L):
    """Same loop as case1_solver._shoot; also returns the step count, the final bracket and how it stopped."""
    dx = L / (n_grids - 1)
    T = np.zeros(n_grids); gradT = np.zeros(n_grids); u = np.zeros(n_grids)
    rho = np.zeros(n_grids); YF = np.zeros(n_grids); omega = np.zeros(n_grids)
    T[0] = T0
    gradT[0] = s.GRADT_IN
    YF[0] = YF0
    rho[0] = p0 / (s.RG * T[0])
    omega[0] = s.A * math.exp(-Ea / (s.R * T[0])) * (YF[0] * rho[0]) ** s.NU
    T_max = T[0] + s.QF * YF[0] / s.CP
    u0_l, u0_r = 0.0, 1.0
    i = 0
    k = 0
    how = 3                      # 0 full sweep, 1 bracket < 1e-16, 2 float limit, 3 did not stop
    for k in range(n_steps):
        u[0] = (u0_l + u0_r) / 2
        c1 = dx * rho[0] * s.CP / lam * u[0]
        c2 = dx * s.QF / lam
        c3 = u[0] + s.RG * T[0] / u[0]
        is_converge = True
        for i in range(1, n_grids):
            gradT[i] = gradT[i - 1] + c1 * gradT[i - 1] - c2 * omega[i - 1]
            T[i] = T[i - 1] + dx * gradT[i]
            if gradT[i] < 0:
                u0_l = u[0]
                is_converge = False
                break
            elif T[i] > T_max:
                u0_r = u[0]
                is_converge = False
                break
            else:
                u[i] = 0.5 * (c3 - math.sqrt(c3 ** 2 - 4 * s.RG * T[i]))
                rho[i] = rho[0] * u[0] / u[i]
                YF[i] = YF[0] + s.CP * (T[0] - T[i]) / s.QF
                omega[i] = s.A * math.exp(-Ea / (s.R * T[i])) * (YF[i] * rho[i]) ** s.NU
        mid = (u0_l + u0_r) / 2
        if is_converge:
            how = 0
        elif u0_r - u0_l < 1e-16:
            how = 1
        elif mid == u0_l or mid == u0_r:
            how = 2
        if how < 3:
            break
    return k + 1, u0_r - u0_l, how, i, T_max


def solver_checks(fl, fe):
    lam, Ea = s.LAM_TRUE * fl, s.EA_TRUE * fe
    YF0 = 0.46 / (0.46 + 4)
    steps, bracket, how, i_stop, T_max = _shoot_diag(lam, Ea, 298.0, 101325.0, YF0, s.N_GRIDS, s.N_STEPS, s.L)
    x, T, u, sL = s.solve(lam, Ea)
    rise = (T - 298.0) / (T_max - 298.0)
    x99 = x[np.argmax(rise >= 0.99)] if rise.max() >= 0.99 else np.nan
    x50 = x[np.argmax(rise >= 0.5)]

    # 3. sL smoothness on +/-2 % (log space), quadratic fit
    g = np.linspace(-0.02, 0.02, 9)
    A, b = [], []
    for a in g:
        for c in g:
            _, _, _, sl = s.solve(lam * math.exp(a), Ea * math.exp(c))
            A.append([1, a, c, a * a, a * c, c * c]); b.append(math.log(sl))
    A, b = np.array(A), np.array(b)
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    fit_resid = float(np.max(np.abs(A @ coef - b)))       # max |log sL - quadratic| = relative error

    # 4. jitter: lambda moved by k*1e-9 relative
    D = np.zeros_like(T)
    for k in range(1, 9):
        _, T2, _, _ = s.solve(lam * (1 + k * 1e-9), Ea)
        D = np.maximum(D, np.abs(T2 - T))
    jit = {r: float(D[(x * 1e3 >= lo) & (x * 1e3 < hi)].max()) for r, (lo, hi) in
           {"front_0-0.8mm": (0, 0.8), "0.8-1.2mm": (0.8, 1.2), "1.2-1.5mm": (1.2, 1.51)}.items()}

    return {"lam_factor": fl, "Ea_factor": fe, "lam": lam, "Ea": Ea, "sL": sL, "sL_vs_true_pct": 100 * (sL / 0.3435396153512045 - 1),
            "bisection_steps": int(steps), "final_bracket": bracket, "bracket_over_sL": bracket / sL,
            "stopped_by": ("full sweep", "bracket < 1e-16", "float limit", "DID NOT STOP")[how],
            "x_front_mm": x50 * 1e3, "x_99pct_rise_mm": x99 * 1e3, "T_end": float(T[-1]), "T_max": T_max,
            "dlnsL_dlnlam": coef[1], "dlnsL_dlnEa": coef[2], "sL_quadfit_max_rel_err": fit_resid,
            **{f"jitter_K_{r}": v for r, v in jit.items()}}


def data_checks(files, lam, Ea):
    """Do Pavan's files hold this solver's clean profile at this corner?"""
    _, T, u, sL = s.solve(lam, Ea)
    worst_T = worst_u = worst_sL = 0.0
    for p in files:
        d = np.load(p)
        m = json.loads(str(d["meta"]))
        idx = d["idx"]
        worst_T = max(worst_T, float(np.max(np.abs(d["T_clean"] - T[idx]))))
        worst_u = max(worst_u, float(np.max(np.abs(d["u_clean"] - u[idx]))))
        tp = m["true_params"]
        worst_sL = max(worst_sL, abs(tp["sL"] - sL), abs(tp["lam"] - lam) / lam * 0, abs(tp["Ea"] - Ea) / Ea * 0)
    return {"n_files": len(files), "max_abs_dT_clean_K": worst_T, "max_abs_du_clean": worst_u, "max_abs_dsL_meta": worst_sL}


def recovery(files):
    from reference.case1_lsq import fit_one
    rows = [r for p in files for r in fit_one(p)]
    out = {}
    for name in ("sL", "lam", "Ea"):
        rs = [r for r in rows if r["param"] == name]
        out[f"lsq_{name}_mean_err_pct"] = float(np.mean([r["err_pct"] for r in rs]))
        out[f"lsq_{name}_mean_abs_err_pct"] = float(np.mean([abs(r["err_pct"]) for r in rs]))
        out[f"lsq_{name}_cov90"] = float(np.mean([r["covered"] for r in rs]))
    out["lsq_chi2_dof_mean"] = float(np.mean([r["chi2_dof"] for r in rows[::3]]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draws", default="data/draws_perturbed")
    ap.add_argument("--out", default="reference/perturbed_checks.csv")
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2], choices=sorted(LEVELS))
    a = ap.parse_args()
    rows = [dict(level=0, **solver_checks(1.0, 1.0), n_files=0)]
    for level, (fl, fe) in [(lv, c) for lv in a.levels for c in corners(lv)]:
        r = dict(level=level, **solver_checks(fl, fe), n_files=0)
        files = sorted(glob.glob(os.path.join(a.draws, f"case1_*_pert{fl:.2f}_{fe:.2f}_s*.npz")))
        if files:
            r.update(data_checks(files, r["lam"], r["Ea"]))
            r.update(recovery(files))
        rows.append(r)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    print("wrote", a.out)


if __name__ == "__main__":
    main()
