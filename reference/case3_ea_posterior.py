"""Classical reference for Case 3: one-dimensional posterior over Ea with Cantera, Lambda derived (G5).

Forward model: the Case 3 reference setup of counterflow_prem/ref_solution/ref_ctf_pre.py (Cantera
CounterflowPremixedFlame, 1S_CH4_MP1, phi 0.8, 1 atm, 501 fixed grid points, no refinement) with the
activation energy of the single reaction replaced by Ea. Lambda (sim.L, N/m^4) is not a free parameter:
with fixed inlet mass fluxes the solver returns it as an eigenvalue, so it is a function Lambda(Ea).

Every solve restarts from the same converged solution at the true Ea and uses tightened tolerances,
so the likelihood is a deterministic, smooth function of Ea (consecutive restarts otherwise leave a
path dependence of about 4e-5 in Lambda).

Likelihood: Gaussian with the per-sensor sigma stored in the file, all observed fields (u, V, T, 5 Y's).
Prior: flat in Ea. Posterior on a grid: a coarse scan locates the mode, then a fine grid of +/-6
posterior sd. Reported: mean, median and the equal-tailed 90 % interval of Ea and of Lambda(Ea).

Usage (repo root; needs 1S_CH4_MP1.yaml where Cantera finds it, as in the README setup):
    python -m reference.case3_ea_posterior data/draws/case3_gaussian_n05_obs25_s0001.npz --out reference/case3_ea_posterior.csv
"""
import argparse
import csv
import os
import time

import cantera as ct
import numpy as np

from data_generation.build_library import load_dataset

EA_TRUE = 8.368e7                     # J/kmol (2.0e4 cal/mol in the mechanism)
SPECIES = ("O2", "H2O", "CH4", "CO2", "N2")
RTOL, ATOL = 1e-7, 1e-13


class Flame:
    def __init__(self, mech="1S_CH4_MP1.yaml"):
        ct.use_legacy_rate_constants(False)
        self.gas = ct.Solution(mech)
        self.gas.TP = 300.0, ct.one_atm
        self.gas.set_equivalence_ratio(0.8, "CH4:1.0", "O2:1.0, N2:3.76")
        sim = ct.CounterflowPremixedFlame(self.gas, grid=np.linspace(0, 0.02, 501))
        sim.reactants.mdot = 1; sim.reactants.T = 300.0; sim.reactants.X = self.gas.X
        sim.products.mdot = 1; sim.products.T = 300.0; sim.products.X = "N2:1"
        sim.boundary_emissivities = 0.0, 0.0
        sim.radiation_enabled = False
        sim.flame.set_steady_tolerances(default=[RTOL, ATOL])
        sim.flame.set_transient_tolerances(default=[RTOL, ATOL])
        self.sim = sim
        self.set_Ea(EA_TRUE)
        sim.set_initial_guess(equilibrate=False)
        sim.solve(0, refine_grid=False)
        self.base = sim.to_array()            # converged state at the true Ea: every solve restarts here
        self.n_solves = 1

    def set_Ea(self, Ea):
        r = self.gas.reaction(0)
        r.rate = ct.ArrheniusRate(r.rate.pre_exponential_factor, r.rate.temperature_exponent, Ea)
        self.gas.modify_reaction(0, r)

    def solve(self, Ea):
        self.set_Ea(Ea)
        self.sim.from_array(self.base)
        self.sim.solve(0, refine_grid=False)
        self.n_solves += 1
        sim = self.sim
        names = self.gas.species_names
        prof = {"u": sim.velocity.copy(), "V": sim.spread_rate.copy(), "T": sim.T.copy()}
        for s in SPECIES:
            prof["Y_" + s] = sim.Y[names.index(s)].copy()
        return prof, float(sim.L[0])


def loglik(flame, d, Ea):
    prof, lam = flame.solve(Ea)
    idx, ll = d["idx"], 0.0
    for f in d["meta"]["observed_fields"]:
        r = (d["fields"][f] - prof[f][idx]) / d["sigma"][f]
        ll -= 0.5 * float(r @ r)
    return ll, lam


def weighted_quantiles(values, w, qs):
    o = np.argsort(values)
    v, cw = values[o], np.cumsum(w[o]) / np.sum(w)
    return [float(np.interp(q, cw, v)) for q in qs]


def run(path, level=0.90, n_fine=81, grid_out=None):
    t0 = time.perf_counter()
    d = load_dataset(path)
    fl = Flame()
    # coarse scan: +/-5 % around the truth's neighbourhood is far wider than the posterior
    coarse = EA_TRUE * np.linspace(0.95, 1.05, 21)
    llc = np.array([loglik(fl, d, e)[0] for e in coarse])
    k = int(np.argmax(llc))
    k = min(max(k, 1), len(coarse) - 2)
    # quadratic through the top three points -> mode and curvature -> posterior sd estimate
    x3, y3 = coarse[k - 1:k + 2], llc[k - 1:k + 2]
    a, b, _ = np.polyfit(x3 - x3[1], y3, 2)
    mode = x3[1] - b / (2 * a)
    sd = np.sqrt(-1 / (2 * a)) if a < 0 else 0.01 * EA_TRUE
    for _ in range(2):                    # refine the curvature estimate close to the mode
        h = 0.5 * sd
        y = np.array([loglik(fl, d, mode + s * h)[0] for s in (-1, 0, 1)])
        a = (y[0] - 2 * y[1] + y[2]) / (2 * h * h)
        b = (y[2] - y[0]) / (2 * h)
        mode, sd = mode - b / (2 * a), np.sqrt(-1 / (2 * a))
    fine = mode + sd * np.linspace(-6, 6, n_fine)
    res = [loglik(fl, d, e) for e in fine]
    ll = np.array([r[0] for r in res])
    lam = np.array([r[1] for r in res])
    w = np.exp(ll - ll.max())
    w /= np.trapezoid(w, fine) if hasattr(np, "trapezoid") else np.trapz(w, fine)
    dx = np.gradient(fine)
    wq = w * dx                               # probability mass per grid point
    # smoothness of the log-likelihood: residual of a quadratic fit relative to its range
    qfit = np.polyval(np.polyfit(fine - mode, ll, 2), fine - mode)
    smooth = float(np.max(np.abs(ll - qfit)))

    truth = d["meta"]["true_params"]
    q = [0.5 - level / 2, 0.5, 0.5 + level / 2]
    rows = []
    for name, vals, true in (("Ea", fine, truth["Ea"]), ("pCurv", lam, truth["pCurv"])):
        lo, med, hi = weighted_quantiles(vals, wq, q)
        lo, hi = min(lo, hi), max(lo, hi)
        mean = float(np.sum(vals * wq) / np.sum(wq))
        rows.append({"file": os.path.basename(path), "data_seed": d["meta"].get("data_seed", 0), "param": name,
                     "true": true, "post_mean": mean, "post_median": med,
                     "post_sd": float(np.sqrt(np.sum((vals - mean) ** 2 * wq) / np.sum(wq))),
                     f"lo{int(level*100)}": lo, f"hi{int(level*100)}": hi, "covered": int(lo <= true <= hi),
                     "halfwidth_pct": (hi - lo) / 2 / abs(true) * 100,
                     "err_median_pct": 100 * (med - true) / abs(true),
                     "loglik_quadfit_max_dev": smooth, "chi2_dof_at_mode": float(-2 * ll.max() / (
                         sum(len(d["fields"][f]) for f in d["meta"]["observed_fields"]) - 1)),
                     "n_grid": n_fine, "n_solves": fl.n_solves, "wall_s": time.perf_counter() - t0})
    if grid_out:
        with open(grid_out, "w", newline="") as fh:
            wr = csv.writer(fh, lineterminator="\n")
            wr.writerow(["Ea", "loglik", "posterior_density", "pCurv"])
            wr.writerows(zip(fine, ll, w, lam))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--level", type=float, default=0.90)
    ap.add_argument("--n-fine", type=int, default=81)
    ap.add_argument("--out", default="reference/case3_ea_posterior.csv")
    a = ap.parse_args()
    rows = []
    for p in a.files:
        rows += run(p, a.level, a.n_fine, grid_out=a.out.replace(".csv", "_grid_" + os.path.basename(p).replace(".npz", ".csv")))
        for r in rows[-2:]:
            print(f"{r['file']} {r['param']:5s} median {r['post_median']:.6g} (true {r['true']:.6g}, {r['err_median_pct']:+.3f} %) "
                  f"90%: [{r['lo90']:.6g}, {r['hi90']:.6g}] covered={r['covered']} half-width {r['halfwidth_pct']:.3f} % "
                  f"chi2/dof {r['chi2_dof_at_mode']:.2f} solves {r['n_solves']} {r['wall_s']:.0f}s", flush=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
