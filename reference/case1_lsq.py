"""Classical reference for Case 1: weighted least squares + Jacobian (Gauss-Newton) covariance.

Model: the Case 1 reference solver, theta = (lambda, Ea); sL is the solver's eigenvalue,
so its interval comes from the delta method. Residuals are (y - f(theta)) / sigma with the
per-sensor sigma stored in each file (the noise std the data were drawn with).
Parameters are fitted in log space (better conditioned); intervals are reported in
natural units, estimate +/- z * sd (z = 1.645 for 90 %).

Finite-difference steps are relative 1e-2 in log-theta: the solver's profile has up to
~10 K of round-off jitter in the last 0.3 mm (shooting instability, also present in the
reference data), which dominates smaller steps. `--check-step` compares with 5e-3.

Usage (repo root):
    python -m reference.case1_lsq data/draws/case1_gaussian_n05_obs25_s0001.npz [...] --out reference/lsq_case1.csv
"""
import argparse
import csv
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm

from data_generation.build_library import load_dataset
from reference import case1_solver as solver

THETA0 = (0.03, 1.5e5)    # same initial guess as the Case 1 inverse PINN
FD_STEP = 1e-2


class Fit:
    def __init__(self, path):
        self.d = load_dataset(path)
        self.fields = self.d["meta"]["observed_fields"]
        self.y = np.concatenate([self.d["fields"][f] for f in self.fields])
        self.sigma = np.concatenate([self.d["sigma"][f] for f in self.fields])
        self.n_solves = 0

    def model(self, log_theta):
        self.n_solves += 1
        return solver.predict(np.exp(log_theta), self.d["idx"], self.fields)

    def resid(self, log_theta):
        return (self.y - self.model(log_theta)[0]) / self.sigma

    def jac(self, log_theta, step=FD_STEP):
        """Central differences of the residuals and of sL w.r.t. log theta."""
        cols, dsl = [], []
        for j in range(len(log_theta)):
            e = np.zeros_like(log_theta); e[j] = step
            fp, sp = self.model(log_theta + e)
            fm, sm = self.model(log_theta - e)
            cols.append(-(fp - fm) / (2 * step) / self.sigma)
            dsl.append((sp - sm) / (2 * step))
        return np.column_stack(cols), np.array(dsl)


def fit_one(path, level=0.90, check_step=False):
    t0 = time.perf_counter()
    f = Fit(path)
    res = least_squares(f.resid, np.log(THETA0), jac=lambda p: f.jac(p)[0],
                        method="trf", x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=200)
    lt = res.x
    J, dsl = f.jac(lt)
    cov_log = np.linalg.inv(J.T @ J)                # known sigma: no rescaling
    theta = np.exp(lt)
    cov = np.outer(theta, theta) * cov_log          # delta method to natural units
    _, sL = f.model(lt)
    var_sL = dsl @ cov_log @ dsl
    dof = len(f.y) - len(lt)
    chi2_dof = float(np.sum(res.fun ** 2) / dof)
    z = norm.ppf(0.5 + level / 2)

    step_ratio = None
    if check_step:
        J2, _ = f.jac(lt, step=FD_STEP / 2)
        sd1 = np.sqrt(np.diag(np.linalg.inv(J.T @ J)))
        sd2 = np.sqrt(np.diag(np.linalg.inv(J2.T @ J2)))
        step_ratio = float(np.max(np.abs(sd2 / sd1 - 1)))

    meta = f.d["meta"]
    truth = meta["true_params"]
    rows = []
    for name, est, sd in (("sL", sL, np.sqrt(var_sL)),
                          ("lam", theta[0], np.sqrt(cov[0, 0])),
                          ("Ea", theta[1], np.sqrt(cov[1, 1]))):
        lo, hi = est - z * sd, est + z * sd
        rows.append({
            "file": path.split("/")[-1], "config": f"{meta['noise_type']}_{int(round(meta['noise_level']*100)):02d}_obs{meta['n_obs']}",
            "data_seed": meta.get("data_seed", 0), "param": name, "true": truth[name], "estimate": est,
            "err_pct": 100 * (est - truth[name]) / abs(truth[name]), "sd": sd,
            f"lo{int(level*100)}": lo, f"hi{int(level*100)}": hi, "covered": int(lo <= truth[name] <= hi),
            "corr_lam_Ea": cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]), "chi2_dof": chi2_dof,
            "fd_step_sd_change": step_ratio, "status": res.status, "n_solves": f.n_solves,
            "wall_s": time.perf_counter() - t0})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--level", type=float, default=0.90)
    ap.add_argument("--check-step", action="store_true")
    ap.add_argument("--out", default="reference/lsq_case1.csv")
    a = ap.parse_args()
    rows = [r for p in a.files for r in fit_one(p, a.level, a.check_step)]
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['file']:40s} {r['param']:4s} est {r['estimate']:.5g} (true {r['true']:.5g}, err {r['err_pct']:+.2f} %) "
              f"90%: [{r['lo90']:.5g}, {r['hi90']:.5g}] covered={r['covered']} chi2/dof={r['chi2_dof']:.2f}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
