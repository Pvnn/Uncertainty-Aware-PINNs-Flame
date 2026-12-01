"""Calibrate at theta0, test at perturbed theta (Case 1, G5-25).

    python solvers/perturbed_coverage.py [study]     # default study case1_perturbed; e.g. case1_perturbed_large

Calibration: the 40 cases of C1-G5-25 (data/records/case1_grid, data generated at the true parameters theta0).
Test: the cases of data/records/case1_perturbed/C1-G5-25-<corner>.csv, data generated at lambda*f_lam, Ea*f_Ea by the reference solver
(reference/case1_solver.py); the truth of a test case is the perturbed value stored in its record (true_* columns).
Two intervals per parameter: ABSOLUTE (estimate +- q, q the conformal quantile of the calibration errors in natural units) and RELATIVE
(estimate +- q_rel * |estimate|, q_rel the quantile of |error| / |truth| at theta0). Coverage with Clopper-Pearson 95 % intervals, per corner and pooled.
"""
import csv
import glob
import math
import os
import sys

import numpy as np
from scipy.stats import beta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "solvers"))
import grid_check as gc  # noqa: E402

ALPHA = (0.10, 0.05)


def quantile(cal, alpha):
    n = len(cal)
    k = math.ceil((n + 1) * (1 - alpha))
    return np.inf if k > n else np.sort(cal)[k - 1]


def cp(k, n, a=0.05):
    return (0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)), (1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k))


def per_case(path, params):
    _, by = gc.load(path)
    out = {}
    for pn, (e, t) in params.items():
        mu, sd, tr, _ = gc.case_stats(by, e, t)
        out[pn] = (mu, tr)
    return out


def main():
    study = sys.argv[1] if len(sys.argv) > 1 else "case1_perturbed"
    case3 = "case3" in study
    params = gc.PARAMS if case3 else gc.PARAMS_CASE1
    cal = per_case(os.path.join(ROOT, "data", "records", "case3_grid" if case3 else "case1_grid", "C3-G5-25.csv" if case3 else "C1-G5-25.csv"), params)
    files = sorted(glob.glob(os.path.join(ROOT, "data", "records", study, "*.csv")))
    rows = []
    pooled = {}
    for f in files:
        corner = os.path.splitext(os.path.basename(f))[0].replace("C1-G5-25-", "").replace("C3-G5-25-", "")
        te = per_case(f, params)
        for pn in params:
            mu_c, tr_c = cal[pn]
            mu_t, tr_t = te[pn]
            abs_cal, rel_cal = np.abs(mu_c - tr_c), np.abs(mu_c - tr_c) / np.abs(tr_c)
            err = mu_t - tr_t
            for alpha in ALPHA:
                qa, qr = quantile(abs_cal, alpha), quantile(rel_cal, alpha)
                cov_a = np.abs(err) <= qa
                cov_r = np.abs(err) <= qr * np.abs(mu_t)
                for kind, cov in (("absolute", cov_a), ("relative", cov_r)):
                    k, n = int(cov.sum()), len(cov)
                    lo, hi = cp(k, n)
                    rows.append(dict(corner=corner, param=pn, alpha=alpha, kind=kind, covered=k, n=n, coverage=k / n, cp_lo=lo, cp_hi=hi,
                                     mean_signed_err_pct=float(np.mean(err / np.abs(tr_t)) * 100), mean_abs_err_pct=float(np.mean(np.abs(err) / np.abs(tr_t)) * 100),
                                     cal_mean_abs_err_pct=float(np.mean(rel_cal) * 100)))
                    t = pooled.setdefault((pn, alpha, kind), [0, 0])
                    t[0] += k; t[1] += n
    for r in rows:
        print(f"{r['corner']:6s} {r['param']:7s} a={r['alpha']:.2f} {r['kind']:8s} coverage {r['coverage']:.2f} [{r['cp_lo']:.2f},{r['cp_hi']:.2f}] "
              f"({r['covered']}/{r['n']})  signed err {r['mean_signed_err_pct']:+.2f} %  |err| {r['mean_abs_err_pct']:.2f} % (calibration |err| {r['cal_mean_abs_err_pct']:.2f} %)")
    print("--- pooled over corners")
    for (pn, alpha, kind), (k, n) in sorted(pooled.items()):
        lo, hi = cp(k, n)
        print(f"{pn:7s} a={alpha:.2f} {kind:8s} coverage {k / n:.3f} [{lo:.2f},{hi:.2f}] ({k}/{n})")
    if rows:
        out = os.path.join(ROOT, "data", "records", "perturbed_coverage.csv" if study == "case1_perturbed" else f"{study}_coverage.csv")
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader(); w.writerows(rows)
        print("wrote", out)


if __name__ == "__main__":
    main()
