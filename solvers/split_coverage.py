"""Split-conformal coverage that is a real test (leave-one-out coverage is ceil(n(1-alpha))/n for any scores, so it cannot fail).

    python solvers/split_coverage.py                       # odd/even case split on every grid record file
    python solvers/split_coverage.py --fresh               # calibrate on cases 1-40, test on the fresh cases 41-60 (data/records/case1_fresh)

Odd/even: calibrate on the odd data seeds, test on the even ones, and the other way round; coverage is pooled over the two directions
(40 test cases per configuration and parameter). Fresh: the calibration set is the 40 cases of the grid, the test set the new cases.
The interval is estimate +- q with q the ceil((n+1)(1-alpha))-th smallest absolute error of the calibration cases. 95 % Clopper-Pearson
intervals are given for the coverage.
"""
import argparse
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


def quantile(cal, alpha):
    n = len(cal)
    k = math.ceil((n + 1) * (1 - alpha))
    return np.inf if k > n else np.sort(cal)[k - 1]


def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def errors(path, params):
    _, by = gc.load(path)
    seeds = sorted(by)
    out = {}
    for pn, (e, t) in params.items():
        mu, sd, tr, _ = gc.case_stats(by, e, t)
        out[pn] = (np.array(seeds), mu - tr, np.abs(tr))
    return out


def report(label, cov_rows):
    for pn, alpha, k, n, width in cov_rows:
        lo, hi = cp(k, n)
        print(f"{label:12s} {pn:7s} alpha {alpha:.2f}  coverage {k / n:.3f} [{lo:.2f}, {hi:.2f}] ({k}/{n})  width {width:.1f} %")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows_out = []
    if a.fresh:
        files = sorted(glob.glob(os.path.join(ROOT, "data", "records", "case1_fresh", "*.csv")))
    else:
        files = sorted(glob.glob(os.path.join(ROOT, "data", "records", "case[13]_grid", "*.csv")))
    for f in files:
        cfg = os.path.splitext(os.path.basename(f))[0]
        params = gc.PARAMS_CASE1 if cfg.startswith("C1") else gc.PARAMS
        e = errors(f, params)
        if a.fresh:
            g = errors(os.path.join(ROOT, "data", "records", "case1_grid", cfg + ".csv"), params)
        for pn in params:
            seeds, err, tr = e[pn]
            for alpha in (0.10, 0.05):
                if a.fresh:
                    cal = np.abs(g[pn][1]); test = np.abs(err)
                    q = quantile(cal, alpha)
                    k, n, width = int(np.sum(test <= q)), len(test), 2 * q / tr[0] * 100
                else:
                    odd, even = seeds % 2 == 1, seeds % 2 == 0
                    k = n = 0
                    ws = []
                    for cal_m, test_m in ((odd, even), (even, odd)):
                        q = quantile(np.abs(err[cal_m]), alpha)
                        k += int(np.sum(np.abs(err[test_m]) <= q)); n += int(test_m.sum()); ws.append(2 * q / tr[0] * 100)
                    width = float(np.mean(ws))
                lo, hi = cp(k, n)
                rows_out.append({"config": cfg, "param": pn, "alpha": alpha, "covered": k, "n_test": n, "coverage": k / n,
                                 "cp95_lo": lo, "cp95_hi": hi, "mean_width_pct": width})
                print(f"{cfg:10s} {pn:7s} alpha {alpha:.2f}  coverage {k / n:.3f} [{lo:.2f}, {hi:.2f}] ({k}/{n})  width {width:.1f} %")
    tot = {}
    for r in rows_out:
        t = tot.setdefault(r["alpha"], [0, 0])
        t[0] += r["covered"]; t[1] += r["n_test"]
    for al, (k, n) in tot.items():
        lo, hi = cp(k, n)
        print(f"POOLED alpha {al:.2f}: {k}/{n} = {k / n:.3f} [{lo:.3f}, {hi:.3f}]")
    out = a.out or os.path.join(ROOT, "data", "records", "split_coverage_fresh.csv" if a.fresh else "split_coverage_oddeven.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows_out)
    print("wrote", out)


if __name__ == "__main__":
    main()
