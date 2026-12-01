"""Fair comparison after calibration: conformal intervals around the estimate of each method, Case 3 (or Case 1) cases 1..N.

    python solvers/baseline_conformal.py case3 C3-G5-25 20

Per method (warm ensemble K = 8, Laplace parameters-only and last-layer, MC dropout) and per parameter: raw coverage of
mean +- 1.645 sd; Spearman(sd, |error|); and leave-one-out split-conformal at alpha 0.10 and 0.05 with the ABSOLUTE score
(|true - estimate|, so it depends on the point estimate only) and the NORMALISED score (|true - estimate| / sd of the method), with the
mean width as % of the true value. Leave-one-out coverage equals ceil(n(1-alpha))/n for any scores, so it is not a test; the width is what differs. Leave-one-out uses N - 1
calibration cases (>= 19 are needed for alpha 0.05).
"""
import csv
import math
import os
import sys

import numpy as np
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from calibration.conformal import SplitConformal  # noqa: E402

CASES = {"case3": {"Lambda": ("pCurv", "pCurv_est"), "E_a": ("Ea", "Ea_est")},
         "case1": {"s_L": ("sL", "sL_est"), "lambda": ("lam", "lam_est"), "E_a": ("Ea", "Ea_est")}}


def load(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def loo(est, tr, sd, alpha, norm):
    n = len(est)
    cov, wid = [], []
    for i in range(n):
        m = np.arange(n) != i
        cp = SplitConformal(alpha, norm).fit(tr[m], est[m], sd[m] if norm else None)
        lo, hi = cp.predict_interval(est[i:i + 1], sd[i:i + 1] if norm else None)
        cov.append(lo[0] <= tr[i] <= hi[0]); wid.append(hi[0] - lo[0])
    return float(np.mean(cov)), float(np.mean(wid)) / abs(tr[0]) * 100


def main():
    case, config, last = sys.argv[1], sys.argv[2], int(sys.argv[3])
    rec = lambda study: os.path.join(ROOT, "data", "records", study, f"{config}.csv")
    grid, lap, drop = load(rec(f"{case}_grid")), load(rec(f"{case}_laplace")), load(rec(f"{case}_dropout"))
    seeds = range(1, last + 1)
    for pname, (key, col) in CASES[case].items():
        methods = {}
        est, sd, tr = [], [], []
        for s in seeds:
            rows = [r for r in grid if int(r["data_seed"]) == s]
            v = np.array([float(r[col]) for r in rows])
            est.append(v.mean()); sd.append(v.std(ddof=1)); tr.append(float(rows[0]["true_" + key]))
        methods["ensemble K=8"] = (np.array(est), np.array(sd), np.array(tr))
        for mode in ("last_layer", "params"):
            rows = sorted([r for r in lap if r["mode"] == mode and int(r["data_seed"]) in seeds], key=lambda r: int(r["data_seed"]))
            methods["Laplace " + mode] = tuple(np.array([float(r[c]) for r in rows]) for c in (col, key + "_sd", "true_" + key))
        rows = sorted([r for r in drop if int(r["data_seed"]) in seeds], key=lambda r: int(r["data_seed"]))
        methods["MC dropout"] = tuple(np.array([float(r[c]) for r in rows]) for c in (col, key + "_sd", "true_" + key))
        print(f"\n{pname} ({config}, cases 1..{last})")
        print(f"{'method':22s} {'n':>3s} {'mean|err|%':>10s} {'raw90':>6s} {'Spearman':>9s} | {'abs 90 %':>9s} {'norm 90 %':>10s} | {'abs 95 %':>9s} {'norm 95 %':>10s}   (widths, % of true)")
        for name, (e, s_, t) in methods.items():
            err = np.abs(e - t)
            rho = spearmanr(s_, err)[0]
            raw = float(np.mean(err <= 1.645 * s_))
            w = {}
            for alpha in (0.10, 0.05):
                for norm in (False, True):
                    w[(alpha, norm)] = loo(e, t, s_, alpha, norm)[1]
            print(f"{name:22s} {len(e):3d} {err.mean() / abs(t[0]) * 100:10.2f} {raw:6.2f} {rho:+9.2f} | {w[(0.10, False)]:9.2f} {w[(0.10, True)]:10.2f} | {w[(0.05, False)]:9.2f} {w[(0.05, True)]:10.2f}")


if __name__ == "__main__":
    main()
