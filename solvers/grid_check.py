"""Independent coverage check of one coverage-grid configuration (our own analysis; uses Amritha's SplitConformal).

    python solvers/grid_check.py data/records/case3_grid/C3-G5-25.csv

Checks: (1) record integrity, (2) error / bias / spread, (3) raw ensemble intervals (Gaussian and empirical-quantile),
(4) does the member spread carry information about the case error, (5) standardised residuals, (6) split-conformal
(absolute and normalised) by leave-one-out and by repeated random splits, (7) sensitivity to the number of members K.
Unit of analysis = one case (one noisy dataset); the estimate of a case is the mean of its members.
"""
import csv
import math
import os
import sys
import collections

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from calibration.conformal import SplitConformal, conformal_quantile  # noqa: E402

PARAMS = {"Lambda": ("pCurv_est", "true_pCurv"), "E_a": ("Ea_est", "true_Ea")}  # Case 3
PARAMS_CASE1 = {"s_L": ("sL_est", "true_sL"), "lambda": ("lam_est", "true_lam"), "E_a": ("Ea_est", "true_Ea")}
LEVELS = (0.5, 0.8, 0.9, 0.95)


def z_of(level):  # two-sided normal quantile
    from statistics import NormalDist
    return NormalDist().inv_cdf(0.5 + level / 2)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(path):
    rows = list(csv.DictReader(open(path)))
    by = collections.defaultdict(list)
    for r in rows:
        by[int(r["data_seed"])].append(r)
    return rows, dict(sorted(by.items()))


def integrity(rows, by):
    print("== 1. integrity")
    print(f"rows {len(rows)}, cases {len(by)}, members/case {sorted({len(v) for v in by.values()})}")
    seeds = [r["member_seed"] for r in rows]
    print("unique member seeds:", len(set(seeds)) == len(seeds), "| data_seed range", min(by), "-", max(by), "(official anchor file = seed 0, not in the grid)")
    for k in ("noise_type", "noise_level", "n_obs", "method", "init_from", "git"):
        print(f"  {k}: {sorted({r[k] for r in rows})}")
    for p, (e, t) in PARAMS.items():
        v = np.array([float(r[e]) for r in rows])
        print(f"  {p}: all finite {np.isfinite(v).all()}, true values {sorted({r[t] for r in rows})}, member range [{v.min():.4g}, {v.max():.4g}]")
    w = np.array([float(r["wall_s"]) for r in rows])
    print(f"  wall per member: mean {w.mean():.0f} s, min {w.min():.0f}, max {w.max():.0f}")


def case_stats(by, e, t):
    mu, sd, tr, ind = [], [], [], []
    for s, m in by.items():
        v = np.array([float(r[e]) for r in m])
        mu.append(v.mean()); sd.append(v.std(ddof=1)); tr.append(float(m[0][t])); ind.append(v)
    return np.array(mu), np.array(sd), np.array(tr), ind


def analyse(by, p, e, t, rng):
    mu, sd, tr, ind = case_stats(by, e, t)
    n = len(mu)
    err = mu - tr
    rel = err / abs(tr) * 100
    print(f"\n================ {p}  (true {tr[0]:.6g}, {n} cases)")
    print("== 2. error / bias / spread")
    print(f"mean|err| {np.mean(np.abs(rel)):.2f} %  median|err| {np.median(np.abs(rel)):.2f} %  RMSE {np.sqrt(np.mean(rel**2)):.2f} %  max|err| {np.max(np.abs(rel)):.2f} %")
    se = rel.std(ddof=1) / math.sqrt(n)
    print(f"bias {rel.mean():+.2f} % (t = {rel.mean()/se:+.2f}, {n-1} dof), between-case sd of error {rel.std(ddof=1):.2f} %")
    print(f"mean member spread (sd) {np.mean(sd)/abs(tr[0])*100:.2f} %, between-case range of sd [{sd.min()/abs(tr[0])*100:.2f}, {sd.max()/abs(tr[0])*100:.2f}] %")
    ind_err = np.concatenate([(v - tr[0]) / abs(tr[0]) * 100 for v in ind])
    print(f"single member |err| mean {np.mean(np.abs(ind_err)):.2f} % vs ensemble-mean |err| {np.mean(np.abs(rel)):.2f} % (averaging gain {np.mean(np.abs(ind_err))/np.mean(np.abs(rel)):.2f}x)")
    print(f"RMS of error / RMS of spread = {np.sqrt(np.mean(err**2))/np.sqrt(np.mean(sd**2)):.2f} (1.0 = spread matches error; >1 = intervals too narrow)")
    # --- 3 raw intervals
    print("== 3. raw ensemble intervals: coverage (Wilson 95 % CI) ")
    print("level | gauss mean+-z*sd          | empirical member quantiles | mean +- z*sd*sqrt(1+1/K)")
    K = len(ind[0])
    for lv in LEVELS:
        z = z_of(lv)
        cg = np.abs(err) <= z * sd
        lo = np.array([np.quantile(v, (1 - lv) / 2) for v in ind]); hi = np.array([np.quantile(v, 1 - (1 - lv) / 2) for v in ind])
        ce = (tr >= lo) & (tr <= hi)
        cp = np.abs(err) <= z * sd * math.sqrt(1 + 1 / K)
        f = lambda c: f"{c.mean():.2f} [{wilson(c.sum(), n)[0]:.2f},{wilson(c.sum(), n)[1]:.2f}]"
        print(f"{lv:.2f}  | {f(cg):<26}| {f(ce):<27}| {f(cp)}")
    # --- 4 does spread carry information
    from scipy.stats import spearmanr, pearsonr
    rho, pv = spearmanr(sd, np.abs(err))
    print("== 4. information in the spread")
    print(f"Spearman(sd, |error|) = {rho:+.2f} (p = {pv:.2f}); Pearson = {pearsonr(sd, np.abs(err))[0]:+.2f}  (0 = spread says nothing about which cases are worse)")
    # --- 5 standardised
    z = err / sd
    print("== 5. standardised residuals z = error / spread (ideal: sd 1)")
    print(f"sd(z) {z.std(ddof=1):.2f}, median|z| {np.median(np.abs(z)):.2f} (ideal 0.67), max|z| {np.max(np.abs(z)):.2f}, |z|>1.645 in {np.sum(np.abs(z) > 1.645)}/{n}")
    return mu, sd, tr, err


def conformal_block(mu, sd, tr, err, alpha_list=(0.1, 0.05), reps=2000, seed=0):
    n = len(mu)
    print("== 6. split conformal (Amritha's SplitConformal; unit = case)")
    rng = np.random.default_rng(seed)
    for alpha in alpha_list:
        need = math.ceil(1 / alpha) - 1
        for norm in (False, True):
            name = "normalised" if norm else "absolute  "
            # leave-one-out
            cov, wid = [], []
            for i in range(n):
                m = np.arange(n) != i
                cp = SplitConformal(alpha, norm).fit(tr[m], mu[m], sd[m] if norm else None)
                if not np.isfinite(cp.q_):
                    cov.append(np.nan); continue
                lo, hi = cp.predict_interval(mu[i:i+1], sd[i:i+1] if norm else None)
                cov.append(float(lo[0] <= tr[i] <= hi[0])); wid.append(hi[0] - lo[0])
            cov = np.array(cov)
            ok = ~np.isnan(cov)
            line = f"alpha {alpha:.2f} {name} LOO: coverage {np.nanmean(cov):.2f} [by construction, not a test; use solvers/split_coverage.py] (n_cal {n-1}, min needed {need})"
            if ok.any():
                line += f", mean width {np.mean(wid)/abs(tr[0])*100:.2f} % of true"
            # repeated random 50/50 splits
            cs, ws = [], []
            for _ in range(reps):
                perm = rng.permutation(n); ci, ti = perm[: n // 2], perm[n // 2:]
                if len(ci) < need:
                    break
                cp = SplitConformal(alpha, norm).fit(tr[ci], mu[ci], sd[ci] if norm else None)
                lo, hi = cp.predict_interval(mu[ti], sd[ti] if norm else None)
                cs.append(np.mean((tr[ti] >= lo) & (tr[ti] <= hi))); ws.append(np.mean(hi - lo))
            if cs:
                line += f" | 50/50 splits: coverage {np.mean(cs):.2f} (sd {np.std(cs):.2f}), width {np.mean(ws)/abs(tr[0])*100:.2f} %"
            else:
                line += f" | 50/50 split impossible (n_cal {n//2} < {need})"
            print(line)


def k_sensitivity(by, e, t, K_list=(4, 6, 8)):
    print("== 7. sensitivity to the number of members K (first K members of each case)")
    for K in K_list:
        mu, sd, tr, errs = [], [], [], []
        for m in by.values():
            v = np.array([float(r[e]) for r in m[:K]])
            mu.append(v.mean()); sd.append(v.std(ddof=1)); tr.append(float(m[0][t]))
        mu, sd, tr = map(np.array, (mu, sd, tr))
        err = mu - tr
        c = {lv: np.mean(np.abs(err) <= z_of(lv) * sd) for lv in (0.8, 0.9)}
        print(f"K={K}: mean|err| {np.mean(np.abs(err))/abs(tr[0])*100:.2f} %, mean sd {np.mean(sd)/abs(tr[0])*100:.2f} %, gaussian cover 80 %: {c[0.8]:.2f}, 90 %: {c[0.9]:.2f}")


def main():
    path = sys.argv[1]
    rows, by = load(path)
    global PARAMS
    if rows[0]["case"] == "case1":
        PARAMS = PARAMS_CASE1
    integrity(rows, by)
    rng = np.random.default_rng(0)
    for p, (e, t) in PARAMS.items():
        mu, sd, tr, err = analyse(by, p, e, t, rng)
        conformal_block(mu, sd, tr, err)
        k_sensitivity(by, e, t)
    # joint view
    L = case_stats(by, *PARAMS["Lambda"]); E = case_stats(by, *PARAMS["E_a"])
    r = np.corrcoef((L[0] - L[2]) / abs(L[2][0]), (E[0] - E[2]) / abs(E[2][0]))[0, 1]
    print(f"\n== joint: correlation of the Lambda error and the E_a error across cases = {r:+.2f}")


if __name__ == "__main__":
    main()
