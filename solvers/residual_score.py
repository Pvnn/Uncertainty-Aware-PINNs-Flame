"""Does a fit-quality score of a case predict how wrong its parameter estimate is? (alternative to the member spread)

    python solvers/residual_score.py data/records/case1_grid/C1-G5-25.csv

The ensemble spread turned out not to predict which cases have large errors (grid_check.py, Spearman ~ 0). This script tests a
score that comes from the fit itself and is read from files that already exist (no new runs):

  score_member = final training objective of the member (PDE residual + weighted data misfit), Case 1: ``adam.loss_train``;
                 Case 3: the fresh-point objective kept by the guard (``fresh_guard.best_validation``), else the L-BFGS / Adam
                 training loss
  score_case   = mean over the case's members

For each parameter: Spearman(score_case, |error|) and split-conformal intervals whose width scales with the score
(normalised scores with scale = score_case) compared with the absolute ones (leave-one-out coverage and mean width).
A positive, significant Spearman and a narrower normalised width would make the score useful; otherwise it is reported as negative.
"""
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "solvers"))
import grid_check as gc  # noqa: E402
from calibration.conformal import SplitConformal  # noqa: E402


def member_score(run_dir):
    d = run_dir if os.path.isabs(run_dir) else os.path.join(ROOT, run_dir)
    with open(os.path.join(d, "summary.json")) as f:
        s = json.load(f)
    g = s.get("fresh_guard")
    if g and g.get("best_validation") is not None:
        return float(g["best_validation"])
    for k in ("lbfgs", "adam"):
        v = s.get(k)
        if v and v.get("loss_train") is not None:
            return float(v["loss_train"])
    return float("nan")


def main():
    path = sys.argv[1]
    rows, by = gc.load(path)
    if rows[0]["case"] == "case1":
        gc.PARAMS = gc.PARAMS_CASE1
    scores = np.array([np.mean([member_score(r["run_dir"]) for r in m]) for m in by.values()])
    print(f"{os.path.basename(path)}: {len(by)} cases; case score min/median/max = {scores.min():.3g} / {np.median(scores):.3g} / {scores.max():.3g}")
    if not np.isfinite(scores).all() or (scores <= 0).any():
        print("  some scores missing or not positive: cannot normalise")
        return
    from scipy.stats import spearmanr
    for p, (e, t) in gc.PARAMS.items():
        mu, sd, tr, ind = gc.case_stats(by, e, t)
        err = np.abs(mu - tr)
        rho, pv = spearmanr(scores, err)
        rho_sd, _ = spearmanr(sd, err)
        out = [f"{p}: Spearman(score, |err|) = {rho:+.2f} (p = {pv:.2f}); for comparison Spearman(spread, |err|) = {rho_sd:+.2f}"]
        for alpha in (0.10, 0.05):
            res = {}
            for norm in (False, True):
                cov, wid = [], []
                n = len(mu)
                for i in range(n):
                    m = np.arange(n) != i
                    cp = SplitConformal(alpha, norm).fit(tr[m], mu[m], scores[m] if norm else None)
                    lo, hi = cp.predict_interval(mu[i:i + 1], scores[i:i + 1] if norm else None)
                    cov.append(lo[0] <= tr[i] <= hi[0]); wid.append(hi[0] - lo[0])
                res[norm] = (np.mean(cov), np.mean(wid) / abs(tr[0]) * 100)
            out.append(f"   alpha {alpha:.2f}: absolute coverage {res[False][0]:.2f} width {res[False][1]:.2f} % | score-normalised coverage {res[True][0]:.2f} width {res[True][1]:.2f} %")
        print("\n".join(out))


if __name__ == "__main__":
    main()
