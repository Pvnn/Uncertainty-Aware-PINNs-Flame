"""
Sample-size study: how many calibration cases does the absolute-score conformal band need?

Residual of a case = |truth - case estimate| (case estimate = mean of the 8 members, records.py).
For n calibration cases drawn at random from a pool and a nominal level 1-alpha, the band half-width is the
ceil((n+1)(1-alpha))-th smallest calibration residual (infinite when n < 1/alpha - 1: n < 19 at 95 %, n < 9 at 90 %).

  fresh   pool = the 40 grid cases of C1-G5-25 / C1-G5-50, test = the 20 fresh cases (seeds 41-60)
          n = 5, 10, 20, 30, 40  (n = 40 is a single calibration set)
  grid    pool = the 40 cases of each configuration, test = the 40 - n cases left over, n = 5, 10, 20, 30

Columns: finite = share of calibration draws that give a finite band; cov = mean held-out coverage over the
finite draws and its standard deviation across draws; W/|y| = mean full width / |truth|.
Within one configuration the MEAN coverage is fixed by n (about n/(n+1) of the way to 1 - alpha), so the
informative columns are the spread of coverage and the width. Sets of one case share cases, so the
pooled numbers are optimistic.

Run from the repo root:
    python -m calibration.sample_size data/records/case1_grid data/records/case3_grid --fresh data/records/case1_fresh [--repeats 500]
"""
import sys

import numpy as np

from calibration import conformal as C
from calibration import records as R
from calibration.param_calibration import clopper_pearson

NS_FRESH = (5, 10, 20, 30, 40)
NS_GRID = (5, 10, 20, 30)
ALPHAS = (0.10, 0.05)


def draw_study(pool_res, truth_abs, n, alpha, repeats, rng, test_res=None):
    """
    pool_res: residuals of the pool of cases. Draw n of them at random as calibration set, `repeats` times.
    test_res: fixed test residuals (fresh cases); None = the cases of the pool not drawn.
    Returns dict(finite, cov_mean, cov_std, width, k, m): k covered of m test decisions over the finite draws.
    """
    pool_res = np.asarray(pool_res, dtype=float)
    reps = 1 if n >= pool_res.size else repeats
    covs, widths, k, m = [], [], 0, 0
    for _ in range(reps):
        idx = rng.permutation(pool_res.size)[:n]
        q = C.conformal_quantile(pool_res[idx], alpha)
        if not np.isfinite(q):
            continue
        if test_res is None:
            mask = np.ones(pool_res.size, dtype=bool)
            mask[idx] = False
            test = pool_res[mask]
        else:
            test = np.asarray(test_res, dtype=float)
        hit = test <= q
        covs.append(hit.mean())
        widths.append(2.0 * q / truth_abs)
        k += int(hit.sum())
        m += test.size
    out = {"finite": len(covs) / reps, "k": k, "m": m}
    out["cov_mean"] = float(np.mean(covs)) if covs else float("nan")
    out["cov_std"] = float(np.std(covs)) if len(covs) > 1 else float("nan")
    out["width"] = float(np.mean(widths)) if widths else float("nan")
    return out


def _residuals(cfg, p):
    return np.abs(cfg.truth[p] - cfg.mean(p))


def run(grid_folders, fresh_folder=None, repeats=500, seed=0):
    rng = np.random.default_rng(seed)
    tables = {}
    fresh = {c.config_id: c for c in R.load_folder(fresh_folder)} if fresh_folder else {}
    for folder in grid_folders:
        for cfg in R.load_folder(folder):
            for p in cfg.params:
                res = _residuals(cfg, p)
                y = abs(cfg.truth[p])
                for a in ALPHAS:
                    for n in NS_GRID:
                        tables.setdefault(("grid", n, a), []).append(draw_study(res, y, n, a, repeats, rng))
                    if cfg.config_id in fresh:
                        fres = _residuals(fresh[cfg.config_id], p)
                        for n in NS_FRESH:
                            tables.setdefault(("fresh", n, a), []).append(draw_study(res, y, n, a, repeats, rng, fres))
    return tables


def _avg(rows, key):
    v = [r[key] for r in rows if np.isfinite(r[key])]
    return float(np.mean(v)) if v else float("nan")


def report(tables):
    for kind, title in (("fresh", "TEST = fresh cases (seeds 41-60), calibration drawn from the 40 grid cases"),
                        ("grid", "TEST = the grid cases not drawn (calibration and test both from the 40-case grid)")):
        keys = sorted((k for k in tables if k[0] == kind), key=lambda k: (-k[2], k[1]))
        if not keys:
            continue
        print(f"\n{title}\nsets averaged: {len(tables[keys[0]])}")
        print(f"{'alpha':>6}{'n_cal':>6}{'finite':>8}{'cov mean':>10}{'cov sd':>8}{'W/|y|':>9}{'covered/tested':>17}")
        for _, n, a in keys:
            rows = tables[(kind, n, a)]
            k = sum(r["k"] for r in rows)
            m = sum(r["m"] for r in rows)
            fin = _avg(rows, "finite")
            if m == 0:
                print(f"{a:>6.2f}{n:>6}{fin:>8.2f}{'no finite band (n < %d)' % (int(np.ceil(1 / a)) - 1):>43}")
                continue
            print(f"{a:>6.2f}{n:>6}{fin:>8.2f}{_avg(rows, 'cov_mean'):>10.3f}{_avg(rows, 'cov_std'):>8.3f}"
                  f"{_avg(rows, 'width'):>9.3f}{'%d/%d' % (k, m):>17}")
    print("\nfresh, n = 40 pooled (one calibration set): covered/tested with Clopper-Pearson 95 %:")
    for a in ALPHAS:
        rows = tables.get(("fresh", 40, a), [])
        if rows:
            k, m = sum(r["k"] for r in rows), sum(r["m"] for r in rows)
            lo, hi = clopper_pearson(k, m)
            print(f"  alpha {a:.2f}: {k}/{m} = {k / m:.3f}  [{lo:.3f}, {hi:.3f}]  (the 3 parameters of a case are correlated)")


if __name__ == "__main__":
    argv = sys.argv[1:]
    fresh, repeats = None, 500
    if "--fresh" in argv:
        i = argv.index("--fresh")
        fresh = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    if "--repeats" in argv:
        i = argv.index("--repeats")
        repeats = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    if not argv:
        sys.exit(__doc__)
    report(run(argv, fresh, repeats))