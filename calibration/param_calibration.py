"""
A2a: parameter-level calibration on the per-case ensemble records (absolute-score split conformal),
compared with the raw ensemble interval.

For one configuration, parameter p and nominal level 1-alpha:
  case estimate = mean of the K members;  spread = their standard deviation (records.py)
  raw interval  = estimate +/- z * spread                        (Gaussian reading of the ensemble)
  conformal     = estimate +/- q, q = conformal quantile of |truth - estimate| over a calibration set of cases

Two ways to choose the calibration set:
  odd/even  (plan 3.1) cases with odd data_seed calibrate the even ones and vice versa. Each case is a test
            case once, so PICP = covered cases / n. This is the coverage to report.
  loo       leave-one-out: the other n-1 cases calibrate case i. USED FOR THE WIDTH ONLY. Its coverage is
            ceil(n (1 - alpha)) / n for ANY data (38/40 = 0.950 for n = 40, alpha = 0.05), so it cannot show
            whether calibration works.

Within one configuration even the odd/even coverage cannot expose a miscalibrated method: by exchangeability
its expectation is fixed by the number of calibration cases (about 20/21 here). Evidence of calibration needs
new cases (more seeds), or the shift tests of A3.

Columns: CP = Clopper-Pearson 95 % interval of the odd/even coverage; W/|y| = mean width / |truth| (odd/even,
loo, raw); ECE = mean |coverage - level| over the levels 0.1 ... 0.95.

Run from the repo root:
    python -m calibration.param_calibration data/records/case1_grid data/records/case3_grid [--alpha 0.05]
"""
import sys

import numpy as np
from scipy.stats import beta

from calibration import conformal as C
from calibration import metrics as M
from calibration import records as R

LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])


def clopper_pearson(k, n, conf=0.95):
    """Exact two-sided binomial interval for k successes in n trials."""
    a = (1.0 - conf) / 2.0
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - a, k + 1, n - k))
    return lo, hi


def loo_absolute(est, truth, alpha):
    """Leave-one-out bands: lower, upper, half-width q (one per case). Use for widths, not for coverage."""
    est = np.asarray(est, dtype=float).ravel()
    res = np.abs(truth - est)
    q = np.array([C.conformal_quantile(np.delete(res, i), alpha) for i in range(est.size)])
    return est - q, est + q, q


def oddeven_absolute(est, truth, seeds, alpha):
    """Odd data_seed cases calibrate the even ones and vice versa. Returns lower, upper (one per case)."""
    est = np.asarray(est, dtype=float).ravel()
    seeds = np.asarray(seeds)
    res = np.abs(truth - est)
    q = np.empty(est.size)
    for parity in (0, 1):
        cal, test = seeds % 2 == parity, seeds % 2 != parity
        q[test] = C.conformal_quantile(res[cal], alpha)
    return est - q, est + q


def evaluate(est, sd, truth, seeds, alpha=0.05, levels=LEVELS):
    est, sd = np.asarray(est, float).ravel(), np.asarray(sd, float).ravel()
    n = est.size
    lo, hi = oddeven_absolute(est, truth, seeds, alpha)
    cov = (truth >= lo) & (truth <= hi)
    llo, lhi, _ = loo_absolute(est, truth, alpha)
    rlo, rhi = M.gaussian_interval(est, sd, 1.0 - alpha)
    cov_l = np.array([np.mean(np.abs(truth - est) <= (oddeven_absolute(est, truth, seeds, 1 - l)[1] - est))
                      for l in levels])
    y = abs(truth)
    return {
        "n": n, "k": int(cov.sum()), "picp": float(cov.mean()), "cp": clopper_pearson(int(cov.sum()), n),
        "picp_raw": M.picp(np.full(n, truth), rlo, rhi),
        "w": float(np.mean(hi - lo) / y), "w_loo": float(np.mean(lhi - llo) / y),
        "w_raw": float(np.mean(rhi - rlo) / y),
        "ece_raw": M.ece(np.full(n, truth), est, sd, levels),
        "ece_conf": float(np.mean(np.abs(cov_l - levels))),
    }


def main(folders, alpha=0.05):
    print(f"nominal {1 - alpha:.2f}; conformal = odd/even absolute-score split (loo only for the width)\n")
    print(f"{'config':<11}{'par':<7}{'n':>3}{'PICP':>7}{'CP 95% interval':>17}{'raw':>7}"
          f"{'W/|y|':>8}{'W loo':>8}{'W raw':>8}{'ECEraw':>8}{'ECEcnf':>8}")
    tk = tn = 0
    raw_all = []
    for folder in folders:
        for c in R.load_folder(folder):
            for p in c.params:
                r = evaluate(c.mean(p), c.sd(p), c.truth[p], c.seeds, alpha)
                tk += r["k"]
                tn += r["n"]
                raw_all.append(r["picp_raw"])
                print(f"{c.config_id:<11}{p:<7}{r['n']:>3}{r['picp']:>7.3f}"
                      f"{'[%.2f, %.2f]' % r['cp']:>17}{r['picp_raw']:>7.3f}{r['w']:>8.3f}{r['w_loo']:>8.3f}"
                      f"{r['w_raw']:>8.3f}{r['ece_raw']:>8.3f}{r['ece_conf']:>8.3f}")
    lo, hi = clopper_pearson(tk, tn)
    print(f"\npooled over all configuration x parameter sets: conformal {tk}/{tn} = {tk / tn:.3f}, "
          f"Clopper-Pearson [{lo:.3f}, {hi:.3f}]; mean raw coverage {np.mean(raw_all):.3f}")
    print("(parameters of one case are correlated, so the pooled interval is optimistic)")


if __name__ == "__main__":
    argv = sys.argv[1:]
    alpha = 0.05
    if "--alpha" in argv:
        i = argv.index("--alpha")
        alpha = float(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    if not argv:
        sys.exit(__doc__)
    main(argv, alpha)