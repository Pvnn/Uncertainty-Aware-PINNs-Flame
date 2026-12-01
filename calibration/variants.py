"""
A2b: interval variants on the per-case ensemble records, all calibrated with the odd/even case split
(odd data_seed cases calibrate the even ones and vice versa; every case is a test case once).

  absolute        est +/- q                        q from |truth - est|
  normalised      est +/- q * sd                   q from |truth - est| / sd   (sd = member spread of the case)
  bias_corrected  (est - b) +/- q                  b = mean signed calibration error; each calibration score uses
                                                   the b of the OTHER calibration cases (cross-fitted), the test
                                                   cases use the b of all of them
  cqr             [lo - q, hi + q]                 lo, hi = member quantiles alpha/2, 1-alpha/2;
                                                   q from max(lo - truth, truth - hi)   (conformalised quantile
                                                   regression on the ensemble members; q can be negative)

With 40 cases there are 20 calibration cases per fold: a 95 % band needs at least 19, and then q is the largest
(or second largest) calibration score, so these bands are wide and noisy. Coverage of any variant within one
configuration is fixed by exchangeability up to the number of calibration cases; the informative column is
the WIDTH at that coverage. bias_corrected is only approximately valid (b is estimated on the calibration cases).

Run from the repo root:
    python -m calibration.variants data/records/case1_grid data/records/case3_grid [--alpha 0.05] [--config C1-G5-25,C3-G5-25]
"""
import sys

import numpy as np

from calibration import conformal as C
from calibration import records as R
from calibration.param_calibration import clopper_pearson


def _folds(seeds):
    seeds = np.asarray(seeds)
    for parity in (0, 1):
        cal = seeds % 2 == parity
        yield cal, ~cal


def absolute(est, sd, mem, truth, cal, te, alpha):
    q = C.conformal_quantile(np.abs(truth - est[cal]), alpha)
    return est[te] - q, est[te] + q


def normalised(est, sd, mem, truth, cal, te, alpha):
    if np.any(sd <= 0):
        raise ValueError("normalised needs a positive member spread for every case")
    q = C.conformal_quantile(np.abs(truth - est[cal]) / sd[cal], alpha)
    return est[te] - q * sd[te], est[te] + q * sd[te]


def bias_corrected(est, sd, mem, truth, cal, te, alpha):
    e = est[cal] - truth                                   # signed calibration errors
    m = e.size
    b_loo = (e.sum() - e) / max(m - 1, 1)                  # mean of the OTHER calibration errors
    q = C.conformal_quantile(np.abs(e - b_loo), alpha)
    c = est[te] - e.mean()
    return c - q, c + q


def cqr(est, sd, mem, truth, cal, te, alpha):
    lo, hi = np.quantile(mem, [alpha / 2.0, 1.0 - alpha / 2.0], axis=1)
    q = C.conformal_quantile(np.maximum(lo[cal] - truth, truth - hi[cal]), alpha)
    return lo[te] - q, hi[te] + q


METHODS = {"absolute": absolute, "normalised": normalised, "bias_corrected": bias_corrected, "cqr": cqr}


def run_param(est, sd, mem, truth, seeds, alpha, methods=METHODS):
    """Returns {method: (covered_count, n, mean_width / |truth|)} using the odd/even folds."""
    est, sd, mem = np.asarray(est, float), np.asarray(sd, float), np.asarray(mem, float)
    out = {}
    for name, fn in methods.items():
        k, n, w = 0, 0, []
        for cal, te in _folds(seeds):
            lo, hi = fn(est, sd, mem, truth, cal, te, alpha)
            k += int(np.sum((truth >= lo) & (truth <= hi)))
            n += lo.size
            w.append(hi - lo)
        out[name] = (k, n, float(np.mean(np.concatenate(w)) / abs(truth)))
    return out


def main(folders, alpha=0.05, only=None):
    names = list(METHODS)
    rows = []
    for folder in folders:
        for c in R.load_folder(folder):
            if only and c.config_id not in only:
                continue
            for p in c.params:
                r = run_param(c.mean(p), c.sd(p), c.members[p], c.truth[p], c.seeds, alpha)
                rows.append((c.config_id, p, r))
    print(f"nominal {1 - alpha:.2f}, odd/even split; each cell: coverage / mean width relative to |truth|\n")
    print(f"{'config':<11}{'par':<7}" + "".join(f"{m:>20}" for m in names))
    for cid, p, r in rows:
        print(f"{cid:<11}{p:<7}" + "".join(f"{r[m][0] / r[m][1]:>10.3f} /{r[m][2]:>7.3f}" for m in names))
    print("\nOver all sets listed above:")
    print(f"{'method':<16}{'pooled coverage':>17}{'CP 95% interval':>18}{'mean W/W_abs':>14}{'narrower than abs':>19}")
    for m in names:
        k = sum(r[m][0] for _, _, r in rows)
        n = sum(r[m][1] for _, _, r in rows)
        ratio = [r[m][2] / r["absolute"][2] for _, _, r in rows]
        lo, hi = clopper_pearson(k, n)
        print(f"{m:<16}{k / n:>11.3f} ({k}/{n}){'[%.3f, %.3f]' % (lo, hi):>18}{np.mean(ratio):>14.3f}"
              f"{sum(x < 1 for x in ratio):>12}/{len(ratio)}")
    print("(parameters of one case are correlated, so pooled intervals are optimistic)")


if __name__ == "__main__":
    argv = sys.argv[1:]
    alpha, only = 0.05, None
    if "--alpha" in argv:
        i = argv.index("--alpha")
        alpha = float(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    if "--config" in argv:
        i = argv.index("--config")
        only = set(argv[i + 1].split(","))
        argv = argv[:i] + argv[i + 2:]
    if not argv:
        sys.exit(__doc__)
    main(argv, alpha, only)