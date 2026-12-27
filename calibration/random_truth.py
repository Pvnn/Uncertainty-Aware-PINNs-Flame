"""
Random-parameter test (Case 1, 5 % Gaussian noise, 25 sensors). Written before the run.

Question: do the intervals hold when every dataset comes from a flame with its own true parameters?
Data:     40 datasets (data seeds 101-140). lambda is uniform within +/-30 % and Ea within +/-10 % of the reference values, the range
          of the parameter-shift test; the true sL is the eigenvalue of the solver that made the data. Anchor, recipe and PINN are
          those of C1-G5-25.
Intervals at the 90 % level, estimate +/- q in natural units (the score of the paper):
          stored        q from the 40 cases of C1-G5-25, which all share the reference parameters
          recalibrated  q from the random-parameter cases themselves: odd data seeds calibrate the even ones and the reverse
Reported whatever the outcome: coverage per parameter (n = 40) and pooled (n = 120, 95 % interval from resampling whole datasets,
          calibration included), half-widths in % of the reference value, and the slope of the estimate on the truth (1 = the
          estimate follows the data, 0 = it stays at the anchor).
Reading:  the stored interval "holds" if its pooled coverage is at least 0.85; otherwise the paper says that it does not.

    python -m calibration.random_truth
"""
import csv
import glob
import os

import numpy as np

from calibration import conformal as C
from calibration import records as R

PARAMS = {"sL": ("sL_est", "true_sL"), "lam": ("lam_est", "true_lam"), "Ea": ("Ea_est", "true_Ea")}
PARTS = "data/records/_random_truth_parts/*/*/C1-G5-25-random.csv"
SEEDS = range(101, 141)
OUT = "data/records/case1_random_truth"


def merge():
    """Join the worker files into one record file; stop if any dataset is incomplete."""
    rows, head = [], None
    for f in sorted(glob.glob(PARTS)):
        with open(f, newline="") as fh:
            r = csv.DictReader(fh)
            head = r.fieldnames
            rows += list(r)
    n = {s: sum(int(r["data_seed"]) == s for r in rows) for s in SEEDS}
    if any(v != 8 for v in n.values()) or len(rows) != 8 * len(SEEDS):
        raise SystemExit(f"run incomplete, members per dataset {n}")
    rows.sort(key=lambda r: (int(r["data_seed"]), int(r["member"])))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "C1-G5-25-random.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=head, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return rows


def hits(cal, err, seeds):
    """Covered or not, arrays (n_params, n_cases), for the stored and the recalibrated interval. Errors are absolute."""
    q = np.array([C.conformal_quantile(e, 0.10) for e in cal])
    stored = err <= q[:, None]
    re = np.zeros_like(stored)
    qre = []
    for odd in (0, 1):
        m = seeds % 2 == odd
        qo = np.array([C.conformal_quantile(e[~m], 0.10) for e in err])
        re[:, m] = err[:, m] <= qo[:, None]
        qre.append(qo)
    return stored, re, q, np.mean(qre, axis=0)


def main():
    rows = merge()
    cfg = R.read_config("data/records/case1_grid/C1-G5-25.csv")
    cal = np.array([np.abs(cfg.err(p)) for p in PARAMS])
    ref = np.array([float(cfg.truth[p]) for p in PARAMS])
    seeds = np.array(list(SEEDS))
    est = np.array([[np.mean([float(r[e]) for r in rows if int(r["data_seed"]) == s]) for s in seeds] for e, _ in PARAMS.values()])
    tru = np.array([[next(float(r[t]) for r in rows if int(r["data_seed"]) == s) for s in seeds] for _, t in PARAMS.values()])
    err = np.abs(est - tru)
    stored, re, q, qre = hits(cal, err, seeds)
    rng = np.random.default_rng(0)
    out = []
    for i, p in enumerate(PARAMS):
        slope = np.polyfit(tru[i], est[i], 1)[0]
        out.append(dict(param=p, n=len(seeds), covered_stored=int(stored[i].sum()), half_width_stored_pct=100 * q[i] / ref[i],
                        covered_recalibrated=int(re[i].sum()), half_width_recalibrated_pct=100 * qre[i] / ref[i],
                        mean_abs_err_pct=float(np.mean(err[i] / tru[i])) * 100, mean_signed_err_pct=float(np.mean((est[i] - tru[i]) / tru[i])) * 100, slope=slope))
        print("  {param:4s} stored {covered_stored}/{n} (+/-{half_width_stored_pct:.1f} %)  recalibrated {covered_recalibrated}/{n} "
              "(+/-{half_width_recalibrated_pct:.1f} %)  |err| {mean_abs_err_pct:.2f} %  err {mean_signed_err_pct:+.2f} %  slope {slope:.2f}".format(**out[-1]))
    n = len(seeds)
    boot = np.array([[h.mean() for h in hits(cal[:, rng.integers(0, cal.shape[1], cal.shape[1])], err[:, ix], np.arange(n))[:2]]
                     for ix in (rng.permutation(rng.integers(0, n, n)) for _ in range(4000))])
    for k, (name, h) in enumerate((("stored", stored), ("recalibrated", re))):
        lo, hi = np.percentile(boot[:, k], [2.5, 97.5])
        print(f"pooled {name:12s} {int(h.sum())}/{h.size} = {h.mean():.3f} (resampling {lo:.3f}-{hi:.3f})")
    with open("data/records/case1_random_truth_coverage.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
