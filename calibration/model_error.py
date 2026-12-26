"""
Model-error test (Case 1, 5 % Gaussian noise, 25 sensors). Written before the run.

Question: do the intervals still cover the truth when the flame does not follow the assumed model exactly?
Data:     reaction order 1.55 (data seeds 61-80) and 1.65 (81-100). The PINN and the least-squares fit both assume 1.6.
          lambda and Ea keep their true values; the true sL is the eigenvalue of the solver that made the data.
Known before the run (design calculation with noise-free data, least squares with order 1.6): the wrong order biases Ea by
          -5.1 and +5.2 %, more than the conformal half-width of 4.2 %, while chi2 hardly changes (0.01 per dof). lambda and
          sL move by less than 0.5 %. The conformal intervals are therefore expected to fail on Ea. The orders were not changed
          after this calculation.
Intervals at the 90 % level. The first two are unaware of the model error:
          conformal      ensemble mean +/- q, q from the 40 cases of C1-G5-25 (order 1.6)
          least squares  estimate +/- 1.645 sd, same datasets, known noise
          recalibrated   ensemble mean +/- q, q from model-error cases of BOTH orders: odd data seeds calibrate the even ones
                         and the reverse (20 calibration cases). Second question: does coverage return when the simulated
                         calibration cases include the model uncertainty, and what does that cost in width?
Reported whatever the outcome: coverage per parameter and order (n = 20) and pooled (n = 120, Clopper-Pearson, optimistic
because the parameters of one dataset are correlated), mean signed error, half-width, and chi2/dof of the least-squares fit,
which shows whether the user could have noticed the model error.
Reading:  "survives" = pooled coverage of at least 0.85; otherwise the paper says that the interval fails under this model error.
          A wider interval covers more, so half-widths are always reported next to coverage and signed errors.

    python -m calibration.model_error
"""
import csv
import glob
import os
from multiprocessing import Pool

import numpy as np

from calibration import conformal as C
from calibration import records as R
from calibration.param_calibration import clopper_pearson
from reference import case1_lsq

PARAMS = ("sL", "lam", "Ea")
PARTS = "data/records/_model_error_parts/*/*/C1-G5-25-nu{nu}.csv"
SEEDS = {"1.55": range(61, 81), "1.65": range(81, 101)}
OUT = "data/records/case1_model_error"


def merge(nu):
    """Join the worker files of one reaction order into one record file."""
    rows, head = [], None
    for f in sorted(glob.glob(PARTS.format(nu=nu))):
        with open(f, newline="") as fh:
            r = csv.DictReader(fh)
            head = r.fieldnames
            rows += list(r)
    n = {s: sum(int(r["data_seed"]) == s for r in rows) for s in SEEDS[nu]}
    if any(v != 8 for v in n.values()) or len(rows) != 160:
        raise SystemExit(f"order {nu}: run incomplete, members per dataset {n}")
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"C1-G5-25-nu{nu}.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=head, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return R.read_config(path)


def main():
    cal = R.read_config("data/records/case1_grid/C1-G5-25.csv")
    q = {p: C.conformal_quantile(np.abs(cal.mean(p) - cal.truth[p]), 0.10) for p in PARAMS}
    cfgs = {nu: merge(nu) for nu in SEEDS}
    err = {p: np.concatenate([c.mean(p) - c.truth[p] for c in cfgs.values()]) for p in PARAMS}
    seeds = np.concatenate([np.asarray(c.seeds) for c in cfgs.values()])
    qre = {p: {odd: C.conformal_quantile(np.abs(err[p][seeds % 2 != odd]), 0.10) for odd in (0, 1)} for p in PARAMS}
    out, pooled = [], {"conformal": [], "least squares": [], "recalibrated": []}
    for nu, cfg in cfgs.items():
        files = [f"data/draws_model_error/case1_gaussian_n05_obs25_nu{nu}_s{s:04d}.npz" for s in SEEDS[nu]]
        with Pool(8) as pool:    # about a minute per fit without numba
            lsq = [r for rows in pool.map(case1_lsq.fit_one, files, chunksize=1) for r in rows]
        print(f"order {nu}: least squares chi2/dof {np.mean([r['chi2_dof'] for r in lsq[::3]]):.2f}")
        for p in PARAMS:
            t = cfg.truth[p]
            r = [x for x in lsq if x["param"] == p]
            for kind, est, half in (("conformal", cfg.mean(p), np.full(cfg.n_cases, q[p])),
                                    ("least squares", np.array([x["estimate"] for x in r]), 1.645 * np.array([x["sd"] for x in r])),
                                    ("recalibrated", cfg.mean(p), np.array([qre[p][int(s) % 2] for s in cfg.seeds]))):
                cov = np.abs(est - t) <= half
                pooled[kind] += list(cov)
                out.append(dict(order=nu, param=p, interval=kind, covered=int(cov.sum()), n=len(cov),
                                mean_err_pct=100 * float(np.mean(est - t)) / t, half_width_pct=100 * float(np.mean(half)) / t))
                print("  {param:4s} {interval:14s} {covered}/{n}  mean error {mean_err_pct:+7.2f} %  half-width {half_width_pct:6.2f} %".format(**out[-1]))
    for kind, c in pooled.items():
        lo, hi = clopper_pearson(int(np.sum(c)), len(c))
        print(f"pooled {kind:14s} {int(np.sum(c))}/{len(c)} = {np.mean(c):.3f} ({lo:.3f}-{hi:.3f})")
    with open("data/records/case1_model_error_coverage.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
