"""Coverage table of the Case 1 least-squares reference, per configuration and parameter.

Usage (repo root):
    python -m reference.case1_lsq data/draws/case1_*.npz --out reference/lsq_case1_all.csv   # refit everything, or
    python -m reference.lsq_summary --add new_fits.csv                                       # merge new fits, then summarise
    python -m reference.lsq_summary                                                          # summarise only
Writes reference/lsq_case1_summary.csv (exact Clopper-Pearson 95 % interval for the coverage).
"""
import argparse
import csv
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

ALL = "reference/lsq_case1_all.csv"
SUMMARY = "reference/lsq_case1_summary.csv"


def merge(new_path, all_path=ALL):
    rows = list(csv.DictReader(open(all_path)))
    new = list(csv.DictReader(open(new_path)))
    keep = {(r["file"], r["param"]) for r in new}
    rows = [r for r in rows if (r["file"], r["param"]) not in keep] + new
    rows.sort(key=lambda r: (r["file"], ["sL", "lam", "Ea"].index(r["param"])))
    with open(all_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    return len(rows)


def summarise(all_path=ALL, out=SUMMARY):
    g = defaultdict(list)
    for r in csv.DictReader(open(all_path)):
        g[(r["config"], r["param"])].append(r)
    out_rows = []
    for (c, p), rs in sorted(g.items()):
        k = sum(int(r["covered"]) for r in rs); n = len(rs)
        ci = binomtest(k, n).proportion_ci(0.95, "exact")
        z = np.array([(float(r["estimate"]) - float(r["true"])) / float(r["sd"]) for r in rs])
        out_rows.append(dict(
            config=c, param=p, n_cases=n, coverage90=round(k / n, 3),
            cov_ci95_lo=round(ci.low, 3), cov_ci95_hi=round(ci.high, 3),
            z_mean=round(z.mean(), 3), z_sd=round(z.std(ddof=1), 3),
            mean_abs_err_pct=round(np.mean([abs(float(r["err_pct"])) for r in rs]), 3),
            mean_halfwidth90_pct=round(np.mean([1.645 * float(r["sd"]) / float(r["true"]) * 100 for r in rs]), 3),
            mean_chi2_dof=round(np.mean([float(r["chi2_dof"]) for r in rs]), 3),
            mean_wall_s=round(np.mean([float(r["wall_s"]) for r in rs]), 2)))
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(out_rows)
    return out_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--add", help="CSV of new fits from case1_lsq to merge into the full table first")
    a = ap.parse_args()
    if a.add:
        print("rows in", ALL, ":", merge(a.add))
    rows = summarise()
    for r in rows:
        print(f"{r['config']:20s} {r['param']:4s} n={r['n_cases']:3d} cov90 {r['coverage90']:.3f} "
              f"[{r['cov_ci95_lo']:.2f},{r['cov_ci95_hi']:.2f}] z_sd {r['z_sd']:.2f} half-width {r['mean_halfwidth90_pct']:.2f} %")
    print("wrote", SUMMARY)


if __name__ == "__main__":
    main()
