"""
A2b: physics-residual-normalised score, from data/records/member_objectives.csv.

Per case the score is built from the 8 members' training objectives (and, for Case 3, the fresh-point objective
ratio). The two scales below were fixed in advance, not tuned:
  train  scale = sqrt(mean over members of train_objective)   (the objective is a squared residual)
  ratio  scale = mean over members of fresh_over_train         (Case 3 only; the PDE residual at fresh points
                                                                relative to the training points)
Interval = estimate +/- q * scale, q from the odd/even calibration cases (variants.normalised).
The Spearman correlation between the case score and the absolute error says whether the score can help:
about 0 or negative means no, and normalising by it only adds noise.

Run from the repo root:
    python -m calibration.resid_normalised data/records/case1_grid data/records/case3_grid [--alpha 0.05] [--objectives path.csv]
"""
import csv
import os
import sys

import numpy as np
from scipy.stats import spearmanr

from calibration import records as R
from calibration import variants as V
from calibration.param_calibration import clopper_pearson

COLS = ("train_objective", "fresh_objective", "fresh_over_train")


def read_objectives(path, cfg):
    """{column: array (n_cases, K)} aligned with cfg (data_seed order, member order); missing values are NaN."""
    seed_index = {int(s): i for i, s in enumerate(cfg.seeds)}
    out = {c: np.full((cfg.n_cases, cfg.k), np.nan) for c in COLS}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["config_id"] != cfg.config_id:
                continue
            i, m = seed_index.get(int(r["data_seed"])), int(r["member"])
            if i is None or m >= cfg.k:
                continue
            for c in COLS:
                if r[c] != "":
                    out[c][i, m] = float(r[c])
    return out


def scales(obj):
    """{name: per-case positive scale}; a score is skipped when any member value is missing or not positive."""
    out = {}
    t = obj["train_objective"]
    if np.isfinite(t).all() and (t > 0).all():
        out["resid_train"] = np.sqrt(t.mean(axis=1))
    q = obj["fresh_over_train"]
    if np.isfinite(q).all() and (q > 0).all():
        out["resid_ratio"] = q.mean(axis=1)
    return out


def main(folders, objectives_csv, alpha=0.05):
    rows, all_names = [], ["absolute"]
    for folder in folders:
        for c in R.load_folder(folder):
            sc = scales(read_objectives(objectives_csv, c))
            methods = {"absolute": V.absolute}
            for name, s in sc.items():
                methods[name] = (lambda s: lambda est, sd, mem, truth, cal, te, a:
                                 V.normalised(est, s, mem, truth, cal, te, a))(s)
                if name not in all_names:
                    all_names.append(name)
            for p in c.params:
                r = V.run_param(c.mean(p), c.sd(p), c.members[p], c.truth[p], c.seeds, alpha, methods)
                rho = {n: float(spearmanr(s, np.abs(c.err(p)))[0]) for n, s in sc.items()}
                rows.append((c.config_id, p, r, rho))
    print(f"nominal {1 - alpha:.2f}, odd/even split; cell = coverage / mean width relative to |truth|; "
          f"rho = Spearman(score, |error|)\n")
    print(f"{'config':<11}{'par':<7}{'absolute':>17}" + "".join(f"{n:>17}{'rho':>7}" for n in all_names[1:]))
    for cid, p, r, rho in rows:
        line = f"{cid:<11}{p:<7}{r['absolute'][0] / r['absolute'][1]:>8.3f} /{r['absolute'][2]:>6.3f}"
        for n in all_names[1:]:
            if n in r:
                line += f"{r[n][0] / r[n][1]:>8.3f} /{r[n][2]:>6.3f}{rho[n]:>+7.2f}"
            else:
                line += f"{'-':>17}{'':>7}"
        print(line)
    print("\nPooled over the sets that have the score:")
    print(f"{'method':<14}{'sets':>5}{'coverage':>10}{'CP 95% interval':>18}{'mean W/W_abs':>14}{'narrower':>10}{'mean rho':>10}")
    for n in all_names:
        sel = [(r, rho) for _, _, r, rho in rows if n in r]
        k = sum(r[n][0] for r, _ in sel)
        m = sum(r[n][1] for r, _ in sel)
        ratio = [r[n][2] / r["absolute"][2] for r, _ in sel]
        lo, hi = clopper_pearson(k, m)
        mr = np.mean([rho[n] for _, rho in sel]) if n != "absolute" else float("nan")
        print(f"{n:<14}{len(sel):>5}{k / m:>10.3f}{'[%.3f, %.3f]' % (lo, hi):>18}{np.mean(ratio):>14.3f}"
              f"{sum(x < 1 for x in ratio):>6}/{len(sel):<3}{mr:>+10.2f}")


if __name__ == "__main__":
    argv = sys.argv[1:]
    alpha, csv_path = 0.05, None
    if "--alpha" in argv:
        i = argv.index("--alpha")
        alpha = float(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    if "--objectives" in argv:
        i = argv.index("--objectives")
        csv_path = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    if not argv:
        sys.exit(__doc__)
    if csv_path is None:        # default: data/records/member_objectives.csv, next to the grid folders
        csv_path = os.path.join(os.path.dirname(os.path.normpath(argv[0])), "member_objectives.csv")
    main(argv, csv_path, alpha)