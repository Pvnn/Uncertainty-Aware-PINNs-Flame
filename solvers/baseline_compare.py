"""Compare the Laplace and MC-dropout baselines with the warm ensemble on the same cases (Case 3 or Case 1).

    python solvers/baseline_compare.py case3 C3-G5-25 [last_case]
    python solvers/baseline_compare.py case1 C1-G5-25 10 [dropout_study]

For every method the case estimate and a standard deviation are taken from the records, and the table gives, per parameter:
mean absolute error of the estimate (% of true), mean sd (% of true), RMS(error) / RMS(sd) (1 = the sd has the size of the error;
larger = too narrow), and the coverage of mean +- 1.645 sd over the cases. The dropout rows also give the 5-95 % quantile coverage.
Ensemble: mean and sd of the K = 8 warm members of the grid; Laplace and dropout: one fine-tuned network per case.
"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = {
    "case3": {"Lambda": ("pCurv", "pCurv_est"), "E_a": ("Ea", "Ea_est")},
    "case1": {"s_L": ("sL", "sL_est"), "lambda": ("lam", "lam_est"), "E_a": ("Ea", "Ea_est")},
}


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def stats(est, sd, true):
    err = est - true
    return (np.mean(np.abs(err)) / abs(true[0]) * 100, np.mean(sd) / abs(true[0]) * 100,
            np.sqrt(np.mean(err ** 2)) / np.sqrt(np.mean(sd ** 2)), np.mean(np.abs(err) <= 1.645 * sd))


def main():
    case, config = sys.argv[1], sys.argv[2]
    last = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    drop_study = sys.argv[4] if len(sys.argv) > 4 else f"{case}_dropout"
    lap = load(os.path.join(ROOT, "data", "records", f"{case}_laplace", f"{config}.csv"))
    grid = load(os.path.join(ROOT, "data", "records", f"{case}_grid", f"{config}.csv"))
    dpath = os.path.join(ROOT, "data", "records", drop_study, f"{config}.csv")
    drop = load(dpath) if os.path.exists(dpath) else []
    seeds = list(range(1, last + 1))
    print(f"{config}: cases 1..{last}; Laplace rows {len(lap)}, dropout rows {len(drop)}")
    for pname, (key, col) in CASES[case].items():
        print(f"\n{pname}")
        print(f"{'method':26s} {'n':>3s} {'mean|err| %':>12s} {'mean sd %':>10s} {'RMS err/sd':>11s} {'cover 90 %':>11s}")
        # ensemble
        est, sd, tr = [], [], []
        for s in seeds:
            v = np.array([float(r[col]) for r in grid if int(r["data_seed"]) == s])
            if len(v) < 2:
                continue
            est.append(v.mean()); sd.append(v.std(ddof=1)); tr.append(float(next(r["true_" + key] for r in grid if int(r["data_seed"]) == s)))
        a = stats(np.array(est), np.array(sd), np.array(tr))
        print(f"{'ensemble (K=8, warm)':26s} {len(est):3d} {a[0]:12.2f} {a[1]:10.2f} {a[2]:11.2f} {a[3]:11.2f}")
        for mode in sorted({r["mode"] for r in lap}):
            rows = [r for r in lap if r["mode"] == mode and int(r["data_seed"]) in seeds]
            if not rows:
                continue
            e = np.array([float(r[col]) for r in rows]); s_ = np.array([float(r[key + "_sd"]) for r in rows]); t = np.array([float(r["true_" + key]) for r in rows])
            a = stats(e, s_, t)
            print(f"{'Laplace ' + mode:26s} {len(rows):3d} {a[0]:12.2f} {a[1]:10.2f} {a[2]:11.2f} {a[3]:11.2f}")
        rows = [r for r in drop if int(r["data_seed"]) in seeds]
        if rows:
            t = np.array([float(r["true_" + key]) for r in rows])
            for lab, ecol in (("MC dropout (trained value)", key + "_est"), ("MC dropout (sample mean)", key + "_mcmean")):
                e = np.array([float(r[ecol]) for r in rows]); s_ = np.array([float(r[key + "_sd"]) for r in rows])
                a = stats(e, s_, t)
                print(f"{lab:26s} {len(rows):3d} {a[0]:12.2f} {a[1]:10.2f} {a[2]:11.2f} {a[3]:11.2f}")
            q = np.mean([(float(r[key + "_q05"]) <= float(r["true_" + key]) <= float(r[key + "_q95"])) for r in rows])
            print(f"{'  5-95 % sample quantiles':26s} {'':3s} {'':12s} {'':10s} {'':11s} {q:11.2f}")
            print(f"  dropout masks failed / retried (mean per case): {np.mean([int(r['n_failed']) for r in rows]):.1f} / {np.mean([int(r['n_retried']) for r in rows]):.1f} of {rows[0]['n_samples']} kept")


if __name__ == "__main__":
    main()
