"""
Conformal check on the noisy sensor library (data/noisy/case1/*.npz), measurement level.

For every sensor the file stores the noisy value (T, u), the true value (T_clean, u_clean) and the
noise std used (sigma_T, sigma_u). Non-conformity score = |noisy - clean|, optionally divided by sigma.
The band around a noisy observation is  observation +/- q  (absolute)  or  +/- q*sigma  (normalized).
Coverage is measured on held-out sensors of the SAME file, averaged over many random splits.

Three bands are compared:
  normalized  q from |noisy-clean|/sigma   (width follows the local noise)
  absolute    q from |noisy-clean|         (one width for all sensors)
  naive 1.96  +/- 1.96*sigma, no calibration (exact only for Gaussian noise)

A 95 % conformal band needs at least 19 calibration points, so files with N_obs < 38 are split with
19 calibration sensors, and files with N_obs < 22 (10 and 15 sensors) are skipped.

Run from the repo root:
    python calibration/conformal_on_noisy.py <file.npz or folder> [--alpha 0.05] [--repeats 500]
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from calibration import conformal as C

NAME = re.compile(r"case\d+_(gaussian|laplace)_n(\d+)_obs(\d+)")
MIN_TEST = 3


def analyse(y, clean, sigma, alpha, repeats, seed0=0):
    y, clean, sigma = (np.asarray(a, float).ravel() for a in (y, clean, sigma))
    keep = sigma > 0
    y, clean, sigma = y[keep], clean[keep], sigma[keep]
    n = y.size
    n_cal = max(C.min_calibration_points(alpha), n // 2)
    if n - n_cal < MIN_TEST:
        return None
    res = np.abs(y - clean)
    z = res / sigma
    cov = {"norm": [], "abs": [], "naive": []}
    for s in range(repeats):
        perm = np.random.default_rng(seed0 + s).permutation(n)
        cal, test = perm[:n_cal], perm[n_cal:]
        q_n = C.conformal_quantile(z[cal], alpha)
        q_a = C.conformal_quantile(res[cal], alpha)
        cov["norm"].append(np.mean(z[test] <= q_n))
        cov["abs"].append(np.mean(res[test] <= q_a))
        cov["naive"].append(np.mean(z[test] <= 1.959964))
    out = {k: float(np.mean(v)) for k, v in cov.items()}
    out.update(n_cal=n_cal, n_test=n - n_cal)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--repeats", type=int, default=500)
    a = ap.parse_args()

    files = [a.path] if a.path.endswith(".npz") else sorted(glob.glob(os.path.join(a.path, "*.npz")))
    if not files:
        sys.exit(f"no .npz files found in {a.path}")

    d0 = np.load(files[0])
    try:
        print("meta keys:", list(json.loads(str(d0["meta"])).keys()))
    except Exception as e:                      # meta layout is Gopika's, so do not depend on it
        print("meta not parsed:", e)
    print(f"nominal {1 - a.alpha:.2f}, {a.repeats} random splits per file\n")
    print(f"{'noise':<9}{'lvl%':>5}{'N':>4}{'fld':>4}{'n_cal':>6}{'n_test':>7}"
          f"{'normalized':>12}{'absolute':>10}{'naive1.96':>11}")
    rows, skipped = [], 0
    for f in files:
        m = NAME.search(os.path.basename(f))
        kind, lvl, nobs = (m.group(1), int(m.group(2)), int(m.group(3))) if m else ("?", 0, 0)
        d = np.load(f)
        for fld in ("T", "u"):
            if fld not in d.files:
                continue
            r = analyse(d[fld], d[fld + "_clean"], d["sigma_" + fld], a.alpha, a.repeats)
            if r is None:
                skipped += 1
                continue
            rows.append((kind, lvl, nobs, fld, r))
            print(f"{kind:<9}{lvl:>5}{nobs:>4}{fld:>4}{r['n_cal']:>6}{r['n_test']:>7}"
                  f"{r['norm']:>12.3f}{r['abs']:>10.3f}{r['naive']:>11.3f}")
    print(f"\nskipped {skipped} (file, field) cases with too few sensors for a {1 - a.alpha:.0%} band\n")
    print("Mean over evaluated files:")
    print(f"{'noise':<9}{'fld':>4}{'files':>6}{'normalized':>12}{'absolute':>10}{'naive1.96':>11}")
    for kind in sorted({r[0] for r in rows}):
        for fld in ("T", "u"):
            sel = [r[4] for r in rows if r[0] == kind and r[3] == fld]
            if sel:
                print(f"{kind:<9}{fld:>4}{len(sel):>6}"
                      f"{np.mean([s['norm'] for s in sel]):>12.3f}"
                      f"{np.mean([s['abs'] for s in sel]):>10.3f}"
                      f"{np.mean([s['naive'] for s in sel]):>11.3f}")


if __name__ == "__main__":
    main()