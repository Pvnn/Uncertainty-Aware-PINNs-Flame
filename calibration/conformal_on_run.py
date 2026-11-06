"""
Draft: split-conformal bands on the profiles of one finished run folder.

For each field the "truth" is <field>_1D_reference.npy and the point prediction is
<field>_1D_predicted.npy. Calibration scores are |reference - prediction| at grid points.

Two checks are printed:
  random split   grid points split at random, repeated; coverage should be near the nominal level.
  blocked split  calibrate on one half of the domain, test on the other. Grid points are
                 neighbours and the PINN error is concentrated near the flame front, so the points
                 are NOT exchangeable and coverage can be far from nominal. This is the reason the
                 parameter-level calibration (one case = one inversion experiment) is the real design.

Run from the repo root:
    python calibration/conformal_on_run.py <run_dir> [--alpha 0.05] [--repeats 200]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from calibration import conformal as C
from utils import harness as H


def analyse(y, pred, alpha, repeats, cal_fraction=0.5):
    y, pred = np.ravel(y).astype(float), np.ravel(pred).astype(float)
    n = y.size
    covs, widths = [], []
    for s in range(repeats):
        r = C.evaluate_split(y, pred, alpha=alpha, cal_fraction=cal_fraction, seed=s)
        covs.append(r["coverage"])
        widths.append(r["mean_width"])
    half = n // 2
    blocked = []
    for cal, test in ((slice(0, half), slice(half, n)), (slice(half, n), slice(0, half))):
        cp = C.SplitConformal(alpha).fit(y[cal], pred[cal])
        blocked.append(cp.coverage(y[test], pred[test]))
    scale = np.mean(np.abs(y)) or 1.0
    return {"random_cov": float(np.mean(covs)), "random_std": float(np.std(covs)),
            "width_rel": float(np.mean(widths) / scale),
            "blocked_lr": blocked[0], "blocked_rl": blocked[1]}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--repeats", type=int, default=200)
    a = ap.parse_args()

    pred, ref = H.load_fields(a.run_dir)
    if not pred:
        sys.exit(f"no data/*_1D_predicted.npy found in {a.run_dir}")
    print(f"Run: {a.run_dir}\nnominal coverage {1 - a.alpha:.2f}, {a.repeats} random splits, 50/50\n")
    print(f"{'field':<8}{'random cov':>11}{'(std)':>8}{'width/|y|':>11}{'cal L->test R':>15}{'cal R->test L':>15}")
    for k in pred:
        r = analyse(ref[k], pred[k], a.alpha, a.repeats)
        print(f"{k:<8}{r['random_cov']:>11.3f}{r['random_std']:>8.3f}{r['width_rel']:>11.4f}"
              f"{r['blocked_lr']:>15.3f}{r['blocked_rl']:>15.3f}")


if __name__ == "__main__":
    main()