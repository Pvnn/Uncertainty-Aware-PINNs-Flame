"""
Figure: empirical coverage against nominal level, per case, pooled over its configurations and parameters.

  raw ensemble     estimate +/- z * member spread (Gaussian reading), coverage of the true value
  conformal        absolute-score conformal, odd/even case split (odd cases calibrate even ones and vice versa)
  band             Clopper-Pearson 95 % interval of the conformal coverage (the parameters of one case are
                   correlated, so the band is optimistic)

Levels 0.10 ... 0.95: with 20 calibration cases the band is finite up to 0.95.
Writes <out>/coverage_vs_nominal.png and .pdf.

Run from the repo root:
    python -m calibration.fig_coverage data/records/case1_grid data/records/case3_grid [--out figures]
"""
import os
import sys

import numpy as np
from scipy.stats import norm

from calibration import conformal as C
from calibration import figstyle
from calibration import records as R
from calibration import variants as V
from calibration.param_calibration import clopper_pearson

LEVELS = np.round(np.arange(0.10, 0.951, 0.05), 2)


def coverage_counts(est, sd, truth, seeds, levels=LEVELS):
    """Covered counts of the raw interval and of the odd/even conformal band at each level. Returns raw, conf, n."""
    est, sd, seeds = np.asarray(est, float), np.asarray(sd, float), np.asarray(seeds)
    res = np.abs(truth - est)
    raw = np.array([int(np.sum(res <= norm.ppf(0.5 + l / 2.0) * sd)) for l in levels])
    conf = np.zeros(len(levels), dtype=int)
    for i, l in enumerate(levels):
        for cal, te in V._folds(seeds):
            q = C.conformal_quantile(res[cal], 1.0 - l)
            conf[i] += int(np.sum(res[te] <= q))
    return raw, conf, est.size


def pooled(folder, levels=LEVELS):
    raw = np.zeros(len(levels), dtype=int)
    conf = np.zeros(len(levels), dtype=int)
    n, sets = 0, 0
    for cfg in R.load_folder(folder):
        for p in cfg.params:
            r, c, m = coverage_counts(cfg.mean(p), cfg.sd(p), cfg.truth[p], cfg.seeds, levels)
            raw += r
            conf += c
            n += m
            sets += 1
    return raw, conf, n, sets


def draw(ax, raw, conf, n, sets, title, levels=LEVELS):
    col = figstyle.COLORS
    lo, hi = zip(*[clopper_pearson(int(k), n) for k in conf])
    ax.plot([0, 1], [0, 1], "--", color=col["ideal"], lw=0.9, label="ideal")
    ax.fill_between(levels, lo, hi, color=col["conformal"], alpha=0.18, lw=0)
    ax.plot(levels, conf / n, "o-", color=col["conformal"], ms=3, label="conformal (odd/even)")
    ax.plot(levels, raw / n, "s-", color=col["raw"], ms=3, label="raw ensemble")
    ax.set_xlim(0.05, 1.0)
    ax.set_ylim(0.05, 1.0)
    ax.set_xlabel("nominal level")
    ax.set_title(f"{title}: {sets} sets x {n // sets} cases", fontsize=7)


def main(folders, out="figures"):
    plt = figstyle.apply()
    os.makedirs(out, exist_ok=True)
    fig, axes = plt.subplots(1, len(folders), figsize=figstyle.DOUBLE if len(folders) > 1 else figstyle.SINGLE,
                             sharey=True, squeeze=False)
    for ax, folder in zip(axes[0], folders):
        raw, conf, n, sets = pooled(folder)
        draw(ax, raw, conf, n, sets, os.path.basename(os.path.normpath(folder)).replace("_grid", "").replace("case", "Case "))
        print(f"{folder}: {sets} sets x {n // sets} cases; coverage at 0.90 and 0.95: conformal "
              f"{conf[LEVELS == 0.90][0] / n:.3f}, {conf[LEVELS == 0.95][0] / n:.3f}; raw "
              f"{raw[LEVELS == 0.90][0] / n:.3f}, {raw[LEVELS == 0.95][0] / n:.3f}")
    axes[0][0].set_ylabel("empirical coverage")
    axes[0][0].legend(loc="upper left")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"coverage_vs_nominal.{ext}"))
    print("wrote", os.path.join(out, "coverage_vs_nominal.png"), "and .pdf")


if __name__ == "__main__":
    argv = sys.argv[1:]
    out = "figures"
    if "--out" in argv:
        i = argv.index("--out")
        out = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    if not argv:
        sys.exit(__doc__)
    main(argv, out)