"""
Figure: ensemble spread against noise level at 15, 25 and 50 sensors (Case 1, Gaussian), with the log-log fit of
calibration/scaling.py drawn as lines.

    python -m calibration.fig_scaling data/records/case1_grid [--out figures]
"""
import os
import sys

import numpy as np

from calibration import figstyle, records as R
from calibration.scaling import fit_loglinear, grid_rows

NAMES = {"sL": r"flame speed $s_L$", "lam": r"thermal conductivity $\lambda$", "Ea": r"activation energy $E_a$"}
SENSORS = {15: ("#7FB8DA", "s"), 25: ("#0072B2", "o"), 50: ("#003A5C", "^")}   # ordered quantity: one hue, light to dark


def main(folder, out="figures"):
    plt = figstyle.apply()
    os.makedirs(out, exist_ok=True)
    rows = grid_rows(R.load_folder(folder))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
    for ax, p in zip(axes, NAMES):
        sel = [r for r in rows if r["param"] == p]
        s = np.array([r["sigma"] for r in sel])
        n = np.array([r["nobs"] for r in sel])
        y = 100 * np.array([r["spread"] for r in sel])
        f = fit_loglinear(s, n, y)
        grid = np.geomspace(0.009, 0.11, 50)
        for k, (c, m) in SENSORS.items():
            ax.plot(100 * grid, np.exp(f["a"]) * grid ** f["b"] * k ** f["c"], color=c, lw=1.2)
            ax.plot(100 * s[n == k], y[n == k], m, color=c, ms=4.5, mec="white", mew=0.5, label=f"{k} sensors")
        ax.set(xscale="log", yscale="log", xlabel="noise level (%)", title=NAMES[p])
        ax.set_xticks([1, 2, 5, 10], ["1", "2", "5", "10"])
        ax.minorticks_off()
        t = {"sL": [0.2, 0.5, 1, 2, 4], "lam": [2, 5, 10, 20, 40], "Ea": [0.2, 0.5, 1, 2, 5]}[p]
        ax.set_yticks(t, [f"{v:g}" for v in t])
        ax.text(0.97, 0.05, rf"$\propto \sigma^{{{f['b']:.2f}}}\, N^{{{f['c']:.2f}}}$", transform=ax.transAxes, ha="right", fontsize=8)
        print(p, len(sel), "points, exponents", round(f["b"], 3), round(f["c"], 3))
    axes[0].set_ylabel("ensemble spread (% of true value)")
    axes[0].legend(loc="upper left", handletextpad=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"scaling.{ext}"))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    main(a[0], a[a.index("--out") + 1] if "--out" in a else "figures")
