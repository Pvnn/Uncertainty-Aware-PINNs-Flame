"""
Figure: a band calibrated at one noise level and used at another (Case 1, Gaussian, same sensors, 90 % level),
with and without dividing the errors by the noise scale. Cells come from calibration/shift_noise_level.py.

    python -m calibration.fig_noise_shift data/records/case1_grid [--out figures]
"""
import os
import sys

import numpy as np

from calibration import figstyle, records as R
from calibration.shift_noise_level import collect, pool

STYLE = {"u": ("#0072B2", "s", "unscaled band"), "s": ("#882255", "o", r"scaled by $\sigma/\sqrt{N_{\mathrm{obs}}}$")}


def main(folder, out="figures"):
    plt = figstyle.apply()
    os.makedirs(out, exist_ok=True)
    cfg = R.load_folder(folder)
    noise = {c.config_id: c.noise_level for c in cfg}
    pairs = {}
    for c in collect(cfg, levels=(0.90,)):
        if c["kind"] == "noise":
            pairs.setdefault((c["src"], c["tgt"]), []).append(c)
    ratio = np.array([noise[t] / noise[s] for s, t in pairs])
    pooled = [pool(v) for v in pairs.values()]                       # one value per pair, 3 parameters x 40 cases
    print(len(pairs), "ordered pairs")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for ax, key, ref in ((axes[0], "cov_", 0.90), (axes[1], "w_", 1.0)):
        ax.axhline(ref, ls="--", lw=0.9, color=figstyle.COLORS["ideal"], label="nominal")
        for k, (color, marker, label) in STYLE.items():
            y = np.array([p[key + k] for p in pooled])
            ax.plot(ratio * (0.97 if k == "u" else 1.03), y, marker, color=color, ms=3.5, alpha=0.45, mew=0, label=label)
            xs = sorted(set(np.round(ratio, 6)))
            ax.plot(xs, [y[np.isclose(ratio, x)].mean() for x in xs], color=color, lw=1.4)
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5, 10], ["0.1", "0.2", "0.5", "1", "2", "5", "10"])
        ax.minorticks_off()
        ax.set_xlabel("noise level of use / noise level of calibration")
    axes[0].set(ylabel="coverage", ylim=(0, 1.04), title="(a) Coverage of a 90 % band")
    axes[1].set(yscale="log", ylabel="width / width needed", title="(b) Band width")
    axes[1].set_yticks([0.1, 0.2, 0.5, 1, 2, 5, 10], ["0.1", "0.2", "0.5", "1", "2", "5", "10"])
    axes[1].minorticks_off()
    axes[0].legend(loc="lower left", handletextpad=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"noise_shift.{ext}"))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    main(a[0], a[a.index("--out") + 1] if "--out" in a else "figures")
