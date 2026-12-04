"""
Shared figure style for the paper figures (A4). Every figure script calls apply() once and takes its colours
from COLORS, so all figures look the same.

    from calibration import figstyle
    figstyle.apply()
    fig, ax = plt.subplots(figsize=figstyle.SINGLE)
"""
import matplotlib

matplotlib.use("Agg")                     # no window needed
import matplotlib.pyplot as plt

SINGLE = (3.4, 3.0)                       # inches, one journal column
DOUBLE = (7.0, 3.0)                       # two columns

# Okabe-Ito colour-blind-safe palette, fixed meaning per method
COLORS = {
    "raw": "#D55E00",                     # raw ensemble interval
    "conformal": "#0072B2",               # absolute-score conformal
    "normalised": "#009E73",
    "bias_corrected": "#CC79A7",
    "cqr": "#E69F00",
    "ideal": "#444444",                   # the diagonal
}


def apply():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.4, "axes.linewidth": 0.7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "grid.linewidth": 0.5, "legend.frameon": False, "figure.dpi": 120, "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })
    return plt
