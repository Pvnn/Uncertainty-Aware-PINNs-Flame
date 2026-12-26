"""
Figure: overview of the method, one visual per panel. The plots show data of this study; the network sketch, the boxes
and the arrows are schematic.

  a  reference temperature fields. The Case 3 streamlines follow from the similarity solution (axial u(x), radial V(x) r).
     Points: one noisy dataset at 5 % noise and 25 sensors.
  b  PINN inversion.
  c  thermal conductivity of the eight warm-started members on C1-G5-25, dataset 1.
  d  conformal calibration of the thermal conductivity on the 40 cases of C1-G5-25.
  e  calibrated 90 % intervals for the first fresh case (dataset 41).

The arrays are read from the runs once (--extract) and stored in figures/data/architecture.npz, so the figure can be
redrawn from the repository alone:

    python -m calibration.fig_architecture [--extract] [--out figures]
"""
import csv
import os
import sys

import numpy as np

from calibration import conformal as C
from calibration import figstyle
from calibration import records as R

CACHE = os.path.join("figures", "data", "architecture.npz")
BLUE, ORANGE, INK, GREY, GREEN = "#0072B2", "#D55E00", "#1F2933", "#66717C", "#00795A"
LIGHT_BLUE, LIGHT_GREY = "#E3F0F8", "#EEF0F2"
W, H = 7.2, 4.62                                    # inches, full page width


# ---------------------------------------------------------------------------------------------------- data
def extract():
    d = {"c1_T_ref": np.load("solvers/runs/ensembles/case1_grid/C1-G5-25/case1_gaussian_n05_obs25_s0001/"
                             "case1_orig_adam_seed1001_m00/data/T_1D_reference.npy")[::10]}
    d["c1_x"] = np.linspace(0, 1.5, d["c1_T_ref"].size)
    z = np.load("data/draws/case1_gaussian_n05_obs25_s0001.npz", allow_pickle=True)
    d["c1_obs_x"], d["c1_obs_T"] = z["x"] * 1e3, z["T"]
    z = np.load("data/noisy/case3/case3_gaussian_n05_obs25.npz", allow_pickle=True)
    d["c3_obs_x"], d["c3_obs_T"] = z["x"] * 1e3, z["T"]
    g = "counterflow_prem/ref_solution/results/1S_CH4_MP1/p1.00_phi0.80/data/"
    for k in ("x", "T", "u", "V"):
        d[f"c3_{k}"] = np.load(g + k + ".npy").ravel()
    grid = R.read_config("data/records/case1_grid/C1-G5-25.csv")
    fresh = R.read_config("data/records/case1_fresh/C1-G5-25.csv")
    for p in ("sL", "lam", "Ea"):
        t = grid.truth[p]
        d[f"cal_{p}"] = (grid.mean(p) / t - 1) * 100
        d[f"new_{p}"] = np.array([(fresh.mean(p)[0] / t - 1) * 100, fresh.sd(p)[0] / t * 100])
    with open("data/records/case1_grid/C1-G5-25.csv") as f:
        d["mem_lam"] = np.array([float(r["lam_est"]) for r in csv.DictReader(f) if r["data_seed"] == "1"])
    d["fresh_seed"] = np.array(int(np.asarray(fresh.seeds)[0]))
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez_compressed(CACHE, **d)
    print("wrote", CACHE)


# ---------------------------------------------------------------------------------------------------- drawing
def main(out="figures"):
    plt = figstyle.apply()
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "mathtext.fontset": "stixsans", "font.size": 8, "axes.grid": False, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.labelsize": 7.5, "axes.linewidth": 0.6, "xtick.major.size": 2,
                         "ytick.major.size": 2, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "axes.labelpad": 1.5, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GREY,
                         "xtick.color": GREY, "ytick.color": GREY})
    d = np.load(CACHE)
    fig = plt.figure(figsize=(W, H))
    bg = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(0, H))
    bg.axis("off")

    def axes(x, y, w, h, **k):
        return fig.add_axes([x / W, y / H, w / W, h / H], **k)

    def box(x, y, w, h, fc, ec, lw=0.8, r=0.05, z=1):
        bg.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec=ec,
                                    lw=lw, zorder=z))

    def text(x, y, s, size=8, color=INK, ha="center", va="center", **k):
        return bg.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, zorder=6, **k)

    def arrow(p, q, color=INK, lw=1.0, rad=0.0, ls="-", z=5, size=7):
        bg.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=size, color=color, lw=lw, ls=ls, zorder=z,
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))

    def flow(pts, color=INK, lw=1.0, ls="-"):
        xs, ys = zip(*pts[:-1])
        bg.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=5, solid_capstyle="butt")
        arrow(pts[-2], pts[-1], color, lw, ls=ls)

    def node(x, y, w, h, s, size=8):
        box(x, y, w, h, LIGHT_BLUE, BLUE, 0.8, 0.04, 3)
        text(x + w / 2, y + h / 2, s, size, linespacing=1.15)

    def panel(x, y, w, h, letter, title):
        box(x, y, w, h, "white", "#C5CDD5", 0.8, 0.07, 0)
        bg.add_patch(Circle((x + 0.17, y + h - 0.17), 0.095, fc=INK, ec="none", zorder=4))
        text(x + 0.17, y + h - 0.173, letter, 7.5, "white", weight="bold")
        text(x + 0.32, y + h - 0.17, title, 9, ha="left", weight="bold")

    TOP, HT = 2.40, 2.17                             # upper row
    LOW, HL = 0.05, 2.00                             # lower row

    # ------------------------------------------------------------------ a  testbeds
    ax0, aw = 0.05, 2.35
    panel(ax0, TOP, aw, HT, "a", "Flames and sensors")

    def flame(y, name, T, x, ox, oT, xmax):
        text(ax0 + 0.14, TOP + y + 0.76, name, 7.5, ha="left")
        img = axes(ax0 + 0.14, TOP + y + 0.32, aw - 0.28, 0.35, xlim=(0, xmax), xticks=[], yticks=[])
        img.imshow(np.tile(T, (2, 1)), extent=(0, xmax, -6, 6), aspect="auto", cmap="inferno", interpolation="bilinear")
        prof = axes(ax0 + 0.14, TOP + y, aw - 0.28, 0.29)
        prof.plot(x, T, color=GREY, lw=1.0)
        prof.plot(ox, oT, "o", ms=2.6, mfc="white", mec=ORANGE, mew=0.8, clip_on=False)
        prof.set(xlim=(0, xmax), ylim=(0, 1.22 * T.max()))
        prof.axis("off")
        for sp in img.spines.values():
            sp.set_visible(False)
        return img

    img = flame(1.05, "Case 1: freely propagating flame", d["c1_T_ref"], d["c1_x"], d["c1_obs_x"], d["c1_obs_T"], 1.5)
    for yy in (-3, 0, 3):
        img.annotate("", (0.22, yy), (0.03, yy), arrowprops=dict(arrowstyle="-|>", color="white", lw=0.8, mutation_scale=6))
    x3, rr = d["c3_x"] * 1e3, np.linspace(-6, 6, 61)
    img = flame(0.12, "Case 3: counterflow flame", d["c3_T"], x3, d["c3_obs_x"], d["c3_obs_T"], 20)
    xs = np.linspace(0, 20, 161)
    U = np.tile(np.interp(xs, x3, d["c3_u"]), (rr.size, 1)) * 1e3       # mm/s
    Vr = np.interp(xs, x3, d["c3_V"])[None, :] * rr[:, None]            # mm/s
    img.streamplot(xs, rr, U, Vr, start_points=[(sx, r) for sx in (0.15, 19.85) for r in (-3, -1, 1, 3)], color="white",
                   linewidth=0.6, arrowsize=0.5, density=6, broken_streamlines=False, integration_direction="forward")
    img.set(xlim=(0, 20), ylim=(-6, 6))

    # ------------------------------------------------------------------ b  PINN inversion
    bx, bw = 2.66, 4.49
    panel(bx, TOP, bw, HT, "b", "PINN inversion")
    nx, ny = bx + 0.25, TOP + 1.02
    rows = [-0.36, -0.12, 0.12, 0.36]
    cols = [(nx, [0]), (nx + 0.36, rows), (nx + 0.70, rows), (nx + 1.06, rows)]
    for (xa, ya), (xb, yb) in zip(cols[:-1], cols[1:]):
        for p in ya:
            for q in yb:
                bg.plot([xa, xb], [ny + p, ny + q], color="#B8C2CC", lw=0.5, zorder=2)
    for i, (xx, yy) in enumerate(cols):
        for p in yy:
            io = i in (0, 3)
            bg.add_patch(Circle((xx, ny + p), 0.075 if io else 0.06, fc="white" if io else "#9AA5B1",
                                ec=INK if io else "#7B8794", lw=0.8, zorder=4))
            if i == 3:
                text(xx + 0.12, ny + p, {0.36: "$T$", 0.12: "$u$", -0.12: "$V$", -0.36: "$Y_k$"}[p], 8.5, ha="left")
    text(nx, ny, "$x$", 8)
    text(nx + 0.53, ny - 0.58, "network, weights $w$", 7.5)
    node(bx + 1.86, TOP + 1.16, 1.12, 0.40, "Flame equations")
    node(bx + 1.86, TOP + 0.48, 1.12, 0.40, "Sensor data")
    arrow((bx + 1.60, ny + 0.08), (bx + 1.85, TOP + 1.32))
    arrow((bx + 1.60, ny - 0.08), (bx + 1.85, TOP + 0.72))
    node(bx + 3.32, TOP + 0.82, 1.00, 0.40, "Loss $\\mathcal{L}(w,\\theta)$")
    arrow((bx + 2.99, TOP + 1.34), (bx + 3.31, TOP + 1.12))
    arrow((bx + 2.99, TOP + 0.70), (bx + 3.31, TOP + 0.92))
    flow([(bx + 3.82, TOP + 1.23), (bx + 3.82, TOP + 1.77), (bx + 0.78, TOP + 1.77), (bx + 0.78, ny + 0.47)], INK, 1.0)
    arrow((bx + 2.42, TOP + 1.77), (bx + 2.42, TOP + 1.57), INK, 1.0)
    text(bx + 3.10, TOP + 1.655, "update $w$, $\\theta$", 7.5)
    flow([(ax0 + aw, TOP + 0.22), (bx + 2.42, TOP + 0.22), (bx + 2.42, TOP + 0.47)], ORANGE, 1.3)
    text(bx + 3.50, TOP + 0.45, "unknown $\\theta$", 7.5)
    text(bx + 3.50, TOP + 0.29, "Case 1: $s_L$, $\\lambda$, $E_a$", 7.5)
    text(bx + 3.50, TOP + 0.14, "Case 3: $\\Lambda$, $E_a$", 7.5)

    # ------------------------------------------------------------------ c  ensemble
    cx, cw = 0.05, 2.35
    panel(cx, LOW, cw, HL, "c", "Warm-started ensemble")
    y0, ph = LOW + 0.40, 1.02
    node(cx + 0.10, y0 + ph / 2 - 0.19, 0.58, 0.38, "Anchor", 7.5)
    a = axes(cx + 1.02, y0, 1.18, ph)
    cols8 = plt.get_cmap("Blues")(np.linspace(0.45, 0.95, 8))
    m = d["mem_lam"] * 1e3
    mu, sd = m.mean(), m.std(ddof=1)
    a.axvspan(mu - sd, mu + sd, color=LIGHT_BLUE, lw=0)
    a.axvline(mu, color=BLUE, lw=1.2)
    a.scatter(m, 7 - np.arange(8), c=cols8, s=22, ec="white", lw=0.5, zorder=3)
    a.set(ylim=(-0.6, 7.6), yticks=[], xticks=[], xlim=(m.min() - 0.7, m.max() + 0.7))
    a.spines["left"].set_visible(False)
    a.set_xlabel("$\\lambda$ of each member", fontsize=7.5, labelpad=3)
    for i in range(8):
        yy = y0 + ph * (7 - i + 0.6) / 8.2
        bg.plot([cx + 0.69, cx + 1.00], [y0 + ph / 2, yy], color=cols8[i], lw=0.9, zorder=2)
    text(cx + 1.02 + 1.18 * (mu - m.min() + 0.7) / (np.ptp(m) + 1.4), y0 + ph + 0.10, "$\\hat\\theta\\pm s$", 8, BLUE)

    # ------------------------------------------------------------------ d  calibration
    dx, dw = 2.66, 2.12
    panel(dx, LOW, dw, HL, "d", "Conformal calibration")
    s = np.sort(np.abs(d["cal_lam"]))
    q = C.conformal_quantile(s, 0.10)
    n = np.arange(1, s.size + 1)
    a = axes(dx + 0.32, y0, 1.66, ph + 0.06)
    a.bar(n[s <= q], s[s <= q], width=0.74, color="#7FB3D5")
    a.bar(n[s > q], s[s > q], width=0.74, color="#C9D1D9")
    a.axhline(q, color=BLUE, lw=1.4)
    a.text(1, q * 1.05, "$q$ (90 % level)", fontsize=8, color=BLUE)
    a.set(xlim=(0, 41), xticks=[], yticks=[], ylim=(0, s.max() * 1.03))
    a.set_ylabel("absolute error of $\\lambda$", fontsize=7.5, labelpad=3)
    a.set_xlabel("40 simulated cases, sorted", fontsize=7.5, labelpad=3)

    # ------------------------------------------------------------------ e  output
    ex, ew = 5.04, 2.11
    panel(ex, LOW, ew, HL, "e", "Calibrated interval")
    a = axes(ex + 0.36, y0, 1.60, ph)
    a.axvline(0, color=GREY, lw=0.8, ls="--")
    for i, p in enumerate(("sL", "lam", "Ea")):
        c = d[f"new_{p}"][0]
        qp = C.conformal_quantile(np.abs(d[f"cal_{p}"]), 0.10)
        a.plot([c - qp, c + qp], [2 - i] * 2, color=BLUE, lw=3.2, solid_capstyle="butt")
        a.plot(c, 2 - i, "o", ms=3.8, mfc="white", mec=BLUE, mew=1)
        print(f"new case {int(d['fresh_seed'])} {p}: error {c:+.2f} %, conformal +/-{qp:.2f} %")
    a.set(yticks=[2, 1, 0], ylim=(-0.5, 2.5), xticks=[-30, -15, 0, 15], xlim=(-37, 17))
    a.set_yticklabels(["$s_L$", "$\\lambda$", "$E_a$"], fontsize=8.5, color=INK)
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y", length=0)
    a.set_xlabel("deviation from truth (%)", fontsize=7.5)
    text(ex + 1.16, y0 + ph + 0.10, "new dataset:  $\\hat\\theta\\pm q$", 8, BLUE)

    # ------------------------------------------------------------------ links between panels
    gap = (LOW + HL + TOP) / 2
    flow([(bx + 0.30, TOP), (bx + 0.30, gap), (cx + 2.0, gap), (cx + 2.0, LOW + HL)], INK, 1.3)
    arrow((cx + 0.30, LOW + HL), (cx + 0.30, TOP), ORANGE, 1.3, ls=(0, (3, 1.5)))
    text(cx + 0.38, gap, "add sensor where\nmembers disagree", 7.5, ORANGE, ha="left", linespacing=1.0)
    arrow((cx + cw, LOW + 0.9), (dx, LOW + 0.9), INK, 1.3, size=9)
    arrow((dx + dw, LOW + 0.9), (ex, LOW + 0.9), INK, 1.3, size=9)

    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(out, f"architecture.{ext}"), bbox_inches=None, dpi=400)
    print("wrote", os.path.join(out, "architecture.{png,pdf,svg}"))


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--extract" in argv or not os.path.exists(CACHE):
        extract()
    main(argv[argv.index("--out") + 1] if "--out" in argv else "figures")
