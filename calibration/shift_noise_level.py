"""
Noise-level shift test (C-H): calibrate the conformal band on one Gaussian configuration, test on another of the same case,
with and without a scale-normalised score. Pass rule: SPLIT_DESIGN.md ("Noise-level shift test").

Unscaled: score |relative error|, band q.
Scaled:   score |relative error| / s, band q_scaled * s_target, with s = sigma / sqrt(N_obs). The exponents (1, -1/2) are fixed
          in advance and not fitted here.

    python -m calibration.shift_noise_level data/records/case1_grid data/records/case3_grid
"""
import sys

import numpy as np

from calibration.conformal import conformal_quantile
from calibration.records import load_folder
from calibration.shift_noise_type import cp_interval

LEVELS = (0.90, 0.95)
TOL = 0.03
MAX_WIDTH_RATIO = 1.25
MAX_UNDER = 0.05

def scale(cfg):
    return cfg.noise_level / np.sqrt(cfg.n_obs)


def shift_type(src, tgt):
    same_n = src.n_obs == tgt.n_obs
    same_s = abs(src.noise_level - tgt.noise_level) < 1e-12
    if same_n and not same_s:
        return "noise"
    if same_s and not same_n:
        return "nobs"
    return "both"


def pairs(configs):
    g = [c for c in configs if c.noise_type == "gaussian" and c.noise_level > 0]
    return [(a, b) for a in g for b in g if a is not b and a.case == b.case]


def shift_cell(src, tgt, param, level):
    s = np.abs(src.rel_err(param))
    t = np.abs(tgt.rel_err(param))
    q_u = conformal_quantile(s, 1.0 - level)
    q_s = conformal_quantile(s / scale(src), 1.0 - level) * scale(tgt)
    q_own = conformal_quantile(t, 1.0 - level)
    return {"hits_u": int(np.sum(t <= q_u)), "hits_s": int(np.sum(t <= q_s)), "n": int(t.size),
            "w_u": float(q_u / q_own), "w_s": float(q_s / q_own)}


def collect(configs, levels=LEVELS):
    cells = []
    for a, b in pairs(configs):
        kind = shift_type(a, b)
        direction = "harder" if scale(b) > scale(a) else "easier"
        for p in a.params:
            for lv in levels:
                c = shift_cell(a, b, p, lv)
                c.update(src=a.config_id, tgt=b.config_id, param=p, level=lv, case=a.case, kind=kind,
                         direction=direction)
                cells.append(c)
    return cells


def pool(sel):
    if not sel:
        return None
    n = sum(c["n"] for c in sel)
    hu, hs = sum(c["hits_u"] for c in sel), sum(c["hits_s"] for c in sel)
    return {"cells": len(sel), "n": n, "hits_u": hu, "hits_s": hs, "cov_u": hu / n, "cov_s": hs / n,
            "w_u": float(np.mean([c["w_u"] for c in sel])), "w_s": float(np.mean([c["w_s"] for c in sel]))}


def verdict(cells, tol=TOL, max_w=MAX_WIDTH_RATIO):
    sel = [c for c in cells if c["case"] == "case1" and c["kind"] == "noise"]
    rows, ok = [], True
    for lv in LEVELS:
        at = [c for c in sel if c["level"] == lv]
        both = pool(at)
        if both is None:
            return {"passed": None, "rows": rows}
        for d in ("harder", "easier"):
            p = pool([c for c in at if c["direction"] == d])
            if p is None:
                return {"passed": None, "rows": rows}
            good = abs(p["cov_s"] - lv) <= tol + 1e-9
            rows.append((lv, d, p, good))
            ok = ok and good
        wide = both["w_s"] <= max_w
        rows.append((lv, "width", both, wide))
        ok = ok and wide
    return {"passed": ok, "rows": rows}

def verdict_v2(cells, max_under=MAX_UNDER, max_w=MAX_WIDTH_RATIO):
    """Rule v2 (post-run): CP interval for scaled coverage contains nominal, point coverage >= nominal - max_under."""
    sel = [c for c in cells if c["case"] == "case1" and c["kind"] == "noise"]
    rows, ok = [], True
    for lv in LEVELS:
        at = [c for c in sel if c["level"] == lv]
        if not at:
            return {"passed": None, "rows": rows}
        for d in ("harder", "easier"):
            s = [c for c in at if c["direction"] == d]
            if not s:
                return {"passed": None, "rows": rows}
            n_eff = len({c["tgt"] for c in s}) * s[0]["n"]
            cov = sum(c["hits_s"] for c in s) / sum(c["n"] for c in s)
            lo, hi = cp_interval(int(round(cov * n_eff)), n_eff)
            good = lo <= lv <= hi and cov >= lv - max_under - 1e-9
            rows.append((lv, d, cov, n_eff, lo, hi, good))
            ok = ok and good
        w = float(np.mean([c["w_s"] for c in at]))
        rows.append((lv, "width", w, None, None, None, w <= max_w))
        ok = ok and w <= max_w
    return {"passed": ok, "rows": rows}


def print_v2(cells):
    v = verdict_v2(cells)
    print("\nRULE v2 (adopted after the run, on review; see SPLIT_DESIGN.md): Clopper-Pearson 95 % interval for scaled coverage "
          f"contains nominal, point coverage >= nominal - {MAX_UNDER}, width ratio <= {MAX_WIDTH_RATIO}; "
          "n_eff = 40 x distinct target configurations")
    for lv, what, a, n_eff, lo, hi, good in v["rows"]:
        if what == "width":
            print(f"  level {lv:.2f} mean scaled/own width ratio {a:.3f}: {'ok' if good else 'FAIL'}")
        else:
            print(f"  level {lv:.2f} {what}: scaled coverage {a:.3f}, n_eff {n_eff}, CP [{lo:.3f}, {hi:.3f}]: "
                  f"{'ok' if good else 'FAIL'}")
    if v["passed"] is None:
        print("VERDICT v2: not applicable")
    else:
        print("VERDICT v2 (post-run):", "PASS" if v["passed"] else "FAIL (report as a negative result)")
def main(folders):
    configs = [c for f in folders for c in load_folder(f)]
    cells = collect(configs)
    for lv in LEVELS:
        print(f"\nlevel {lv:.2f}: Case 1 noise-level shifts (same N_obs); 3 parameters pooled, 120 decisions per row")
        print(f"{'source':<10}{'target':<10}{'dir':<8}{'unscaled':>9}{'scaled':>8}{'w_unsc':>8}{'w_scal':>8}")
        seen = {}
        for c in cells:
            if c["case"] == "case1" and c["kind"] == "noise" and c["level"] == lv:
                seen.setdefault((c["src"], c["tgt"], c["direction"]), []).append(c)
        for (s, t, d), sel in seen.items():
            p = pool(sel)
            print(f"{s:<10}{t:<10}{d:<8}{p['cov_u']:>9.3f}{p['cov_s']:>8.3f}{p['w_u']:>8.2f}{p['w_s']:>8.2f}")
    print("\nPooled by shift kind (CP intervals indicative: decisions share calibration and test cases)")
    print(f"{'case':<7}{'kind':<7}{'dir':<8}{'level':>6}{'cells':>6}{'unscaled':>10}{'scaled':>8}"
          f"{'CP scaled':>16}{'w_unsc':>8}{'w_scal':>8}")
    for case in sorted({c["case"] for c in cells}):
        for kind in ("noise", "nobs", "both"):
            for d in ("harder", "easier"):
                for lv in LEVELS:
                    p = pool([c for c in cells if c["case"] == case and c["kind"] == kind
                              and c["direction"] == d and c["level"] == lv])
                    if p is None:
                        continue
                    lo, hi = cp_interval(p["hits_s"], p["n"])
                    print(f"{case:<7}{kind:<7}{d:<8}{lv:>6.2f}{p['cells']:>6}{p['cov_u']:>10.3f}{p['cov_s']:>8.3f}"
                          f"{lo:>8.3f},{hi:>6.3f}{p['w_u']:>8.2f}{p['w_s']:>8.2f}")
    v = verdict(cells)
    print(f"\nPrimary check (Case 1 noise shifts; scaled coverage within +/-{TOL} of nominal in both directions; "
          f"width ratio <= {MAX_WIDTH_RATIO})")
    for lv, what, p, good in v["rows"]:
        if what == "width":
            print(f"  level {lv:.2f} mean scaled/own width ratio {p['w_s']:.3f}: {'ok' if good else 'FAIL'}")
        else:
            print(f"  level {lv:.2f} {what}: scaled coverage {p['cov_s']:.3f} (unscaled {p['cov_u']:.3f}): "
                  f"{'ok' if good else 'FAIL'}")
    if v["passed"] is None:
        print("VERDICT: not applicable (no Case 1 noise shifts)")
    else:
        print("VERDICT:", "PASS" if v["passed"] else "FAIL (report as a negative result)")
    print_v2(cells)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])