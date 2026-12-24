"""
Partial observability (C-H): how much wider is the calibrated 90 % band when a field is hidden?
Descriptive, see SPLIT_DESIGN.md ("Partial observability"). Widths relative to the all-field band on the same cases.

    python -m calibration.partial_obs_widths data/records/case1_grid data/records/partial_obs
"""
import sys

import numpy as np

from calibration.conformal import conformal_quantile
from calibration.mondrian_test2 import at_seeds
from calibration.records import load_folder

REF = "C1-G5-25"
LEVEL = 0.90
BOOT, SEED = 2000, 0


def summarize(cfg, p, seeds):
    """Quantities for one configuration and parameter on the given case seeds."""
    seeds = np.asarray(seeds)
    rel = at_seeds(cfg, cfg.rel_err(p), seeds)
    spread = at_seeds(cfg, cfg.sd(p), seeds) / abs(cfg.truth[p])
    est = at_seeds(cfg, cfg.mean(p), seeds) / abs(cfg.truth[p])
    a = np.abs(rel)
    odd = (seeds % 2) == 1
    q_odd = conformal_quantile(a[odd], 1.0 - LEVEL)
    q_even = conformal_quantile(a[~odd], 1.0 - LEVEL)
    return {"abs": a, "rmse": float(np.sqrt(np.mean(rel ** 2))), "spread": float(spread.mean()),
            "between": float(est.std(ddof=1)), "w_oe": 0.5 * (q_odd + q_even),
            "w20": conformal_quantile(a, 1.0 - LEVEL)}


def boot_ratio(abs_hidden, abs_ref, repeats=BOOT, seed=SEED):
    """Paired bootstrap 95 % interval of (20-case band hidden) / (20-case band reference)."""
    rng = np.random.default_rng(seed)
    n = abs_ref.size
    out = []
    for _ in range(repeats):
        i = rng.integers(0, n, size=n)
        out.append(conformal_quantile(abs_hidden[i], 1.0 - LEVEL) / conformal_quantile(abs_ref[i], 1.0 - LEVEL))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def table(ref, hidden, params=None):
    seeds = hidden.seeds
    rows = []
    for p in params or hidden.params:
        r, h = summarize(ref, p, seeds), summarize(hidden, p, seeds)
        lo, hi = boot_ratio(h["abs"], r["abs"])
        rows.append({"param": p, "cfg": hidden.config_id, "ref": r, "hid": h,
                     "ratio_oe": h["w_oe"] / r["w_oe"], "ratio20": h["w20"] / r["w20"], "ci": (lo, hi)})
    return rows


def main(folders):
    configs = {c.config_id: c for f in folders for c in load_folder(f)}
    if REF not in configs:
        sys.exit(f"reference configuration {REF} not found; have {sorted(configs)}")
    ref = configs[REF]
    hidden = sorted(k for k in configs if k.startswith(REF + "-hide"))
    if not hidden:
        sys.exit("no partially observed configuration found")
    print(f"all-field reference {REF} restricted to the same seeds; level {LEVEL}; widths are relative (fraction of the true value) in %")
    print(f"{'par':<6}{'config':<17}{'rmse %':>8}{'spread %':>10}{'between %':>11}{'w odd/even %':>14}{'w 20 cases %':>14}"
          f"{'ratio o/e':>11}{'ratio 20':>10}{'  boot 95 %':>16}")
    for k in hidden:
        for r in table(ref, configs[k]):
            if k == hidden[0]:
                a = r["ref"]
                print(f"{r['param']:<6}{REF + ' (all)':<17}{100 * a['rmse']:>8.2f}{100 * a['spread']:>10.3f}{100 * a['between']:>11.2f}"
                      f"{100 * a['w_oe']:>14.2f}{100 * a['w20']:>14.2f}{1.0:>11.2f}{1.0:>10.2f}")
            h = r["hid"]
            print(f"{r['param']:<6}{k:<17}{100 * h['rmse']:>8.2f}{100 * h['spread']:>10.3f}{100 * h['between']:>11.2f}"
                  f"{100 * h['w_oe']:>14.2f}{100 * h['w20']:>14.2f}{r['ratio_oe']:>11.2f}{r['ratio20']:>10.2f}"
                  f"{r['ci'][0]:>8.2f},{r['ci'][1]:>6.2f}")
    print("\nCoverage is not reported: 10 calibration cases make the 0.90 band the largest of 10 scores (coverage about 0.91 by construction).")
    print("hideu is a control: the estimates are far from the truth in every case (see rmse); the ratios are not meaningful and no width claim is made.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])