"""
Noise-type shift test: calibrate the absolute-score conformal band on a Gaussian-noise configuration,
test it on the matching Laplace-noise configuration (same case, level and sensors).

    python -m calibration.shift_noise_type data/records/case1_grid data/records/case3_grid
"""
import sys

import numpy as np

from calibration.conformal import conformal_quantile
from scipy.stats import beta


def conformal_hits(err, seeds, level):
    """Odd/even split in both directions: calibrate on one half, test on the other. Returns (hits, n)."""
    err = np.abs(np.asarray(err, dtype=float))
    odd = (np.asarray(seeds) % 2) == 1
    hits = n = 0
    for cal, test in ((odd, ~odd), (~odd, odd)):
        q = conformal_quantile(err[cal], 1.0 - level)
        hits += int(np.sum(err[test] <= q))
        n += int(test.sum())
    return hits, n


def cp_interval(k, n, conf=0.95):
    """Clopper-Pearson interval for k successes in n trials."""
    a = 1.0 - conf
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi
from calibration.records import load_folder

PAIRS = [("C1-G5-25", "C1-L5-25"), ("C1-G5-50", "C1-L5-50"), ("C3-G5-25", "C3-L5-25")]
LEVELS = (0.90, 0.95)


def shift_cell(src, tgt, param, level):
    """Calibrate on all cases of src, test on all cases of tgt (relative errors)."""
    s = np.abs(src.rel_err(param))
    t = np.abs(tgt.rel_err(param))
    q = conformal_quantile(s, 1.0 - level)
    q_own = conformal_quantile(t, 1.0 - level)
    own_hits, own_n = conformal_hits(tgt.rel_err(param), tgt.seeds, level)
    return {"hits": int(np.sum(t <= q)), "n": int(t.size), "q": q, "q_own": q_own,
            "narrower": 1.0 - q / q_own, "own_hits": own_hits, "own_n": own_n}


def collect(configs, pairs=PAIRS, levels=LEVELS):
    """configs: {config_id: ConfigRecords}. Returns a list of cell dicts."""
    cells = []
    for a, b in pairs:
        for name in (a, b):
            if name not in configs:
                raise KeyError(f"configuration {name} not found; have {sorted(configs)}")
        for p in configs[a].params:
            for lv in levels:
                c = shift_cell(configs[a], configs[b], p, lv)
                c.update(src=a, tgt=b, param=p, level=lv)
                cells.append(c)
    return cells


def pooled(cells, level):
    sel = [c for c in cells if c["level"] == level]
    h, n = sum(c["hits"] for c in sel), sum(c["n"] for c in sel)
    oh, on = sum(c["own_hits"] for c in sel), sum(c["own_n"] for c in sel)
    return {"sets": len(sel), "hits": h, "n": n, "own_hits": oh, "own_n": on}


def main(folders):
    configs = {}
    for f in folders:
        for c in load_folder(f):
            configs[c.config_id] = c
    cells = collect(configs)
    print(f"{'source':<10}{'target':<10}{'param':<7}{'level':>6}{'hits/n':>8}{'cov':>7}"
          f"{'CP lo':>7}{'CP hi':>7}{'own':>7}{'narrower %':>12}")
    for c in cells:
        lo, hi = cp_interval(c["hits"], c["n"])
        print(f"{c['src']:<10}{c['tgt']:<10}{c['param']:<7}{c['level']:>6.2f}"
              f"{str(c['hits']) + '/' + str(c['n']):>8}{c['hits'] / c['n']:>7.3f}{lo:>7.3f}{hi:>7.3f}"
              f"{c['own_hits'] / c['own_n']:>7.3f}{100 * c['narrower']:>12.1f}")
    print()
    for lv in LEVELS:
        p = pooled(cells, lv)
        lo, hi = cp_interval(p["hits"], p["n"])
        print(f"level {lv:.2f}: pooled over {p['sets']} sets: {p['hits']}/{p['n']} = {p['hits'] / p['n']:.3f} "
              f"[{lo:.3f}, {hi:.3f}] (own {p['own_hits'] / p['own_n']:.3f})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])