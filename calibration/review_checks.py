"""
Checks added after an internal review of the draft (27 Dec 2026); all read stored records, no training.

  1. Pooled raw coverage, and coverage of all parameters of a case together (odd/even split).
  2. Scaled interval carried to another sensor count at equal noise (Case 1, Gaussian).
  3. Parameter-shift coverage with an interval from resampling the calibration and the test cases.
  4. Width of the single-fine-tune intervals relative to the ensemble, with a paired bootstrap over cases.

    python -m calibration.review_checks
"""
import csv
import glob

import numpy as np

from calibration import records as R
from calibration.conformal import conformal_quantile
from calibration.shift_noise_level import collect, pool


def q90(e):
    return conformal_quantile(e, 0.10)


def joint(cfg):
    e = np.array([np.abs(cfg.err(p)) for p in cfg.params])
    odd = np.asarray(cfg.seeds) % 2 == 1
    ok = np.zeros(e.shape[1], bool)
    for m in (odd, ~odd):
        ok[m] = (e[:, m] <= np.array([q90(x) for x in e[:, ~m]])[:, None]).all(axis=0)
    return ok.mean()


def shift(study, cal, rng, n_boot=4000):
    E = np.array([np.abs(cal.err(p)) for p in cal.params])
    T = [np.array([np.abs(t.err(p)) for p in cal.params]) for t in map(R.read_config, sorted(glob.glob(f"data/records/{study}/*.csv")))]

    def cov(E, T):
        q = np.array([q90(x) for x in E])[:, None]
        return np.mean([(t <= q).mean() for t in T])

    def draw(a):
        return a[:, rng.integers(0, a.shape[1], a.shape[1])]
    return cov(E, T), np.percentile([cov(draw(E), [draw(t) for t in T]) for _ in range(n_boot)], [2.5, 97.5])


def load(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def relative_width(case, cfgs, keys, rng, n_boot=1500):
    D = []
    for cfg in cfgs:
        g, l, d = (load(f"data/records/{case}_{x}/{cfg}.csv") for x in ("grid", "laplace", "dropout"))
        for k in keys:
            t = float(g[0]["true_" + k])
            err = [np.array([abs(np.mean([float(r[k + "_est"]) for r in rows if int(r["data_seed"]) == s]) - t) for s in range(1, 21)])
                   for rows in (g, [r for r in l if r["mode"] == "last_layer"], d)]
            D.append((cfg, err))

    def width(e):
        return np.mean([q90(np.delete(e, i)) for i in range(len(e))])

    for j, name in ((1, "Laplace"), (2, "dropout")):
        def ratio(ix):
            return np.mean([width(e[j][ix[c]]) / width(e[0][ix[c]]) for c, e in D])
        lo, hi = np.percentile([ratio({c: rng.integers(0, 20, 20) for c in cfgs}) for _ in range(n_boot)], [2.5, 97.5])
        print(f"4. {case} {name}: width relative to the ensemble {ratio({c: np.arange(20) for c in cfgs}):.2f} ({lo:.2f}-{hi:.2f})")


def main():
    rng = np.random.default_rng(0)
    grid = {c: R.load_folder(f"data/records/{c}_grid") for c in ("case1", "case3")}
    raw = np.concatenate([np.abs(c.err(p)) <= 1.645 * c.sd(p) for cs in grid.values() for c in cs for p in c.params])
    print(f"1. raw 90 % interval {raw.sum()}/{raw.size} = {raw.mean():.3f}; joint coverage " +
          ", ".join(f"{k} {np.mean([joint(c) for c in cs]):.2f}" for k, cs in grid.items()))
    cells = [c for c in collect(grid["case1"]) if c["kind"] == "nobs" and c["level"] == 0.90]
    pairs = {}
    for c in cells:
        pairs.setdefault((c["src"], c["tgt"]), []).append(c["hits_s"] / c["n"])
    p, v = pool(cells), [np.mean(x) for x in pairs.values()]
    print(f"2. other sensor count: {p['cov_s']:.3f} over {len(v)} pairs ({min(v):.2f}-{max(v):.2f}), width ratio {p['w_s']:.2f}")
    for study in ("case1_perturbed", "case1_perturbed_large", "case3_perturbed", "case3_perturbed_large"):
        cal = next(c for c in grid[study[:5]] if c.config_id.endswith("-G5-25"))
        c, (lo, hi) = shift(study, cal, rng)
        print(f"3. {study}: {c:.3f} ({lo:.2f}-{hi:.2f})")
    relative_width("case1", ("C1-G5-25", "C1-G5-50"), ("sL", "lam", "Ea"), rng)
    relative_width("case3", ("C3-G5-25", "C3-G10-50"), ("pCurv", "Ea"), rng)


if __name__ == "__main__":
    main()
