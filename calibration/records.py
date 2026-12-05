"""
Reader for the per-case ensemble records (data/records/<study>/<config>.csv, one row per member).

Record format (plan section 3.6): unit = case = `data_seed` (1..N). One case has K members
(one row each). Case estimate = mean of the members, spread = their standard deviation (ddof=1).
The `case` column holds the string "case1" / "case3" (the test case, NOT the case index).

    cfgs = load_folder("data/records/case1_grid")
    c = cfgs[0]                       # one configuration
    est, sd, truth = c.mean("Ea"), c.sd("Ea"), c.truth["Ea"]

numpy and the csv module only. Units: Case 1 E_a in J/mol, Case 3 E_a in J/kmol; use the
relative error (est - truth) / |truth| to compare configurations.

Check the records from the repo root:
    python -m calibration.records data/records/case1_grid data/records/case3_grid
"""
import csv
import glob
import os
import sys

import numpy as np

PARAMS = {
    "case1": [("sL", "sL_est", "true_sL"), ("lam", "lam_est", "true_lam"), ("Ea", "Ea_est", "true_Ea")],
    "case3": [("pCurv", "pCurv_est", "true_pCurv"), ("Ea", "Ea_est", "true_Ea")],
}
REQUIRED = ["case", "config_id", "noise_type", "noise_level", "n_obs", "data_seed", "member"]


def _f(x):
    return float(x) if x not in ("", None) else float("nan")


class ConfigRecords:
    """All cases of one configuration. members[param] has shape (n_cases, K)."""

    def __init__(self, config_id, case, noise_type, noise_level, n_obs, seeds, members, truth, path=""):
        self.config_id, self.case = config_id, case
        self.noise_type, self.noise_level, self.n_obs = noise_type, noise_level, n_obs
        self.seeds, self.members, self.truth, self.path = seeds, members, truth, path

    @property
    def params(self):
        return list(self.members)

    @property
    def n_cases(self):
        return len(self.seeds)

    @property
    def k(self):
        return next(iter(self.members.values())).shape[1]

    def mean(self, p):
        return self.members[p].mean(axis=1)

    def sd(self, p):
        return self.members[p].std(axis=1, ddof=1)

    def err(self, p):
        return self.mean(p) - self.truth[p]

    def rel_err(self, p):
        return self.err(p) / abs(self.truth[p])


def read_config(path):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{path}: empty")
    missing = [c for c in REQUIRED if c not in rows[0]]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    case = rows[0]["case"]
    if case not in PARAMS:
        raise ValueError(f"{path}: unknown case {case!r}")
    cfg = {r["config_id"] for r in rows}
    if len(cfg) != 1:
        raise ValueError(f"{path}: several config_id values {sorted(cfg)}")
    by_seed = {}
    for r in rows:
        by_seed.setdefault(int(r["data_seed"]), []).append(r)
    seeds = np.array(sorted(by_seed))
    ks = {len(v) for v in by_seed.values()}
    if len(ks) != 1:
        raise ValueError(f"{path}: cases have different member counts {sorted(ks)}")
    members, truth = {}, {}
    for name, ecol, tcol in PARAMS[case]:
        members[name] = np.array([[_f(r[ecol]) for r in sorted(by_seed[s], key=lambda r: int(r["member"]))]
                                  for s in seeds])
        t = {_f(r[tcol]) for r in rows}
        if len(t) != 1:
            raise ValueError(f"{path}: {tcol} is not constant: {sorted(t)[:3]}")
        truth[name] = t.pop()
    r0 = rows[0]
    return ConfigRecords(next(iter(cfg)), case, r0["noise_type"], float(r0["noise_level"]),
                         int(r0["n_obs"]), seeds, members, truth, path)


def load_folder(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if not files:
        raise FileNotFoundError(f"no csv files in {folder}")
    return [read_config(f) for f in files]


def problems(cfg, n_cases=40, k=8):
    """List of problems (empty list = fine)."""
    out = []
    if cfg.n_cases != n_cases:
        out.append(f"{cfg.config_id}: {cfg.n_cases} cases, expected {n_cases}")
    if cfg.k != k:
        out.append(f"{cfg.config_id}: {cfg.k} members per case, expected {k}")
    if list(cfg.seeds) != list(range(1, cfg.n_cases + 1)):
        out.append(f"{cfg.config_id}: data_seed values are not 1..{cfg.n_cases}")
    for p, m in cfg.members.items():
        if not np.isfinite(m).all():
            out.append(f"{cfg.config_id}: non-finite {p} estimate")
    return out


def main(folders):
    allp = []
    print(f"{'config':<11}{'par':<7}{'cases':>6}{'K':>3}{'rmse %':>8}{'bias %':>8}{'t(bias)':>8}{'raw90':>7}")
    for folder in folders:
        for c in load_folder(folder):
            allp += problems(c)
            for p in c.params:
                rel = c.rel_err(p)
                n = len(rel)
                t = rel.mean() / (rel.std(ddof=1) / np.sqrt(n))
                raw = np.mean(np.abs(c.err(p)) <= 1.6449 * c.sd(p))
                print(f"{c.config_id:<11}{p:<7}{n:>6}{c.k:>3}{100*np.sqrt((rel**2).mean()):>8.3f}"
                      f"{100*rel.mean():>8.3f}{t:>8.2f}{raw:>7.3f}")
    print("\nproblems:", "none" if not allp else "")
    for p in allp:
        print(" -", p)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])