"""
Mondrian test 1: does pooling the same-noise-level configurations help the 10-own-case conformal band?
Pass rule: see SPLIT_DESIGN.md ("Mondrian test 1"). Level 0.90, relative errors.

    python -m calibration.mondrian_test1 data/records/case1_grid data/records/case3_grid
"""
import sys

import numpy as np

from calibration.conformal import conformal_quantile
from calibration.records import load_folder
from calibration.shift_noise_type import cp_interval

LEVEL, N_OWN, REPEATS = 0.90, 10, 500


def pools(configs):
    """{config_id: [ids of the other Gaussian configs of the same case and noise level]} for Gaussian configs."""
    out = {}
    for c in configs:
        if c.noise_type != "gaussian":
            continue
        out[c.config_id] = [d.config_id for d in configs
                            if d is not c and d.case == c.case and d.noise_type == "gaussian"
                            and abs(d.noise_level - c.noise_level) < 1e-12]
    return out


def bands(s_own, other, level):
    """(own-only quantile, Mondrian quantile) from absolute scores."""
    q_own = conformal_quantile(s_own, 1.0 - level)
    q_m = conformal_quantile(np.concatenate([np.asarray(s_own, float), np.asarray(other, float)]), 1.0 - level)
    return q_own, q_m


def run_cell(tgt, others, param, level=LEVEL, n_own=N_OWN, repeats=REPEATS, seed=0):
    t_all = np.abs(tgt.rel_err(param))
    other = np.concatenate([np.abs(o.rel_err(param)) for o in others])
    rng = np.random.default_rng(seed)
    n = t_all.size
    cov_own, cov_m, qo, qm, ratio = [], [], [], [], []
    for _ in range(repeats):
        perm = rng.permutation(n)
        cal, test = perm[:n_own], perm[n_own:]
        q_own, q_m = bands(t_all[cal], other, level)
        if not np.isfinite(q_own):
            raise ValueError("own-only band is infinite: n_own is too small for this level")
        cov_own.append(np.mean(t_all[test] <= q_own))
        cov_m.append(np.mean(t_all[test] <= q_m))
        qo.append(q_own)
        qm.append(q_m)
        ratio.append(q_m / q_own)
    return {"cov_own": float(np.mean(cov_own)), "cov_m": float(np.mean(cov_m)),
            "q_own": float(np.mean(qo)), "q_m": float(np.mean(qm)),
            "ratio": float(np.mean(ratio)), "n_test": int(n - n_own)}


def collect(configs, level=LEVEL, n_own=N_OWN, repeats=REPEATS):
    byid = {c.config_id: c for c in configs}
    cells = []
    for tid, oids in pools(configs).items():
        if not oids:
            continue
        tgt = byid[tid]
        for p in tgt.params:
            c = run_cell(tgt, [byid[o] for o in oids], p, level, n_own, repeats)
            c.update(cfg=tid, param=p, case=tgt.case, noise=tgt.noise_level, pool=len(oids))
            cells.append(c)
    return cells


def verdict(cells, level=LEVEL):
    if not cells:
        return {"sets": 0, "passed": None}
    cov = float(np.mean([c["cov_m"] for c in cells]))
    cov_own = float(np.mean([c["cov_own"] for c in cells]))
    ratio = float(np.mean([c["ratio"] for c in cells]))
    n_eff = int(sum(c["n_test"] for c in cells))
    lo, hi = cp_interval(int(round(cov * n_eff)), n_eff)
    return {"sets": len(cells), "cov_m": cov, "cov_own": cov_own, "ratio": ratio, "ci": (lo, hi),
            "n_eff": n_eff, "passed": bool(cov >= level and ratio <= 1.0)}


def main(folders):
    configs = [c for f in folders for c in load_folder(f)]
    ps = pools(configs)
    cells = collect(configs)
    print(f"level {LEVEL}, n_own {N_OWN}, {REPEATS} draws; coverage on the other 30 own cases")
    print(f"{'target':<11}{'par':<7}{'pool':>5}{'own cov':>9}{'mond cov':>10}{'q ratio':>9}")
    for c in cells:
        print(f"{c['cfg']:<11}{c['param']:<7}{c['pool']:>5}{c['cov_own']:>9.3f}{c['cov_m']:>10.3f}{c['ratio']:>9.3f}")
    print()
    for key in sorted({(c["case"], c["noise"]) for c in cells}):
        v = verdict([c for c in cells if (c["case"], c["noise"]) == key])
        print(f"{key[0]} noise {key[1]:.2f}: {v['sets']} sets, own {v['cov_own']:.3f}, "
              f"Mondrian {v['cov_m']:.3f}, width ratio {v['ratio']:.3f}")
    v = verdict(cells)
    if v["sets"] == 0:
        print("\nNo configuration has a same-noise-level partner: not applicable.")
    else:
        print(f"\nPOOLED over {v['sets']} sets: own {v['cov_own']:.3f}, Mondrian {v['cov_m']:.3f} "
              f"[CP {v['ci'][0]:.3f}, {v['ci'][1]:.3f}, n_eff {v['n_eff']}], mean width ratio {v['ratio']:.3f}")
        print("VERDICT:", "PASS" if v["passed"] else "FAIL (report as a negative result)")
    na = sorted(i for i, o in ps.items() if not o)
    print("not applicable (no pool):", ", ".join(na) if na else "none")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])