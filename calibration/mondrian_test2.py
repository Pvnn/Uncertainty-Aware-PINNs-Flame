"""
Mondrian test 2: pooling all other Case 1 Gaussian configurations with a scale-normalised score.
Pass rule: SPLIT_DESIGN.md ("Mondrian test 2"). Level 0.90, relative errors, own 10 cases + pool, test on the other 30.

Score |relative error| / s with s = sigma * N_obs ** n_exp. Verdict: n_exp = -1/2 for all parameters (fixed in advance).
Secondary (outside the verdict): E_a with n_exp = -2/3.

    python -m calibration.mondrian_test2 data/records/case1_grid data/records/case1_grid_15sensor
    python -m calibration.mondrian_test2 data/records/case1_grid data/records/case1_grid_15sensor --post-run

--post-run prints the checks made after the verdict (pool restricted to the calibration case indices, both width
ratios, coverage per sensor count). The pre-fixed rule and its verdict are not changed by them.
"""
import sys

import numpy as np

from calibration.conformal import conformal_quantile
from calibration.records import load_folder
from calibration.shift_noise_type import cp_interval

LEVEL, N_OWN, REPEATS = 0.90, 10, 500
DEFAULT_EXP = -0.5
MIN_POINT, MAX_RATIO = 0.85, 1.0


def scale(cfg, n_exp=DEFAULT_EXP):
    return cfg.noise_level * cfg.n_obs ** n_exp


def eligible(configs):
    """Case 1 Gaussian configurations with noise (Laplace, Case 3 and the clean control are excluded)."""
    return [c for c in configs if c.case == "case1" and c.noise_type == "gaussian" and c.noise_level > 0]


def mondrian_quantile(own_cal_scaled, pool_scaled, level):
    return conformal_quantile(np.concatenate([np.asarray(own_cal_scaled, float), np.asarray(pool_scaled, float)]),
                              1.0 - level)


def at_seeds(cfg, values, seeds):
    """values[i] belongs to cfg.seeds[i]; return the entries for the given data seeds."""
    seeds = np.asarray(seeds)
    idx = np.searchsorted(cfg.seeds, seeds)
    ok = idx < cfg.seeds.size
    if not ok.all() or np.any(cfg.seeds[idx] != seeds):
        raise ValueError(f"{cfg.config_id}: data seeds of the calibration cases are missing")
    return values[idx]


def run_cell(tgt, others, param, n_exp=DEFAULT_EXP, level=LEVEL, n_own=N_OWN, repeats=REPEATS, seed=0,
             same_cases=False):
    t = np.abs(tgt.rel_err(param))
    s_t = scale(tgt, n_exp)
    scaled = [np.abs(o.rel_err(param)) / scale(o, n_exp) for o in others]
    pool_all = np.concatenate(scaled)
    rng = np.random.default_rng(seed)
    n = t.size
    cov_own, cov_m, ratio, halves, owns = [], [], [], [], []
    for _ in range(repeats):
        perm = rng.permutation(n)
        cal, test = perm[:n_own], perm[n_own:]
        q_own = conformal_quantile(t[cal], 1.0 - level)
        if not np.isfinite(q_own):
            raise ValueError("own-only band is infinite: n_own is too small for this level")
        if same_cases:
            pool = np.concatenate([at_seeds(o, v, tgt.seeds[cal]) for o, v in zip(others, scaled)])
        else:
            pool = pool_all
        half = mondrian_quantile(t[cal] / s_t, pool, level) * s_t
        cov_own.append(np.mean(t[test] <= q_own))
        cov_m.append(np.mean(t[test] <= half))
        ratio.append(half / q_own)
        halves.append(half)
        owns.append(q_own)
    return {"cov_own": float(np.mean(cov_own)), "cov_m": float(np.mean(cov_m)), "ratio": float(np.mean(ratio)),
            "ratio_of_means": float(np.mean(halves) / np.mean(owns)),
            "n_test": int(n - n_own), "n_exp": n_exp}


def collect(configs, exps=None, params=None, level=LEVEL, n_own=N_OWN, repeats=REPEATS, same_cases=False):
    exps = exps or {}
    elig = eligible(configs)
    cells = []
    for tgt in elig:
        others = [o for o in elig if o is not tgt]
        if not others:
            continue
        for p in tgt.params:
            if params is not None and p not in params:
                continue
            c = run_cell(tgt, others, p, exps.get(p, DEFAULT_EXP), level, n_own, repeats, same_cases=same_cases)
            c.update(cfg=tgt.config_id, param=p, nobs=tgt.n_obs, noise=tgt.noise_level)
            cells.append(c)
    return cells


def verdict(cells, level=LEVEL, min_point=MIN_POINT, max_ratio=MAX_RATIO):
    if not cells:
        return {"sets": 0, "passed": None}
    cov = float(np.mean([c["cov_m"] for c in cells]))
    cov_own = float(np.mean([c["cov_own"] for c in cells]))
    ratio = float(np.mean([c["ratio"] for c in cells]))
    n_eff = int(sum({c["cfg"]: c["n_test"] for c in cells}.values()))
    lo, hi = cp_interval(int(round(cov * n_eff)), n_eff)
    ok = lo <= level <= hi and cov >= min_point - 1e-9 and ratio <= max_ratio + 1e-9
    return {"sets": len(cells), "cov_m": cov, "cov_own": cov_own, "ratio": ratio, "ci": (lo, hi),
            "n_eff": n_eff, "passed": bool(ok)}


def _mean(cells, key):
    return float(np.mean([c[key] for c in cells]))


def main(folders):
    configs = [c for f in folders for c in load_folder(f)]
    cells = collect(configs)
    print(f"level {LEVEL}, n_own {N_OWN}, {REPEATS} draws; score |rel err| / (sigma N_obs^{DEFAULT_EXP}); "
          f"pool = all other Case 1 Gaussian configurations; coverage on the other 30 own cases")
    print(f"{'target':<11}{'par':<7}{'N':>4}{'own cov':>9}{'mond2 cov':>11}{'width ratio':>13}")
    for c in cells:
        print(f"{c['cfg']:<11}{c['param']:<7}{c['nobs']:>4}{c['cov_own']:>9.3f}{c['cov_m']:>11.3f}{c['ratio']:>13.3f}")
    print("\nBy sensor count and parameter (expected for E_a: below nominal at 15, above at 50)")
    print(f"{'N':>4}{'par':<7}{'sets':>5}{'own cov':>9}{'mond2 cov':>11}{'width ratio':>13}")
    for n in sorted({c["nobs"] for c in cells}):
        for p in sorted({c["param"] for c in cells}):
            sel = [c for c in cells if c["nobs"] == n and c["param"] == p]
            print(f"{n:>4}{p:<7}{len(sel):>5}{_mean(sel, 'cov_own'):>9.3f}{_mean(sel, 'cov_m'):>11.3f}{_mean(sel, 'ratio'):>13.3f}")
    v = verdict(cells)
    if v["sets"] == 0:
        print("\nNot applicable: fewer than two eligible configurations.")
        return
    print(f"\nPOOLED over {v['sets']} sets: own {v['cov_own']:.3f}, Mondrian-2 {v['cov_m']:.3f} "
          f"[CP {v['ci'][0]:.3f}, {v['ci'][1]:.3f}, n_eff {v['n_eff']}], mean width ratio {v['ratio']:.3f}")
    print("VERDICT:", "PASS" if v["passed"] else "FAIL (report as a negative result)")
    sec = collect(configs, exps={"Ea": -2.0 / 3.0}, params=("Ea",))
    base = [c for c in cells if c["param"] == "Ea"]
    print("\nSecondary (outside the verdict): E_a with sensor exponent -2/3 against -1/2")
    print(f"{'N':>4}{'exp':>8}{'sets':>5}{'mond2 cov':>11}{'width ratio':>13}")
    for n in sorted({c["nobs"] for c in base}):
        for label, grp in (("-1/2", base), ("-2/3", sec)):
            sel = [c for c in grp if c["nobs"] == n]
            print(f"{n:>4}{label:>8}{len(sel):>5}{_mean(sel, 'cov_m'):>11.3f}{_mean(sel, 'ratio'):>13.3f}")
    for label, grp in (("-1/2", base), ("-2/3", sec)):
        print(f"all N, exponent {label}: coverage {_mean(grp, 'cov_m'):.3f}, width ratio {_mean(grp, 'ratio'):.3f}")


def post_run_report(configs):
    print("POST-RUN CHECKS (made after the verdict; the pre-fixed rule and its verdict are unchanged)")
    for label, same in (("A. pool = all 40 cases of the other 11 configurations (as in the verdict run)", False),
                        ("B. pool = the same 10 case indices as the calibration cases (110 pool scores)", True)):
        cells = collect(configs, same_cases=same)
        v = verdict(cells)
        print(f"\n{label}")
        if v["sets"] == 0:
            print("  not applicable")
            continue
        print(f"  pooled over {v['sets']} sets: own {v['cov_own']:.3f}, Mondrian-2 {v['cov_m']:.3f} "
              f"[CP {v['ci'][0]:.3f}, {v['ci'][1]:.3f}, n_eff {v['n_eff']}]")
        print(f"  width: mean of per-draw ratios {v['ratio']:.3f} (used by the rule); "
              f"mean Mondrian / mean own-only width per cell, averaged over cells {_mean(cells, 'ratio_of_means'):.3f}")
        print("  coverage by sensor count:")
        for p in ("Ea", "lam", "sL"):
            parts = []
            for n_obs in sorted({c["nobs"] for c in cells}):
                sel = [c for c in cells if c["param"] == p and c["nobs"] == n_obs]
                parts.append(f"N={n_obs}: {_mean(sel, 'cov_m'):.3f}")
            print(f"    {p:<5}" + "   ".join(parts))
        print("  same rule applied post-run:", "PASS" if v["passed"] else "FAIL")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit(__doc__)
    if "--post-run" in sys.argv[1:]:
        post_run_report([c for f in args for c in load_folder(f)])
    else:
        main(args)