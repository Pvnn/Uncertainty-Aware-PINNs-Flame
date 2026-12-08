"""
Objective 4 (C-E): how do member spread, error and conformal band scale with noise level and N_obs?
Case 1 Gaussian grid: log(y) = a + b log(sigma) + c log(N_obs), one fit per parameter and response.
The clean-sensor control (sigma = 0, one case x 8 members per sensor count) is reported separately,
because log(0) is undefined and one case gives only a rough spread.

    python -m calibration.scaling data/records/case1_grid --control data/records/sigma0_control
"""
import argparse

import numpy as np
from scipy.stats import t as student_t

from calibration.conformal import conformal_quantile
from calibration.records import load_folder

RESPONSES = ("spread", "rmse", "width95")


def summarize(cfg, p):
    """Relative quantities for one configuration and parameter."""
    rel = cfg.rel_err(p)
    spread = cfg.sd(p) / abs(cfg.truth[p])
    return {"spread": float(spread.mean()),
            "rmse": float(np.sqrt(np.mean(rel ** 2))),
            "width95": float(conformal_quantile(np.abs(rel), 0.05))}


def fit_loglinear(sigma, nobs, y, conf=0.95):
    """OLS of log y on [1, log sigma, log N]. Returns a, b, c, CIs, R2 (of log y) and n."""
    sigma, nobs, y = (np.asarray(v, dtype=float) for v in (sigma, nobs, y))
    n = y.size
    if n < 4:
        raise ValueError("need at least 4 points for a 3-parameter fit")
    X = np.column_stack([np.ones(n), np.log(sigma), np.log(nobs)])
    z = np.log(y)
    beta = np.linalg.lstsq(X, z, rcond=None)[0]
    res = z - X @ beta
    df = n - 3
    s2 = float(res @ res) / df
    se = np.sqrt(s2 * np.diag(np.linalg.inv(X.T @ X)))
    tcrit = float(student_t.ppf(0.5 + conf / 2.0, df))
    ss_tot = float(np.sum((z - z.mean()) ** 2))
    r2 = 1.0 - float(res @ res) / ss_tot if ss_tot > 0 else float("nan")
    return {"a": float(beta[0]), "b": float(beta[1]), "c": float(beta[2]),
            "b_ci": (float(beta[1] - tcrit * se[1]), float(beta[1] + tcrit * se[1])),
            "c_ci": (float(beta[2] - tcrit * se[2]), float(beta[2] + tcrit * se[2])),
            "r2": r2, "n": n}


def grid_rows(configs):
    """One row per Gaussian configuration x parameter."""
    rows = []
    for c in configs:
        if c.noise_type != "gaussian" or c.noise_level <= 0:
            continue
        for p in c.params:
            r = summarize(c, p)
            r.update(cfg=c.config_id, param=p, sigma=c.noise_level, nobs=c.n_obs, case=c.case)
            rows.append(r)
    return rows


def control_rows(grid, control):
    """Clean-sensor control against the 1 % noise configuration with the same N_obs."""
    out = []
    for s0 in control:
        for p in s0.params:
            rel = float(s0.rel_err(p)[0])
            spread = float(s0.sd(p)[0] / abs(s0.truth[p]))
            ref = [c for c in grid if c.noise_type == "gaussian" and c.n_obs == s0.n_obs
                   and abs(c.noise_level - 0.01) < 1e-12 and c.case == s0.case]
            ref_spread = float(summarize(ref[0], p)["spread"]) if ref else float("nan")
            out.append({"cfg": s0.config_id, "param": p, "nobs": s0.n_obs, "rel_err": rel,
                        "spread": spread, "ref_spread": ref_spread,
                        "ratio": spread / ref_spread if ref else float("nan")})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("grid", nargs="+")
    ap.add_argument("--control", default=None)
    a = ap.parse_args(argv)
    grid = [c for f in a.grid for c in load_folder(f)]
    rows = grid_rows(grid)
    print(f"{'config':<11}{'par':<7}{'sigma':>7}{'N':>4}{'spread %':>10}{'rmse %':>9}{'width95 %':>11}")
    for r in rows:
        print(f"{r['cfg']:<11}{r['param']:<7}{r['sigma']:>7.2f}{r['nobs']:>4}"
              f"{100 * r['spread']:>10.4f}{100 * r['rmse']:>9.4f}{100 * r['width95']:>11.4f}")
    print("\nlog(y) = a + b log(sigma) + c log(N_obs); 95 % CI in brackets (t, df = n - 3)")
    print(f"{'par':<7}{'response':<9}{'n':>3}{'b (sigma)':>11}{'CI':>18}{'c (N_obs)':>11}{'CI':>18}{'R2':>7}")
    for p in sorted({r["param"] for r in rows}):
        sel = [r for r in rows if r["param"] == p]
        for resp in RESPONSES:
            f = fit_loglinear([r["sigma"] for r in sel], [r["nobs"] for r in sel], [r[resp] for r in sel])
            print(f"{p:<7}{resp:<9}{f['n']:>3}{f['b']:>11.3f}{f['b_ci'][0]:>9.3f},{f['b_ci'][1]:>8.3f}"
                  f"{f['c']:>11.3f}{f['c_ci'][0]:>9.3f},{f['c_ci'][1]:>8.3f}{f['r2']:>7.3f}")
    if a.control:
        print("\nClean-sensor control (sigma = 0; 1 case x 8 members each; spread sd is uncertain by about +/-25 %)")
        print(f"{'config':<8}{'par':<7}{'N':>4}{'|rel err| %':>13}{'spread %':>10}{'spread at 1 %':>15}{'ratio':>8}")
        for r in control_rows(grid, load_folder(a.control)):
            print(f"{r['cfg']:<8}{r['param']:<7}{r['nobs']:>4}{100 * abs(r['rel_err']):>13.4f}"
                  f"{100 * r['spread']:>10.4f}{100 * r['ref_spread']:>15.4f}{r['ratio']:>8.3f}")


if __name__ == "__main__":
    main()