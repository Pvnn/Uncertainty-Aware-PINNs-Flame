"""Classical reference for Case 1: MCMC posterior with the reference solver (G5).

Same forward model and likelihood as reference/case1_lsq.py:
  theta = (lambda, Ea); sL is the solver's eigenvalue (recorded for every sample);
  log-likelihood = -0.5 * sum(((y - f(theta)) / sigma)^2) with the per-sensor sigma stored in each file.
Prior: uniform in (log lambda, log Ea) on lambda in [0.005, 0.1] W/(m K), Ea in [6e4, 2.4e5] J/mol
(about a factor 4-5 either side of the truth; the posterior is far narrower, so the prior does not bind).
Sampler: emcee affine-invariant ensemble, walkers started in a small ball around the least-squares optimum.
Reported: posterior mean, median and the equal-tailed 90 % credible interval for sL, lambda and Ea,
plus acceptance fraction, integrated autocorrelation time and effective sample size.

Usage (repo root):
    python -m reference.case1_mcmc data/draws/case1_gaussian_n05_obs25_s0001.npz [...] --out reference/mcmc_case1.csv
"""
import argparse
import csv
import os
import time

import emcee
import numpy as np
from scipy.optimize import least_squares

from reference import case1_lsq as L

LOG_BOUNDS = np.log(np.array([[0.005, 0.1], [6e4, 2.4e5]]))


def run(path, walkers=16, steps=3000, burn=1000, seed=0, level=0.90, chain_dir=None):
    t0 = time.perf_counter()
    f = L.Fit(path)

    def log_prob(p):
        if np.any(p < LOG_BOUNDS[:, 0]) or np.any(p > LOG_BOUNDS[:, 1]):
            return -np.inf, np.nan
        pred, sL = f.model(p)
        r = (f.y - pred) / f.sigma
        return -0.5 * float(r @ r), sL

    ls = least_squares(f.resid, np.log(L.THETA0), jac=lambda p: f.jac(p)[0], method="trf",
                       x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12)
    J, _ = f.jac(ls.x)
    sd = np.sqrt(np.diag(np.linalg.inv(J.T @ J)))
    rng = np.random.default_rng(seed)
    p0 = ls.x + 0.1 * sd * rng.standard_normal((walkers, 2))   # tight ball; burn-in spreads it

    sampler = emcee.EnsembleSampler(walkers, 2, log_prob, blobs_dtype=[("sL", float)],
                                    moves=emcee.moves.StretchMove(), )
    sampler.random_state = np.random.RandomState(seed).get_state()
    sampler.run_mcmc(p0, steps, progress=False)

    chain = sampler.get_chain(discard=burn, flat=True)            # (n, 2) log-params
    sLs = sampler.get_blobs(discard=burn, flat=True)["sL"]
    tau = sampler.get_autocorr_time(discard=burn, tol=0)
    n_eff = chain.shape[0] / np.max(tau)
    # split-chain Gelman-Rubin over walkers (first vs second half of each walker's kept chain)
    c = sampler.get_chain(discard=burn)                           # (steps-burn, walkers, 2)
    half = c.shape[0] // 2
    parts = np.concatenate([c[:half], c[half:2 * half]], axis=1)  # (half, 2*walkers, 2)
    m, n = parts.shape[1], parts.shape[0]
    W = parts.var(axis=0, ddof=1).mean(axis=0)
    B = n * parts.mean(axis=0).var(axis=0, ddof=1)
    rhat = np.sqrt(((n - 1) / n * W + B / n) / W)

    if chain_dir:
        os.makedirs(chain_dir, exist_ok=True)
        thin = max(1, int(np.ceil(np.max(tau) / 2)))
        np.savez_compressed(os.path.join(chain_dir, os.path.basename(path).replace(".npz", "_chain.npz")),
                            lam=np.exp(chain[::thin, 0]), Ea=np.exp(chain[::thin, 1]), sL=sLs[::thin])

    meta = f.d["meta"]
    truth = meta["true_params"]
    q = [100 * (0.5 - level / 2), 50, 100 * (0.5 + level / 2)]
    rows = []
    for name, samp in (("sL", sLs), ("lam", np.exp(chain[:, 0])), ("Ea", np.exp(chain[:, 1]))):
        lo, med, hi = np.percentile(samp, q)
        rows.append({
            "file": os.path.basename(path),
            "config": f"{meta['noise_type']}_{int(round(meta['noise_level']*100)):02d}_obs{meta['n_obs']}",
            "data_seed": meta.get("data_seed", 0), "param": name, "true": truth[name],
            "post_mean": float(np.mean(samp)), "post_median": float(med), "post_sd": float(np.std(samp, ddof=1)),
            f"lo{int(level*100)}": float(lo), f"hi{int(level*100)}": float(hi),
            "covered": int(lo <= truth[name] <= hi),
            "halfwidth_pct": float((hi - lo) / 2 / abs(truth[name]) * 100),
            "err_median_pct": float(100 * (med - truth[name]) / abs(truth[name])),
            "acceptance": float(np.mean(sampler.acceptance_fraction)),
            "tau_max": float(np.max(tau)), "n_eff": float(n_eff), "rhat_max": float(np.max(rhat)),
            "walkers": walkers, "steps": steps, "burn": burn, "n_solves": f.n_solves,
            "wall_s": time.perf_counter() - t0})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--walkers", type=int, default=16)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--burn", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--level", type=float, default=0.90)
    ap.add_argument("--chains", default="reference/mcmc_chains")
    ap.add_argument("--out", default="reference/mcmc_case1.csv")
    a = ap.parse_args()
    rows = []
    for p in a.files:
        rows += run(p, a.walkers, a.steps, a.burn, a.seed, a.level, a.chains)
        for r in rows[-3:]:
            print(f"{r['file']:40s} {r['param']:4s} median {r['post_median']:.5g} (true {r['true']:.5g}) "
                  f"90%: [{r['lo90']:.5g}, {r['hi90']:.5g}] covered={r['covered']} "
                  f"tau {r['tau_max']:.0f} n_eff {r['n_eff']:.0f} rhat {r['rhat_max']:.3f} {r['wall_s']:.0f}s", flush=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
