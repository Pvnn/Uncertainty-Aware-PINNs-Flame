"""Analyse the sensor placement test (data/records/placement/<config>.csv).

For every strategy and replicate the curve over the added sensors (steps 1..15, 11..25 sensors) is summarised by its mean (the area
under the curve divided by the number of steps) for: ensemble sd of each parameter (% of the true value), absolute error of the ensemble
mean (%), and the temperature L2 error of the ensemble mean. Strategies are compared with ``random`` and with each other by the
per-replicate difference (paired: same noise realisation, same start, same member seeds); with R replicates the exact sign-flip test
cannot give a two-sided p below 2 / 2^R, so the number of replicates in which a strategy is better is reported as well.

    python solvers/placement_analysis.py [config_id]
"""
import csv
import itertools
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRUE = {"sL": None, "lam": 0.026, "Ea": 121417.2}
STRATS = ("uniform", "random", "gradient", "variance", "doptimal", "laplace")  # the last two exist for replicates 0-4 only
METRICS = [("lam_sd", "lambda sd %"), ("Ea_sd", "E_a sd %"), ("sL_sd", "s_L sd %"), ("lam_err", "lambda |err| %"), ("Ea_err", "E_a |err| %"),
           ("T_l2re_pct", "T L2RE %")]


def perm_p(d):
    d = np.asarray(d)
    n = len(d)
    obs = abs(d.mean())
    return sum(abs((d * np.array(s)).mean()) >= obs - 1e-15 for s in itertools.product((1, -1), repeat=n)) / 2 ** n


def main():
    cfg = sys.argv[1] if len(sys.argv) > 1 else "C1-G5"
    rows = list(csv.DictReader(open(os.path.join(ROOT, "data", "records", "placement", f"{cfg}.csv"), newline="")))
    sL_true = None
    for r in rows:
        r["step"] = int(r["step"])
    present = {s_: {r["replicate"] for r in rows if r["strategy"] == s_ and r["step"] == 15} for s_ in STRATS}
    reps = sorted(set.intersection(*present.values()), key=int)  # replicates with every rule finished
    # the true sL is in the member records: use the relative sd as sd / |mean| of the truth-sized quantity via the error columns
    def val(r, key):
        if key.endswith("_sd"):
            p = key[:-3]
            tv = TRUE[p] if TRUE[p] else abs(float(r["sL_mean"])) / (1 + float(r["sL_err_pct"]) / 100)
            return float(r[key]) / abs(tv) * 100
        if key.endswith("_err"):
            return abs(float(r[key[:-4] + "_err_pct"]))
        return float(r[key])

    curves = {}  # (metric, strategy, rep) -> mean over steps 1..15
    for key, _ in METRICS:
        for s in STRATS:
            for rep in reps:
                v = [val(r, key) for r in rows if r["strategy"] == s and r["replicate"] == rep and r["step"] >= 1]
                curves[(key, s, rep)] = np.mean(v)
    print(f"{cfg}: {len(reps)} replicates, steps 1..15 (11-25 sensors); mean over steps, then over replicates")
    print(f"{'metric':16s}" + "".join(f"{s:>11s}" for s in STRATS) + "   paired differences (mean, replicates where the first rule is better)")
    for key, name in METRICS:
        m = {s: np.mean([curves[(key, s, rep)] for rep in reps]) for s in STRATS}
        d = np.array([curves[(key, "variance", rep)] - curves[(key, "random", rep)] for rep in reps])
        du = np.array([curves[(key, "doptimal", rep)] - curves[(key, "uniform", rep)] for rep in reps])
        dv = np.array([curves[(key, "doptimal", rep)] - curves[(key, "variance", rep)] for rep in reps])
        print(f"{name:16s}" + "".join(f"{m[s]:11.2f}" for s in STRATS) + f"   var-rand {d.mean():+.2f} ({int((d < 0).sum())}/{len(reps)}, p={perm_p(d):.3f}); "
              f"dopt-unif {du.mean():+.2f} ({int((du < 0).sum())}/{len(reps)}); dopt-var {dv.mean():+.2f} ({int((dv < 0).sum())}/{len(reps)})")
    print("\nbest strategy per replicate (lowest mean ensemble sd of lambda / of E_a):")
    for rep in reps:
        bl = min(STRATS, key=lambda s: curves[("lam_sd", s, rep)]); be = min(STRATS, key=lambda s: curves[("Ea_sd", s, rep)])
        print(f"  replicate {rep}: lambda sd -> {bl}, E_a sd -> {be}")
    print("\nsd at the final step (25 sensors), mean over replicates [lambda sd %, E_a sd %]:")
    for s in STRATS:
        last = [r for r in rows if r["strategy"] == s and r["step"] == 15]
        print(f"  {s:9s} {np.mean([val(r, 'lam_sd') for r in last]):6.2f}  {np.mean([val(r, 'Ea_sd') for r in last]):5.2f}")
    print("\nsd by number of added sensors (lambda sd %, mean over replicates):")
    steps = (3, 6, 9, 12, 15)
    print(f"{'strategy':10s}" + "".join(f"{'+' + str(k):>8s}" for k in steps))
    for s in STRATS:
        print(f"{s:10s}" + "".join(f"{np.mean([val(r, 'lam_sd') for r in rows if r['strategy'] == s and r['step'] == k]):8.2f}" for k in steps))


if __name__ == "__main__":
    main()
