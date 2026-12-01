"""Paired comparison of warm-started and from-scratch ensembles on the same cases (same bootstrapped data per member seed).

    python solvers/warm_vs_scratch.py C1-G5-25          # Case 1
    python solvers/warm_vs_scratch.py C3-G5-25 case3    # Case 3: scratch records in data/records/case3_scratch, warm members limited to the
                                                         # same member numbers as the scratch ensemble (paired by member seed)

Reads data/records/case1_grid/<config>.csv (warm) and data/records/_scratch_parts/<config>_*/case1_scratch/<config>.csv (scratch;
merged to data/records/case1_scratch/<config>.csv). Compares, per parameter, on the cases present in both: error of the ensemble
mean, member spread, raw 90 % coverage (mean +- 1.645 sd), leave-one-out absolute conformal width at alpha 0.10, the error of single
members, and the paired per-case difference with a sign-flip permutation test; and the mean wall-clock per member.
"""
import csv
import glob
import itertools
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "solvers"))
import grid_check as gc  # noqa: E402
from calibration.conformal import SplitConformal  # noqa: E402


def merge(config):
    out_dir = os.path.join(ROOT, "data", "records", "case1_scratch")
    os.makedirs(out_dir, exist_ok=True)
    rows, header = [], None
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "records", "_scratch_parts", f"{config}_*", "case1_scratch", f"{config}.csv"))):
        with open(f, newline="") as fh:
            rd = csv.DictReader(fh)
            header = rd.fieldnames
            rows += list(rd)
    rows.sort(key=lambda r: (int(r["data_seed"]), int(r["member"])))
    path = os.path.join(out_dir, f"{config}.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return path


def by_case(path, seeds=None, max_member=None):
    rows, by = gc.load(path)
    if max_member is not None:
        by = {s: [r for r in m if int(r["member"]) < max_member] for s, m in by.items()}
    if seeds is not None:
        by = {s: m for s, m in by.items() if s in seeds}
    return by


def loo_width(mu, tr, alpha=0.10):
    n = len(mu)
    w = []
    for i in range(n):
        m = np.arange(n) != i
        cp = SplitConformal(alpha).fit(tr[m], mu[m])
        lo, hi = cp.predict_interval(mu[i:i + 1])
        w.append(hi[0] - lo[0])
    return float(np.mean(w)) / abs(tr[0]) * 100


def paired_p(d):
    """Two-sided sign-flip permutation test of mean(d) = 0 (exact)."""
    d = np.asarray(d)
    n = len(d)
    obs = abs(d.mean())
    cnt = sum(abs((d * np.array(s)).mean()) >= obs - 1e-15 for s in itertools.product((1, -1), repeat=n))
    return cnt / 2 ** n


def main():
    config = sys.argv[1]
    case3 = len(sys.argv) > 2 and sys.argv[2] == "case3"
    if case3:
        gc.PARAMS = gc.PARAMS
        params = gc.PARAMS
        sp = os.path.join(ROOT, "data", "records", "case3_scratch", f"{config}.csv")
        wp = os.path.join(ROOT, "data", "records", "case3_grid", f"{config}.csv")
        scratch = by_case(sp)
        k = max(len(m) for m in scratch.values())
        warm = by_case(wp, set(scratch), max_member=k)
    else:
        params = gc.PARAMS_CASE1
        sp = merge(config)
        wp = os.path.join(ROOT, "data", "records", "case1_grid", f"{config}.csv")
        scratch = by_case(sp)
        warm = by_case(wp, set(scratch))
    common = sorted(set(scratch) & set(warm))
    print(f"{config}: {len(common)} common cases {common}; members per case warm {sorted({len(warm[s]) for s in common})}, scratch {sorted({len(scratch[s]) for s in common})}")
    ww = np.mean([float(r["wall_s"]) for s in common for r in warm[s]])
    sw = np.mean([float(r["wall_s"]) for s in common for r in scratch[s]])
    print(f"mean wall per member: warm {ww:.0f} s, scratch {sw:.0f} s (x{sw / ww:.1f})")
    for p, (e, t) in params.items():
        res = {}
        for name, by in (("warm", {s: warm[s] for s in common}), ("scratch", {s: scratch[s] for s in common})):
            mu, sd, tr, ind = gc.case_stats(by, e, t)
            err = np.abs(mu - tr) / abs(tr[0]) * 100
            single = np.mean([np.abs(v - tr[0]) / abs(tr[0]) * 100 for v in ind])
            res[name] = dict(err=err, sd=sd / abs(tr[0]) * 100, single=single,
                             cov90=float(np.mean(np.abs(mu - tr) <= 1.645 * sd)), width=loo_width(mu, tr), rms_ratio=float(np.sqrt(np.mean((mu - tr) ** 2)) / np.sqrt(np.mean(sd ** 2))),
                             mu=mu)
        d = res["scratch"]["err"] - res["warm"]["err"]
        print(f"\n{p}")
        for name in ("warm", "scratch"):
            r = res[name]
            print(f"  {name:8s} mean|err| {r['err'].mean():.2f} %  single-member |err| {r['single']:.2f} %  mean spread {r['sd'].mean():.2f} %  "
                  f"RMS err/RMS spread {r['rms_ratio']:.2f}  raw 90 % coverage {r['cov90']:.2f}  conformal 90 % width {r['width']:.2f} %")
        dm = (res["scratch"]["mu"] - res["warm"]["mu"]) / abs(res["warm"]["mu"].mean()) * 100
        print(f"  paired |err| difference (scratch - warm) {d.mean():+.2f} % (permutation p = {paired_p(d):.3f}); "
              f"ensemble means differ by {np.mean(np.abs(dm)):.2f} % on average; corr of the two ensembles' errors {np.corrcoef(res['warm']['mu'] - tr, res['scratch']['mu'] - tr)[0, 1]:+.2f}")


if __name__ == "__main__":
    main()
