"""
Follow-up to calibration/model_error.py, added AFTER its result was seen (not part of the fixed plan).

Question: does least squares recover its coverage too when it is recalibrated on the model-error cases, and how wide is it then?
Same split as the "recalibrated" ensemble interval: odd data seeds calibrate the even ones and the reverse, both orders pooled.

    python -m calibration.model_error_lsq_recalibrated
"""
import csv
from multiprocessing import Pool

import numpy as np

from calibration import conformal as C
from calibration.model_error import PARAMS, SEEDS
from calibration.param_calibration import clopper_pearson
from reference import case1_lsq


def main():
    keys = [(nu, s) for nu in SEEDS for s in SEEDS[nu]]
    files = [f"data/draws_model_error/case1_gaussian_n05_obs25_nu{nu}_s{s:04d}.npz" for nu, s in keys]
    with Pool(8) as pool:
        rows = [r for rr in pool.map(case1_lsq.fit_one, files, chunksize=1) for r in rr]
    with open("data/records/case1_model_error_lsq.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["reaction_order"] + list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(dict(r, reaction_order=keys[i // 3][0]) for i, r in enumerate(rows))
    odd = np.array([s % 2 for _, s in keys])
    hits = []
    for p in PARAMS:
        r = [x for x in rows if x["param"] == p]
        e = np.array([abs(x["estimate"] - x["true"]) for x in r])
        t = np.array([abs(x["true"]) for x in r])
        q = np.array([C.conformal_quantile(e[odd != o], 0.10) for o in odd])
        hits += list(e <= q)
        print(f"{p:4s} {int(np.sum(e <= q))}/{len(e)}  half-width {100 * np.mean(q / t):.2f} %")
    lo, hi = clopper_pearson(int(np.sum(hits)), len(hits))
    print(f"pooled {int(np.sum(hits))}/{len(hits)} = {np.mean(hits):.3f} ({lo:.3f}-{hi:.3f})")


if __name__ == "__main__":
    main()
