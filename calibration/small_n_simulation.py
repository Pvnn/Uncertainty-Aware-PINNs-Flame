"""
How reliable is split-conformal coverage when the calibration set is small?
Run from the repo root:  python calibration/small_n_simulation.py
Residuals ~ N(0,1), prediction = 0, target coverage 95 %, 2000 random calibration sets per size.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from calibration import conformal as C

SEED, REPEATS, POOL, N_TEST = 0, 2000, 60000, 2000

rng = np.random.default_rng(SEED)
y = rng.standard_normal(POOL)
f = np.zeros(POOL)
print(f"{'n_cal':>6}{'mean coverage':>15}{'std of coverage':>17}")
for n in (19, 25, 40, 100):
    covs = []
    for _ in range(REPEATS):
        idx = rng.choice(POOL, n + N_TEST, replace=False)
        cp = C.SplitConformal(0.05).fit(y[idx[:n]], f[idx[:n]])
        covs.append(cp.coverage(y[idx[n:]], f[idx[n:]]))
    print(f"{n:>6}{np.mean(covs):>15.4f}{np.std(covs):>17.4f}")