"""Run from the repo root:  python -W error -m unittest calibration.test_variants -v"""
import unittest

import numpy as np

from calibration import variants as V


def make(n, offset=0.0, sd_scale=None, k=8, seed=0):
    """truth = 10; the case estimate has error offset + sigma_i * N(0,1); members spread around the estimate."""
    rng = np.random.default_rng(seed)
    sigma = rng.uniform(0.2, 1.0, n) if sd_scale is None else np.full(n, sd_scale)
    est = 10.0 + offset + sigma * rng.standard_normal(n)
    mem = est[:, None] + sigma[:, None] * rng.standard_normal((n, k))
    return est, mem.std(axis=1, ddof=1), mem, sigma


class TestVariants(unittest.TestCase):
    def test_bias_correction_narrows_a_constant_offset(self):
        wa, wb, cov = [], [], []
        for s in range(100):
            est, sd, mem, _ = make(40, offset=1.0, sd_scale=0.3, seed=s)
            r = V.run_param(est, sd, mem, 10.0, np.arange(1, 41), 0.05)
            wa.append(r["absolute"][2])
            wb.append(r["bias_corrected"][2])
            cov.append(r["bias_corrected"][0] / r["bias_corrected"][1])
        self.assertLess(np.mean(wb), 0.6 * np.mean(wa))
        self.assertGreater(np.mean(cov), 0.92)

    def test_normalised_equalises_coverage_across_difficulty(self):
        n = 800
        est, sd, mem, sigma = make(n, seed=3)
        sd = sigma                                   # an informative spread
        seeds = np.arange(1, n + 1)
        gaps = {}
        for name, fn in (("absolute", V.absolute), ("normalised", V.normalised)):
            ins, group = [], []
            for cal, te in V._folds(seeds):
                lo, hi = fn(est, sd, mem, 10.0, cal, te, 0.1)
                ins.append((10.0 >= lo) & (10.0 <= hi))
                group.append(sigma[te])
            ins, group = np.concatenate(ins), np.concatenate(group)
            gaps[name] = abs(ins[group < 0.45].mean() - ins[group > 0.75].mean())
        self.assertLess(gaps["normalised"], gaps["absolute"])
        self.assertLess(gaps["normalised"], 0.06)

    def test_cqr_average_coverage_is_nominal(self):
        cov = []
        for s in range(60):
            est, sd, mem, _ = make(200, seed=s)
            r = V.run_param(est, sd, mem, 10.0, np.arange(1, 201), 0.1, {"cqr": V.cqr})
            cov.append(r["cqr"][0] / r["cqr"][1])
        self.assertGreater(np.mean(cov), 0.88)
        self.assertLess(np.mean(cov), 0.94)

    def test_infinite_band_with_few_cases(self):
        est, sd, mem, _ = make(12, seed=4)
        cal = np.arange(12) % 2 == 0
        for fn in (V.absolute, V.normalised, V.bias_corrected):
            lo, hi = fn(est, sd, mem, 10.0, cal, ~cal, 0.05)
            self.assertTrue(np.all(np.isinf(lo)) and np.all(np.isinf(hi)))

    def test_normalised_rejects_zero_spread(self):
        est, sd, mem, _ = make(40, seed=5)
        sd[3] = 0.0
        with self.assertRaises(ValueError):
            V.normalised(est, sd, mem, 10.0, np.arange(40) % 2 == 0, np.arange(40) % 2 == 1, 0.05)


if __name__ == "__main__":
    unittest.main()