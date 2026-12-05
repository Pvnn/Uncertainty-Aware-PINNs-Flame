"""Run from the repo root:  python -m unittest calibration.test_param_calibration -v"""
import math
import unittest

import numpy as np

from calibration import param_calibration as P


class TestClopperPearson(unittest.TestCase):
    def test_known_values(self):
        lo, hi = P.clopper_pearson(38, 40)
        self.assertAlmostEqual(lo, 0.831, places=3)
        self.assertAlmostEqual(hi, 0.994, places=3)

    def test_edges(self):
        self.assertEqual(P.clopper_pearson(0, 40)[0], 0.0)
        self.assertEqual(P.clopper_pearson(40, 40)[1], 1.0)


class TestCoverage(unittest.TestCase):
    def test_loo_coverage_is_an_identity(self):
        """LOO coverage = ceil(n(1-alpha))/n for any data, so it cannot test calibration."""
        for seed, draw in enumerate((lambda r: r.standard_normal(40), lambda r: r.standard_t(2, 40),
                                     lambda r: r.uniform(-1, 1, 40))):
            est = draw(np.random.default_rng(seed))
            lo, hi, _ = P.loo_absolute(est, 0.0, 0.05)
            self.assertAlmostEqual(np.mean((0.0 >= lo) & (0.0 <= hi)), math.ceil(40 * 0.95) / 40)

    def test_oddeven_average_coverage_matches_theory(self):
        """Gaussian errors, 40 cases: odd/even coverage averages about 20/21 over many simulations."""
        rng = np.random.default_rng(0)
        seeds = np.arange(1, 41)
        covs = []
        for _ in range(400):
            est = rng.standard_normal(40)
            lo, hi = P.oddeven_absolute(est, 0.0, seeds, 0.05)
            covs.append(np.mean((0.0 >= lo) & (0.0 <= hi)))
        self.assertGreater(np.mean(covs), 0.93)
        self.assertLess(np.mean(covs), 0.97)

    def test_conformal_repairs_an_overconfident_ensemble(self):
        rng = np.random.default_rng(1)
        seeds = np.arange(1, 41)
        raw, conf = [], []
        for _ in range(200):
            est = 10.0 + rng.standard_normal(40)
            r = P.evaluate(est, np.full(40, 0.5), 10.0, seeds, alpha=0.05)    # sd half of the true error
            raw.append(r["picp_raw"])
            conf.append(r["picp"])
        self.assertLess(np.mean(raw), 0.8)
        self.assertGreater(np.mean(conf), 0.92)

    def test_infinite_band_with_few_cases(self):
        lo, hi, q = P.loo_absolute(np.random.default_rng(2).standard_normal(12), 0.0, 0.05)
        self.assertTrue(np.all(np.isinf(q)))


if __name__ == "__main__":
    unittest.main()