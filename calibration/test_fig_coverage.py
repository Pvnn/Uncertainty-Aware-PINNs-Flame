"""Run from the repo root:  python -W error -m unittest calibration.test_fig_coverage -v"""
import os
import tempfile
import unittest

import numpy as np

from calibration import fig_coverage as F
from calibration import test_records as TR


class TestCoverageCounts(unittest.TestCase):
    def test_calibrated_gaussian_ensemble_follows_the_diagonal(self):
        rng = np.random.default_rng(0)
        n = 4000
        sd = rng.uniform(0.2, 1.0, n)
        est = 10.0 + sd * rng.standard_normal(n)              # the spread is the true error scale
        raw, conf, m = F.coverage_counts(est, sd, 10.0, np.arange(1, n + 1))
        self.assertEqual(m, n)
        np.testing.assert_allclose(raw / m, F.LEVELS, atol=0.03)
        np.testing.assert_allclose(conf / m, F.LEVELS, atol=0.03)

    def test_overconfident_spread_undercovers_but_conformal_does_not(self):
        rng = np.random.default_rng(1)
        n = 4000
        est = 10.0 + rng.standard_normal(n)
        raw, conf, m = F.coverage_counts(est, np.full(n, 0.5), 10.0, np.arange(1, n + 1))
        self.assertLess(raw[-1] / m, 0.8)                     # nominal 0.95
        self.assertGreater(conf[-1] / m, 0.93)

    def test_small_n_rounds_the_level_up(self):
        """20 calibration cases: the 0.10 level uses rank ceil(21 * 0.1) = 3, so coverage is about 3/21, not 0.10."""
        rng = np.random.default_rng(2)
        covs = []
        for _ in range(300):
            est = 10.0 + rng.standard_normal(40)
            _, conf, m = F.coverage_counts(est, np.ones(40), 10.0, np.arange(1, 41))
            covs.append(conf[0] / m)
        self.assertAlmostEqual(float(np.mean(covs)), 3 / 21, delta=0.02)


class TestMain(unittest.TestCase):
    def test_writes_png_and_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = os.path.join(tmp, "case1_grid")
            os.makedirs(folder)
            TR.write_fake(os.path.join(folder, "C1-G5-25.csv"), n_cases=40, k=4)
            out = os.path.join(tmp, "figs")
            F.main([folder], out)
            for ext in ("png", "pdf"):
                path = os.path.join(out, f"coverage_vs_nominal.{ext}")
                self.assertTrue(os.path.exists(path) and os.path.getsize(path) > 1000)


if __name__ == "__main__":
    unittest.main()