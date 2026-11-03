"""Run from the repo root:  python -m unittest calibration.test_metrics -v"""
import unittest
import numpy as np
from scipy.stats import norm

from calibration import metrics as M

N = 20000
TOL = 0.01          # about 6 binomial standard errors at N = 20000


def make(sigma_pred_factor=1.0, seed=0):
    """Truth ~ N(mu, sigma); prediction mean = mu, std = factor * sigma."""
    rng = np.random.default_rng(seed)
    mu = rng.uniform(1.0, 5.0, N)
    sigma = rng.uniform(0.1, 0.5, N)
    y = mu + sigma * rng.standard_normal(N)
    return y, mu, sigma_pred_factor * sigma, sigma


class TestKnownCoverage(unittest.TestCase):
    def test_picp_recovers_nominal_levels(self):
        y, mu, sd, _ = make()
        for c in (0.50, 0.80, 0.90, 0.95, 0.99):
            lo, hi = M.gaussian_interval(mu, sd, c)
            self.assertAlmostEqual(M.picp(y, lo, hi), c, delta=TOL, msg=f"level {c}")

    def test_ece_near_zero_when_calibrated(self):
        y, mu, sd, _ = make()
        self.assertLess(M.ece(y, mu, sd), TOL)

    def test_overconfident_undercovers(self):
        y, mu, sd, _ = make(sigma_pred_factor=0.5)
        lo, hi = M.gaussian_interval(mu, sd, 0.95)
        expected = 2 * norm.cdf(1.96 * 0.5) - 1          # about 0.675
        self.assertAlmostEqual(M.picp(y, lo, hi), expected, delta=TOL)
        self.assertGreater(M.ece(y, mu, sd), 0.1)

    def test_underconfident_overcovers(self):
        y, mu, sd, _ = make(sigma_pred_factor=2.0)
        lo, hi = M.gaussian_interval(mu, sd, 0.95)
        self.assertGreater(M.picp(y, lo, hi), 0.99)

    def test_mpiw_matches_known_width(self):
        _, _, sd, sigma = make()
        lo, hi = M.gaussian_interval(np.zeros(N), sd, 0.95)
        self.assertAlmostEqual(M.mpiw(lo, hi), 2 * 1.959964 * sigma.mean(), places=3)

    def test_interval_from_samples_matches_gaussian(self):
        rng = np.random.default_rng(1)
        samples = rng.standard_normal((20000, 5))         # 5 cases, N(0,1)
        lo, hi = M.interval_from_samples(samples, 0.95)
        np.testing.assert_allclose(lo, -1.96, atol=0.08)
        np.testing.assert_allclose(hi, 1.96, atol=0.08)


class TestReport(unittest.TestCase):
    def test_three_parameters(self):
        y, mu, sd, _ = make(seed=3)
        truth = {"Ea": y, "Lambda": y * 2, "sL": y / 10}
        mean = {"Ea": mu, "Lambda": mu * 2, "sL": mu / 10}
        std = {"Ea": sd, "Lambda": sd * 2, "sL": sd / 10}
        rep = M.evaluate_parameters(truth, mean, std, 0.95)
        for k in truth:
            self.assertAlmostEqual(rep[k]["picp"], 0.95, delta=TOL)
            self.assertLess(rep[k]["ece"], TOL)
        self.assertIn("PICP", M.format_report(rep))


class TestValidation(unittest.TestCase):
    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            M.picp([1, 2], [0, 0], [1])                    # size mismatch
        with self.assertRaises(ValueError):
            M.picp([1], [2], [1])                          # lower > upper
        with self.assertRaises(ValueError):
            M.gaussian_interval([1], [-1], 0.95)           # negative std
        with self.assertRaises(ValueError):
            M.gaussian_interval([1], [1], 1.5)             # bad confidence
        with self.assertRaises(ValueError):
            M.interval_from_samples(np.ones((1, 3)), 0.95) # one member only

    def test_boundary_counts_as_inside(self):
        self.assertEqual(M.picp([1.0], [1.0], [2.0]), 1.0)


if __name__ == "__main__":
    unittest.main()