"""Run from the repo root:  python -m unittest calibration.test_conformal -v"""
import unittest
import numpy as np

from calibration import conformal as C


def heteroscedastic(n, seed):
    """y = f + sigma*eps with sigma varying 10x; the model predicts f exactly."""
    rng = np.random.default_rng(seed)
    f = rng.uniform(1.0, 5.0, n)
    sigma = rng.uniform(0.1, 1.0, n)
    y = f + sigma * rng.standard_normal(n)
    return y, f, sigma


class TestQuantile(unittest.TestCase):
    def test_min_points(self):
        self.assertEqual(C.min_calibration_points(0.05), 19)
        self.assertEqual(C.min_calibration_points(0.10), 9)

    def test_finite_only_with_enough_points(self):
        self.assertTrue(np.isinf(C.conformal_quantile(np.arange(18.0), 0.05)))
        self.assertTrue(np.isfinite(C.conformal_quantile(np.arange(19.0), 0.05)))

    def test_known_quantile(self):
        # n = 99, alpha = 0.1: k = ceil(100*0.9) = 90 -> the 90th smallest score = 90
        self.assertEqual(C.conformal_quantile(np.arange(1.0, 100.0), 0.1), 90.0)


class TestCoverage(unittest.TestCase):
    def test_average_coverage_at_least_nominal(self):
        """Guarantee is marginal: average held-out coverage over many calibration draws."""
        y, f, _ = heteroscedastic(6000, seed=0)
        covs = [C.evaluate_split(y, f, alpha=0.05, cal_fraction=0.05, seed=s)["coverage"]
                for s in range(300)]                  # n_cal = 300
        self.assertGreaterEqual(np.mean(covs), 0.95 - 0.005)
        self.assertLess(np.mean(covs), 0.97)

    def test_single_large_split_reaches_95(self):
        y, f, sig = heteroscedastic(40000, seed=1)
        r = C.evaluate_split(y, f, alpha=0.05, cal_fraction=0.5, seed=0)
        self.assertGreaterEqual(r["coverage"], 0.945)
        r = C.evaluate_split(y, f, sig, alpha=0.05, cal_fraction=0.5, seed=0, normalized=True)
        self.assertGreaterEqual(r["coverage"], 0.945)

    def test_normalized_is_more_uniform_across_difficulty(self):
        y, f, sig = heteroscedastic(40000, seed=2)
        ci, ti = C.split_indices(y.size, 0.5, seed=0)
        low, high = sig[ti] < 0.4, sig[ti] > 0.7
        gaps = {}
        for norm in (False, True):
            cp = C.SplitConformal(0.05, norm).fit(y[ci], f[ci], sig[ci] if norm else None)
            lo, hi = cp.predict_interval(f[ti], sig[ti] if norm else None)
            ins = (y[ti] >= lo) & (y[ti] <= hi)
            gaps[norm] = abs(ins[low].mean() - ins[high].mean())
        self.assertLess(gaps[True], gaps[False])
        self.assertLess(gaps[True], 0.02)

    def test_small_calibration_set_gives_infinite_band(self):
        y, f, _ = heteroscedastic(50, seed=3)
        cp = C.SplitConformal(0.05).fit(y[:10], f[:10])
        lo, hi = cp.predict_interval(f[10:])
        self.assertTrue(np.all(np.isinf(lo)) and np.all(np.isinf(hi)))


class TestValidation(unittest.TestCase):
    def test_errors(self):
        with self.assertRaises(ValueError):
            C.SplitConformal(0.05).fit([1, 2], [1])
        with self.assertRaises(ValueError):
            C.SplitConformal(0.05, normalized=True).fit([1.0], [1.0])
        with self.assertRaises(RuntimeError):
            C.SplitConformal().predict_interval([1.0])
        with self.assertRaises(ValueError):
            C.conformal_quantile([], 0.05)
        with self.assertRaises(ValueError):
            C.split_indices(10, 1.5)

    def test_split_is_reproducible_and_disjoint(self):
        a = C.split_indices(100, 0.4, seed=5)
        b = C.split_indices(100, 0.4, seed=5)
        np.testing.assert_array_equal(a[0], b[0])
        self.assertEqual(len(set(a[0]) & set(a[1])), 0)
        self.assertEqual(len(a[0]) + len(a[1]), 100)


if __name__ == "__main__":
    unittest.main()