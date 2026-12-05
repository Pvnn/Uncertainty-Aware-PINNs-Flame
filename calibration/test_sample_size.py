"""Run from the repo root:  python -W error -m unittest calibration.test_sample_size -v"""
import unittest

import numpy as np

from calibration import sample_size as S


def gaussian_pool(n, seed):
    return np.abs(np.random.default_rng(seed).standard_normal(n))


class TestDrawStudy(unittest.TestCase):
    def test_no_finite_band_below_the_minimum(self):
        pool = gaussian_pool(40, 0)
        for n, alpha in ((5, 0.10), (10, 0.05), (18, 0.05)):
            r = S.draw_study(pool, 1.0, n, alpha, 50, np.random.default_rng(1))
            self.assertEqual(r["finite"], 0.0)
            self.assertEqual(r["m"], 0)
        r = S.draw_study(pool, 1.0, 19, 0.05, 50, np.random.default_rng(1))
        self.assertEqual(r["finite"], 1.0)

    def test_mean_coverage_follows_k_over_n_plus_one(self):
        """n = 20, alpha = 0.05: rank 20 of 20, expected coverage 20/21 on a large fresh test set."""
        rng = np.random.default_rng(2)
        pool = gaussian_pool(20000, 3)                      # large pool: draws behave like draws from the population
        test = gaussian_pool(20000, 4)
        r = S.draw_study(pool, 1.0, 20, 0.05, 1000, rng, test_res=test)
        self.assertAlmostEqual(r["cov_mean"], 20 / 21, delta=0.01)

    def test_spread_of_coverage_shrinks_with_n(self):
        pool, test = gaussian_pool(5000, 5), gaussian_pool(20000, 6)
        sd = {n: S.draw_study(pool, 1.0, n, 0.10, 600, np.random.default_rng(7), test_res=test)["cov_std"]
              for n in (10, 30, 100)}
        self.assertGreater(sd[10], sd[30])
        self.assertGreater(sd[30], sd[100])

    def test_full_pool_is_a_single_draw(self):
        pool = gaussian_pool(40, 8)
        r = S.draw_study(pool, 1.0, 40, 0.10, 500, np.random.default_rng(9), test_res=gaussian_pool(20, 10))
        self.assertEqual(r["m"], 20)
        self.assertTrue(np.isnan(r["cov_std"]))

    def test_width_is_twice_the_quantile_over_truth(self):
        pool = np.arange(1.0, 41.0)
        r = S.draw_study(pool, 2.0, 40, 0.10, 1, np.random.default_rng(0), test_res=np.array([1.0]))
        self.assertAlmostEqual(r["width"], 2 * 37.0 / 2.0)       # rank ceil(41 * 0.9) = 37 of 40


if __name__ == "__main__":
    unittest.main()