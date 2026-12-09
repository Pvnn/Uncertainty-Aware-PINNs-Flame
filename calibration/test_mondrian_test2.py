import unittest

import numpy as np

from calibration import mondrian_test2 as m2
from calibration.records import ConfigRecords

U = (np.arange(1, 41) - 0.25) / 40.0


def make_cfg(name, sigma, nobs, err, case="case1", noise_type="gaussian"):
    err = np.asarray(err, dtype=float)
    members = {"Ea": np.repeat(100.0 + err[:, None], 8, axis=1)}
    return ConfigRecords(name, case, noise_type, sigma, nobs, np.arange(1, len(err) + 1), members, {"Ea": 100.0})


def proportional(name, sigma, nobs, factor=1.0):
    """Relative errors equal factor * sigma * N^-1/2 * U, so the scaled score is factor * U."""
    return make_cfg(name, sigma, nobs, 100.0 * factor * sigma * nobs ** -0.5 * U)


def cell(i, cov_m, ratio):
    return {"cfg": f"c{i}", "cov_m": cov_m, "cov_own": 0.91, "ratio": ratio, "n_test": 30}


class TestMondrian2(unittest.TestCase):
    def test_scale_and_eligibility(self):
        a = make_cfg("A", 0.05, 25, U)
        self.assertAlmostEqual(m2.scale(a), 0.01, places=12)
        self.assertAlmostEqual(m2.scale(a, -1.0), 0.002, places=12)
        cfgs = [a, make_cfg("L", 0.05, 25, U, noise_type="laplace"), make_cfg("C3", 0.05, 25, U, case="case3"),
                make_cfg("S0", 0.0, 25, U)]
        self.assertEqual([c.config_id for c in m2.eligible(cfgs)], ["A"])

    def test_mondrian_quantile_known_answer(self):
        # 10 own scores 1..10 + 40 pool scores 1..40: 50 scores, rank ceil(51 * 0.9) = 46 -> 36
        self.assertEqual(m2.mondrian_quantile(np.arange(1, 11), np.arange(1, 41), 0.90), 36.0)

    def test_exact_scaling_gives_about_nominal(self):
        tgt = proportional("T", 0.05, 25)
        others = [proportional("A", 0.10, 25), proportional("B", 0.02, 50), proportional("C", 0.05, 50)]
        c = m2.run_cell(tgt, others, "Ea", repeats=200)
        self.assertGreater(c["cov_m"], 0.85)
        self.assertLess(c["cov_m"], 0.96)
        self.assertGreater(c["ratio"], 0.8)
        self.assertLess(c["ratio"], 1.2)

    def test_pool_that_ignores_the_scale_undercovers(self):
        tgt = proportional("T", 0.05, 25)
        others = [proportional("A", 0.10, 25, 0.1), proportional("B", 0.02, 50, 0.1), proportional("C", 0.05, 50, 0.1)]
        c = m2.run_cell(tgt, others, "Ea", repeats=100)
        self.assertGreater(c["cov_own"], 0.8)
        self.assertLess(c["cov_m"], 0.3)

    def test_verdict_rule(self):
        good = [cell(i, 0.90, 0.9) for i in range(12)]
        v = m2.verdict(good)
        self.assertTrue(v["passed"])
        self.assertEqual(v["n_eff"], 360)
        self.assertFalse(m2.verdict([cell(i, 0.80, 0.9) for i in range(12)])["passed"])   # coverage too low
        self.assertFalse(m2.verdict([cell(i, 1.00, 0.9) for i in range(12)])["passed"])   # CP excludes 0.90 from above
        self.assertFalse(m2.verdict([cell(i, 0.90, 1.1) for i in range(12)])["passed"])   # wider than own-only
        self.assertIsNone(m2.verdict([])["passed"])


if __name__ == "__main__":
    unittest.main()