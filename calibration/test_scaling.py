import unittest

import numpy as np

from calibration import scaling as sc
from calibration.records import ConfigRecords

OFF = np.linspace(-1, 1, 8)


def make_cfg(name, sigma, nobs, err, spread, n_cases=None):
    """truth 100, relative member spread exactly `spread`, relative errors err / 100."""
    err = np.asarray(err, dtype=float)
    members = {"Ea": 100.0 + err[:, None] + (spread * 100.0 / OFF.std(ddof=1)) * OFF[None, :]}
    return ConfigRecords(name, "case1", "gaussian", sigma, nobs, np.arange(1, len(err) + 1), members, {"Ea": 100.0})


class TestScaling(unittest.TestCase):
    def test_fit_recovers_exact_power_law(self):
        s = np.array([0.01, 0.02, 0.05, 0.10, 0.01, 0.10, 0.05])
        n = np.array([15, 25, 25, 50, 50, 15, 50])
        f = sc.fit_loglinear(s, n, 3.0 * s ** 1.0 * n ** -0.5)
        self.assertAlmostEqual(f["b"], 1.0, places=9)
        self.assertAlmostEqual(f["c"], -0.5, places=9)
        self.assertAlmostEqual(f["a"], np.log(3.0), places=9)
        self.assertAlmostEqual(f["r2"], 1.0, places=9)

    def test_ci_contains_truth_with_noise(self):
        s = np.array([0.01, 0.02, 0.05, 0.10, 0.01, 0.10, 0.05, 0.02])
        n = np.array([15, 25, 25, 50, 50, 15, 50, 50])
        wiggle = np.exp(0.03 * np.array([1, -1, 1, -1, -1, 1, 1, -1]))
        f = sc.fit_loglinear(s, n, 3.0 * s * n ** -0.5 * wiggle)
        self.assertLess(f["b_ci"][0], 1.0)
        self.assertGreater(f["b_ci"][1], 1.0)
        self.assertLess(f["c_ci"][0], -0.5)
        self.assertGreater(f["c_ci"][1], -0.5)

    def test_too_few_points(self):
        with self.assertRaises(ValueError):
            sc.fit_loglinear([0.01, 0.02, 0.05], [15, 25, 50], [1.0, 2.0, 3.0])

    def test_summarize_known_answer(self):
        c = make_cfg("A", 0.05, 25, np.arange(1, 41), 0.02)
        r = sc.summarize(c, "Ea")
        self.assertAlmostEqual(r["spread"], 0.02, places=9)
        self.assertAlmostEqual(r["rmse"], float(np.sqrt(np.mean((np.arange(1, 41) / 100.0) ** 2))), places=9)
        self.assertAlmostEqual(r["width95"], 0.39, places=9)       # rank ceil(41 * 0.95) = 39

    def test_control_compares_with_one_percent_config(self):
        g1 = make_cfg("G1-25", 0.01, 25, np.arange(1, 41), 0.02)
        g5 = make_cfg("G5-25", 0.05, 25, np.arange(1, 41), 0.10)
        s0 = make_cfg("S0-25", 0.0, 25, [1.0], 0.002)
        rows = sc.control_rows([g1, g5], [s0])
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["ref_spread"], 0.02, places=9)
        self.assertAlmostEqual(rows[0]["ratio"], 0.1, places=9)

    def test_grid_rows_skips_laplace_and_clean(self):
        g = make_cfg("G", 0.05, 25, np.arange(1, 41), 0.02)
        lap = make_cfg("L", 0.05, 25, np.arange(1, 41), 0.02)
        lap.noise_type = "laplace"
        s0 = make_cfg("S0", 0.0, 25, [1.0], 0.002)
        self.assertEqual([r["cfg"] for r in sc.grid_rows([g, lap, s0])], ["G"])


if __name__ == "__main__":
    unittest.main()