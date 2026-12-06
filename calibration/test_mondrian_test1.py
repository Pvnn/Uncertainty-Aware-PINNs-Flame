import unittest

import numpy as np

from calibration import mondrian_test1 as mt
from calibration.records import ConfigRecords


def make_cfg(name, err, case="case1", noise_type="gaussian", noise=0.05):
    err = np.asarray(err, dtype=float)
    members = {"Ea": np.repeat(100.0 + err[:, None], 8, axis=1)}
    return ConfigRecords(name, case, noise_type, noise, 25, np.arange(1, len(err) + 1), members, {"Ea": 100.0})


class TestMondrian(unittest.TestCase):
    def test_pools(self):
        e = np.arange(1, 41)
        cfgs = [make_cfg("A", e), make_cfg("B", e), make_cfg("C", e, noise=0.10),
                make_cfg("D", e, noise_type="laplace"), make_cfg("E", e, case="case3")]
        p = mt.pools(cfgs)
        self.assertEqual(p["A"], ["B"])
        self.assertEqual(p["B"], ["A"])
        self.assertEqual(p["C"], [])
        self.assertEqual(p["E"], [])
        self.assertNotIn("D", p)

    def test_bands_known_answer(self):
        q_own, q_m = mt.bands(np.arange(1, 11), np.arange(1, 41), 0.90)
        self.assertEqual(q_own, 10.0)      # rank ceil(11 * 0.9) = 10
        self.assertEqual(q_m, 36.0)        # 50 scores, rank ceil(51 * 0.9) = 46 -> 36

    def test_wide_pool_overcovers_and_widens(self):
        tgt = make_cfg("T", np.arange(1, 41))
        oth = make_cfg("O", 100.0 * np.arange(1, 41))
        c = mt.run_cell(tgt, [oth], "Ea", repeats=30)
        self.assertEqual(c["cov_m"], 1.0)
        self.assertGreater(c["ratio"], 1.0)

    def test_narrow_pool_undercovers(self):
        tgt = make_cfg("T", np.arange(1, 41))
        oth = make_cfg("O", 0.01 * np.arange(1, 41))
        c = mt.run_cell(tgt, [oth], "Ea", repeats=50)
        self.assertGreater(c["cov_own"], 0.8)
        self.assertLess(c["cov_m"], 0.8)

    def test_verdict_rule(self):
        ok = [{"cov_m": 0.92, "cov_own": 0.91, "ratio": 0.8, "n_test": 30}]
        wide = [{"cov_m": 0.92, "cov_own": 0.91, "ratio": 1.1, "n_test": 30}]
        low = [{"cov_m": 0.85, "cov_own": 0.91, "ratio": 0.8, "n_test": 30}]
        self.assertTrue(mt.verdict(ok)["passed"])
        self.assertFalse(mt.verdict(wide)["passed"])
        self.assertFalse(mt.verdict(low)["passed"])
        self.assertIsNone(mt.verdict([])["passed"])


if __name__ == "__main__":
    unittest.main()