import unittest

import numpy as np

from calibration import shift_noise_type as sh
from calibration.records import ConfigRecords


def make_cfg(name, err, case="case1"):
    err = np.asarray(err, dtype=float)
    members = {"Ea": np.repeat(100.0 + err[:, None], 8, axis=1)}
    return ConfigRecords(name, case, "gaussian", 0.05, 25, np.arange(1, len(err) + 1), members, {"Ea": 100.0})


class TestShiftNoiseType(unittest.TestCase):
    def test_same_distribution_known_answer(self):
        # errors 1..40 on both sides: 95 % rank is 39, so the band covers 39 of 40 target cases.
        a, b = make_cfg("A", np.arange(1, 41)), make_cfg("B", np.arange(1, 41))
        c = sh.shift_cell(a, b, "Ea", 0.95)
        self.assertEqual((c["hits"], c["n"]), (39, 40))

    def test_level_90_rank(self):
        a, b = make_cfg("A", np.arange(1, 41)), make_cfg("B", np.arange(1, 41))
        c = sh.shift_cell(a, b, "Ea", 0.90)
        self.assertEqual(c["hits"], 37)          # rank ceil(41 * 0.9) = 37

    def test_too_narrow_source_undercovers(self):
        a, b = make_cfg("A", 0.5 * np.arange(1, 41)), make_cfg("B", np.arange(1, 41))
        c = sh.shift_cell(a, b, "Ea", 0.95)      # q = 19.5 -> covers target errors 1..19
        self.assertEqual(c["hits"], 19)
        self.assertAlmostEqual(c["narrower"], 0.5, places=9)

    def test_pooled_sums_cells(self):
        cfgs = {n: make_cfg(n, np.arange(1, 41)) for n in ("A1", "B1", "A2", "B2")}
        cells = sh.collect(cfgs, pairs=[("A1", "B1"), ("A2", "B2")], levels=(0.95,))
        p = sh.pooled(cells, 0.95)
        self.assertEqual((p["sets"], p["hits"], p["n"]), (2, 78, 80))

    def test_missing_configuration_is_reported(self):
        with self.assertRaises(KeyError):
            sh.collect({"A": make_cfg("A", np.arange(1, 41))}, pairs=[("A", "B")])


if __name__ == "__main__":
    unittest.main()