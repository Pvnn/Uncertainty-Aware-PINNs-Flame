import unittest

import numpy as np

from calibration import shift_noise_level as sl
from calibration.records import ConfigRecords

I = np.arange(1, 41)


def make_cfg(name, sigma, nobs, err, case="case1", noise_type="gaussian"):
    err = np.asarray(err, dtype=float)
    members = {"Ea": np.repeat(100.0 + err[:, None], 8, axis=1)}
    return ConfigRecords(name, case, noise_type, sigma, nobs, np.arange(1, len(err) + 1), members, {"Ea": 100.0})


def pair():
    # errors proportional to sigma / sqrt(N); target offset by 0.25 so that no case sits exactly on a band edge
    src = make_cfg("S", 0.05, 25, (0.05 / 5.0) * I)
    tgt = make_cfg("T", 0.10, 25, (0.10 / 5.0) * (I - 0.25))
    return src, tgt


def cell(level, direction, hits_s, n=40, w_s=1.0, kind="noise", case="case1"):
    return {"level": level, "direction": direction, "hits_s": hits_s, "hits_u": 0, "n": n,
            "w_s": w_s, "w_u": 1.0, "kind": kind, "case": case}


class TestShiftNoiseLevel(unittest.TestCase):
    def test_scale(self):
        self.assertAlmostEqual(sl.scale(pair()[0]), 0.01, places=12)

    def test_scaled_band_fixes_a_noise_level_shift(self):
        src, tgt = pair()
        c95 = sl.shift_cell(src, tgt, "Ea", 0.95)
        self.assertEqual((c95["hits_u"], c95["hits_s"], c95["n"]), (19, 39, 40))
        self.assertAlmostEqual(c95["w_s"], 39.0 / 38.75, places=6)
        c90 = sl.shift_cell(src, tgt, "Ea", 0.90)
        self.assertEqual((c90["hits_u"], c90["hits_s"]), (18, 37))

    def test_pairs_and_kinds(self):
        a, b, c = make_cfg("A", 0.05, 25, I), make_cfg("B", 0.10, 25, I), make_cfg("C", 0.05, 50, I)
        lap = make_cfg("L", 0.05, 25, I, noise_type="laplace")
        clean = make_cfg("S0", 0.0, 25, I)
        other = make_cfg("E", 0.05, 25, I, case="case3")
        cells = sl.collect([a, b, c, lap, clean, other], levels=(0.95,))
        self.assertEqual(len(cells), 6)
        self.assertEqual(sorted(x["kind"] for x in cells), ["both", "both", "nobs", "nobs", "noise", "noise"])
        d = {(x["src"], x["tgt"]): x["direction"] for x in cells}
        self.assertEqual(d[("A", "B")], "harder")
        self.assertEqual(d[("B", "A")], "easier")

    def test_verdict_pass(self):
        cells = [cell(0.90, d, 36) for d in ("harder", "easier")] + [cell(0.95, d, 38) for d in ("harder", "easier")]
        cells.append(cell(0.95, "harder", 10, case="case3"))        # Case 3 does not affect the verdict
        self.assertTrue(sl.verdict(cells)["passed"])

    def test_verdict_fails_on_coverage_or_width(self):
        base = [cell(0.90, d, 36) for d in ("harder", "easier")] + [cell(0.95, "easier", 38)]
        low = base + [cell(0.95, "harder", 34)]
        wide = [cell(0.90, d, 36, w_s=1.5) for d in ("harder", "easier")] + \
               [cell(0.95, d, 38) for d in ("harder", "easier")]
        self.assertFalse(sl.verdict(low)["passed"])
        self.assertFalse(sl.verdict(wide)["passed"])

    def test_verdict_not_applicable(self):
        self.assertIsNone(sl.verdict([])["passed"])


if __name__ == "__main__":
    unittest.main()