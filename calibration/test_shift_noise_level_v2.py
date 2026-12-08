import unittest

from calibration import shift_noise_level as sl


def cell(level, direction, tgt, hits, w_s=1.0, n=40):
    return {"level": level, "direction": direction, "tgt": tgt, "hits_s": hits, "hits_u": 0, "n": n,
            "w_s": w_s, "w_u": 1.0, "kind": "noise", "case": "case1"}


def build(hits, n_targets, w_s=1.0):
    """hits[(level, direction)] per cell; one cell per distinct target."""
    return [cell(lv, d, f"{d}{i}", hits[(lv, d)], w_s)
            for lv in (0.90, 0.95) for d in ("harder", "easier") for i in range(n_targets)]


OK = {(0.90, "harder"): 36, (0.90, "easier"): 36, (0.95, "harder"): 38, (0.95, "easier"): 38}


class TestRuleV2(unittest.TestCase):
    def test_calibrated_passes(self):
        v = sl.verdict_v2(build(OK, 7))
        self.assertTrue(v["passed"])
        self.assertEqual([r[3] for r in v["rows"] if r[1] != "width"], [280] * 4)

    def test_point_coverage_floor(self):
        # 33/40 = 0.825: CP interval [0.672, 0.927] contains 0.90, but 0.825 < 0.90 - 0.05
        hits = dict(OK)
        hits[(0.90, "easier")] = 33
        self.assertFalse(sl.verdict_v2(build(hits, 1))["passed"])

    def test_overcoverage_fails_through_the_interval(self):
        # 280/280: lower CP limit about 0.987 > 0.90
        hits = dict(OK)
        hits[(0.90, "harder")] = 40
        self.assertFalse(sl.verdict_v2(build(hits, 7))["passed"])

    def test_n_eff_counts_distinct_targets_not_parameters(self):
        cells = [cell(lv, d, "t", 36 if lv == 0.90 else 38) for lv in (0.90, 0.95)
                 for d in ("harder", "easier") for _ in range(3)]
        rows = sl.verdict_v2(cells)["rows"]
        self.assertEqual([r[3] for r in rows if r[1] != "width"], [40] * 4)

    def test_wide_band_fails_and_missing_is_not_applicable(self):
        self.assertFalse(sl.verdict_v2(build(OK, 7, w_s=1.5))["passed"])
        self.assertIsNone(sl.verdict_v2([])["passed"])


if __name__ == "__main__":
    unittest.main()