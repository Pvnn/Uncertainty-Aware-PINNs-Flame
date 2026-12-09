import unittest

import numpy as np

from calibration import partial_obs_widths as pw
from calibration.records import ConfigRecords


def make_cfg(name, seeds, rel, same_estimate=False):
    """Truth 100; case mean = 100 * (1 + rel); identical members."""
    seeds = np.asarray(seeds)
    rel = np.asarray(rel, dtype=float)
    est = np.full_like(rel, 100.0 * (1 + rel[0])) if same_estimate else 100.0 * (1.0 + rel)
    members = {"Ea": np.repeat(est[:, None], 8, axis=1)}
    return ConfigRecords(name, "case1", "gaussian", 0.05, 25, seeds, members, {"Ea": 100.0})


R = 0.001 * np.arange(1, 21)


class TestPartialObsWidths(unittest.TestCase):
    def test_odd_even_width_known_answer(self):
        s = pw.summarize(make_cfg("A", np.arange(1, 21), R), "Ea", np.arange(1, 21))
        # odd cases 1,3,...,19 (x0.001): 10 of 10 -> 0.019; even 2,...,20 -> 0.020; mean 0.0195
        self.assertAlmostEqual(s["w_oe"], 0.0195, places=12)
        self.assertAlmostEqual(s["w20"], 0.019, places=12)          # 19th smallest of 20

    def test_doubled_errors_give_ratio_two_and_a_tight_bootstrap_interval(self):
        ref, hid = make_cfg("R", np.arange(1, 21), R), make_cfg("H", np.arange(1, 21), 2 * R)
        row = pw.table(ref, hid)[0]
        self.assertAlmostEqual(row["ratio_oe"], 2.0, places=9)
        self.assertAlmostEqual(row["ratio20"], 2.0, places=9)
        self.assertAlmostEqual(row["ci"][0], 2.0, places=9)
        self.assertAlmostEqual(row["ci"][1], 2.0, places=9)

    def test_reference_is_restricted_to_the_same_seeds(self):
        rel40 = np.concatenate([R, 50.0 * np.ones(20)])             # seeds 21-40 are huge and must be ignored
        ref40, ref20 = make_cfg("R40", np.arange(1, 41), rel40), make_cfg("R20", np.arange(1, 21), R)
        seeds = np.arange(1, 21)
        a, b = pw.summarize(ref40, "Ea", seeds), pw.summarize(ref20, "Ea", seeds)
        self.assertAlmostEqual(a["w20"], b["w20"], places=12)
        self.assertAlmostEqual(a["w_oe"], b["w_oe"], places=12)

    def test_between_case_sd_detects_a_collapse(self):
        seeds = np.arange(1, 21)
        collapsed = pw.summarize(make_cfg("C", seeds, R, same_estimate=True), "Ea", seeds)
        spread_out = pw.summarize(make_cfg("S", seeds, R), "Ea", seeds)
        self.assertAlmostEqual(collapsed["between"], 0.0, places=12)
        self.assertGreater(spread_out["between"], 0.005)


if __name__ == "__main__":
    unittest.main()