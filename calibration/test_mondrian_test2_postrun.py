import unittest

import numpy as np

from calibration import mondrian_test2 as m2
from calibration.conformal import conformal_quantile
from calibration.records import ConfigRecords

I = (np.arange(1, 41)) / 40.0


def make_cfg(name, sigma, nobs, rel):
    """Relative errors equal rel (truth 100, members identical)."""
    rel = np.asarray(rel, dtype=float)
    members = {"Ea": np.repeat(100.0 + 100.0 * rel[:, None], 8, axis=1)}
    return ConfigRecords(name, "case1", "gaussian", sigma, nobs, np.arange(1, len(rel) + 1), members, {"Ea": 100.0})


def fixture():
    tgt = make_cfg("T", 0.05, 25, 0.01 * I)
    others = [make_cfg("A", 0.10, 25, 0.02 * I[::-1]), make_cfg("B", 0.02, 50, 0.004 * (I ** 2))]
    return tgt, others


def expected_ratio(tgt, others, cal, pool_all):
    t = np.abs(tgt.rel_err("Ea"))
    s_t = m2.scale(tgt)
    scaled = [np.abs(o.rel_err("Ea")) / m2.scale(o) for o in others]
    pool = np.concatenate(scaled) if pool_all else np.concatenate([v[cal] for v in scaled])
    half = conformal_quantile(np.concatenate([t[cal] / s_t, pool]), 0.10) * s_t
    return half / conformal_quantile(t[cal], 0.10)


class TestPostRunChecks(unittest.TestCase):
    def test_at_seeds(self):
        cfg = make_cfg("X", 0.05, 25, I)
        self.assertEqual(list(m2.at_seeds(cfg, np.arange(40), [3, 1])), [2, 0])
        with self.assertRaises(ValueError):
            m2.at_seeds(cfg, np.arange(40), [99])

    def test_same_cases_pool_uses_the_calibration_indices(self):
        tgt, others = fixture()
        cal = np.random.default_rng(0).permutation(40)[:10]
        c = m2.run_cell(tgt, others, "Ea", repeats=1, same_cases=True)
        want = expected_ratio(tgt, others, cal, pool_all=False)
        self.assertAlmostEqual(c["ratio"], want, places=12)
        self.assertAlmostEqual(c["ratio_of_means"], want, places=12)

    def test_default_pool_is_unchanged(self):
        tgt, others = fixture()
        cal = np.random.default_rng(0).permutation(40)[:10]
        c = m2.run_cell(tgt, others, "Ea", repeats=1)
        self.assertAlmostEqual(c["ratio"], expected_ratio(tgt, others, cal, pool_all=True), places=12)


if __name__ == "__main__":
    unittest.main()