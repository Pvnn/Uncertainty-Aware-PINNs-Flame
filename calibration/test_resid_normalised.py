"""Run from the repo root:  python -W error -m unittest calibration.test_resid_normalised -v"""
import csv
import os
import tempfile
import unittest

import numpy as np

from calibration import records as R
from calibration import resid_normalised as RN
from calibration import test_records as TR
from calibration import variants as V


def write_objectives(path, config_id, n_cases, k, fresh=False, skip=None, bad=None):
    """Fake member_objectives.csv: train objective 0.001 * (1 + seed) * (1 + 0.1 * member)."""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["study", "config_id", "data_seed", "member", "train_objective", "fresh_objective",
                    "fresh_over_train", "guard_stopped_at"])
        for s in range(1, n_cases + 1):
            for m in range(k):
                if skip == (s, m):
                    continue
                t = 0.001 * (1 + s) * (1 + 0.1 * m)
                if bad == (s, m):
                    t = 0.0
                w.writerow(["fake", config_id, s, m, t, 2 * t if fresh else "", 2.0 if fresh else "", ""])


class TestReadAndScales(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.rec = os.path.join(self.tmp.name, "C1-G5-25.csv")
        self.obj = os.path.join(self.tmp.name, "member_objectives.csv")
        TR.write_fake(self.rec, n_cases=5, k=4)
        self.cfg = R.read_config(self.rec)

    def tearDown(self):
        self.tmp.cleanup()

    def test_alignment_with_the_grid(self):
        write_objectives(self.obj, "C1-G5-25", 5, 4)
        o = RN.read_objectives(self.obj, self.cfg)["train_objective"]
        self.assertEqual(o.shape, (5, 4))
        self.assertAlmostEqual(o[2, 3], 0.001 * 4 * 1.3)           # data_seed 3 is row 2 (factor 1 + 3), member 3 is column 3

    def test_other_configurations_are_ignored(self):
        write_objectives(self.obj, "C1-G9-99", 5, 4)
        o = RN.read_objectives(self.obj, self.cfg)["train_objective"]
        self.assertTrue(np.isnan(o).all())

    def test_scale_is_sqrt_of_the_mean_train_objective(self):
        write_objectives(self.obj, "C1-G5-25", 5, 4)
        o = RN.read_objectives(self.obj, self.cfg)["train_objective"]
        sc = RN.scales(RN.read_objectives(self.obj, self.cfg))
        np.testing.assert_allclose(sc["resid_train"], np.sqrt(o.mean(axis=1)))
        self.assertEqual(sc["resid_train"].shape, (5,))

    def test_fresh_ratio_is_used_only_when_present(self):
        write_objectives(self.obj, "C1-G5-25", 5, 4, fresh=False)
        self.assertEqual(list(RN.scales(RN.read_objectives(self.obj, self.cfg))), ["resid_train"])
        write_objectives(self.obj, "C1-G5-25", 5, 4, fresh=True)
        sc = RN.scales(RN.read_objectives(self.obj, self.cfg))
        self.assertEqual(sorted(sc), ["resid_ratio", "resid_train"])
        np.testing.assert_allclose(sc["resid_ratio"], 2.0)

    def test_missing_member_drops_the_score(self):
        write_objectives(self.obj, "C1-G5-25", 5, 4, skip=(2, 1))
        self.assertEqual(RN.scales(RN.read_objectives(self.obj, self.cfg)), {})

    def test_non_positive_objective_drops_the_score(self):
        write_objectives(self.obj, "C1-G5-25", 5, 4, bad=(3, 0))
        self.assertEqual(RN.scales(RN.read_objectives(self.obj, self.cfg)), {})


def odd_even(est, scale, alpha=0.05):
    """Coverage and mean width of the absolute and the normalised band (truth = 10, odd/even folds)."""
    seeds = np.arange(1, est.size + 1)
    mem = est[:, None]
    out = {}
    for name, fn in (("absolute", V.absolute), ("normalised", V.normalised)):
        ins, wid = [], []
        for cal, te in V._folds(seeds):
            lo, hi = fn(est, scale, mem, 10.0, cal, te, alpha)
            ins.append((10.0 >= lo) & (10.0 <= hi))
            wid.append(hi - lo)
        out[name] = (float(np.concatenate(ins).mean()), float(np.concatenate(wid).mean()))
    return out


class TestScoreQuality(unittest.TestCase):
    def test_informative_scale_is_narrower_at_nominal_coverage(self):
        cov, wn, wa = [], [], []
        for seed in range(10):
            rng = np.random.default_rng(seed)
            sigma = rng.uniform(0.2, 1.0, 400)                    # true error scale differs between cases
            r = odd_even(10.0 + sigma * rng.standard_normal(400), scale=sigma)
            cov.append(r["normalised"][0])
            wn.append(r["normalised"][1])
            wa.append(r["absolute"][1])
        self.assertGreater(np.mean(cov), 0.93)
        self.assertLess(np.mean(cov), 0.97)
        self.assertLess(np.mean(wn), 0.95 * np.mean(wa))

    def test_uninformative_scale_is_wider(self):
        wn, wa, cov = [], [], []
        for seed in range(10):
            rng = np.random.default_rng(100 + seed)
            est = 10.0 + 0.5 * rng.standard_normal(400)         # constant error scale
            r = odd_even(est, scale=rng.uniform(0.2, 1.0, 400))  # a score unrelated to the error
            wn.append(r["normalised"][1])
            wa.append(r["absolute"][1])
            cov.append(r["normalised"][0])
        self.assertGreater(np.mean(wn), 1.05 * np.mean(wa))
        self.assertGreater(np.mean(cov), 0.93)                  # still valid, only less efficient


if __name__ == "__main__":
    unittest.main()