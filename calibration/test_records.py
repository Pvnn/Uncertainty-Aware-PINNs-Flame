"""Run from the repo root:  python -m unittest calibration.test_records -v"""
import csv
import os
import tempfile
import unittest

import numpy as np

from calibration import records as R

COLS = ["study", "case", "config_id", "noise_type", "noise_level", "n_obs", "data_seed", "method", "member",
        "member_seed", "init_from", "sL_est", "lam_est", "Ea_est", "pCurv_est", "true_sL", "true_lam",
        "true_Ea", "true_pCurv", "wall_s", "steps", "run_dir", "git"]


def write_fake(path, case="case1", n_cases=5, k=4, seed=0, shuffle=False):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(1, n_cases + 1):
        for m in range(k):
            r = dict.fromkeys(COLS, "")
            r.update(study="fake", case=case, config_id="C1-G5-25", noise_type="gaussian", noise_level="0.05",
                     n_obs="25", data_seed=s, method="boot", member=m, Ea_est=100 + rng.normal(),
                     true_Ea=100.0)
            if case == "case1":
                r.update(sL_est=0.3 + 0.01 * rng.normal(), lam_est=0.026, true_sL=0.3, true_lam=0.026)
            else:
                r.update(pCurv_est=-1000 + rng.normal(), true_pCurv=-1000.0)
            rows.append(r)
    if shuffle:
        rng.shuffle(rows)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)


class TestRecords(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "C1-G5-25.csv")

    def tearDown(self):
        self.tmp.cleanup()

    def test_shapes_and_values(self):
        write_fake(self.path, n_cases=5, k=4)
        c = R.read_config(self.path)
        self.assertEqual((c.n_cases, c.k), (5, 4))
        self.assertEqual(c.params, ["sL", "lam", "Ea"])
        self.assertEqual(c.members["Ea"].shape, (5, 4))
        self.assertAlmostEqual(c.truth["Ea"], 100.0)
        np.testing.assert_allclose(c.mean("Ea"), c.members["Ea"].mean(axis=1))
        np.testing.assert_allclose(c.sd("Ea"), c.members["Ea"].std(axis=1, ddof=1))
        np.testing.assert_allclose(c.rel_err("Ea"), (c.mean("Ea") - 100.0) / 100.0)

    def test_row_order_does_not_matter(self):
        write_fake(self.path, shuffle=False)
        a = R.read_config(self.path).members["Ea"]
        write_fake(self.path, shuffle=True)
        b = R.read_config(self.path).members["Ea"]
        np.testing.assert_allclose(a, b)

    def test_case3_parameters(self):
        write_fake(self.path, case="case3")
        c = R.read_config(self.path)
        self.assertEqual(c.params, ["pCurv", "Ea"])
        self.assertAlmostEqual(c.truth["pCurv"], -1000.0)

    def test_problems_detects_wrong_size(self):
        write_fake(self.path, n_cases=5, k=4)
        c = R.read_config(self.path)
        self.assertEqual(R.problems(c, n_cases=5, k=4), [])
        self.assertEqual(len(R.problems(c, n_cases=40, k=8)), 2)

    def test_bad_files(self):
        with open(self.path, "w") as fh:
            fh.write("a,b\n1,2\n")
        with self.assertRaises(ValueError):
            R.read_config(self.path)
        write_fake(self.path)
        with open(self.path, newline="") as fh:
            rows = list(csv.DictReader(fh))
        rows[3]["true_Ea"] = "101.0"
        with open(self.path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLS)
            w.writeheader()
            w.writerows(rows)
        with self.assertRaises(ValueError):
            R.read_config(self.path)      # truth not constant


if __name__ == "__main__":
    unittest.main()