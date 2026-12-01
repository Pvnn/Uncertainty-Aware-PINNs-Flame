"""Ensemble runner and extra noise draws (CPU, tiny runs)."""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import csv
import json
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from solvers import draws, ensemble  # noqa: E402
from solvers.fast_pinn import FastPinnConfig, run  # noqa: E402

ROOT = ensemble.ROOT


def _load(path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}
OFFICIAL = os.path.join(ROOT, "data", "noisy", "case1", "case1_gaussian_n05_obs25.npz")


class Draws(unittest.TestCase):
    def test_draw_shares_layout_with_the_official_file_but_not_the_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = draws.make_case_file("case1", "gaussian", 0.05, 25, 1, tmp)
            self.assertEqual(p, draws.make_case_file("case1", "gaussian", 0.05, 25, 1, tmp))  # reused, not rewritten
            a, b = _load(OFFICIAL), _load(p)
            np.testing.assert_array_equal(a["x"], b["x"])
            np.testing.assert_array_equal(a["T_clean"], b["T_clean"])
            self.assertFalse(np.allclose(a["T"], b["T"]))
            meta = json.loads(str(b["meta"]))
            self.assertEqual(meta["data_seed"], 1)
            self.assertGreater(meta["noise_seed"], 1_000_000)
            p2 = draws.make_case_file("case1", "gaussian", 0.05, 25, 2, tmp)
            self.assertFalse(np.allclose(_load(p2)["T"], b["T"]))
            with self.assertRaises(ValueError):
                draws.make_case_file("case1", "gaussian", 0.05, 25, 0, tmp)


class MemberData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.f = draws.make_case_file("case1", "gaussian", 0.05, 25, 1, cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _m(self, method, seed):
        out = ensemble.member_dataset(self.f, method, seed, os.path.join(self.tmp.name, f"m_{method}_{seed}.npz"))
        return _load(out)

    def test_init_is_identical_boot_resamples_param_renoises(self):
        o = _load(self.f)
        i = self._m("init", 5)
        np.testing.assert_array_equal(i["T"], o["T"])
        b = self._m("boot", 5)
        self.assertEqual(len(b["x"]), len(o["x"]))
        self.assertTrue(set(b["x"]).issubset(set(o["x"])))
        self.assertLess(len(set(b["x"])), len(o["x"]))  # with replacement: duplicates, so fewer distinct sensors
        for k, j in zip(b["x"], range(len(b["x"]))):  # T stays attached to its sensor
            self.assertEqual(b["T"][j], o["T"][list(o["x"]).index(k)])
        p = self._m("param", 5)
        np.testing.assert_array_equal(p["x"], o["x"])
        self.assertFalse(np.allclose(p["T"], o["T"]))
        self.assertLess(abs(np.mean(p["T"] - o["T"])), 3 * float(np.mean(o["sigma_T"])))
        np.testing.assert_array_equal(self._m("boot", 5)["x"], b["x"])  # reproducible
        self.assertFalse(np.array_equal(self._m("boot", 6)["x"], b["x"]))


class PruneModelLast(unittest.TestCase):
    def _make(self, tmp, with_final):
        md = os.path.join(tmp, "models")
        os.makedirs(md)
        for name, size in (("model_last-1200.pt", 2_000_000), ("model_last-200.pt", 500), ("model_stage1_last-5000.pt", 2_000_000)):
            with open(os.path.join(md, name), "wb") as f:
                f.write(b"x" * size)
        if with_final:
            with open(os.path.join(md, "final-1200.pt"), "wb") as f:
                f.write(b"y" * 10)
        return md

    def test_removes_big_model_last_only_when_final_exists(self):
        with tempfile.TemporaryDirectory() as t:
            md = self._make(t, True)
            self.assertEqual(ensemble.prune_model_last(t), 2_000_000)
            self.assertEqual(sorted(os.listdir(md)), ["final-1200.pt", "model_last-200.pt", "model_stage1_last-5000.pt"])
        with tempfile.TemporaryDirectory() as t:
            md = self._make(t, False)
            self.assertEqual(ensemble.prune_model_last(t), 0)
            self.assertIn("model_last-1200.pt", os.listdir(md))


class DropCheckpoints(unittest.TestCase):
    def test_removes_every_checkpoint_and_keeps_other_files(self):
        with tempfile.TemporaryDirectory() as t:
            md = os.path.join(t, "models")
            os.makedirs(md)
            for name in ("final-1200.pt", "model_last-1200.pt", "model_stage1_last-5000.pt"):
                with open(os.path.join(md, name), "wb") as f:
                    f.write(b"x" * 1000)
            with open(os.path.join(t, "summary.json"), "w") as f:
                f.write("{}")
            self.assertEqual(ensemble.drop_checkpoints(t), 3000)
            self.assertEqual(os.listdir(md), [])
            self.assertTrue(os.path.exists(os.path.join(t, "summary.json")))


class RunEnsemble(unittest.TestCase):
    def test_two_members_write_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = draws.make_case_file("case1", "gaussian", 0.05, 25, 1, tmp)
            a = run(FastPinnConfig(case="case1", engine="orig", optimizer="adam", n_iter=2, seed=7, out_root=tmp, tag="anchor"))
            ck = a["checkpoint"]
            rows, agg = ensemble.run_ensemble("case1", f, "boot", 2, ck, os.path.join(tmp, "ens"), "unit", "G5-25",
                                              records_dir=os.path.join(tmp, "rec"), recipe={"n_iter": 2})
            self.assertEqual(len(rows), 2)
            with open(os.path.join(tmp, "rec", "unit", "G5-25.csv"), newline="") as fh:
                got = list(csv.DictReader(fh))
            self.assertEqual(len(got), 2)
            ensemble.run_ensemble("case1", f, "boot", 2, ck, os.path.join(tmp, "ens"), "unit", "G5-25",
                                  records_dir=os.path.join(tmp, "rec"), recipe={"n_iter": 2})  # re-run: no duplicate rows
            with open(os.path.join(tmp, "rec", "unit", "G5-25.csv"), newline="") as fh:
                self.assertEqual(len(list(csv.DictReader(fh))), 2)
            self.assertEqual(list(got[0].keys()), ensemble.COLUMNS)
            self.assertEqual(got[0]["data_seed"], "1")
            self.assertEqual(got[0]["method"], "boot")
            self.assertNotEqual(got[0]["member_seed"], got[1]["member_seed"])
            for r in got:
                self.assertAlmostEqual(float(r["true_Ea"]), 1.214172e5, places=0)
                for p in ("sL", "lam", "Ea"):
                    self.assertTrue(np.isfinite(float(r[p + "_est"])))
                self.assertEqual(r["pCurv_est"], "")
            self.assertTrue(os.path.exists(os.path.join(tmp, "ens", os.path.splitext(os.path.basename(f))[0], "ensemble.json")))


if __name__ == "__main__":
    unittest.main()
