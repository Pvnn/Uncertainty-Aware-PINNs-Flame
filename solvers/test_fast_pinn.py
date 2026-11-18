"""Tests for solvers/fast_pinn.py: both testbeds in ONE process, harness-format outputs, engine switch, seeding.

CPU only (safe while a GPU run is active). Use -1, not an empty string: on Windows an empty CUDA_VISIBLE_DEVICES
leaves torch.cuda.is_available() True with zero devices.
    PowerShell:  $env:CUDA_VISIBLE_DEVICES="-1"; $env:DDE_BACKEND="pytorch"
                 python -m unittest solvers.test_fast_pinn -v        (from the repo root)

These check integration and mechanics on a handful of steps. They say nothing about speed or about whether hybrid
beats Adam-only; that needs the GPU benchmark.
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # must precede torch import
os.environ.setdefault("DDE_BACKEND", "pytorch")

import csv
import json
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

torch.set_num_threads(1)

from solvers.fast_pinn import ROOT, FastPinnConfig, run  # noqa: E402
from solvers.hybrid_lbfgs import HybridConfig  # noqa: E402
from utils import harness as H  # noqa: E402

TINY = HybridConfig(adam_steps=5, lbfgs_maxiter=10, lbfgs_iter_per_step=5, display_every=5)


def _cfg(tmp, **kw):
    base = dict(out_root=tmp, hybrid=TINY, stage1_steps=5)
    base.update(kw)
    return FastPinnConfig(**base)


class FastPinnIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = cls.tmp.name
        # Case 3 first, then Case 1, in the same process: proves the two `configs` packages do not collide.
        cls.s3, cls.b3 = run(_cfg(t, case="case3", engine="v1", optimizer="hybrid"), return_built=True)
        cls.s1, cls.b1 = run(_cfg(t, case="case1", engine="orig", optimizer="hybrid"), return_built=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    # ---- run-folder contents (harness format)
    def _check_folder(self, summary):
        d = summary["run_dir"]
        for name in ("parameters_history.csv", "losses_history.csv", "metrics.txt", "run_config.json",
                     "summary.json", "profiling_metrics.json"):
            self.assertTrue(os.path.exists(d + name), f"missing {name}")
        with open(d + "parameters_history.csv", newline="") as f:
            rows = list(csv.reader(f))
        self.assertEqual(sum(1 for r in rows if r and r[0] == "epoch"), 1, "header duplicated mid-file")
        self.assertGreater(len(rows), 2)
        cfg = json.load(open(d + "run_config.json"))
        self.assertEqual(cfg["config"]["seed"], 42)
        self.assertIn("describe", cfg["git"])
        self.assertTrue(os.path.isdir(d + "data"))

    def test_progress_csv_and_parameter_mapping(self):
        for s in (self.s3, self.s1):
            with open(s["run_dir"] + "progress.csv", newline="") as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0][:4], ["step", "wall_s", "pde_calls", "loss_train"])
            self.assertEqual(rows[0][4:], s["param_columns"])
            self.assertEqual(len(s["param_columns"]), len(s["param_true"]))
            steps = [float(r[0]) for r in rows[1:]]
            self.assertEqual(steps, sorted(steps))
            # last logged physical values equal the inferred (final-iterate) parameters
            last = [float(v) for v in rows[-1][4:]]
            inferred = [v["inferred"] for v in s["inferred_params"].values()]
            np.testing.assert_allclose(last, inferred, rtol=1e-8)

    def test_case3_run_folder(self):
        self._check_folder(self.s3)

    def test_case1_run_folder(self):
        self._check_folder(self.s1)

    def test_both_cases_trained_with_expected_phases(self):
        for s in (self.s3, self.s1):
            self.assertEqual(s["adam"]["steps"], 5)
            self.assertGreater(s["lbfgs"]["iterations"], 0)
            self.assertTrue(s["resampler_removed_for_lbfgs"] or s is self.s1)  # Case 1 has no resampler
            self.assertTrue(all(np.isfinite(s["final_params"])))

    # ---- checkpoint round trip through the shared harness helpers (never exercised on a real model before)
    def _round_trip(self, summary, built):
        path = summary["checkpoint"]
        before = {k: v.clone() for k, v in built.net.state_dict().items()}
        x = torch.linspace(0, 1, 7, dtype=torch.float64)[:, None] * built.case.x_r
        y_before = built.net(x).detach().clone()
        with torch.no_grad():  # damage the network, then restore it from the file
            for p in built.net.parameters():
                p.add_(1.0)
        self.assertFalse(torch.allclose(built.net(x), y_before))
        ck = H.load_checkpoint(path, built.net)
        for k, v in built.net.state_dict().items():
            torch.testing.assert_close(v, before[k], rtol=0, atol=0)
        torch.testing.assert_close(built.net(x), y_before, rtol=0, atol=0)
        ext = list(ck["extra"]["external_variables"].values())
        inferred = [v["inferred"] for v in summary["inferred_params"].values()]
        np.testing.assert_allclose(ext, inferred, rtol=1e-12)

    def test_checkpoint_round_trip_case3(self):
        self._round_trip(self.s3, self.b3)

    def test_checkpoint_round_trip_case1(self):
        self._round_trip(self.s1, self.b1)

    # ---- Task 2 acceptance: the shared harness consumes the outputs without changes
    def _harness_cli(self, summary, true):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "utils", "harness.py"), summary["run_dir"],
                            "--true", *true], capture_output=True, text=True, cwd=ROOT, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.assertTrue(os.path.exists(summary["run_dir"] + "eval_summary.json"))

    def test_harness_reads_case3_folder(self):
        self._harness_cli(self.s3, ["pCurv=-13646.1", "Ea1=83680000"])

    def test_harness_reads_case1_folder(self):
        self._harness_cli(self.s1, ["sL=0.3435396", "lam=0.026", "Ea=121417.2"])


class FastPinnSwitches(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_engine_switch_does_not_change_the_training_trajectory(self):
        """Same seed, orig vs v1 on Case 3 through the hybrid path: final L-BFGS loss and inferred parameters agree.

        Why hybrid and not Adam-only: Adam's early steps are essentially lr*sign(gradient), so even a wrong
        gradient *magnitude* gives an identical parameter path (measured: a 1e-3 error in T_xx moved Lambda by 1e-15
        after 3 Adam steps, i.e. an Adam-only version of this test cannot fail). L-BFGS uses the gradient values:
        with this setup the engines agree to ~4e-16, while injected 1e-3 errors in T_xx / js_x / mu_x show up
        at 1.5e-8 / 1.2e-7 / 9e-11 in the final loss, so rtol 1e-11 separates a correct engine from a wrong one.
        """
        kw = dict(case="case3", optimizer="hybrid", stage1_steps=3,
                  hybrid=HybridConfig(adam_steps=3, lbfgs_maxiter=10, lbfgs_iter_per_step=5, display_every=3))
        so = run(_cfg(self.tmp.name, engine="orig", **kw))
        sv = run(_cfg(self.tmp.name, engine="v1", **kw))
        np.testing.assert_allclose(sv["lbfgs"]["loss_train"], so["lbfgs"]["loss_train"], rtol=1e-11,
                                   err_msg="final L-BFGS loss differs between engines")
        for name in so["inferred_params"]:
            np.testing.assert_allclose(sv["inferred_params"][name]["inferred"],
                                       so["inferred_params"][name]["inferred"], rtol=1e-10, err_msg=name)
        self.assertNotEqual(so["run_dir"], sv["run_dir"])

    def test_adam_only_goes_through_the_same_path(self):
        s = run(_cfg(self.tmp.name, case="case1", engine="orig", optimizer="adam", n_iter=5))
        self.assertIsNone(s["lbfgs"])
        self.assertEqual(s["adam"]["steps"], 5)
        self.assertTrue(os.path.exists(s["run_dir"] + "parameters_history.csv"))

    def test_seed_reproducible_and_seed_matters_and_no_overwrite(self):
        a = run(_cfg(self.tmp.name, case="case1", engine="orig", seed=7))
        b = run(_cfg(self.tmp.name, case="case1", engine="orig", seed=7))
        c = run(_cfg(self.tmp.name, case="case1", engine="orig", seed=8))
        self.assertEqual(len({a["run_dir"], b["run_dir"], c["run_dir"]}), 3, "a run folder was reused")
        np.testing.assert_allclose(a["final_params"], b["final_params"], rtol=1e-12, err_msg="same seed differs")
        self.assertFalse(np.allclose(a["final_params"], c["final_params"], rtol=1e-9), "seed has no effect")

    def test_case1_rejects_vectorized_engine_and_bad_options(self):
        with self.assertRaises(ValueError):
            run(_cfg(self.tmp.name, case="case1", engine="v1"))
        with self.assertRaises(ValueError):
            run(_cfg(self.tmp.name, optimizer="sgd"))

    def test_observation_hook_is_called_before_training(self):
        seen = {}

        def hook(case, args):
            seen["n_bcs"] = len(case.icbcocs)

        run(_cfg(self.tmp.name, case="case1", engine="orig", observation_hook=hook, optimizer="adam", n_iter=2))
        self.assertGreater(seen.get("n_bcs", 0), 0)

    def test_warm_start_loads_network_and_parameters_and_skips_stage1(self):
        anchor, ab = run(_cfg(self.tmp.name, case="case3", engine="v1", optimizer="adam", n_iter=5, seed=1),
                         return_built=True)
        w = {k: v.detach().clone() for k, v in ab.net.state_dict().items()}
        member, mb = run(_cfg(self.tmp.name, case="case3", engine="v1", optimizer="adam", n_iter=0, seed=2,
                              init_from=anchor["checkpoint"]), return_built=True)
        info = member["warm_start"]
        self.assertEqual(info["anchor_step"], anchor["adam"]["step_at_end"])
        # zero training steps: the member must equal the anchor exactly (weights and parameters)
        for k, v in mb.net.state_dict().items():
            torch.testing.assert_close(v.cpu(), w[k].cpu(), rtol=0, atol=0)
        np.testing.assert_allclose(member["final_params"], anchor["final_params"], rtol=1e-12)
        self.assertTrue([f for f in os.listdir(anchor["run_dir"] + "models") if f.startswith("model_stage1")])
        self.assertEqual([f for f in os.listdir(member["run_dir"] + "models") if f.startswith("model_stage1")], [],
                         "a warm-started run must not redo Stage 1")
        # different seed -> different data and collocation points: further training must move away from the anchor
        m2 = run(_cfg(self.tmp.name, case="case3", engine="v1", optimizer="adam", n_iter=5, seed=2,
                      init_from=anchor["checkpoint"]))
        self.assertFalse(np.allclose(m2["final_params"], anchor["final_params"], rtol=1e-12))

    def test_warm_start_rejects_checkpoint_from_another_case(self):
        a = run(_cfg(self.tmp.name, case="case1", engine="orig", optimizer="adam", n_iter=2, seed=1))
        with self.assertRaises(ValueError):
            run(_cfg(self.tmp.name, case="case3", engine="v1", optimizer="adam", n_iter=1, init_from=a["checkpoint"]))

    def test_better_checkpoints_are_off_by_default(self):
        a = run(_cfg(self.tmp.name, case="case1", engine="orig", optimizer="adam", n_iter=250, seed=3))
        self.assertEqual([f for f in os.listdir(a["run_dir"] + "models") if f.startswith("model_better")], [])
        b = run(_cfg(self.tmp.name, case="case1", engine="orig", optimizer="adam", n_iter=250, seed=3, save_better=True))
        self.assertTrue([f for f in os.listdir(b["run_dir"] + "models") if f.startswith("model_better")])

    def test_fix_pressure_resets_gas_to_one_atm(self):
        # documents the Phase 1 behaviour: Case.__init__ leaves the shared gas near 1.14 atm unless fix_pressure is set
        a, ba = run(_cfg(self.tmp.name, case="case3", engine="v1", optimizer="adam", n_iter=1, seed=1, fix_pressure=False), return_built=True)
        b, bb = run(_cfg(self.tmp.name, case="case3", engine="v1", optimizer="adam", n_iter=1, seed=1),
                    return_built=True)  # default is the fixed pressure
        self.assertGreater(abs(ba.args.gas.P - 101325.0), 5000.0, "the Phase 1 pressure drift is no longer present")
        self.assertAlmostEqual(bb.args.gas.P, 101325.0, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
