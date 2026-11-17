"""Tests for solvers/hybrid_lbfgs.py and for the vectorized engine *inside* DeepXDE.

CPU only, single thread (safe while a GPU run is active):
    PowerShell:  $env:CUDA_VISIBLE_DEVICES="-1"; $env:DDE_BACKEND="pytorch"
                 python -m unittest solvers.test_hybrid_lbfgs -v        (from the repo root)

These test MECHANICS (switch point, logging, frozen points, per-step override) and that the real Case 3 path runs.
They say nothing about whether hybrid converges faster than Adam-only; that needs the GPU benchmark.
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # must precede torch import
os.environ.setdefault("DDE_BACKEND", "pytorch")

import csv
import math
import tempfile
import unittest

import numpy as np
import torch

torch.set_num_threads(1)

import solvers.case3_setup  # noqa: F401  (puts repo root and counterflow_prem/src on sys.path)
import deepxde as dde  # noqa: E402
from deepxde.optimizers import config as opt_config  # noqa: E402

from solvers.case3_setup import build_case3  # noqa: E402
from solvers.hybrid_lbfgs import EvalCounter, HybridConfig, ProgressLogger, train_hybrid  # noqa: E402
from solvers.vectorized_ad import make_ode  # noqa: E402
from utils.callbacks_modi import VariableSaver  # noqa: E402
from utils.seed import set_seed  # noqa: E402

dde.config.real.set_float64()


# ------------------------------------------------------------------------- toy inverse ODE
class ToyInverseODE(unittest.TestCase):
    """y' + lam*y = 0 on [0,1], observations of y = exp(-2x); infer lam (true 2, start 1)."""

    SWITCH, MAXITER, IPS = 40, 100, 20

    @classmethod
    def setUpClass(cls):
        set_seed(0)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.csv_path = os.path.join(cls.tmp.name, "parameters_history.csv")
        lam = dde.Variable(1.0, dtype=torch.float64)
        counter = EvalCounter()

        def pde(x, y):
            return dde.grad.jacobian(y, x) + lam * y

        xs = np.linspace(0, 1, 10)[:, None]
        obs = dde.icbc.PointSetBC(xs, np.exp(-2 * xs))
        data = dde.data.PDE(dde.geometry.Interval(0, 1), counter.wrap(pde), [obs], num_domain=40, num_boundary=0,
                            train_distribution="pseudo", num_test=40)
        net = dde.nn.FNN([1, 16, 16, 1], "tanh", "Glorot normal")
        cls.model = dde.Model(data, net)

        # record the train step at which the resampler actually resamples
        cls.resample_steps = []
        orig = data.resample_train_points

        def spy(*a, **k):
            cls.resample_steps.append(cls.model.train_state.step)
            return orig(*a, **k)

        data.resample_train_points = spy

        saver = VariableSaver({"lam": lam}, {"lam": 1.0}, period=10, filename=cls.csv_path)
        resampler = dde.callbacks.PDEPointResampler(period=5)
        progress = ProgressLogger({"lam": (lam, 2.0)}, counter, period=10)  # scale 2.0 => logged = lam / 2
        cls.progress, cls.lam = progress, lam
        cfg = HybridConfig(adam_steps=cls.SWITCH, lbfgs_maxiter=cls.MAXITER, lbfgs_iter_per_step=cls.IPS,
                           display_every=20)
        cls.summary = train_hybrid(cls.model, cfg, loss_weights=[1, 10], external_trainable_variables=[lam],
                                   callbacks=[resampler, saver, progress], var_saver=saver, eval_counter=counter,
                                   progress=progress, adam_verbose=0, lbfgs_verbose=0)
        cls.saver = saver

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_switch_happens_at_configured_step(self):
        self.assertEqual(self.summary["adam"]["step_at_end"], self.SWITCH)
        self.assertGreater(self.summary["lbfgs"]["iterations"], 0)
        self.assertLessEqual(self.summary["lbfgs"]["iterations"], self.MAXITER + self.IPS)

    def test_per_step_override_took_effect(self):
        self.assertEqual(opt_config.LBFGS_options["iter_per_step"], self.IPS)
        self.assertGreater(opt_config.LBFGS_options["fun_per_step"], self.IPS)

    def test_external_variable_moves_during_lbfgs(self):
        p_switch, p_end = self.summary["adam"]["params"][0], self.summary["final_params"][0]
        self.assertGreater(abs(p_end - p_switch), 1e-6)

    def test_resampler_removed_and_points_frozen_in_lbfgs(self):
        self.assertTrue(self.summary["resampler_removed_for_lbfgs"])
        self.assertGreater(len(self.resample_steps), 0, "resampler never ran in the Adam phase (test is vacuous)")
        self.assertLessEqual(max(self.resample_steps), self.SWITCH, "resampling happened during L-BFGS")

    def test_parameter_csv_has_one_header_and_fine_lbfgs_rows(self):
        with open(self.csv_path, newline="") as f:
            rows = list(csv.reader(f))
        headers = [r for r in rows if r and r[0] == "epoch"]
        self.assertEqual(len(headers), 1, "header row duplicated in the middle of the CSV")
        data = [(float(r[0]), float(r[1])) for r in rows[1:]]
        epochs = [d[0] for d in data]
        self.assertEqual(epochs, sorted(epochs), "epoch column not non-decreasing")
        after = [e for e in epochs if e > self.SWITCH]
        self.assertGreaterEqual(len(after), self.MAXITER // self.IPS - 1,
                                "too few rows after the switch: per-step override or period=1 not effective")

    def test_loss_finite_and_lbfgs_does_not_increase_it(self):
        a, l = self.summary["adam"]["loss_train"], self.summary["lbfgs"]["loss_train"]
        self.assertTrue(math.isfinite(a) and math.isfinite(l))
        self.assertLess(l, a)

    def test_progress_logger_rows(self):
        rows = np.array(self.progress.rows)
        self.assertGreater(len(rows), 4)
        self.assertTrue(np.all(np.diff(rows[:, 0]) >= 0), "step not non-decreasing")
        self.assertTrue(np.all(np.diff(rows[:, 1]) >= 0), "wall-clock not non-decreasing")
        self.assertTrue(np.all(np.diff(rows[:, 2]) >= 0), "PDE-call count not non-decreasing")
        self.assertGreaterEqual(rows[0, 1], 0.0)
        # logged value is variable / scale
        self.assertAlmostEqual(rows[-1, 4], float(self.lam.detach().item()) / 2.0, places=12)
        self.assertEqual(self.progress.period, 10, "period was not restored after the L-BFGS phase")
        after = rows[rows[:, 0] > self.SWITCH]
        self.assertGreaterEqual(len(after), self.MAXITER // self.IPS - 1, "L-BFGS rows too sparse (period not 1)")

    def test_cost_accounting_present(self):
        self.assertGreater(self.summary["adam"]["pde_calls"], 0)
        self.assertGreater(self.summary["lbfgs"]["pde_calls"], 0)
        self.assertGreater(self.summary["lbfgs"]["wall_s"], 0)


# ------------------------------------------------------------------------- Case 3 inside DeepXDE
class Case3InsideDeepXDE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.args, cls.case, cls.net = build_case3()
        cls.ext = [cls.case.pCurv_infe_s] + list(cls.case.Eas_infe_s)

    def _data(self, ode, counter=None):
        set_seed(7)  # same collocation points for every data object
        fn = counter.wrap(ode) if counter is not None else ode
        return dde.data.PDE(self.case.geom, fn, self.case.icbcocs, num_domain=100, num_boundary=0,
                            train_distribution="pseudo", num_test=100)

    def _weights(self, data):
        return [1] * len(self.case.names["equations"]) + [100] * len(data.bcs)

    def test_engine_matches_original_step0_loss_vector(self):
        """dde.data.PDE binds the ode at construction: the engine must be passed to it, not assigned afterwards."""
        vecs = {}
        for engine in ("orig", "v0", "v1"):
            data = self._data(make_ode(self.case, self.net, engine))
            model = dde.Model(data, self.net)
            model.compile("adam", 1e-3, loss_weights=self._weights(data), external_trainable_variables=self.ext)
            model.train(iterations=0, verbose=0)
            vecs[engine] = np.array(model.losshistory.loss_train[0])
        self.assertEqual(len(vecs["orig"]), len(self.case.names["equations"]) + len(self.case.icbcocs))
        for engine in ("v0", "v1"):
            np.testing.assert_allclose(vecs[engine], vecs["orig"], rtol=1e-9, atol=0,
                                       err_msg=f"{engine} step-0 per-term loss differs from the original")

    def test_hybrid_smoke_on_real_problem(self):
        counter = EvalCounter()
        data = self._data(make_ode(self.case, self.net, "v1"), counter)
        model = dde.Model(data, self.net)
        tmp = tempfile.TemporaryDirectory()
        try:
            saver = VariableSaver({"pCurv": self.case.pCurv_infe_s, "Ea1": self.case.Eas_infe_s[0]},
                                  self.args.scales, period=1, filename=os.path.join(tmp.name, "p.csv"))
            cfg = HybridConfig(adam_steps=5, lbfgs_maxiter=10, lbfgs_iter_per_step=5, display_every=5)
            s = train_hybrid(model, cfg, loss_weights=self._weights(data), external_trainable_variables=self.ext,
                             callbacks=[dde.callbacks.PDEPointResampler(period=10), saver], var_saver=saver,
                             eval_counter=counter, adam_verbose=0, lbfgs_verbose=0)
        finally:
            tmp.cleanup()
        self.assertTrue(math.isfinite(s["lbfgs"]["loss_train"]))
        self.assertTrue(all(math.isfinite(p) for p in s["final_params"]))
        self.assertEqual(s["adam"]["step_at_end"], 5)
        self.assertGreater(s["lbfgs"]["iterations"], 0)
        self.assertTrue(s["resampler_removed_for_lbfgs"])


if __name__ == "__main__":
    unittest.main()
