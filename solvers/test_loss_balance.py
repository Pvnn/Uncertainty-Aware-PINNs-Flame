"""Gradient-statistics loss balancing (solvers/loss_balance.py) on Case 3, CPU, a few steps."""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import csv
import json
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from solvers.fast_pinn import FastPinnConfig, run  # noqa: E402
from solvers.hybrid_lbfgs import HybridConfig  # noqa: E402
from solvers.loss_balance import GradientBalancer  # noqa: E402


def _cfg(tmp, **kw):
    base = dict(case="case3", engine="v1", optimizer="hybrid", seed=1, out_root=tmp, stage1_steps=3, n_domain=40, n_test=20,
                loss_balance="anneal", balance_period=2,
                hybrid=HybridConfig(adam_steps=4, lbfgs_maxiter=4, lbfgs_iter_per_step=2, display_every=2))
    base.update(kw)
    return FastPinnConfig(**base)


class LossBalance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.s, cls.b = run(_cfg(cls.tmp.name, tag="anchor"), return_built=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_pde_weights_fixed_data_weights_move_and_are_recorded(self):
        n_eq = len(self.b.case.names["equations"])
        w = self.b.loss_weights
        self.assertEqual(w[:n_eq], [1] * n_eq)
        self.assertTrue(any(abs(x - 100.0) > 1e-9 for x in w[n_eq:]), "data weights never changed")
        self.assertTrue(all(1.0 <= x <= 1e4 for x in w[n_eq:]))
        d = self.s["run_dir"]
        with open(d + "loss_weights_history.csv") as f:
            rows = list(csv.reader(f))
        self.assertEqual(len(rows) - 1, 2)  # steps 2 and 4 of 4 Adam steps
        self.assertEqual(self.s["loss_balance"]["updates"], 2)
        with open(d + "loss_weights_final.json") as f:
            np.testing.assert_allclose(json.load(f), w)

    def test_lbfgs_uses_the_final_weights(self):
        self.assertIs(self.b.model.loss_weights, self.b.loss_weights)

    def test_target_weights_do_not_depend_on_the_current_weights(self):
        n_eq = len(self.b.case.names["equations"])
        bal = GradientBalancer(self.b.loss_weights, n_eq)  # same list object as the model's loss_weights
        bal.model = self.b.model
        saved = list(self.b.loss_weights)
        try:
            h1, g1 = bal.estimate()
            self.b.loss_weights[n_eq] *= 7.0
            h2, g2 = bal.estimate()
        finally:
            self.b.loss_weights[:] = saved
        np.testing.assert_allclose(h2, h1, rtol=1e-9)
        self.assertTrue(np.all(h1 > 0) and g1 > 0)

    def test_mean_reference_is_milder_than_max(self):
        n_eq = len(self.b.case.names["equations"])
        hm, hx = [], []
        for ref, out in (("max", hx), ("mean", hm)):
            bal = GradientBalancer(self.b.loss_weights, n_eq, ref=ref)
            bal.model = self.b.model
            out.extend(bal.estimate()[0])
        self.assertTrue(np.all(np.array(hm) < np.array(hx)))

    def test_fixed_data_weight(self):
        s, b = run(_cfg(self.tmp.name, tag="fixed", loss_balance=None, data_weight=1000.0, hybrid=HybridConfig(adam_steps=1, lbfgs_maxiter=1, lbfgs_iter_per_step=1, display_every=1)), return_built=True)
        n_eq = len(b.case.names["equations"])
        self.assertEqual(b.loss_weights, [1] * n_eq + [1000.0] * (len(b.loss_weights) - n_eq))
        self.assertNotIn("loss_balance", s)

    def test_member_starts_from_the_anchor_weights(self):
        a = self.s
        ck = a["checkpoint"]
        m, bm = run(_cfg(self.tmp.name, tag="member", seed=2, balance_period=10 ** 9, init_from=ck,
                         hybrid=HybridConfig(adam_steps=2, lbfgs_maxiter=2, lbfgs_iter_per_step=2, display_every=2)),
                    return_built=True)
        np.testing.assert_allclose(bm.loss_weights, self.b.loss_weights)

    def test_not_available_for_case1(self):
        with self.assertRaises(ValueError):
            run(_cfg(self.tmp.name, case="case1", engine="orig", optimizer="adam", n_iter=1))


if __name__ == "__main__":
    unittest.main()
