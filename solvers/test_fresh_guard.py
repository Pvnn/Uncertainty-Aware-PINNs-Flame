"""Fresh-point guard for the L-BFGS phase (CPU, tiny runs)."""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import csv
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from solvers.fast_pinn import FastPinnConfig, run  # noqa: E402
from solvers.hybrid_lbfgs import HybridConfig  # noqa: E402


def _cfg(tmp, **kw):
    base = dict(case="case3", engine="v1", optimizer="hybrid", seed=1, out_root=tmp, stage1_steps=3, n_domain=40, n_test=20,
                fresh_guard=True, hybrid=HybridConfig(adam_steps=3, lbfgs_maxiter=12, lbfgs_iter_per_step=3, display_every=3))
    base.update(kw)
    return FastPinnConfig(**base)


class Guard(unittest.TestCase):
    def test_logs_validation_and_keeps_the_best_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            s, b = run(_cfg(tmp), return_built=True)
            g = s["fresh_guard"]
            self.assertIsNotNone(g["best_step"])
            with open(s["run_dir"] + "fresh_guard.csv", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertGreaterEqual(len(rows), 2)
            vals = np.array([float(r["validation"]) for r in rows])
            self.assertAlmostEqual(g["best_validation"] / float(vals.min()), 1.0, places=5)
            self.assertGreaterEqual(len(b.data.test_x), 1000)  # the guard enlarges the validation set

    def test_stops_after_patience_and_restores_the_best_state(self):
        from types import SimpleNamespace
        from solvers.fresh_guard import FreshPointGuard
        net = torch.nn.Linear(2, 1)
        ext = [torch.nn.Parameter(torch.tensor(1.0))]
        model = SimpleNamespace(net=net, stop_training=False, train_state=SimpleNamespace(step=0, loss_test=[0.0], loss_train=[0.0]))
        g = FreshPointGuard(ext, factor=3.0, patience=2)
        g.model = model
        seq = [(1, 10.0), (2, 5.0), (3, 6.0), (4, 20.0), (5, 30.0), (6, 40.0)]
        best_w = None
        for step, val in seq:
            model.train_state.step, model.train_state.loss_test = step, [val]
            if step == 2:
                best_w = net.weight.detach().clone()
                ext[0].data.fill_(2.0)
            if step > 2:
                with torch.no_grad():
                    net.weight.add_(1.0)  # the network drifts away after the best step
                    ext[0].add_(1.0)
            g.on_epoch_end()
            if model.stop_training:
                break
        self.assertTrue(model.stop_training)
        self.assertEqual(g.stopped_at, 5)  # 20 and 30 are above 3 x 5 = 15 for two consecutive steps
        g.on_train_end()
        self.assertEqual(g.best_step, 2)
        self.assertTrue(torch.equal(net.weight.detach(), best_w))
        self.assertEqual(float(ext[0]), 2.0)

    def test_guard_needs_hybrid_case3(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run(FastPinnConfig(case="case1", engine="orig", optimizer="adam", n_iter=1, out_root=tmp, fresh_guard=True))


if __name__ == "__main__":
    unittest.main()
