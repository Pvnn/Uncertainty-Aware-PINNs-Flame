"""Adaptive collocation callback on a tiny 1-D problem (CPU)."""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import deepxde as dde  # noqa: E402
from solvers.adaptive_points import AdaptivePoints, residual_scores, select_points  # noqa: E402


def f(x):
    return 400.0 * np.exp(-((x - 0.5) / 0.05) ** 2)  # sharp source at x = 0.5


def make_model(n_domain=30):
    dde.config.set_random_seed(0)

    def pde(x, y):
        import torch
        src = 400.0 * torch.exp(-((x - 0.5) / 0.05) ** 2)
        return dde.grad.hessian(y, x) - src

    geom = dde.geometry.Interval(0, 1)
    bc = dde.icbc.DirichletBC(geom, lambda x: 0 * x, lambda x, on: on)
    data = dde.data.PDE(geom, pde, bc, num_domain=n_domain, num_boundary=2, train_distribution="pseudo", num_test=50)
    net = dde.nn.FNN([1, 16, 16, 1], "tanh", "Glorot normal")
    model = dde.Model(data, net)
    model.compile("adam", lr=1e-3)
    return model


class Selection(unittest.TestCase):
    def test_rar_takes_the_largest(self):
        s = np.array([1.0, 5.0, 2.0, 9.0, 3.0])
        self.assertEqual(sorted(select_points(s, 2, "rar").tolist()), [1, 3])

    def test_rad_is_unique_and_reproducible(self):
        s = np.linspace(0.1, 5, 200)
        a = select_points(s, 30, "rad", rng=np.random.default_rng(1))
        b = select_points(s, 30, "rad", rng=np.random.default_rng(1))
        self.assertEqual(a.tolist(), b.tolist())
        self.assertEqual(len(set(a.tolist())), 30)
        # biased towards the large scores, but not only the top ones (k2 keeps some exploration)
        self.assertGreater(s[a].mean(), s.mean())
        self.assertLess(s[a].min(), np.quantile(s, 0.5))

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            select_points(np.ones(3), 1, "x")


class Callback(unittest.TestCase):
    def test_scores_peak_at_the_source(self):
        model = make_model()
        model.train(iterations=1, display_every=1000)
        X = np.linspace(0.02, 0.98, 400)[:, None]
        s = residual_scores(model, X)
        self.assertEqual(s.shape, (400,))
        self.assertLess(abs(X[int(np.argmax(s))][0] - 0.5), 0.15)

    def test_anchors_are_added_kept_and_capped(self):
        model = make_model(n_domain=30)
        with tempfile.TemporaryDirectory() as tmp:
            cb = AdaptivePoints("rar", period=10, n_cand=500, n_add=5, max_anchors=12, history_path=os.path.join(tmp, "h.csv"))
            resampler = dde.callbacks.PDEPointResampler(period=3)
            model.train(iterations=60, display_every=1000, callbacks=[resampler, cb])
            self.assertEqual(len(model.data.anchors), 12)  # 5 + 5 + 2, then capped
            self.assertEqual([r[1] for r in cb.history], [5, 10, 12])
            # anchors survived the resampling and are part of the training points
            tx = model.train_state.X_train
            for a in model.data.anchors:
                self.assertTrue(np.any(np.all(np.isclose(tx, a), axis=1)))
            self.assertGreaterEqual(len(tx), 12 + 30)
            with open(os.path.join(tmp, "h.csv")) as fh:
                self.assertEqual(len(fh.read().strip().splitlines()), 4)
        self.assertEqual(cb.summary()["anchors"], 12)
        # added points sit nearer the source than random ones
        self.assertLess(np.mean(np.abs(model.data.anchors[:, 0] - 0.5)), 0.25)

    def test_flag_for_hybrid_trainer(self):
        self.assertTrue(AdaptivePoints.adam_only)


if __name__ == "__main__":
    unittest.main()
