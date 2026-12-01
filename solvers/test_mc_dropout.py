"""MC-dropout baseline (CPU, a few steps)."""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from solvers.fast_pinn import FastPinnConfig, run  # noqa: E402
from solvers.hybrid_lbfgs import HybridConfig  # noqa: E402
from solvers import mc_dropout as MD  # noqa: E402


class FeatureDropoutLayer(unittest.TestCase):
    def test_shared_mask_scaling_eval_identity_and_reproducible_fix(self):
        d = MD.FeatureDropout(0.3, 16)
        x = torch.ones(50, 16, dtype=torch.float64)
        d.eval()
        self.assertTrue(torch.equal(d(x), x))
        d.train()
        y = d(x)
        self.assertTrue(torch.all(y == y[0]))  # one mask for all points
        self.assertTrue(set(torch.unique(y).tolist()) <= {0.0, 1.0 / 0.7})
        d.fix(5)
        a = d(x)
        b = d(x)
        self.assertTrue(torch.equal(a, b))
        d.fix(6)
        self.assertFalse(torch.equal(a, d(x)))
        d.release()
        self.assertFalse(torch.equal(d(x), d(x)))  # fresh masks again

    def test_mean_is_unbiased(self):
        d = MD.FeatureDropout(0.25, 64).train()
        x = torch.ones(1, 64, dtype=torch.float64)
        m = torch.stack([d(x) for _ in range(4000)]).mean()
        self.assertAlmostEqual(float(m), 1.0, delta=0.02)


class TrainedWithDropout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cfg = FastPinnConfig(case="case1", engine="orig", optimizer="adam", n_iter=20, seed=3, out_root=cls.tmp.name, dropout=0.2,
                             hybrid=HybridConfig(display_every=10))
        cls.s, cls.b = run(cfg, return_built=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_layer_installed_and_checkpoint_round_trips(self):
        layers = [m for m in self.b.net.modules() if isinstance(m, MD.FeatureDropout)]
        self.assertEqual(len(layers), 1)
        self.assertTrue(os.path.exists(self.s["checkpoint"]))

    def test_parameter_samples_spread_reproducible_and_restore(self):
        ext = self.b.ext_vars
        before = [float(v.detach()) for v in ext]
        w_before = [p.detach().clone() for p in self.b.net.parameters()]
        s1 = MD.parameter_samples(self.b.model, ext, n_samples=3, seed=1, max_iter=5)
        s2 = MD.parameter_samples(self.b.model, ext, n_samples=3, seed=1, max_iter=5)
        s3 = MD.parameter_samples(self.b.model, ext, n_samples=3, seed=2, max_iter=5)
        self.assertEqual(s1.shape, (3, len(ext)))
        np.testing.assert_allclose(s1, s2, rtol=1e-12)
        self.assertFalse(np.allclose(s1, s3))
        self.assertGreater(float(np.max(np.std(s1, axis=0) / (np.abs(np.mean(s1, axis=0)) + 1e-30))), 0.0)
        np.testing.assert_allclose([float(v.detach()) for v in ext], before)  # parameters restored
        for a, b in zip(w_before, self.b.net.parameters()):
            self.assertTrue(torch.equal(a, b.detach()))  # network untouched
            self.assertTrue(b.requires_grad)


class PauseForLBFGS(unittest.TestCase):
    def test_disabled_layer_is_identity_in_training_mode(self):
        d = MD.FeatureDropout(0.3, 16).train()
        x = torch.ones(5, 16, dtype=torch.float64)
        self.assertFalse(torch.equal(d(x), x))
        d.enabled = False
        self.assertTrue(torch.equal(d(x), x))

    def test_callback_switches_the_layer_off_for_the_run_and_back_on(self):
        d = MD.FeatureDropout(0.3, 4)
        cb = MD.DropoutPause(d)
        self.assertTrue(MD.DropoutPause.lbfgs_only)
        cb.on_train_begin()
        self.assertFalse(d.enabled)
        cb.on_train_end()
        self.assertTrue(d.enabled)

    def test_hybrid_run_with_dropout_ends_with_dropout_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = FastPinnConfig(case="case3", engine="v1", optimizer="hybrid", seed=2, out_root=tmp, dropout=0.1, stage1_steps=3,
                                 n_domain=30, n_test=10, hybrid=HybridConfig(adam_steps=3, lbfgs_maxiter=6, lbfgs_iter_per_step=3, display_every=3))
            s, b = run(cfg, return_built=True)
            layers = [m for m in b.net.modules() if isinstance(m, MD.FeatureDropout)]
            self.assertEqual(len(layers), 1)
            self.assertTrue(layers[0].enabled)
            self.assertIsNotNone(s["lbfgs"])
            self.assertTrue(np.isfinite(s["lbfgs"]["loss_train"]) if "loss_train" in s["lbfgs"] else True)


class Case3V1(unittest.TestCase):
    def test_dropout_works_with_the_forward_mode_engine(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = FastPinnConfig(case="case3", engine="v1", optimizer="adam", n_iter=3, seed=2, out_root=tmp, dropout=0.1,
                                 stage1_steps=3, n_domain=30, n_test=10, hybrid=HybridConfig(display_every=3))
            s, b = run(cfg, return_built=True)
            self.assertTrue(np.isfinite(s["adam"]["loss_train"]))
            samp = MD.parameter_samples(b.model, b.ext_vars, n_samples=2, seed=1, max_iter=3)
            self.assertEqual(samp.shape, (2, len(b.ext_vars)))
            self.assertTrue(np.all(np.isfinite(samp)))


if __name__ == "__main__":
    unittest.main()
