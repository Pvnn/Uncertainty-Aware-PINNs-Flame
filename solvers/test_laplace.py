"""Gauss-Newton Laplace baseline (CPU, tiny trainings)."""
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
from solvers import laplace as LP  # noqa: E402


class Case1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cfg = FastPinnConfig(case="case1", engine="orig", optimizer="adam", n_iter=30, seed=3, out_root=cls.tmp.name,
                             hybrid=HybridConfig(display_every=10))
        cls.s, cls.b = run(cfg, return_built=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_residual_vector_reproduces_the_training_loss(self):
        m = self.b.model
        ts = m.train_state
        r = LP.residual_vector(m)
        loss = float(m.outputs_losses_train(ts.X_train, ts.y_train, ts.train_aux_vars)[1].sum())
        self.assertAlmostEqual(float(r @ r), loss, delta=1e-8 * max(1.0, abs(loss)))

    def test_jacobian_does_not_depend_on_the_step_and_restores(self):
        ext = self.b.ext_vars
        before = [float(v.detach()) for v in ext]
        w_before = [p.detach().clone() for p in self.b.net.parameters()]
        J1 = LP.jacobian(self.b.model, ext, "params", rel_step=1e-6)
        J2 = LP.jacobian(self.b.model, ext, "params", rel_step=1e-5)
        self.assertEqual(J1.shape[1], len(ext))
        np.testing.assert_allclose(J1, J2, rtol=1e-3, atol=1e-8 * np.abs(J1).max())
        np.testing.assert_allclose([float(v.detach()) for v in ext], before, rtol=0, atol=0)
        for a, b in zip(w_before, self.b.net.parameters()):
            self.assertTrue(torch.equal(a, b.detach()))

    def test_covariance_properties_and_last_layer_inflates(self):
        ext = self.b.ext_vars
        lp = LP.laplace(self.b.model, ext, "params")
        ll = LP.laplace(self.b.model, ext, "last_layer")
        for r in (lp, ll):
            self.assertEqual(r["cov"].shape, (len(ext), len(ext)))
            np.testing.assert_allclose(r["cov"], r["cov"].T)
            self.assertTrue(np.all(np.linalg.eigvalsh(r["cov"]) >= -1e-12 * np.abs(r["cov"]).max()))
            self.assertTrue(np.all(r["sd"] > 0) and np.all(np.isfinite(r["sd"])))
        # extra nuisance unknowns cannot make the marginal parameter variance smaller
        self.assertTrue(np.all(ll["sd"] >= lp["sd"] * (1 - 1e-6)))
        self.assertGreater(ll["p"], lp["p"])

    def test_scales_with_the_loss_level(self):
        ext = self.b.ext_vars
        lp = LP.laplace(self.b.model, ext, "params")
        self.assertAlmostEqual(lp["s2"] * (lp["m"] - lp["p"]), lp["loss"], delta=1e-9 * lp["loss"])

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            LP.laplace(self.b.model, self.b.ext_vars, "x")


class Case3V1(unittest.TestCase):
    def test_forward_mode_engine(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = FastPinnConfig(case="case3", engine="v1", optimizer="adam", n_iter=3, seed=2, out_root=tmp, stage1_steps=3,
                                 n_domain=30, n_test=10, hybrid=HybridConfig(display_every=3))
            s, b = run(cfg, return_built=True)
            m = b.model
            ts = m.train_state
            r = LP.residual_vector(m)
            loss = float(m.outputs_losses_train(ts.X_train, ts.y_train, ts.train_aux_vars)[1].sum())
            self.assertAlmostEqual(float(r @ r), loss, delta=1e-8 * max(1.0, abs(loss)))
            lp = LP.laplace(m, b.ext_vars, "params")
            self.assertTrue(np.all(np.isfinite(lp["sd"])))
            self.assertEqual(len(lp["sd"]), len(b.ext_vars))
            # Case 3's layers are weight-normalised (no plain ``weight``): the last-layer mode must still work (it failed on the GPU run)
            ll = LP.laplace(m, b.ext_vars, "last_layer")
            self.assertGreater(ll["p"], lp["p"])
            self.assertTrue(np.all(np.isfinite(ll["sd"])))
            self.assertTrue(np.all(ll["sd"] >= lp["sd"] * (1 - 1e-6)))


if __name__ == "__main__":
    unittest.main()
