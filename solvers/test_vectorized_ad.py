"""Equivalence tests: vectorized engines (v0, v1) vs the original Case.ode (23 dde.grad calls).

Run on CPU, single thread, so it never touches the GPU (safe while a long GPU run is active):
    PowerShell:  $env:CUDA_VISIBLE_DEVICES="-1"; $env:DDE_BACKEND="pytorch"
                 python -m unittest solvers.test_vectorized_ad -v      (from the repo root)

Criteria (float64): residuals and full loss gradients (all network weights, pCurv, Ea) agree to
rtol 1e-9 relative to the max magnitude of each tensor (forward and reverse mode sum in different orders, so
bit-identical output is not expected).
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # must precede torch import
os.environ.setdefault("DDE_BACKEND", "pytorch")

import sys
import unittest

import torch

torch.set_num_threads(1)

from solvers.case3_setup import build_case3, trainable_params  # noqa: E402
from solvers.vectorized_ad import VectorizedCtfOde, VectorizedCtfOdeV1  # noqa: E402

RTOL = 1e-9


def _rel(a, b):
    return ((a - b).abs().max() / (a.abs().max() + 1e-300)).item()


def _loss(res):
    return sum((r ** 2).mean() for r in res)


class _EquivalenceBase:
    engine_name = None  # looked up on this module at setUpClass time (lets tests patch the engine)

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.args, cls.case, cls.net = build_case3()
        cls.fast = getattr(sys.modules[__name__], cls.engine_name)(cls.case, cls.net)

    def _compare(self, x0):
        params = trainable_params(self.case, self.net)
        x = x0.clone().requires_grad_(True)
        res_ref = self.case.ode(x, self.net(x))
        g_ref = torch.autograd.grad(_loss(res_ref), params, allow_unused=True)

        res_new = self.fast(x0.clone())
        g_new = torch.autograd.grad(_loss(res_new), params, allow_unused=True)

        self.assertEqual(len(res_ref), len(res_new))
        for i, (a, b) in enumerate(zip(res_ref, res_new)):
            self.assertLess(_rel(a, b), RTOL, f"residual {i}")
        self.assertEqual(len(g_ref), len(g_new))
        for i, (a, b) in enumerate(zip(g_ref, g_new)):
            self.assertIsNotNone(a, f"ref grad {i} is None")
            self.assertIsNotNone(b, f"new grad {i} is None")
            self.assertLess(_rel(a, b), RTOL, f"grad of param tensor {i}")
        # explicit check on the two inferred physical parameters (last two entries)
        self.assertLess(_rel(g_ref[-2], g_new[-2]), RTOL, "d loss / d pCurv")
        self.assertLess(_rel(g_ref[-1], g_new[-1]), RTOL, "d loss / d Ea")

    def test_random_points_default_init(self):
        torch.manual_seed(1)
        self._compare(torch.rand(100, 1, dtype=torch.float64) * 0.02)

    def test_domain_edges_and_small_batch(self):
        x = torch.tensor([[0.0], [1e-6], [0.01], [0.02 - 1e-6], [0.02]], dtype=torch.float64)
        self._compare(x)

    def test_zz_perturbed_weights_and_params(self):
        """Non-trivial network (random weight perturbation) and shifted pCurv / Ea. Named zz so it runs last,
        since it mutates the shared network."""
        torch.manual_seed(2)
        with torch.no_grad():
            for p in self.net.parameters():
                p.add_(0.1 * torch.randn_like(p))
            self.case.pCurv_infe_s.mul_(1.3)
            self.case.Eas_infe_s[0].mul_(0.8)
        self._compare(torch.rand(64, 1, dtype=torch.float64) * 0.02)


class EquivalenceV0(_EquivalenceBase, unittest.TestCase):
    engine_name = "VectorizedCtfOde"


class EquivalenceV1(_EquivalenceBase, unittest.TestCase):
    engine_name = "VectorizedCtfOdeV1"


if __name__ == "__main__":
    unittest.main()
