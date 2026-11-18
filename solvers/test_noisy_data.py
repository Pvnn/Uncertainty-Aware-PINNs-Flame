"""The Module 1 dataset hook feeds exactly the file's sensors and values to the Case 1 constraints (CPU, a few seconds)."""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import json
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from solvers.fast_pinn import FastPinnConfig, run  # noqa: E402
from solvers.noisy_data import make_hook  # noqa: E402


def _np(a):
    return np.asarray(a.detach().cpu().numpy() if hasattr(a, "detach") else a).ravel()


class NoisyDataHook(unittest.TestCase):
    def test_injected_observations_equal_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            x = np.linspace(0.0, 0.0015, 7)
            T = 298.0 + 1500.0 * x / 0.0015
            u = 0.5 + 0.0 * x
            meta = {"observed_fields": ["T", "u"], "noise_type": "gaussian", "noise_level": 0.05, "n_obs": 7}
            p = os.path.join(tmp, "d.npz")
            np.savez(p, x=x, idx=np.arange(7), T=T + 3.0, T_clean=T, u=u * 1.01, u_clean=u, meta=json.dumps(meta))
            for clean in (False, True):
                cfg = FastPinnConfig(case="case1", engine="orig", optimizer="adam", seed=1, n_iter=1, out_root=tmp,
                                     stage1_steps=1, observation_hook=make_hook(p, clean))
                s, built = run(cfg, return_built=True)
                ocs = {n: oc for n, oc in zip(built.case.names["ICBCOCs"], built.case.icbcocs)}
                self.assertEqual(built.case.n_ob, 7)
                np.testing.assert_array_equal(_np(ocs["OC_T"].points), x)
                np.testing.assert_array_equal(_np(ocs["OC_T"].values), T if clean else T + 3.0)
                np.testing.assert_array_equal(_np(ocs["OC_u"].values), u if clean else u * 1.01)


if __name__ == "__main__":
    unittest.main()
