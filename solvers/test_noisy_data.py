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

    def test_hidden_field_constraint_is_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            x = np.linspace(0.0, 0.0015, 7)
            u = 0.5 + 0.0 * x
            meta = {"observed_fields": ["u"], "noise_type": "gaussian", "noise_level": 0.05, "n_obs": 7}
            p = os.path.join(tmp, "d.npz")
            np.savez(p, x=x, idx=np.arange(7), u=u * 1.01, u_clean=u, meta=json.dumps(meta))
            cfg = FastPinnConfig(case="case1", engine="orig", optimizer="adam", seed=1, n_iter=2, out_root=tmp, stage1_steps=1,
                                 observation_hook=make_hook(p))
            s, built = run(cfg, return_built=True)
            self.assertNotIn("OC_T", built.case.names["ICBCOCs"])
            self.assertEqual(len(built.case.icbcocs), len(built.case.names["ICBCOCs"]))
            ocs = dict(zip(built.case.names["ICBCOCs"], built.case.icbcocs))
            np.testing.assert_array_equal(_np(ocs["OC_u"].values), u * 1.01)
            self.assertEqual(len(built.data.bcs), len(built.case.names["ICBCOCs"]))

    def test_case3_all_fields_including_species(self):
        from solvers.case3_setup import build_case3
        with tempfile.TemporaryDirectory() as tmp:
            _, case, _ = build_case3(n_ob=16, noise_level=0.0)
            sp = [n[3:] for n in case.names["ICBCOCs"] if n.startswith("OC_") and n not in ("OC_u", "OC_V", "OC_T")]
            self.assertGreaterEqual(len(sp), 1)
            x = np.linspace(0.0, 0.02, 9)
            arrs = {"u": 1.0 + x, "V": 2.0 * x, "T": 300.0 + 1e4 * x}
            for k, s in enumerate(sp):
                arrs["Y_" + s] = 0.1 * (k + 1) + x
            meta = {"observed_fields": list(arrs), "noise_type": "gaussian", "noise_level": 0.02, "n_obs": 9}
            kw = {}
            for f, v in arrs.items():
                kw[f] = v + 0.5
                kw[f + "_clean"] = v
            p = os.path.join(tmp, "c3.npz")
            np.savez(p, x=x, idx=np.arange(9), meta=json.dumps(meta), **kw)
            for clean in (False, True):
                case.icbcocs  # the hook acts on a freshly built case
                _, case2, _ = build_case3(n_ob=16, noise_level=0.0)
                make_hook(p, clean)(case2, None)
                ocs = {n: oc for n, oc in zip(case2.names["ICBCOCs"], case2.icbcocs)}
                self.assertEqual(case2.n_ob, 9)
                for f, v in arrs.items():
                    oc = ocs["OC_" + (f[2:] if f.startswith("Y_") else f)]
                    np.testing.assert_array_equal(_np(oc.points), x)
                    np.testing.assert_array_equal(_np(oc.values), v if clean else v + 0.5)

    def test_unknown_field_is_an_error(self):
        from solvers.case3_setup import build_case3
        with tempfile.TemporaryDirectory() as tmp:
            _, case, _ = build_case3(n_ob=16, noise_level=0.0)
            x = np.linspace(0.0, 0.02, 4)
            p = os.path.join(tmp, "bad.npz")
            np.savez(p, x=x, idx=np.arange(4), Y_XYZ=x, Y_XYZ_clean=x,
                     meta=json.dumps({"observed_fields": ["Y_XYZ"], "noise_type": "gaussian", "noise_level": 0.0, "n_obs": 4}))
            with self.assertRaises(ValueError):
                make_hook(p)(case, None)


if __name__ == "__main__":
    unittest.main()
