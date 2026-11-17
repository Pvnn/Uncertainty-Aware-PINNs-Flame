"""Build the Case 3 (counterflow) args / Case / Maps objects exactly as counterflow_prem/src/main_ctf_pre_inv.py
does, so the vectorized engine, its tests and the benchmarks all use one configuration.

Importing this module puts the repo root and counterflow_prem/src on sys.path (same as the main scripts do).
"""
import contextlib
import os
import sys
from types import SimpleNamespace

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CASE3_SRC = os.path.join(ROOT, "counterflow_prem", "src")
for _p in (ROOT, CASE3_SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cantera as ct  # noqa: E402
import deepxde as dde  # noqa: E402

dde.config.real.set_float64()

from utils.gas1d import Gas1D_1stepIr  # noqa: E402
from configs.case_ctf_pre import Case  # noqa: E402
from configs.maps_ctf_pre import Maps  # noqa: E402


@contextlib.contextmanager
def _in_dir(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def build_case3_args(n_ob=16, noise_level=0.0, phi=0.8, pCurv0=-10000.0, Ea0=10e7):
    """args matching main_ctf_pre_inv.py's __main__ block (inverse problem, 1S_CH4_MP1, p = 1 atm)."""
    args = SimpleNamespace()
    args.case_id = 1
    args.problem_type, args.bc_type, args.oc_type = "inverse", "none", "soft"
    args.gas = ct.Solution("1S_CH4_MP1.yaml")
    args.gas.transport_model = "mixture-averaged"  # "Mix" in the original (deprecated alias of the same model)
    args.infer_paras = {"pCurv": pCurv0, "Eas": [Ea0]}
    args.scales = {"x": 4 / 0.02, "u": 1., "V": 0.01, "T": 0.001, "Ys": [1, 1, 1, 1, 1.],
                   "pCurv": 1e-5, "Eas": [1e-8], "Ea1": 1e-8}
    args.shifts = {"x": -0.02 / 2}
    args.gas1d = Gas1D_1stepIr(args.gas, args)
    args.mdot_u = args.mdot_b = 1.0
    args.fuel, args.oxidizer = "CH4:1.0", "O2:1.0, N2:3.76"
    args.length, args.p, args.T_u, args.T_b, args.phi = 0.02, ct.one_atm, 300.0, 300.0, phi
    args.n_ob, args.noise_level = n_ob, noise_level
    return args


def build_case3(**kwargs):
    """Return (args, case, net). Case reads reference data via a path relative to counterflow_prem/src."""
    args = build_case3_args(**kwargs)
    with _in_dir(CASE3_SRC):
        case = Case(args)
    maps = Maps(args=args, case=case)
    return args, case, maps.net


def trainable_params(case, net):
    """Network weights plus the two inferred physical parameters (pCurv, Ea)."""
    return list(net.parameters()) + [case.pCurv_infe_s] + list(case.Eas_infe_s)
