"""Time one forward solve of the Case 1 reference solver and of the Case 3 Cantera counterflow solver.

Run from the repo root:  python -m reference.time_solvers
Case 1: plain Python (same speed as ref_free_simple.py) and, if numba is installed, compiled.
Case 3: one solve from the initial guess (as ref_ctf_pre.py does) and the median of 5 restarts
with a changed Ea (the cost per point of a grid posterior). Needs 1S_CH4_MP1.yaml where Cantera finds it.
"""
import platform
import time

import numpy as np

from reference import case1_solver as s1


def time_case1():
    YF0 = 0.46 / (0.46 + 4)
    args = (s1.LAM_TRUE, s1.EA_TRUE, 298.0, 101325.0, YF0, s1.N_GRIDS, s1.N_STEPS, s1.L)
    f = getattr(s1._shoot, "py_func", s1._shoot)
    t = time.perf_counter(); f(*args); py = time.perf_counter() - t
    nb = None
    if hasattr(s1._shoot, "py_func"):
        s1._shoot(*args)                                  # compile once
        t = time.perf_counter()
        for _ in range(20):
            s1._shoot(*args)
        nb = (time.perf_counter() - t) / 20
    return py, nb


def time_case3():
    import cantera as ct
    ct.use_legacy_rate_constants(False)
    gas = ct.Solution("1S_CH4_MP1.yaml")
    gas.TP = 300.0, ct.one_atm
    gas.set_equivalence_ratio(0.8, "CH4:1.0", "O2:1.0, N2:3.76")
    sim = ct.CounterflowPremixedFlame(gas, grid=np.linspace(0, 0.02, 501))
    sim.reactants.mdot = 1; sim.reactants.T = 300.0; sim.reactants.X = gas.X
    sim.products.mdot = 1; sim.products.T = 300.0; sim.products.X = "N2:1"
    sim.boundary_emissivities = 0.0, 0.0; sim.radiation_enabled = False
    t = time.perf_counter(); sim.set_initial_guess(equilibrate=False); sim.solve(0, refine_grid=False)
    scratch = time.perf_counter() - t
    lam0 = sim.L[0]
    restarts = []
    for f in (1.01, 0.99, 1.05, 0.95, 1.0):
        r = gas.reaction(0)
        r.rate = ct.ArrheniusRate(r.rate.pre_exponential_factor, r.rate.temperature_exponent, 8.368e7 * f)
        gas.modify_reaction(0, r)
        t = time.perf_counter(); sim.solve(0, refine_grid=False); restarts.append(time.perf_counter() - t)
    return scratch, float(np.median(restarts)), lam0


if __name__ == "__main__":
    print("machine:", platform.processor() or platform.machine(), "|", platform.system(), platform.release())
    py, nb = time_case1()
    print(f"Case 1 reference solver, one solve: {py:.2f} s plain Python" + (f", {nb:.4f} s with numba" if nb else " (numba not installed)"))
    try:
        sc, rs, lam0 = time_case3()
        print(f"Case 3 Cantera counterflow, one solve: {sc:.2f} s from the initial guess, {rs:.2f} s median restart with changed Ea; Lambda = {lam0:.1f} (solver output)")
    except Exception as e:  # noqa: BLE001
        print("Case 3 timing failed:", e)
