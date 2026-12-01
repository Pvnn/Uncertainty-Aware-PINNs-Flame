"""Case 3 reference flame at a perturbed activation energy (Cantera counterflow premixed flame, mechanism 1S_CH4_MP1).

    python solvers/case3_perturbed.py --check            # reproduce the stored reference at factor 1.0 and report Lambda at 0.95 / 1.05

``solve_case3(f_ea)`` re-solves the problem of counterflow_prem/ref_solution/ref_ctf_pre.py (uniform 501-point grid, no refinement, 1 atm,
phi = 0.8, mdot = 1 on both sides) with the pre-exponential factor and temperature exponent of reaction 0 unchanged and the activation energy
multiplied by ``f_ea``. It returns the profiles in the layout of ``data_generation.build_library.load_reference`` (x, u, V, T, Y_<species>)
and the true parameters {"Ea": ..., "pCurv": ...} of the perturbed flame (pCurv = sim.L[0], the pressure curvature Lambda, an output of the
solver). ``solvers/draws.make_case_file(..., perturb=(1.0, f_ea))`` uses it for Case 3.
"""
import argparse
import os
import sys

import numpy as np

import cantera as ct

ct.use_legacy_rate_constants(False)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SPECIES = ("O2", "H2O", "CH4", "CO2", "N2")  # column order of Ys.npy (mechanism order), as in data_generation.build_library.CASES["case3"]
EA_TRUE = 8.368e7  # J/kmol, as used by main_ctf_pre_inv.py
_CACHE = {}


def solve_case3(f_ea, n_grid=501, length=0.02, phi=0.8, mech="1S_CH4_MP1.yaml"):
    key = (round(float(f_ea), 6), n_grid)
    if key in _CACHE:
        return _CACHE[key]
    gas = ct.Solution(os.path.join(ROOT, mech))
    gas.TP = 300.0, ct.one_atm
    gas.set_equivalence_ratio(phi, "CH4:1.0", "O2:1.0, N2:3.76")
    if f_ea != 1.0:
        r = gas.reaction(0)
        r.rate = ct.ArrheniusRate(r.rate.pre_exponential_factor, r.rate.temperature_exponent, r.rate.activation_energy * f_ea)
        gas.modify_reaction(0, r)
    ea = float(gas.reaction(0).rate.activation_energy)
    sim = ct.CounterflowPremixedFlame(gas, grid=np.linspace(0, length, n_grid))
    sim.reactants.mdot = 1.0
    sim.reactants.T = 300.0
    sim.reactants.X = gas.X
    sim.products.mdot = 1.0
    sim.products.T = 300.0
    sim.products.X = "N2:1"
    sim.boundary_emissivities = 0.0, 0.0
    sim.radiation_enabled = False
    sim.set_initial_guess(equilibrate=False)
    sim.solve(0, refine_grid=False)
    names = list(gas.species_names)
    ref = {"x": np.asarray(sim.grid), "u": np.asarray(sim.velocity), "V": np.asarray(sim.spread_rate), "T": np.asarray(sim.T)}
    Y = np.asarray(sim.Y)  # (n_species, n_points)
    for s in SPECIES:
        ref["Y_" + s] = np.ascontiguousarray(Y[names.index(s)])
    true = {"Ea": ea, "pCurv": float(sim.L[0])}
    _CACHE[key] = (ref, true)
    return ref, true


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--factors", type=float, nargs="+", default=[0.95, 1.05])
    a = ap.parse_args()
    d = os.path.join(ROOT, "counterflow_prem", "ref_solution", "results", "1S_CH4_MP1", "p1.00_phi0.80", "data")
    ref, true = solve_case3(1.0)
    if a.check and os.path.isdir(d):
        stored = {k: np.load(os.path.join(d, k + ".npy")) for k in ("x", "u", "V", "T", "pCurv")}
        print("Lambda: solved %.4f, stored %.4f" % (true["pCurv"], float(stored["pCurv"])))
        for k in ("x", "u", "V", "T"):
            print(f"max |{k} solved - stored| = {np.abs(ref[k] - stored[k]).max():.3g} (range {np.ptp(stored[k]):.3g})")
    print("Ea = %.6g J/kmol, Lambda = %.4f" % (true["Ea"], true["pCurv"]))
    for f in a.factors:
        r, t = solve_case3(f)
        print("factor %.2f: Ea %.6g, Lambda %.4f (%+.2f %%), T_max %.1f, u(0) %.4f" % (f, t["Ea"], t["pCurv"], (t["pCurv"] / true["pCurv"] - 1) * 100, r["T"].max(), r["u"][0]))


if __name__ == "__main__":
    main()
