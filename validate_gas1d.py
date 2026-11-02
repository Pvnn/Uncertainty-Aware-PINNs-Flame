import sys, os
import numpy as np
import torch
import cantera as ct

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.gas1d import Gas1D

P = 101325.0
TOL = 0.1  # percent
T_GRID = np.linspace(300.0, 2000.0, 69)

gas = ct.Solution("1S_CH4_MP1.yaml")
gas.transport_model = "mixture-averaged"
ns = gas.n_species

# unburnt (phi=0.8) and burnt compositions
gas.TP = 300.0, P
gas.set_equivalence_ratio(0.8, "CH4:1.0", "O2:1.0, N2:3.76")
Y_u = gas.Y.copy()
gas.equilibrate("HP")
Y_b = gas.Y.copy()

# composition changes with T (progress variable) so omega_dot sees mixtures
c = (T_GRID - T_GRID[0]) / (T_GRID[-1] - T_GRID[0])
Y_GRID = Y_u[None, :] + c[:, None] * (Y_b - Y_u)[None, :]

# Cantera reference
ref = {k: [] for k in ["cp", "h", "mu", "lam", "omega"]}
for T, Y in zip(T_GRID, Y_GRID):
    gas.TPY = T, P, Y
    ref["cp"].append(gas.cp_mass)
    ref["h"].append(gas.enthalpy_mass)
    ref["mu"].append(gas.viscosity)
    ref["lam"].append(gas.thermal_conductivity)
    ref["omega"].append(gas.net_production_rates * gas.molecular_weights)  # kg/m3/s
ref = {k: np.array(v) for k, v in ref.items()}

# Gas1D (torch)
g1d = Gas1D(gas)
T_t = torch.tensor(T_GRID, dtype=torch.float64).reshape(-1, 1)
Y_t = torch.tensor(Y_GRID, dtype=torch.float64)
N = len(T_GRID)

def call(fn):
    try:
        out = fn(T_t, Y_t)
    except Exception:
        out = fn(T_t.float(), Y_t.float())
    return out.detach().cpu().numpy().reshape(N, -1).squeeze()

mine = {
    "cp": call(g1d.cal_cp),
    "h": call(g1d.cal_h),
    "mu": call(g1d.cal_mu),
    "lam": call(g1d.cal_lam),
    "omega": call(g1d.cal_omega_dot_mass).reshape(N, ns),
}

names = {"cp": "c_p", "h": "h", "mu": "mu", "lam": "lambda", "omega": "omega_dot"}
lines = [f"{'Property':<12}{'max rel err %':>16}{'mean rel err %':>18}{'result':>10}"]
all_pass = True
for k in ["cp", "h", "mu", "lam", "omega"]:
    a, b = mine[k].reshape(ref[k].shape), ref[k]
    scale = np.max(np.abs(b))
    mask = np.abs(b) > 1e-8 * scale  # skip near-zero reference values
    rel = np.abs(a - b)[mask] / np.abs(b)[mask] * 100
    ok = rel.max() < TOL
    all_pass &= ok
    lines.append(f"{names[k]:<12}{rel.max():>16.4e}{rel.mean():>18.4e}{'PASS' if ok else 'FAIL':>10}")

lines.append(f"\nOverall: {'PASS' if all_pass else 'FAIL'} (target < {TOL}%)")
lines.append(f"T sweep: {T_GRID[0]:.0f}-{T_GRID[-1]:.0f} K, {N} points, p = 1 atm, phi = 0.8")
lines.append(f"Cantera {ct.__version__}, torch {torch.__version__}")
text = "\n".join(lines)
print(text)
with open("validate_gas1d_output.txt", "w") as f:
    f.write(text + "\n")