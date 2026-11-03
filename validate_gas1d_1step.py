"""
Validation script for Gas1D_1stepIr (1-step irreversible reaction kinetics subclass).
Verifies:
  1. Forward rate constant (k_f) vs Cantera
  2. Reverse rate constant (k_r == 0)
  3. Net rate of progress (RoP) vs Cantera
  4. Molar species net production rates (omega_dot) vs Cantera
  5. Mass species net production rates (omega_dot_mass) vs Cantera
  6. Heat release rate (omegaT_dot) vs Cantera
  7. Inverse mode: autograd gradient backprop for inferred activation energy (Eas)
Across a 69-point temperature sweep from 300 K to 2000 K (p = 1 atm, phi = 0.8).
"""
import sys
import os
import numpy as np
import torch
import cantera as ct
import deepxde as dde

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.gas1d import Gas1D_1stepIr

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

# composition progress variable along T grid
c = (T_GRID - T_GRID[0]) / (T_GRID[-1] - T_GRID[0])
Y_GRID = Y_u[None, :] + c[:, None] * (Y_b - Y_u)[None, :]

# Cantera reference values
ref = {
    "k_f": [],
    "RoP": [],
    "omega_mole": [],
    "omega_mass": [],
    "HRR": [],
}
for T, Y in zip(T_GRID, Y_GRID):
    gas.TPY = T, P, Y
    ref["k_f"].append(gas.forward_rate_constants[0])
    ref["RoP"].append(gas.net_rates_of_progress[0])
    ref["omega_mole"].append(gas.net_production_rates)
    ref["omega_mass"].append(gas.net_production_rates * gas.molecular_weights)
    ref["HRR"].append(gas.heat_release_rate)

ref = {k: np.array(v) for k, v in ref.items()}

# 1. Forward Mode Evaluation
class ForwardArgs:
    infer_paras = {}
    scales = {}

g1d_1step = Gas1D_1stepIr(gas, ForwardArgs())
T_t = torch.tensor(T_GRID, dtype=torch.float64).reshape(-1, 1)
Y_t = torch.tensor(Y_GRID, dtype=torch.float64)
N = len(T_GRID)

kf_pred = g1d_1step.cal_k_f(T_t, Y_t).detach().cpu().numpy().reshape(N)
kr_pred = g1d_1step.cal_k_r(T_t, Y_t).detach().cpu().numpy().reshape(N)
rop_pred = g1d_1step.cal_RoP(T_t, Y_t).detach().cpu().numpy().reshape(N)
omega_mole_pred = g1d_1step.cal_omega_dot(T_t, Y_t).detach().cpu().numpy().reshape(N, ns)
omega_mass_pred = g1d_1step.cal_omega_dot_mass(T_t, Y_t).detach().cpu().numpy().reshape(N, ns)
hrr_pred = g1d_1step.cal_omegaT_dot(T_t, Y_t).detach().cpu().numpy().reshape(N)

# Metrics calculation
def eval_diff(pred, true):
    scale = np.max(np.abs(true))
    mask = np.abs(true) > 1e-8 * scale
    if not np.any(mask):
        return 0.0, 0.0
    rel = np.abs(pred - true)[mask] / np.abs(true)[mask] * 100.0
    return float(np.max(rel)), float(np.mean(rel))

lines = [
    "================================================================================",
    "                Gas1D_1stepIr Kinetic & Reaction Rate Validation                ",
    "================================================================================",
    f"{'Property':<18}{'Max Rel Err %':>18}{'Mean Rel Err %':>18}{'Result':>12}",
    "-" * 68,
]

all_pass = True

# k_f
mx, mn = eval_diff(kf_pred, ref["k_f"])
ok = mx < TOL
all_pass &= ok
lines.append(f"{'k_f (forward rate)':<18}{mx:>18.4e}{mn:>18.4e}{'PASS' if ok else 'FAIL':>12}")

# k_r (must be exact 0.0)
kr_max = float(np.max(np.abs(kr_pred)))
kr_ok = kr_max == 0.0
all_pass &= kr_ok
lines.append(f"{'k_r (reverse rate==0)':<18}{kr_max:>18.4e}{kr_max:>18.4e}{'PASS' if kr_ok else 'FAIL':>12}")

# RoP
mx, mn = eval_diff(rop_pred, ref["RoP"])
ok = mx < TOL
all_pass &= ok
lines.append(f"{'RoP (rate of progress)':<18}{mx:>18.4e}{mn:>18.4e}{'PASS' if ok else 'FAIL':>12}")

# omega_dot (molar)
mx, mn = eval_diff(omega_mole_pred, ref["omega_mole"])
ok = mx < TOL
all_pass &= ok
lines.append(f"{'omega_dot (molar)':<18}{mx:>18.4e}{mn:>18.4e}{'PASS' if ok else 'FAIL':>12}")

# omega_dot_mass (mass)
mx, mn = eval_diff(omega_mass_pred, ref["omega_mass"])
ok = mx < TOL
all_pass &= ok
lines.append(f"{'omega_dot_mass (mass)':<18}{mx:>18.4e}{mn:>18.4e}{'PASS' if ok else 'FAIL':>12}")

# omegaT_dot (heat release rate)
mx, mn = eval_diff(hrr_pred, ref["HRR"])
ok = mx < TOL
all_pass &= ok
lines.append(f"{'omegaT_dot (HRR)':<18}{mx:>18.4e}{mn:>18.4e}{'PASS' if ok else 'FAIL':>12}")

# 2. Inverse Mode Autograd Test (reaction zone with fuel & oxidizer reacting)
class InverseArgs:
    infer_paras = {"Eas": [8.3680e7]}
    scales = {"Eas": [1e-8]}

g1d_inv = Gas1D_1stepIr(gas, InverseArgs())
dev = g1d_inv.Eas_infe_s[0].device

mid_idx = len(T_GRID) // 2
T_sample = torch.tensor([[T_GRID[mid_idx]]], dtype=torch.float64, device=dev)
Y_sample = torch.tensor(np.array([Y_GRID[mid_idx]]), dtype=torch.float64, device=dev)

omega_sample = g1d_inv.cal_omega_dot(T_sample, Y_sample)
loss = torch.sum(omega_sample ** 2)
loss.backward()

ea_var = g1d_inv.Eas_infe_s[0]
grad_val = abs(float(ea_var.grad.item())) if ea_var.grad is not None else 0.0
inv_ok = (grad_val > 0.0) and np.isfinite(grad_val)
all_pass &= inv_ok
lines.append(f"{'Eas autograd grad':<18}{grad_val:>18.4e}{'non-zero':>18}{'PASS' if inv_ok else 'FAIL':>12}")

lines.append("-" * 68)
lines.append(f"Overall: {'PASS' if all_pass else 'FAIL'} (all errors < {TOL}%, autograd verified)")
lines.append(f"T sweep: {T_GRID[0]:.0f}-{T_GRID[-1]:.0f} K, {N} points, p = 1 atm, phi = 0.8")
lines.append(f"Cantera {ct.__version__}, torch {torch.__version__}")
lines.append("================================================================================")

output_text = "\n".join(lines)
print(output_text)

with open("validate_gas1d_1step_output.txt", "w") as f:
    f.write(output_text + "\n")
