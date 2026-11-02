# RESULTS: Track 3 (Amritha): Gas1D validation, Case 2, shared harness

Branch: `repro/amritha`

## Environment
- CPU: 12th Gen Intel Core i5-12450H, RAM: 16 GB, no GPU (CPU only)
- Python 3.11, torch 2.15.0+cpu, Cantera 3.2.0, DeepXDE 1.15.1 (backend pytorch), numpy 2.4.6, scipy 1.17.1
- Windows, PowerShell, `DDE_BACKEND=pytorch`
- Random seed: not fixed. No seed is set in `freely_prop/src`, its configs or `utils`; weights use torch's default random init (`i_run=1` is a run index, not a seed). Exact repeats are not guaranteed, so a re-run may differ slightly from the numbers below. The only `np.random` use is observation noise in `configs/case_free.py` (lines 221-222), inactive here (`noise_level=0.0`).

## Fix needed for Cantera 3.x
`utils/gas1d.py` used `reactant_stoich_coeffs3` / `product_stoich_coeffs3`, which Cantera 3.2 removed.
Replaced with `reactant_stoich_coeffs` / `product_stoich_coeffs` (same shape, (n_species, n_reactions) = (5, 1)).
Commit `ccd65b5`. Anyone on Cantera 3.x needs this.

## 1. Gas1D vs Cantera validation
Run: `python validate_gas1d.py` (repo root). Output: `validate_gas1d_output.txt`.
Sweep 300 to 2000 K, 69 points, 1 atm, phi = 0.8, composition from unburnt to burnt. Target: below 0.1 %.

| Property | Max rel. error % | Mean rel. error % | Result |
|---|---|---|---|
| c_p | 4.2e-14 | 1.2e-14 | PASS |
| h | 6.0e-13 | 7.6e-14 | PASS |
| mu | 1.1e-12 | 2.7e-13 | PASS |
| lambda | 1.7e-12 | 4.2e-13 | PASS |
| omega_dot | 3.7e-13 | 6.4e-14 | PASS |

Scope: the base `Gas1D` class on the 1-step CH4 mechanism. Training uses the subclass `Gas1D_1stepIr`,
which overrides the rate functions; its rate terms were not tested separately.

## 2. Case 2 (freely propagating flame, forward problem)
Commands (run from each script's own folder, relative paths):
```
cd freely_prop\ref_solution ; python ref_free.py      # reference sL = 0.28021 m/s
cd ..\src                   ; python main_free.py     # 3 stages, 30000 iterations in stage 3
```
Settings: p = 1 atm, phi = 0.8, T_in = 300 K, length 2.5 mm, mechanism 1S_CH4_MP1.

Training time (CPU): stage 1 (5000 steps) 32 s; stage 2 (1000 steps) 2836 s; stage 3 (30000 steps) 9836 s.
Total 12705 s (about 3.5 h). Best checkpoint at step 27800 (train loss 5.89e-06, test loss 7.31e-06).

Final relative L2 error:

| T | Y_O2 | Y_H2O | Y_CH4 | Y_CO2 | Y_N2 | u | rho |
|---|---|---|---|---|---|---|---|
| 0.177 % | 0.159 % | 0.217 % | 0.192 % | 0.216 % | 0.018 % | 0.155 % | 0.290 % |

s_L inferred: reference 0.28021, final 0.27977, error -0.156 % (metrics.txt).

Accuracy by stage (T / u L2 error): stage 1 3.97 % / 117.8 %, stage 2 3.52 % / 22.6 %, final 0.18 % / 0.16 %.

Notes:
- MAPE (H2O, CO2) and R2 (N2) in metrics.txt are misleading: the reference is near zero or nearly constant. Use L2.
- The tracked reference files in `ref_solution/results` were regenerated locally with Cantera 3.2 and not committed.
- Model checkpoints are git-ignored (`models/`); final model: `models/model_last-30000.pt` in the run folder.
- Run folder: `freely_prop/results/1S_CH4_MP1/p1.00_phi0.80/forward/dmn100_bdr4_T2.5e-3_x1.6e3_x-1.3e-3_sL6.0e-1/1/`

## 3. Shared harness
`utils/harness.py`, documented in `utils/HARNESS_README.md`.
Run: `python utils\harness.py <run_dir> --true sL=0.28021`
End-to-end check on the Case 2 run: per-field L2 and L1 match metrics.txt to 4 decimals for all 8 fields.
The s_L error from parameters_history.csv is -0.157 % (the CSV keeps 5 significant digits) vs -0.156 % in metrics.txt.
Not yet tested on a real model: `save_checkpoint` / `load_checkpoint` (only the file naming was tested).