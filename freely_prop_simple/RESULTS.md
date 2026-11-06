# RESULTS: Track 1 (Gopika): Case 1, simplified freely propagating flame

Branch: `repro/gopika`

## Environment
- CPU: 11th Gen Intel Core i5-11320H @ 3.20 GHz, RAM: 8 GB, no GPU (CPU only)
- Lenovo laptop, Windows, PowerShell
- Python 3.13 (venv), torch 2.15.0 (CPU), DeepXDE 1.15.1 (backend pytorch), Cantera 3.2.0, numpy 2.5.4, scipy 1.18.1, matplotlib 3.11.2
- `DDE_BACKEND=pytorch`, `PYTHONPATH=<repo root>` (the scripts import `utils.*`)
- Random seed: **42**, set with `utils/seed.py` at the start of `main()`, before the observation noise is drawn. Each run folder holds `seed.txt`.

## Code changes (this branch)
- `ref_solution/ref_free_simple.py`: inlet conditions were hard-coded to T = 450 K, phi = 0.40, which is not the case the training scripts load. They are now command-line options (`--T_in`, `--phi`, `--p_atm`; defaults 298 K, 0.46, 1 atm). The solver itself is unchanged.
- `src/main_free_simple.py`, `src/main_free_simple_inv.py`: added `--seed` (default 42), call `set_seed` in `main()`, write `seed.txt`. No change to the network, sampling, loss or optimiser.

## Commands
Run from each script's own folder (relative paths).
```powershell
$env:DDE_BACKEND = "pytorch"
$env:PYTHONPATH = "<repo root>"
cd freely_prop_simple\ref_solution
python ref_free_simple.py --phi 0.42      # sL = 0.29293 m/s (forward case)
python ref_free_simple.py --phi 0.46      # sL = 0.34354 m/s (inverse case)
cd ..\src
python main_free_simple_inv.py            # inverse, seed 42
python main_free_simple.py                # forward, seed 42
```
The regenerated references match the copies already in the repo: s_L identical to all printed digits, max |dT| 2.6e-5 K (phi 0.42) and 9e-11 K (phi 0.46).

## Settings (repo defaults, not tuned)
| | Forward | Inverse |
|---|---|---|
| Flame | p = 1 atm, T_in = 298 K, phi = 0.42 | p = 1 atm, T_in = 298 K, phi = 0.46 |
| Unknowns | s_L (eigenvalue, initial 0.4) | s_L, lambda, E_a (initial 0.4, 0.03, 1.5e5) |
| Data | inlet BCs only, no observations | 10 observation points of T and u, **2 % Gaussian noise**, no BCs |
| Training | 1000-step warm-up + 30000 Adam steps | 30000 Adam steps |
| Collocation | 1001 domain points (Hammersley) | 1001 domain points (Hammersley) |

## Results

### Forward (phi = 0.42)
| Quantity | Value | Target | Result |
|---|---|---|---|
| T relative L2 error | **0.834 %** | < 1 % | PASS |
| s_L | 0.29304 vs 0.29293 m/s (+0.038 %) | | |

Other fields, relative L2: u 0.82 %, rho 1.55 %, Y_F 1.42 %, p 0.89 %, omega 7.32 %.

### Inverse (phi = 0.46)
| Parameter | True | Inferred | Error | Target | Result |
|---|---|---|---|---|---|
| s_L (m/s) | 0.34354 | 0.33574 | -2.27 % | < 3 % | PASS |
| lambda (W/(m K)) | 0.026000 | 0.025819 | -0.70 % | < 3 % | PASS |
| E_a (J/mol) | 1.21417e5 | 1.22270e5 | +0.71 % | < 3 % | PASS |

Reconstructed field, relative L2: T 0.44 %, u 1.98 %, rho 1.34 %, Y_F 0.80 %.
All three parameters settle within about 2000 steps and stay flat. Best model at step 24700.

### Training time (this laptop, CPU)
| Run | Time | Doc baseline |
|---|---|---|
| Forward | 252.5 s (warm-up 1.7 s + main 250.8 s) | ~1-2 min |
| Inverse | 325.7 s | ~2.5 min |

About 2x the baseline, expected for a laptop CPU.

## Notes
- s_L has the largest inverse error. This run uses the script default of 10 sparse points with 2 % noise, which is harder than a noise-free fit.
- The forward omega error (7.3 %) is larger than the others because omega is sharply peaked; it is not a target metric.
- Cross-checked with `utils/harness.py`: L2 for T, u, rho and all parameter errors agree with `metrics.txt` (to the CSV's 5 significant digits). The harness field list covers Case 2 names, so it skips Y_F, omega and p for Case 1.
- Checkpoints (`models/`) are git-ignored and not committed.

## Run folders
- Forward: `freely_prop_simple/results/p1.00_T298_phi0.42/forward/dmn1001_bdr4_T9.9e-4_x6.7e3_x0.0e0_sL4.0e-1/1/`
- Inverse: `freely_prop_simple/results/p1.00_T298_phi0.46/inverse/dmn1001_ob10-N2.0e-2_T9.2e-4_x6.7e3_x0.0e0_sL4.0e-1_lam3.0e-2_Ea1.5e5/1/`

Plots: `pics/fieldComp1_T.png` (predicted vs reference T) and `pics/parameter1_sL.png`, `parameter2_lambda.png`, `parameter3_Ea.png` (parameter history) in each run folder.
