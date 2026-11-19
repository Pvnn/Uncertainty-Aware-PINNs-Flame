# RESULTS: Week 1, Module 1 (Gopika): noisy dataset library

Branch: `phase2/gopika`

## What was built
- `data_generation/noise_models.py`, `sensor_grids.py`, `build_library.py`, unit tests, README.
- `data/noisy/case1/`: 32 files (gaussian, laplace) x (1, 2, 5, 10 %) x (N_obs 10, 15, 25, 50), plus `data/noisy/manifest.csv`.
- `freely_prop_simple/src`: new `--data_file` option so the Case 1 inverse script reads observations from a library file instead of drawing its own noise. Without the option the script behaves as before.

## Commands (repo root unless noted)
```powershell
python -m data_generation.build_library             # library + manifest
python -m data_generation.build_library --verify    # -> "verified 56 files: all identical"
python -m pytest data_generation/tests -q           # -> 43 passed
cd freely_prop_simple\src
python main_free_simple_inv.py --data_file ..\..\data\noisy\case1\case1_gaussian_n05_obs25.npz
python main_free_simple_inv.py --data_file ..\..\data\noisy\case1\case1_gaussian_n10_obs10.npz
```
Seeds: mask 1000 + N_obs; noise 20000 + 1000*type + 10*N_obs + level% (both listed per file in the manifest);
PINN training seed 42 (`utils/seed.py`).

## Acceptance checks
| Check | Result |
|---|---|
| Regenerating every file from `manifest.csv` gives identical data | PASS (`--verify`: 56/56 identical incl. Case 3, sha256 per file in the manifest) |
| Files load in the shared harness format without extra code | PASS: `np.load` only; field names (T, u) match `utils/harness.py`, e.g. `H.evaluate_fields({"T": d["T"]}, {"T": d["T_clean"]})` |
| Unit tests: shapes, fixed-seed reproducibility, noise grows with gradient | PASS, 43 tests |

## Step 5: Case 1 inverse baseline on noisy data
Settings otherwise unchanged from Phase 1 (30000 Adam steps, 1001 collocation points, initial s_L 0.4, lambda 0.03, E_a 1.5e5).
True values: s_L 0.34354 m/s, lambda 0.026 W/(m K), E_a 121417 J/mol.

| Dataset | s_L | lambda | E_a | T rel. L2 | Train time |
|---|---|---|---|---|---|
| Gaussian 5 %, N_obs 25 | +2.10 % | +10.70 % | +0.76 % | 1.89 % | 179.5 s |
| Gaussian 10 %, N_obs 10 | +7.24 % | -14.24 % | -2.46 % | 2.97 % | 170.6 s |
| Gaussian 5 %, N_obs 25, repeated on laptop | +2.16 % | +10.64 % | +0.76 % | 1.93 % | 309.7 s (laptop) |
| Phase 1 reference: 2 % relative noise, 10 uniform points | -2.27 % | -0.70 % | +0.71 % | 0.44 % | 325.7 s (laptop) |

Cross-machine check: the 5 % / N_obs 25 run repeated on the laptop (Windows, i5-11320H, 8 GB, CPU only) agrees
with the cloud run to within 0.06 percentage points on every parameter, so `--data_file` works on Windows and
the result does not depend on the machine beyond floating-point noise.

Both runs converge and the inferred values are physically sensible, so the data is usable. Error grows with
noise and with fewer sensors, as expected. lambda is the least identifiable parameter (also the largest error
in the paper's Table 6 at 2 % noise: 3.14 %); E_a stays within 2.5 % even at 10 % noise with 10 sensors.
These runs are the motivation for Modules 3-4: the point estimates alone give no sign that lambda is off by 10-14 %.

Hardware for the two step-5 runs: cloud Linux container, Intel Xeon @ 2.30 GHz, 2 vCPUs, 7 GB RAM, CPU only;
Python 3.13, torch 2.15.0, DeepXDE 1.15.1, numpy 2.5.3. Single run each (seed 42).

## Case 3 datasets (follow-up, requested in the PR #5 review)
Spec from Pavan: the 501-point p = 1 atm, phi = 0.8 counterflow reference `counterflow_prem` trains on;
observe u, V, T and the five species; 16 sensors (plus 25 and 50) on [0, 0.02] m; same format;
true Lambda = -13,646, E_a = 8.368e7.

- `data/noisy/case3/`: 24 files (gaussian, laplace) x (1, 2, 5, 10 %) x (N_obs 16, 25, 50), rows added to
  the same `manifest.csv`. `--verify`: 56/56 identical (Case 1 + Case 3).
- Species, u and V cross or touch zero, so Case 3 uses `floor_frac = 0.05`:
  `sigma_floor = level * max(|f|, 0.05 * max|f|)`. Without it, sigma ~ 0 on the burnt/fresh sides
  (Pavan's review question). Case 1 keeps `floor_frac = 0`; its 32 files are unchanged (same sha256).
- New `load_dataset(path)` in `build_library.py` returns x, idx, fields, clean, sigma and meta.
- Tests: 43 passed (8 new: floor, loader, species split, manifest merge, real Case 3 reference, rounding tolerance).
- Cross-platform: on Windows 2 of the 24 Case 3 Laplace files regenerate with last-digit differences
  (numpy draws Laplace noise through log(), and the Windows and Linux maths libraries differ in the last bit
  for a few inputs). `--verify` now accepts relative differences up to 1e-12 and reports them separately;
  anything larger, a changed sensor position, or a file edited after the manifest was written still fails.
- The Case 3 inverse PINN has not been run on these files here; Pavan's `fast_pinn` hook is the
  consumer.

## Design choices to confirm with the team
- **Noise floor**: implemented as relative noise, `sigma = level*|f(x)| + alpha*|dT/dx|`, not a constant
  `sigma_floor`. A constant floor sized to mean |T| gave about 100 % noise at the 298 K inlet at the 10 % level.
  Away from the front the levels match the paper's definition; in the front the std rises to about 2.8x (gamma = 1).
- **OH / O / H hiding**: implemented as a general `hidden` list (OH, O, H always hidden). Case 1 has no species,
  so it is a no-op there; `--hide u` gives T-only Case 1 data.
- **File format**: one self-describing `.npz` per dataset (observations, clean values, per-point sigma,
  grid indices, JSON metadata). Amritha: please confirm this works for `conformal.py`.
