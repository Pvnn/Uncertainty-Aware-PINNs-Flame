# data_generation: noisy observation library (Module 1)

Turns clean reference profiles into realistic sensor data: gradient-dependent noise, sparse
non-uniform sensors, and an option to hide fields. Output goes to `data/noisy/`.
numpy only (no torch).

## Files
| File | What it does |
|---|---|
| `noise_models.py` | Gaussian / Laplace noise with std `sigma(x) = level*max(|f(x)|, floor_frac*max|f|) + alpha*|dT/dx|` |
| `sensor_grids.py` | Non-uniform sensor masks, fixed seed per mask |
| `build_library.py` | Builds the library and `manifest.csv`; `--verify` regenerates and compares; `load_dataset()` |
| `tests/` | Unit tests (`python -m pytest data_generation/tests`) |

## Build, check, test (from the repo root)
```powershell
python -m data_generation.build_library                 # Case 1 (32) + Case 3 (24) + data/noisy/manifest.csv
python -m data_generation.build_library --case case3    # one case; manifest keeps the other case's rows
python -m data_generation.build_library --verify        # regenerate every file from the manifest, must print "all identical"
                                                        # (files that differ only by floating-point rounding, <= 1e-12, are listed and pass)
python -m data_generation.build_library --hide u --out data/noisy_Tonly --case case1   # partial observability: T only
python -m pytest data_generation/tests -q
```
`--sample` (3 Case 1 files) and `--hide` replace that case's rows in the `--out` manifest; use a separate `--out` for variants.

## Library
| | Case 1 (`data/noisy/case1/`) | Case 3 (`data/noisy/case3/`) |
|---|---|---|
| Flame | simplified freely propagating, p = 1 atm, T_in = 298 K, phi = 0.46 | counterflow premixed, 1-step CH4, p = 1 atm, phi = 0.8 |
| Reference | `freely_prop_simple/ref_solution/results/p1.00_T298_phi0.46/data` (10000 pts, [0, 1.5] mm) | `counterflow_prem/ref_solution/results/1S_CH4_MP1/p1.00_phi0.80/data` (501 pts, [0, 0.02] m) |
| Observed fields | `T`, `u` | `u`, `V`, `T`, `Y_O2`, `Y_H2O`, `Y_CH4`, `Y_CO2`, `Y_N2` |
| N_obs | 10, 15, 25, 50 | 16, 25, 50 |
| Files | 2 noise types x 4 levels x 4 = 32 | 2 x 4 x 3 = 24 |
| `true_params` | `sL` 0.34354, `lam` 0.026, `Ea` 1.214172e5 | `pCurv` (Lambda) -13646.1, `Ea` 8.368e7 (J/kmol) |
| `floor_frac` | 0 (T, u never near zero) | 0.05 |

File names: `<case>_<gaussian|laplace>_n<01|02|05|10>_obs<N>.npz`.

`manifest.csv` columns: `file, case, noise_type, noise_level, n_obs, noise_seed, mask_seed, gamma,
floor_frac, uniform_frac, observed_fields, hidden_fields, reference, data_sha256`. `file` is relative
to `data/noisy/`; field lists are `|`-separated. A mask is identified by (`case`, `n_obs`, `mask_seed`).

## Loading a file
Every array is 1-D, shape `(N_obs,)`, one key per field (no stacking). With the helper:
```python
from data_generation.build_library import load_dataset
d = load_dataset("data/noisy/case3/case3_gaussian_n05_obs16.npz")
d["x"], d["idx"]           # sensor positions (m), indices into the reference grid
d["fields"]["T"]           # noisy observations, one entry per observed field
d["clean"]["T"]            # true values at the sensors
d["sigma"]["T"]            # noise std used at each sensor
d["meta"]["true_params"]   # e.g. {"pCurv": -13646.1, "Ea": 8.368e7}
```
Or plain numpy, no project code:
```python
import json, numpy as np
d = np.load("data/noisy/case1/case1_gaussian_n05_obs25.npz")
d["x"], d["T"], d["T_clean"], d["sigma_T"], d["idx"]
meta = json.loads(str(d["meta"]))   # seeds, settings, observed_fields, true_params
```
Field names match the shared harness (`T`, `u`, `Y_O2`, ...), so it works on the arrays directly:
```python
from utils import harness as H
H.evaluate_fields({"T": d["T"]}, {"T": d["T_clean"]})   # noise size as relative L2 %
```
Use in the Case 1 inverse PINN (run from `freely_prop_simple/src`):
```powershell
python main_free_simple_inv.py --data_file ..\..\data\noisy\case1\case1_gaussian_n05_obs25.npz
```

## Noise model
```
sigma(x) = level * max(|f(x)|, floor_frac * max|f|)  +  alpha * |dT/dx|
alpha    = gamma * level * mean(|f|) / max|dT/dx|,     gamma = 1
```
- Away from the flame front this is relative noise of size `level` (1, 2, 5, 10 %), the same
  definition as the Phase 1 script and the paper.
- In the front the second term adds up to `gamma * level * mean(|f|)`: for Case 1 T at the
  10 % level the std peaks at about 28 % of the local T.
- Every field uses the temperature-gradient shape (probe-position error tracks the T front).
- Laplace noise has the same std as Gaussian (scale b = sigma / sqrt 2), with heavier tails.
- Why the base is relative, not a constant: a constant floor sized to mean(|T|) put about 100 %
  noise on the 298 K inlet at the 10 % level.
- Why `floor_frac` (Case 3): purely relative noise gives sigma ~ 0 where a field is ~ 0 (species
  on the burnt or fresh side, u at the stagnation point, V at the edges), i.e. a perfect sensor
  exactly where real ones are worst. With 0.05, a sensor's noise base is never below 5 % of that
  field's peak. Case 1 keeps 0 so its files are unchanged.
- No clipping: at high levels noisy species can be slightly below 0 or Y_N2 above 1. Clipping
  would bias the data.

## Sensor masks
Density `uniform_frac + (1 - uniform_frac) * |dT/dx| / max|dT/dx|` with `uniform_frac = 0.3`, sampled by
stratified inverse-CDF (one sensor per equal-probability band, random position inside the band).
Inlet and outlet are always included. Case 1 sensors in the 0.2-0.6 mm front: 3/10, 6/15, 9/25, 20/50
(uniform spacing would give about 27 %). All files of a case with the same N_obs share one mask, so
noise types and levels are compared on identical sensor positions.

## Seeds
| | Case 1 | Case 3 |
|---|---|---|
| Mask | 1000 + N_obs | 3000 + N_obs |
| Noise | 20000 + 1000*type + 10*N_obs + level% | 30000 + 1000*type + 10*N_obs + level% |

type 0 = gaussian, 1 = laplace; e.g. Case 1 gaussian 5 % N_obs 25 = 20255. Each field gets an
independent stream from that seed (`numpy SeedSequence.spawn`). Seeds are in both the file `meta`
and the manifest.

## Partial observability
`--hide` (or `hidden=` in `make_dataset`) removes fields before any noise is drawn; hidden fields are
absent from the file and listed in `meta["hidden_fields"]`. OH, O and H are always hidden, as the
Week 1 brief asks. Neither Case 1 (no species) nor Case 3 (1-step mechanism: O2, H2O, CH4, CO2, N2)
contains them, so this is a no-op for both; it takes effect with a detailed mechanism. Useful
variants: `--hide u` for T-only Case 1 data, `--hide Y_O2 Y_H2O Y_CH4 Y_CO2 Y_N2` for Case 3 without species.
