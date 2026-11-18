# data_generation: noisy observation library (Module 1)

Turns the clean Case 1 reference profile into realistic sensor data: gradient-dependent
noise, sparse non-uniform sensors, and an option to hide fields. Output goes to `data/noisy/`.
numpy only (no torch).

## Files
| File | What it does |
|---|---|
| `noise_models.py` | Gaussian / Laplace noise with std `sigma(x) = level*|f(x)| + alpha*|dT/dx|` |
| `sensor_grids.py` | Non-uniform sensor masks for N_obs = 10, 15, 25, 50, fixed seed per mask |
| `build_library.py` | Builds the 32-file library and `manifest.csv`; `--verify` regenerates and compares |
| `tests/` | Unit tests (`python -m pytest data_generation/tests`) |

## Build, check, test (from the repo root)
```powershell
python -m data_generation.build_library            # 32 files + data/noisy/manifest.csv
python -m data_generation.build_library --verify   # regenerate every file from the manifest, must print "all identical"
python -m data_generation.build_library --sample   # only the 3 sample files
python -m data_generation.build_library --hide u --out data/noisy_Tonly   # partial observability: T only
python -m pytest data_generation/tests -q
```
Note: `--sample` and `--hide` rewrite `manifest.csv` in their `--out` folder; use a separate `--out` for variants.

## Library
One `.npz` per (noise type, noise level, N_obs) = 2 x 4 x 4 = 32 files in `data/noisy/case1/`:
`case1_<gaussian|laplace>_n<01|02|05|10>_obs<10|15|25|50>.npz`.
Source: `freely_prop_simple/ref_solution/results/p1.00_T298_phi0.46/data` (the Case 1 inverse flame,
p = 1 atm, T_in = 298 K, phi = 0.46). Observed fields: T and u, the same as the Case 1 inverse script.

`manifest.csv` columns: `file, case, noise_type, noise_level, n_obs, noise_seed, mask_seed, gamma,
uniform_frac, observed_fields, hidden_fields, reference, data_sha256`.

## Loading a file (plain numpy, no project code)
```python
import json, numpy as np
d = np.load("data/noisy/case1/case1_gaussian_n05_obs25.npz")
d["x"]                       # sensor positions (m), shape (N_obs,)
d["T"], d["u"]               # noisy observations
d["T_clean"], d["u_clean"]   # true values at the sensors
d["sigma_T"], d["sigma_u"]   # noise std used at each sensor
d["idx"]                     # indices into the 10000-point reference grid
meta = json.loads(str(d["meta"]))   # seeds, settings, true_params {sL, lam, Ea}
```
Field names match the shared harness, so it works on the arrays directly:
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
sigma(x) = level * |f(x)|  +  alpha * |dT/dx|,     alpha = gamma * level * mean(|f|) / max|dT/dx|
```
- Away from the flame front this is relative noise of size `level` (1, 2, 5, 10 %), the same
  definition as the Phase 1 script and the paper.
- In the front the second term adds up to `gamma * level * mean(|f|)` (gamma = 1): for T at the
  10 % level the std peaks at about 28 % of the local T.
- The same gradient shape is used for u (probe-position error tracks the temperature front).
- Laplace noise has the same std as Gaussian (scale b = sigma / sqrt 2), with heavier tails.
- Why the floor is relative, not a constant: a constant floor sized to mean(|T|) put about 100 %
  noise on the 298 K inlet at the 10 % level.

## Sensor masks
Density `uniform_frac + (1 - uniform_frac) * |dT/dx| / max|dT/dx|` with `uniform_frac = 0.3`, sampled by
stratified inverse-CDF (one sensor per equal-probability band, random position inside the band).
Inlet and outlet are always included. Seed per mask = 1000 + N_obs. Sensors in the 0.2-0.6 mm
front: 3/10, 6/15, 9/25, 20/50 (uniform spacing would give about 27 %). All files with the same
N_obs share one mask, so noise types and levels are compared on identical sensor positions.

## Seeds
- Mask: `1000 + N_obs`.
- Noise: `20000 + 1000*type + 10*N_obs + level%` (type 0 = gaussian, 1 = laplace), e.g. gaussian
  5 % N_obs 25 = 20255. T and u get independent streams from that seed (`numpy SeedSequence.spawn`).

## Partial observability
`--hide` (or `hidden=` in `make_dataset`) removes fields before any noise is drawn.
OH, O and H are always hidden, as the Week 1 brief asks. Case 1 is the simplified flame and has
no species, so for Case 1 this is a no-op; it takes effect on Case 2/3 profiles. For Case 1 the
useful version is `--hide u` (T-only data); the inverse script then fits T alone.
