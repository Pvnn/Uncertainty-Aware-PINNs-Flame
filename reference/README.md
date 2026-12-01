# reference: classical reference for Case 1 (G5)

| File | What it does |
|---|---|
| `case1_solver.py` | The Case 1 reference solver (`ref_free_simple.py`) as a function `(lambda, Ea) -> (sL, T(x), u(x))`. Line-for-line port; reproduces the stored reference bit for bit. Uses numba if installed (0.014 s/solve), else plain Python (0.6 s/solve). |
| `case1_lsq.py` | Weighted least squares in log-parameters + Gauss-Newton (Jacobian) covariance; 90 % intervals; sL by the delta method. |
| `time_solvers.py` | Times one forward solve of the Case 1 solver and the Case 3 Cantera counterflow solver. |
| `lsq_case1.csv` | Fits for `case1_gaussian_n05_obs25_s0001..s0003` and `case1_gaussian_n02_obs50_s0001` (one row per parameter). |
| `lsq_case1_all.csv`, `lsq_case1_summary.csv` | All 480 noisy Case 1 draws (12 configurations x 40 cases) and coverage per configuration. |

```powershell
pip install numba                       # optional, 40x faster
python -m reference.time_solvers
python -m reference.case1_lsq data/draws/case1_gaussian_n05_obs25_s0001.npz data/draws/case1_gaussian_n05_obs25_s0002.npz data/draws/case1_gaussian_n05_obs25_s0003.npz --out reference/lsq_case1.csv --check-step
```
Data files come from `for_Gopika.zip` (`data/draws/`), loaded with `data_generation.build_library.load_dataset`.

## Model and method
- Parameters `theta = (lambda, Ea)`. The flame speed is not a free parameter of the physics: it is the eigenvalue the
  shooting solver finds for given (lambda, Ea), so its interval is propagated with the delta method.
  (The PINN infers sL, lambda and Ea as three free unknowns.)
- Residuals `(y - f(theta)) / sigma` over the observed fields (T and u), with `sigma` the per-sensor noise std stored in
  each file, i.e. the noise model is known. Covariance `(J^T J)^-1` in log-parameters, mapped to natural units.
- Start from the PINN's initial guess (lambda 0.03, Ea 1.5e5). `scipy.optimize.least_squares` (trf), about 60 solves per fit.
- Finite-difference step 1e-2 in log-theta. The solver's profile has up to ~10 K of round-off jitter in the last 0.3 mm
  (the shooting diverges downstream; the stored reference has the same jitter); with smaller steps it dominates the
  derivative. `--check-step` recomputes with step 5e-3: standard deviations change by 0.6-2 %.

## Results
Forward solve (cloud Xeon 2.3 GHz): Case 1 0.55-0.69 s plain Python, 0.014 s numba. Case 3 Cantera 1.4-1.6 s from the
initial guess, 0.16 s median restart with a changed Ea. Lambda is a Cantera output (eigenvalue `sim.L`, N/m^4): with
fixed inlet mass fluxes it is determined by Ea (about -1.4 % per +1 % Ea).

Least squares over all 12 Case 1 configurations x 40 cases (`lsq_case1_summary.csv`): 90 % coverage 0.775-0.95, and
in 35 of 36 (configuration, parameter) pairs the exact 95 % binomial interval contains 0.90; z-score sd 0.80-1.22.
Example G5-25: coverage sL 0.875, lambda 0.825, Ea 0.900; mean half-width 2.0 %, 3.3 %, 0.48 %.

Identifiability by observed field (least squares, G5-25, 40 cases), mean |error| / 90 % half-width:

| observed | sL | lambda | Ea |
|---|---|---|---|
| T and u | 1.0 / 2.0 % | 1.9 / 3.3 % | 0.25 / 0.48 % |
| T only | 54 / 85 % | 52 / 83 % | 8.5 / 12.5 % |
| u only | 1.1 / 2.1 % | 2.6 / 4.3 % | 0.27 / 0.57 % |

u carries the flame-speed information (u = sL at the inlet); with T alone sL and lambda trade off.

## Next (due Sat 5 Dec)
MCMC with the same solver and likelihood on the same files; Case 3 1-D grid posterior over Ea (Lambda derived).
