# reference: classical reference for Case 1 and Case 3 (G5)

| File | What it does |
|---|---|
| `case1_solver.py` | The Case 1 reference solver (`ref_free_simple.py`) as a function `(lambda, Ea) -> (sL, T(x), u(x))`. Line-for-line port; reproduces the stored reference bit for bit. One addition to the stopping rule so that it also works for sL >= 0.5 (see below). Uses numba if installed (0.015-0.026 s/solve), else plain Python (0.6-2 s/solve). |
| `case1_lsq.py` | Weighted least squares in log-parameters + Gauss-Newton (Jacobian) covariance; 90 % intervals; sL by the delta method. |
| `case1_mcmc.py` | MCMC posterior (emcee) with the same solver and likelihood; 90 % credible intervals and convergence diagnostics. |
| `case3_ea_posterior.py` | Case 3: one-dimensional grid posterior over Ea with Cantera; Lambda derived as the solver's eigenvalue. |
| `check_perturbed.py` | Sign-off checks of the Case 1 solver at the shifted parameters (level 1 and level 2 corners); data checks for the files present in `data/draws_perturbed/`. |
| `test_case1_solver.py` | Tests: truth bit-identical to the stored reference; complete, monotone profile at all eight corners; sL > 0.5 stops. |
| `lsq_summary.py` | Merges new least-squares fits into `lsq_case1_all.csv` and rebuilds the coverage table. |
| `time_solvers.py` | Times one forward solve of the Case 1 solver and of the Case 3 Cantera counterflow solver. |
| `lsq_case1.csv` | Least-squares fits for `case1_gaussian_n05_obs25_s0001..s0003` and `case1_gaussian_n02_obs50_s0001`. |
| `lsq_case1_all.csv`, `lsq_case1_summary.csv` | All 520 noisy Case 1 draws (12 configurations; 60 cases for G5-25 and G5-50, 40 otherwise) and coverage per configuration. **Result in the paper; keep up to date with `lsq_summary.py`.** |
| `mcmc_case1.csv`, `mcmc_chains/` | MCMC results and thinned chains for the same four datasets as `lsq_case1.csv`. |
| `case3_ea_posterior.csv`, `case3_ea_posterior_grid_*.csv` | Case 3 posterior on `case3_gaussian_n05_obs25_s0001` and its grid (Ea, log-likelihood, density, Lambda). |
| `case3_ea_posterior_all.csv` | The same on all 40 Case 3 G5-25 datasets (coverage). |
| `perturbed_checks.csv` | Output of `check_perturbed.py`. |

## Setup and commands (repo root)
```powershell
pip install numba emcee          # numba: 40x faster Case 1 solves; emcee: MCMC
python -m reference.time_solvers
python -m reference.case1_lsq data/draws/case1_gaussian_n05_obs25_s0001.npz --out reference/lsq_case1.csv --check-step
python -m reference.case1_mcmc data/draws/case1_gaussian_n05_obs25_s0001.npz --out reference/mcmc_case1.csv
python -m reference.case3_ea_posterior data/draws/case3_gaussian_n05_obs25_s0001.npz --out reference/case3_ea_posterior.csv
python -m reference.check_perturbed
python -m reference.case1_lsq <new draws> --out new_fits.csv ; python -m reference.lsq_summary --add new_fits.csv
```
Case 3 needs `1S_CH4_MP1.yaml` in Cantera's data folder (main README). Data files are regenerated with `solvers/draws.py` (`data/draws/`, `data/draws_perturbed/`; see the main README).

## Case 1 model and likelihood (least squares and MCMC)
- Parameters `theta = (lambda, Ea)`. The flame speed is not a free parameter of the physics: it is the eigenvalue the
  shooting solver finds for given (lambda, Ea), so its interval comes from the delta method (least squares) or from the
  sL of each MCMC sample. (The PINN infers sL, lambda and Ea as three free unknowns.)
- Residuals `(y - f(theta)) / sigma` over the observed fields (T and u), with `sigma` the per-sensor noise std stored in
  each file, i.e. the noise model is known.
- Least squares: start from the PINN's initial guess (lambda 0.03, Ea 1.5e5), `scipy.optimize.least_squares`, about
  60 solves per fit. Covariance `(J^T J)^-1` in log-parameters, mapped to natural units.
- Finite-difference step 1e-2 in log-theta. The solver's profile has 10-25 K of round-off jitter beyond about 0.8-1.2 mm
  (the shooting diverges downstream; the stored reference has the same jitter); smaller steps let it dominate the
  derivative. `--check-step` recomputes with 5e-3: standard deviations change by 0.6-2 %. On Windows the estimates move
  by about 0.02 % against Linux for the same reason.
- MCMC: emcee, 16 walkers x 3000 steps, 1000 discarded, walkers started near the least-squares optimum; prior uniform in
  (log lambda, log Ea) on lambda in [0.005, 0.1], Ea in [6e4, 2.4e5] (does not bind). About 48 000 solves, 12.5 min per
  dataset on a 2.3 GHz Xeon.

## Case 3 model and likelihood (grid posterior)
- Cantera `CounterflowPremixedFlame` with the settings of `ref_ctf_pre.py` (501 fixed points, no refinement), single
  reaction's Ea replaced. Lambda (`sim.L`, N/m^4) is an eigenvalue fixed by the inlet mass fluxes, so Lambda = Lambda(Ea)
  (monotone; about -1.4 % per +1 % Ea). The posterior over Ea therefore gives Lambda as a derived quantity; the PINN
  instead infers Lambda and Ea as two independent unknowns, so the classical interval answers a narrower question.
- Every solve restarts from the same converged solution at the true Ea with tolerances rtol 1e-7, atol 1e-13, so the
  likelihood is a deterministic function of Ea (chained restarts leave a path dependence of about 4e-5 in Lambda). With
  these tolerances the solution at the true Ea differs from the stored reference (default tolerances) by 1.0 in Lambda
  (7e-5 relative) and at most 1.3 K in T, far below the noise.
- Gaussian likelihood with the stored per-sensor sigma, all eight fields; flat prior in Ea; coarse scan of +/-5 %, then 81
  points over +/-6 posterior sd. About 110 Cantera solves, 17 s per dataset.

## Expected widths if the assumptions change
`python -m reference.case1_design` computes the least-squares half-widths from the solver's Jacobian. With the pre-exponential
factor also unknown, the Ea half-width at 5 % noise and 25 sensors grows from 0.5 % to 11-17 %; with the fuel fraction of a
methane-air mixture, lambda stays the weakest parameter (about 15 %).

## Results
**Timing.** Case 1: 0.55-0.71 s per solve in plain Python, 0.014-0.016 s with numba (cloud Xeon, i5-11320H laptop);
0.026 s on a Ryzen laptop. Case 3: 1.4-1.7 s from the initial guess, 0.16-0.18 s per restart with a changed Ea.

**Least squares, all Case 1 configurations** (`lsq_case1_summary.csv`): 90 % coverage 0.775-0.975; in 41 of 42
(configuration, parameter) pairs the exact 95 % binomial interval contains 0.90 (exception: G1-25 sL, 0.775); z-score
sd 0.75-1.22. G5-25 (60 cases): coverage sL 0.883, lambda 0.833, Ea 0.917; mean half-width 2.0 %, 3.2 %, 0.48 %.

**MCMC vs least squares** (`mcmc_case1.csv`): medians and 90 % intervals agree to within a few percent of the interval
width on all four datasets (for example s0001 lambda: MCMC [0.02474, 0.02645], half-width 3.30 %; least squares 3.24 %),
so the posterior is close to Gaussian and the least-squares intervals are a faithful classical reference. R-hat <= 1.023,
effective sample size 930-1160, acceptance 0.70. Coverage on these four: Ea 4/4; sL and lambda 2/4 (s0002 and s0003 miss
in both methods; over all 60 G5-25 cases least-squares coverage is 0.83-0.88).

**Case 3 posterior** (`case3_ea_posterior.csv`, s0001): Ea median 8.3650e7 (-0.036 %), 90 % [8.3562e7, 8.3741e7],
half-width 0.107 %; Lambda median -13652.2 (-0.045 %), 90 % [-13672.5, -13631.4], half-width 0.150 %; both cover;
chi2/dof 1.05. Over all 40 Case 3 G5-25 datasets (`case3_ea_posterior_all.csv`): 90 % coverage Ea 0.975
[0.87, 1.00], Lambda 0.950 [0.83, 0.99]; mean |error| 0.044 % and 0.061 %; mean half-width 0.110 % and 0.154 %;
z-score sd 0.81, i.e. slightly conservative; chi2/dof 0.75-1.17; 8 min in total.

**Solver at shifted parameters** (`perturbed_checks.csv`). Level 1: lambda x {0.85, 1.15}, Ea x {0.95, 1.05}.
Level 2: lambda x {0.70, 1.30}, Ea x {0.90, 1.10}. At all eight corners the shooting stops in 30-54 of the 500 allowed
bisection steps; the temperature rise is complete (99 %) by 0.70-1.22 mm of the 1.5 mm domain and the profile is monotone;
sL changes by -35 to +49 % and is smooth (a quadratic in log-parameters fits it to 5-6e-7 over +/-2 %, as at the truth;
d ln sL / d ln lambda = 0.498-0.499, the sqrt(lambda) of laminar flame theory); the downstream round-off jitter of the
profile is 11-26 K (11 K at the truth), under 10 % of the 5 % sensor noise. Level 1 data: the clean values and sL in
`data/draws_perturbed/` equal the solver output exactly, and least squares on the 10 noisy cases per corner recovers the
corner values (mean bias sL -0.4 to -0.6 %, lambda -0.3 to -0.5 %, Ea +0.1 %; chi2/dof 0.99-1.00; the least-squares
numbers move by about 0.1 point between Linux and Windows, from the downstream round-off jitter). Level 2 data files were
not available here; run `python -m reference.check_perturbed` with them in `data/draws_perturbed/` to add those checks.

**Stopping-rule fix (lambda x 1.30, Ea x 0.90).** At this corner sL = 0.512. The original rule of `ref_free_simple.py`
stops on a full sweep or when the bisection bracket is below 1e-16, but doubles near 0.5 are 1.1e-16 apart, so the bracket
can never get there: the loop ran all 500 steps, the final fill was skipped, and the profile was T = 0, u = 0 from
x = 1.355 mm to the outlet (970 of 10 000 points; 3 of the 25 G5-25 sensors, 5 of the 50 G5-50 sensors). The solver now
also stops when the bracket cannot be halved (its midpoint equals an end) and raises if it ever runs out of steps. For
sL < 0.5 the original rule always fires first, so nothing changes there: the truth is still bit-identical to the stored
reference and 285 random points with sL < 0.5 give bit-identical profiles. Datasets made at this corner with the old
solver contain the zero tail and must be regenerated.

Identifiability by observed field (least squares, G5-25, 40 cases), mean |error| / 90 % half-width:

| observed | sL | lambda | Ea |
|---|---|---|---|
| T and u | 1.0 / 2.0 % | 1.9 / 3.3 % | 0.25 / 0.48 % |
| T only | 54 / 85 % | 52 / 83 % | 8.5 / 12.5 % |
| u only | 1.1 / 2.1 % | 2.6 / 4.3 % | 0.27 / 0.57 % |
