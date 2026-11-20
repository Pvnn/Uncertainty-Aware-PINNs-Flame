# Project contributions (running list)

Status of each item: **established** (measured, reproducible from the repo), **in progress**, **to verify** (needs the literature check, `literature/`). Update this file when a result lands.

## C-A. Found and fixed the cause of the 14 % Lambda error in FlamePINN-1D Case 3 (established, our code; upstream not checked)

* The base paper (Wu et al. 2025, sec. 3.4, Table 7) reports Lambda error of 13.5 to 14.5 % in every Case 3 setting and attributes it to Cantera's finite-difference discretisation error.
* We show it is a **pressure inconsistency**: `Case.__init__` sets the composition at constant density, which leaves the shared Cantera gas at 115,735 Pa (1.142 atm). The PINN's `Gas1D` reads `gas.P`, so it solves the radial momentum equation with density 1.14221x too high; the Lambda that satisfies the PINN's own equation on the exact Cantera fields is -15,504 (the value every run infers), against -13,577 after the reset (Cantera: -13,575).
* Ruled out first, with evidence: reference grid (4,001 vs 501 points moves Lambda by 0.01 %; training on 4,001-point data leaves the error at 14 %), optimiser, engine, seed.
* Effect of the fix (hybrid trainer, 3 seeds, identical recipe): **Lambda 14.05 % to 0.07 %, E_a 1.70 % to 0.84 %**, no extra cost. The original Phase 1 script rerun for 50k steps with the fix: **Lambda 13.82 to 0.089 %, E_a 1.42 to 0.68 %**; v1 + Adam: Lambda 0.133 %, E_a 0.618 % (`solvers/SOLVER_BENCHMARK.md` 5b-8, 5b-9; `counterflow_prem/RESULTS.md` 9B).
* Evidence and tools: `solvers/residual_on_reference.py` (residual of the PINN's equations on exact Cantera fields; implied-Lambda solve), `solvers/lambda_profile.py`, `solvers/lambda_floor.py`, `solvers/finegrid_reference.py`. Code: `--fix-pressure` became the default (`--legacy-pressure` reproduces the old runs).
* Why it matters: the Lambda error is the only parameter the paper leaves unexplained; this turns it into a verified, explained, removable error and makes Lambda a usable inferred parameter for the calibration work (Module 4). Also a warning for anyone reusing `Case`/`Gas1D` with a shared Cantera object.
* To verify before the paper: whether the upstream repository has the same code path (our copy of `main_ctf_pre_inv.py` does), and whether the paper's own numbers were produced with it.

## C-B. Faster training for the flame PINN (established)

* Forward-mode (jvp) residual engine for the stiff multi-species counterflow problem: op count 70,929 to 19,436, step latency 689.5 to 167.2 ms (4.12x), 50k-step run 7.4 h to 2.2 h at the same accuracy. Equivalent to the original residual to about 1e-15. The general technique is published prior art; the contribution is the adaptation and validation (`solvers/M2_VECTORIZED_AD_NOTES.md` 8).
* Hybrid Adam (500 steps) then L-BFGS with 1,000 frozen points: about 21 min to E_a 1.7 % (0.84 % with the fix), a ~6x further speed-up over Adam. Found and documented the failure modes (100 points overfit; 50k L-BFGS iterations leave the fresh-point residual 8,500x the train loss) and the stopping rule.
* Generalisation of every adopted model is checked off the training points (`solvers/generalization.py`): fresh-point PDE loss within 1.4x of train.

## C-C. Warm-started ensembles (Case 1 and Case 3)

* Members fine-tuned from an anchor cost 29 to 42 s vs 189 s from scratch (6.5x), with new noise draws and collocation points per member, via `--init-from`. Basis of the ensemble UQ in Module 4.
* Case 3, 2 % noise (stand-in setup, noise-free anchor): 8 warm members at about 4-6 min each vs about 20 min from scratch; spread 0.8-0.9 % matches scratch (1.0-1.2 %, n=3); truth inside mean +/- 2 sd for both parameters (SOLVER_BENCHMARK 5b-10).
* Counter-result (Tier 12, same noisy dataset for all members): spread 0.1-0.2 % vs error 0.1-0.6 %, i.e. under-coverage when members share one noise draw; warm-start ensembles must be paired with independent noise draws or conformal recalibration (SOLVER_BENCHMARK 5b-11).

## C-D. UQ for flame parameter inference (in progress, to verify)

* Warm-started ensembles plus conformal calibration with measured coverage on flame parameters (E_a, Lambda, s_L) under realistic noise and sparse sensors. Prior art exists for conformal PINNs and ensemble PINNs in general; the gap claimed is the combination for combustion, to be confirmed by the literature check (`literature/QUERIES.md`, claims C1 to C7).
