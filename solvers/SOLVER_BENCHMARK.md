# Solver Benchmark (DRAFT): Module 2.1 / 2.2, Case 3

Status: **draft, Week 1 of Phase 2.** GPU latency is measured in sections 5b-1 and 5b-2 (probe runs); CPU numbers in section 3 are single-thread diagnostics.

## 1. Baseline (Phase 1, Case 3 inverse, `main_ctf_pre_inv.py`)

| Item | Value | Source |
| :--- | :--- | :--- |
| Hardware | RTX 4050 Laptop (6 GB), i5-13420H, 16 GB, Windows 11, PyTorch 2.6.0+cu124, float64 | `counterflow_prem/RESULTS.md` |
| Stage 2 step latency | **725.19 ms/step** (1.38 it/s) | `profiling_metrics.json` (10k-step run, seed unset) |
| Stage 1 step latency | 9.13 ms/step | same |
| E_a error (5,000 Stage 2 steps) | 5.93 % (lowest logged 4.64 %) | same |
| Paper (RTX 3060) | ~168 ms/step, E_a error 1.55 % at 50,000 steps | Wu et al. 2025, Sec. 3.4 / Table 7 |
| Full-length baseline rerun (done 17 Nov, seed 42, uninterrupted) | E_a error **1.42%** (paper 1.55%), Lambda error 13.82% (paper about 14%), Stage 2 **531.1 ms/step** (26,555 s = 7.4 h for 50,000 steps); E_a stays within 1.55% from step 10,900 | `counterflow_prem/RESULTS.md` section 9A |

Note: steps 100 to 1,000 of that run took about 0.71 s/step but the 50,000-step average is 0.531 s/step, and the earlier 725 ms came
from a different session. The headline speedup must therefore compare runs made back to back (the benchmark runner does this),
not a new number against 725 ms or 531 ms from an earlier session.

Target (Task Assignment 2): **under 200 ms/step**, or document the gap with profiler evidence.

## 2. Precision is not the bottleneck

| Test (`counterflow_prem/src/bench_precision.py`) | FP32 | FP64 |
| :--- | :--- | :--- |
| 4096x4096 matmul | 7.06 TFLOPS | 0.18 TFLOPS |
| Stage 2 step (150 steps) | 761.0 ms | 758.9 ms |

FP64 is 39x slower on raw arithmetic yet step latency is identical, so the step is launch/CPU-bound (many small
kernels on 100 collocation points), not arithmetic-bound. This is why reducing the **number of operations** is
the lever, not precision. (FP32 accuracy was not evaluated.)

## 3. Module 2.1: vectorized autodiff (`vectorized_ad.py`)

Deviation from the task wording: forward-mode `torch.func.jvp` (nested) instead of `vjp`/`vmap`. The network input
is 1-D and points are independent, so one jvp with a tangent of ones gives d/dx of every output at every point,
whereas reverse mode needs one backward per output column (23 in the original). Hessians and d(js)/dx are the nested
second jvp.

**Equivalence** (`python -m unittest solvers.test_vectorized_ad -v`, CPU, float64, real `ModifiedMLP` net):
residuals and gradients for all 29 parameter tensors (including pCurv and Ea) agree to rtol 1e-9 relative to each
tensor's max (observed ~1e-15) on random points, domain edges, and a perturbed network. Negative control: a 1e-6
perturbation of one residual makes all 3 tests fail.

**Operation counts, one residual + loss backward, 100 points** (`torch.profiler`, CPU):

| Path | aten/autograd op calls | CPU 1-thread median |
| :--- | :--- | :--- |
| Original `Case.ode` (23 dde.grad calls) | 70,929 | 516 ms |
| `VectorizedCtfOde` v0 (nested jvp over everything) | 33,590 (2.1x fewer) | 198 ms (2.6x) |
| `VectorizedCtfOdeV1` (double sweep on cheap part only; properties get one sweep) | **19,436 (3.65x fewer)** | **120 ms (4.3x)** |

Forward op count of the primal pieces (no derivatives): net 175, cal_mu 123, cal_Dkms_apo 113, cal_cps 100,
omegaT_dot 191, omega_dot_mass 78, cal_lam 71, cal_rho 15, cal_Xs 14, cal_W 12 (~1,000 total). The 33.6k figure is
therefore dominated by nested forward-mode tangents plus reverse-mode backward through them, mostly in cal_mu,
cal_lam and cal_Dkms_apo.

**v1 design:** the second (nested) derivative is applied only to the cheap network / mole-fraction algebra; the
expensive properties (rho, mu, lam, D'km) get a single-level jvp with tangent (T_x, Ys_x), and d(js)/dx is assembled
by the product rule (see `VectorizedCtfOdeV1` docstring). v0 and v1 both pass the equivalence tests (6 tests, rtol 1e-9,
observed ~1e-15); a negative control (js_x scaled by 1 + 1e-6) makes all v1 tests fail.

**Expectation (NOT a measurement):** if the GPU step is launch-bound, the op-count ratio predicts 725 / 3.65 = ~200 ms
(v0 would have given ~340 ms) and the CPU-time ratio predicts ~170 ms, so v1 sits **right at the 200 ms target**.
The GPU measurement (after the baseline rerun finishes) decides. Further options if still above target:
precomputed constants / fused gas1d, CUDA graphs or `torch.compile`.

## 4. Module 2.2: hybrid Adam + L-BFGS (`hybrid_lbfgs.py`, built; CPU mechanics tests only)

Implementation and test details are in `solvers/M2_VECTORIZED_AD_NOTES.md` section 7.1. Key point for the benchmark:
`set_LBFGS_options` does not update the per-step iteration count in DeepXDE 1.15.1, so the trainer overrides
`iter_per_step`/`fun_per_step` explicitly; report E_a error against wall-clock and PDE-call counts, not iterations alone.

Design notes (from DeepXDE 1.15.1 source):

- `model.compile("L-BFGS")` uses `torch.optim.LBFGS` with `line_search_fn="strong_wolfe"` when `maxls > 0`
  (`optimizers.set_LBFGS_options`; defaults maxcor=100, gtol=1e-8, maxiter=15000, maxls=50).
- `external_trainable_variables` (pCurv, Ea) **are** appended to the L-BFGS parameter list (model.py ~364-368).
- For L-BFGS the `iterations` argument of `train()` is ignored; the budget is `set_LBFGS_options(maxiter=...)`.
- `_train_pytorch_lbfgs` calls `train_next_batch` once per outer loop; each outer loop runs up to `iter_per_step`
  inner L-BFGS iterations on fixed points. `PDEPointResampler(period=10)` would change the objective between outer
  loops, invalidating curvature history. Plan: **freeze collocation points during the L-BFGS phase**.
- Switch: Adam (lr 1e-3, decay 0.95/1000 as in the paper) for 500 steps, then a fresh `compile("L-BFGS")`.
- `main_ctf_pre_inv.py` restores the best-loss checkpoint after training (not valid with L-BFGS; the checkpoint
  callback is epoch/period based). The hybrid trainer must report the final-iterate parameters.

## 5. Case 1 compatibility

`freely_prop_simple/src/configs/case_free_simple.py::ode` has one output with only `T_x` and `T_xx` (2 grad calls),
so a vectorized version is a trivial single nested jvp but gains little (Case 1 is already ~2.5 min). `fast_pinn.py`
will take the ODE engine as a pluggable callable per case.

## 5b. How the GPU benchmark is run and reported (`solvers/benchmark.py`)

```powershell
# standalone PowerShell, GPU free (the runner refuses to start while main_ctf_pre_inv.py / fast_pinn.py is running)
python solvers/benchmark.py run    --case case3 --seeds 42 43 44 --out-root solvers/runs/tier8_fixedP`.

| | Lambda error | E_a error | wall-clock |
|---|---|---|---|
| Tier 2, as-built (gas at 1.14 atm), seeds 42/43/44 | 14.05 % (14.00 to 14.11) | 1.70 % (1.69 to 1.72) | about 1,290 s |
| **Tier 8, pressure fixed**, seed 42 / 43 / 44 | **0.072 / 0.073 / 0.072 %** | **0.85 / 0.82 / 0.84 %** | 1,176 / 1,163 / 1,225 s |

* Inferred Lambda about -13,656 vs the true -13,646: the 14 % error is gone, a factor of about 195 lower, and the spread across seeds is tiny.
* E_a error halves (1.70 to 0.84 %); field L2 relative errors are 0.02 to 1.4 % (u 1.09, V 0.12, T 1.03, rho 0.64 %).
* The speed is unchanged (about 20 min), so the fix costs nothing.
* Caveats: 3 seeds with the same observation noise level (none); one case. Only the hybrid was rerun; the as-built numbers for Adam and the Phase 1 baseline (E_a 1.42 %, Lambda 13.82 %) have not been rerun with the fix.

**Generalisation check** (`solvers/generalization.py`, CPU; 5 fresh draws of 1,000 random points; fields on the 4,001-point Cantera solution; JSON next to each tier):

| Model | fresh-point PDE loss | train PDE loss | ratio | field L2RE vs its 501-point data | vs the 4,001-point solution (all points = the 3,500 unseen points) |
|---|---|---|---|---|---|
| Tier 8 fixed pressure, seeds 42/43/44 | 0.0072 / 0.0062 / 0.0057 | 0.0053 / 0.0046 / 0.0049 | **1.37 / 1.36 / 1.16** | 0.02 to 1.4 % | worst field 2.99 % (u 2.5, T 2.1, V 0.7) |
| Tier 2 as built (1.14 atm), seeds 42/43/44 | 0.030 / 0.030 / 0.027 | 0.025 / 0.025 / 0.026 | 1.23 / 1.19 / 1.05 | 1.0 to 1.7 % | worst field 4.7 % |

* The physics holds off the training points (residual within 1.4x of train; compare 8,500x for the 50k L-BFGS run in 5b-4), so the fixed models are not overfitted to their frozen points.
* The 2.5 to 3 % against the 4,001-point solution is the **data**, not the network: the 501-point Cantera solution that generated the observations is itself 0.7 to 1.9 % from the 4,001-point one
  (u 1.74, T 1.39, H2O 1.81, CO2 1.89 %), and the network is within 0.02 to 1.4 % of that 501-point data. The unseen-point error equals the all-point error (the field error is smooth, not concentrated between grid points).
* Fixed vs as built: the PDE residual is 4 to 5x lower (0.006 vs 0.03), the field error against the converged solution is lower (3.0 vs 4.7 %).

## 5c. Interface requests and open items for teammates

* **Data library (Module 1, Gopika):** `fast_pinn` takes observations through `FastPinnConfig.observation_hook(case, args)`,
  called after the Case is built and before training data are created; the hook may replace `case.icbcocs` entries (and
  `case.ob_*` for Case 3). The on-disk format of `data/noisy/` is **not** implemented because it has not been specified:
  needed are file type, array names and shapes (x, T, u, species?), how the partial-observability mask is stored, the
  manifest columns, and where the loader lives.
* **Shared harness (Amritha):** the checkpoint helpers (`save_checkpoint` / `load_checkpoint`) were tested on a real
  network for both testbeds (exact weight round trip, external variables stored in `extra`); `HARNESS_README.md` still says
  they were untested and could be updated. `utils/harness.py` read both Case 1 and Case 3 run folders unchanged.
  No `utils/` change is requested.
* **Branch hygiene (everyone):** run folders (`solvers/runs/`) are generated output; decide whether to gitignore them
  before the benchmark runs.

## 6. Remaining for Week 2

- 2.3 residual-adaptive collocation (RAD/RAR); note that adaptive points interact with L-BFGS (freeze after selection).
- 2.4 loss balancing (gradient-statistics weights, Wang et al. 2021).
- GPU benchmark table (step latency before/after, E_a error vs steps for Adam-only vs hybrid, seeds, hardware).
