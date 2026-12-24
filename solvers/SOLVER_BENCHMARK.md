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
python solvers/benchmark.py run    --case case3 --seeds 42 43 44 --out-root solvers/runs/bench1 --n-iter 50000 --lbfgs-maxiter 5000
python solvers/benchmark.py report --root solvers/runs/bench1      # writes BENCHMARK_REPORT.md + error-curve PNG
```
Configurations: baseline (orig+adam), v1_adam (2.1 alone), v1_hybrid (2.1 + 2.2), run as separate processes with the
order rotated per seed (thermal throttling must not favour one configuration). The report gives step latency with
speedup and a pass/fail against 200 ms, L-BFGS cost per iteration in wall-clock and PDE calls, final accuracy, and the
step / wall-clock / PDE calls needed to reach and *stay below* E_a (and Lambda) error levels of 10, 5 and 3 %, and it
warns when runs were on CPU, from uncommitted code, or single-seed. Numbers for this document must come from that
report run on the GPU after the baseline job finishes and after the code is committed.
(A CPU demo of the pipeline exists only to test the plumbing; its numbers are not results.)

## 5b-1. Tier-1 GPU probe (17 Nov 2026, code `4a2c308`, RTX 4050 Laptop, 2 seeds, 500-step runs) - PROBE, not final results

Folder `solvers/runs/tier1/` (report: `BENCHMARK_REPORT.md`). Runs were short (500 Adam steps; hybrid = 500 Adam + 500 L-BFGS
iterations) and the Stage 1 warmup was cut to 500 steps, so accuracy numbers here only show direction.

| Finding | Measured |
| :--- | :--- |
| Engine equivalence on the GPU | `test_vectorized_ad`: 6 of 6 pass. Baseline and v1+Adam trajectories are identical at every logged step (loss, Lambda, E_a) |
| Step latency, baseline (orig) | **703.7 ms** (694.5 to 712.8) |
| Step latency, v1 (Module 2.1) | **186.2 ms** (186.1 to 186.3), **3.78x faster, under the 200 ms target (margin 7%)** |
| L-BFGS cost | 233 ms/iteration, 1.11 PDE calls/iteration (about 1.25x an Adam step; line search almost always accepts the first trial) |
| Hybrid loss after 500 + 500 steps | 0.067 (seed 42) and 0.083 (seed 43); the Adam-only 50k baseline had reached 0.054 only at step 50,000 |
| **Hybrid generalisation (problem)** | loss on 100 fresh points: **1.07** (seed 42) and **2025** (seed 43) against train loss 0.067 / 0.083: L-BFGS on frozen points overfits them |
| Hybrid parameter accuracy | seed 42: E_a +20.4% to -2.3%, Lambda 13.7%. seed 43: E_a +21.2% to **+29.3%** (wrong direction), Lambda 12.8% |

Caveats: (1) the baseline latency here (704 ms) matches the first 1,000 steps of the 50k run (about 0.71 s/step) but the
50k run averaged 531 ms/step, so step cost changes during a run for a reason not yet found; the 3.78x ratio holds for the
first 500 steps and has not been checked in steady state. (2) 186 ms includes DeepXDE's periodic test evaluations, as in
the baseline. (3) Two seeds, 500 steps: indicative only. (4) The "cost to reach" tables in the report say "not reached" for
almost everything because the runs are too short; ignore them for this probe.

## 5b-2. Steady-state latency and collocation-point sweep (17 Nov 2026, code `4a2c308` + `--n-domain`, RTX 4050 Laptop) - PROBE

Folders `solvers/runs/tier1b_steady/` and `solvers/runs/tier1b_sweep/`.

**Steady-state latency** (3,000 Adam steps, seed 42, baseline run first): baseline **689.5 ms/step**, v1 **167.2 ms/step**,
**4.12x**, under the 200 ms target. Both runs end at identical loss (0.67192), Lambda error 11.07 % and E_a error 8.03 %,
so the engine change does not alter the trajectory. The 3.78x of the 500-step probe was not a short-run artefact.
(The 531 ms/step average of the 50k baseline run is still unexplained.)

**v1 latency versus collocation points** (Adam, 500 steps): 100 pts 183, 500 pts 188, 1,000 pts 187, 2,000 pts 191 ms/step.
Cost is flat, so more points are free at this size.

**Hybrid (500 Adam + 500 L-BFGS) with more points** (loss on fresh points = DeepXDE test loss on a new sample):

| Points | Seed | Train loss | Fresh-point loss | E_a error | Lambda error |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 100 (5b-1) | 42 | 0.067 | 1.07 | 2.3 % | 13.7 % |
| 100 (5b-1) | 43 | 0.083 | 2025 | 29 % (wrong direction) | 12.8 % |
| 1,000 | 42 | 0.067 | 0.073 | 1.70 % | 14.1 % |
| 1,000 | 43 | 0.082 | 0.103 | 1.40 % | 13.9 % |
| 2,000 | 42 | 0.074 | 0.068 | 1.81 % | 14.2 % |
| 2,000 | 43 | 0.079 | 0.086 | 1.59 % | 14.0 % |

Reading: the L-BFGS overfitting on frozen points was caused by too few points; with 1,000 points fresh-point loss is within
about 1.3x of train loss and both seeds reach E_a error 1.4 to 1.8 % after 1,000 steps (the 50k Adam baseline reached 1.42 %
at 50,000). Lambda stays near 14 % for every optimiser (cause: see section 5b-7). Caveat: 2 seeds, short runs; 1,000 vs 2,000 points not
distinguishable. Tier 2 uses 1,000 points for the hybrid.

## 5b-3. Tier 2: full-length runs (17 Nov 2026, clean code `5db63ae`, RTX 4050 Laptop, seed 42 for Adam, seeds 42/43/44 for hybrid)

Folders `solvers/runs/tier2_adam50k/` and `solvers/runs/tier2_hybrid/`. Reference: Phase 1 baseline, 50,000 steps, 26,555 s,
E_a 1.42 %, Lambda 13.82 % (`counterflow_prem/RESULTS.md` section 9A; main script, not the same process as these runs).

| Run | Wall-clock | Median ms/step | E_a error (final) | Lambda error (final) | Time to E_a <= 3 % (stays) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline, orig + Adam, 50k (reference) | 26,555 s (7.4 h) | 531 avg | 1.42 % | 13.82 % | about 10,900 steps to <= 1.55 % |
| v1 + Adam, 50k, 100 pts (Module 2.1) | **7,828 s (2.2 h)** | **156.6** | 1.47 % | 13.76 % | step 6,400 / 1,232 s |
| v1 + hybrid, 1,000 pts (2.1 + 2.2), 3 seeds | **about 1,290 s (21 min)** | 188 (Adam phase) | **1.70 %** (1.69 to 1.72) | 14.05 % (14.00 to 14.11) | step 600 to 700 / 127 to 137 s |

* **Module 2.1:** 3.39x less wall-clock for the 50k run, same accuracy (E_a 1.47 % vs 1.42 %, Lambda 13.76 % vs 13.82 %).
  Median 156.6 ms/step is under the 200 ms target. The v1 run took 2.2 h against 7.4 h.
* **Module 2.2:** reaches E_a about 1.7 %, Lambda about 14 % in about 21 min, 6x faster than v1+Adam and about 20x faster than the
  baseline, at a cost of about 0.25 percentage points of E_a against v1+Adam (1.47 %) and about 0.1 to 0.2 points on the field errors; E_a is within 3 % after about 130 s. The three seeds agree to 0.03 percentage points.
* **Caveat 1:** the hybrid ends at E_a 1.7 %, slightly above the paper's 1.55 %. Its error reached a minimum of 0.38 to 0.41 % during
  L-BFGS and then drifted up, so the final iterate is not the best one. A checkpoint-selection or early-stop rule (on a
  validation residual, not on the true value) is worth testing.
* **Caveat 2:** Adam used 1 seed; Lambda about 14 % does not change with the optimiser or the engine (cause: see section 5b-7).
* **Caveat 3:** the 3.39x end-to-end ratio compares a seeded fast_pinn run with the earlier main-script run; the controlled
  same-session latency ratio is 4.12x (section 5b-2).

## 5b-4. Tier 3: long hybrid run (50,000 L-BFGS iterations) and stopping-rule replay (17 Nov 2026, code `8ab0f0c`, seed 42)

Folder `solvers/runs/tier3_longhybrid/`. v1 engine, 1,000 points, 500 Adam steps then 50,000 L-BFGS iterations (207 ms/iteration, 10,533 s in total).

| Run | E_a error | Lambda error | Train loss | Loss on fresh points |
| :--- | :--- | :--- | :--- | :--- |
| v1 + Adam 50k (100 pts) | 1.47 % | 13.76 % | n/a | n/a |
| Hybrid, 5,000 L-BFGS its (3 seeds) | 1.69 to 1.72 % | 14.0 to 14.1 % | about 0.07 to 0.08 | about 0.07 to 0.10 |
| Hybrid, 50,000 L-BFGS its (seed 42) | **0.06 %** (last 50 logs: 0.00 to 0.19 %) | 13.69 % | 0.0089 | **76.5** |

Trajectory of E_a error in the long run: 1.7 % (its 2,000 to 10,000), slow rise to about 2.0 % (24,000), then a fall between
28,000 and 30,000 to 0.16 %, then 0.2 to 0.7 % until the end. Lambda falls from 14.1 % to about 13.7 % at the same time. The
trend visible at 5,000 or 20,000 iterations does not predict the end state.

**Field errors (L2 relative, %)** u / T / Y_H2O / rho: Adam 50k 2.17 / 2.15 / 2.45 / 0.95; hybrid 5k (3 seeds) 2.32 to 2.38 / 2.23
to 2.25 / 2.56 to 2.57 / 1.11 to 1.14; hybrid 50k **1.56 / 1.44 / 1.80 / 1.25**. The long run has lower field errors for most
variables (rho slightly higher). The fresh-point loss of 76.5 is a residual on new points, not a field error: it says the PDE
residual is large somewhere between the frozen points, even though the fields match the reference. Where is not yet known.

**Stopping-rule replay** (offline, on saved `parameters_history.csv` and `losses_history.csv`; a fresh-point-loss rule could not be
replayed because that quantity was not logged over time). Parameter-plateau rule (relative range of E_a and Lambda over a window
of 20 to 40 logs below 0.1 to 0.3 %): stops at step 2,050 to 3,200 with E_a 1.69 to 1.76 % on all four runs. Train-loss plateau
rule (drop below 5 % over 20 logs): step 3,450 to 4,500, E_a 1.70 to 1.72 %. These rules cut the 5k runs by about 40 %, but they
stop on the plateau at 1.7 %, so they miss both the transient 0.38 % dip and the late 0.06 % of the long run. Neither signal
can detect the late improvement.

**Decision (17 Nov 2026): adopt the short hybrid** (v1 engine, 1,000 collocation points, 500 Adam steps, L-BFGS capped at 5,000
iterations, about 21 min). Reasons, in order: (1) cost: the 50k L-BFGS run took 2.9 h, slower than v1 + Adam (2.2 h), so it fails
the purpose of Module 2.2; (2) trust: at 50k the PDE residual on fresh points is about 8,500 times the train loss (76.5 vs 0.0089),
so the physics holds only on the frozen points while the fields still match the reference, whereas the 5k runs have fresh-point
loss within 1.3x of train loss on 3 seeds; (3) repeatability: the 5k result agrees across 3 seeds to 0.03 percentage points, the
50k result is one seed with a non-monotone trajectory no stopping rule could predict. The 50k runs for seeds 43 and 44 are not
needed. The 0.06 % E_a of the long run is a single-seed observation, not a headline; it is reported as a negative result that
motivates refreshed or adaptive collocation points (Module 2.3). Week 2: log the fresh-point loss during L-BFGS.

## 5b-5. Tier 4: Case 1 end to end on the GPU (17 Nov 2026, clean code `48f5a63`, RTX 4050 Laptop, seeds 42, 43, 44)

Folder `solvers/runs/tier4_case1/`. Case 1 (simplified freely-propagating flame; infers sL, lambda, E_a), original engine (its residual has two
derivative calls), 1,001 points, 2 % noise, 10 observations. Baseline = Adam 30,000 steps (Phase 1 setting); hybrid = 500 Adam steps +
L-BFGS up to 5,000 iterations. This closes the Task Assignment 2 criterion that `fast_pinn.py` runs end to end on Case 1 as well as Case 3.

| Run | Wall-clock (s) | sL error (%) | lambda error (%) | E_a error (%) | L-BFGS iterations |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Adam 30k, seed 42 / 43 / 44 | 464 / 413 / 384 | 2.24 / 0.53 / 0.39 | 0.64 / 0.83 / 6.28 | 0.71 / 0.42 / 0.91 | n/a |
| Hybrid, seed 42 / 43 / 44 | 282 / 149 / 232 | 2.24 / 0.53 / 0.11 | 0.65 / 0.82 / 5.18 | 0.71 / 0.42 / 0.84 | 5000 / 2750 / 5000 |

* Adam step cost is 13.7 ms (Case 1 is small and launch-bound, so the 4x engine gain does not apply). The hybrid is about 1.9x faster
  on average (mean 221 s against 420 s), 1.4 to 2.6x per seed, for identical accuracy to within the seed spread.
* The error of each seed is almost the same for both optimisers (for example sL 2.24 % on seed 42 for both), so the remaining error is
  set by the seed (the observation noise draw and initialisation), not by the optimiser. Not yet verified by varying the noise seed alone.
* For Case 1 the loss on test points equals the train loss because there is no resampling and the test set is the training set, so
  the fresh-point overfitting check of Case 3 cannot be repeated here without a separate set of points.
* L-BFGS stopped early (2,750 iterations) on seed 43 by its gradient tolerance; the other two used the 5,000-iteration cap.
* Cost of one Case 1 run (hybrid, 149 to 282 s) is the number to use when budgeting the Module 3 ensembles.

## 5b-6. Tier 5: warm-started ensemble members, Case 1 (17 Nov 2026, clean code `f200969`, RTX 4050 Laptop)

Folder `solvers/runs/tier5_warmstart/`. Anchor: the Case 1 hybrid run of seed 42 (`tier4_case1`). Nine members (seeds 43 to 51); each seed draws its
own observation noise and collocation points. Warm start = `fast_pinn.py --init-from <anchor final-*.pt>`: loads network weights and inferred
parameters, skips Stage 1 (Case 3) and starts a fresh optimizer. Scratch reference = the full hybrid (500 Adam + L-BFGS up to 5,000) for the same seeds
(43 and 44 from `tier4_case1`).

| Member recipe | Mean wall-clock per member | Mean error: sL / lambda / E_a (%) | Cost vs scratch |
| :--- | :--- | :--- | :--- |
| Scratch hybrid | 189 s (132 to 232) | 0.76 / 6.57 / 0.86 | 1x |
| Warm A: 200 Adam + L-BFGS up to 1,000, lr 3e-4 | 42 s (17 to 48) | 0.70 / 6.01 / 0.82 | 4.5x cheaper |
| Warm B: 2,000 Adam, lr 3e-4 | **29 s (28 to 31)** | 0.71 / 5.97 / 0.81 | **6.5x cheaper** |

* Per seed, all three recipes give almost the same error (for example seed 44: sL 0.11 %, lambda 5.2 %, E_a 0.84 % for each), so a warm-started member is as accurate as a
  scratch one on its own data; the error is set by the noise draw, not by the recipe. Warm B is the cheapest and equal in accuracy; use it as the default member recipe.
* Ensemble view (9 members, one dataset per member, errors against the known truth): the spread of the member estimates, as a fraction of the true
  value, is sL 0.97 %, lambda 7.3 %, E_a 0.90 % for the warm ensembles (scratch: 1.09 / 7.8 / 0.93 %), and the 5th to 95th percentile range of the
  members contains the truth for all three parameters. This is one set of members, not a coverage estimate; coverage needs repeated experiments (Module 4).
* Cost of a 10-member ensemble: anchor (one scratch hybrid, about 190 s) + 9 x 29 s = about 7.5 min, against about 32 min for 10 scratch members. Fig 4 of the deck
  (relative cost bars, currently "illustrative") can now use measured values.
* Caveat: all members start from one anchor, so their errors are not independent of it; the anchor's seed (42) is not in the ensemble. Lambda has a large, noise-driven
  spread (0.2 % to 13 %).
* Case 3 warm start is implemented (same flag) but not benchmarked here.

## 5b-7. Is the Lambda error (about 14 %) a property of the Cantera reference grid? (18 Nov 2026) - NO

Script `solvers/lambda_floor.py` (CPU, about 30 s), output `solvers/runs/lambda_floor/lambda_floor.json`. It re-solves the Phase 1 reference
(Cantera 3.2.0, mechanism 1S_CH4_MP1, phi 0.8, 1 atm, domain 0.02 m, uniform grid, refinement off) on finer grids. The 501-point run reproduces the stored
Lambda to the last digit.

| Grid points | 251 | 501 (Phase 1 reference) | 1,001 | 2,001 | 4,001 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Lambda (Pa/m^2) | -13,748 | **-13,646** | -13,603 | -13,583 | -13,575 |
| T_max (K) | 1998.2 | 2007.4 | 2012.7 | 2015.6 | 2017.1 |

* The reference Lambda converges (differences of 0.75 %, 0.52 %, 0.21 %, 0.06 % from the 4,001-point value, roughly first order) to about **-13,575**. Refining the grid
  moves the target by under 1 %, so the PINN's 14 % Lambda error (inferred about -15,500) is **not explained by the grid of the reference Lambda**.
* Cantera's own automatic refinement did not give a usable flame (31 points, T_max = 300 K); it was not used.
* Gas1D's properties match Cantera to about 1e-12 (`validate_gas1d_output.txt`), so the property models are not the cause either.
* The base paper attributes the error to the discretisation error of Cantera's finite differences. This study tests only the discretisation of the Lambda value itself.
  A second route is not excluded: the data (T, u, V, species at the observed points) also carry grid error (T_max differs by 10 K between 501 and 4,001 points) and Lambda may be
  sensitive to it. Open tests: (1) rerun the inverse problem with observations taken from the 4,001-point solution and measure Lambda against -13,575; (2) check whether
  the Lambda minimum of the PINN loss is sharp or flat (identifiability).
* **Test (1) done (18 Nov, clean code `a60974b`, `solvers/finegrid_reference.py`, runs in `solvers/runs/tier6_finegrid/`):** same hybrid recipe as Tier 2 (v1, 1,000 points, 500 Adam + 5,000 L-BFGS), observations and
  reference taken from the 4,001-point solution (the hook reproduces the 501-point data exactly when given 501; the 4,001-point observations differ by up to 4.3 % in T and 5.6 % in u).

  | Data | Seed | Lambda reference | Lambda inferred | Lambda error | E_a error |
  | :--- | :--- | :--- | :--- | :--- | :--- |
  | 501 points (Tier 2) | 42 / 43 | -13,646 | -15,572 / -15,563 | 14.11 / 14.05 % | 1.72 / 1.70 % |
  | 4,001 points | 42 / 43 | -13,575 | -15,478 / -15,472 | **14.01 / 13.97 %** | **1.13 / 1.07 %** |

  The inferred Lambda moves by 0.6 % (-15,570 to -15,475) and the error stays at 14 %: the grid error of the **data** does not explain it either. E_a does improve (1.7 to 1.1 %), so data
  accuracy matters for E_a but not for Lambda. Remaining explanations: Lambda is poorly identifiable from these observations, or the PINN's equations differ from Cantera's discretised system in a way
  that biases Lambda (property models are excluded: Gas1D matches Cantera to 1e-12). Next test: scan the loss against Lambda with the network fixed (sharp or flat minimum).
* **Test (2) done (18 Nov, clean code `9aec769`, `solvers/lambda_profile.py`, `solvers/runs/lambda_profile/`):** profile of the loss against Lambda. For each fixed Lambda the network and E_a were refitted from the same trained
  start (200 Adam steps + 1,000 L-BFGS iterations, 1,000 frozen collocation points, identical for all Lambda; seed-42 Tier 2 network, 501-point data).

  | Lambda fixed | -12,000 | -13,646 (Cantera) | -14,600 | **-15,560** | -16,500 | -18,000 |
  | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
  | Train loss | 1.141 | 0.358 | 0.119 | **0.039** | 0.115 | 0.549 |
  | Loss on fresh points | 1.204 | 0.377 | 0.126 | 0.040 | 0.117 | 0.569 |

  The profile has a sharp, nearly symmetric minimum at about **-15,560** (parabola through the three lowest points: about -15,560, 14.0 % from the Cantera value); at the Cantera Lambda the loss is **9x higher**. The fresh-point loss
  follows the train loss, so this is not an overfitting artefact. **So Lambda is well identified, not weakly identified: the loss itself prefers about -15,560.** Combined with tests (1) and the grid study, the offset is not
  the reference grid, not the data grid, not the optimiser, and not weak sensitivity. What remains is a model-form difference: the PINN's equations (as implemented in `case_ctf_pre.py`, with Gas1D properties that match Cantera
  to 1e-12) are not consistent with the Cantera solution at its own Lambda. A single seed and one start; the refit budget is short, so absolute loss values are only comparable within the table.
  Next test: evaluate the PINN residual on the Cantera reference fields themselves (a network fitted to all reference points, Lambda scanned) to find which equation term disagrees (momentum/Lambda coupling, boundary values, transport form).
* **Cause found (18 Nov): the PINN runs at 1.14 atm against a 1 atm reference.** `solvers/residual_on_reference.py` evaluates the PINN's own residual (`Case.ode`) on the Cantera reference, using a cubic spline of
  the 4,001-point solution as a differentiable stand-in for the network (no training). Lambda enters only the radial-momentum residual, linearly, so the Lambda that zeroes it at each point ("implied Lambda") is exact.

  | Gas pressure used by Gas1D | Implied Lambda (mean, std over x) | Preheat zone | Momentum residual (mean square) | Energy residual | Species residuals |
  | :--- | :--- | :--- | :--- | :--- | :--- |
  | 115,735 Pa (state after `Case.__init__`, as in every run so far) | **-15,504** (223) | -15,505.85, std 0.003 | 0.472 | 2.23 | 1.1 to 2.1 |
  | 101,325 Pa (reset after building the Case) | **-13,577** (13) | -13,575.3, std 0.000 | 2.3e-5 | 4.9e-3 | 0.003 to 0.005 |

  (Residuals at the Cantera Lambda -13,575 and the true E_a 8.368e7; Cantera's own L is -13,575.25.) Cause: `Case.__init__` calls `args.gas.X = "N2:1"` and then `set_equivalence_ratio(...)`; Cantera keeps the density
  fixed when the composition is set, so the pressure of the shared gas drifts from 101,325 to 115,734.9 Pa. `Gas1D` reads `gas.P` on every call (density, diffusion coefficients, reaction rates), so
  the equations are evaluated at 1.142 atm while the reference, boundary velocities and observations are at 1 atm. Gas1D's density is exactly 1.14221 x Cantera's at every point (viscosity and conductivity agree
  to every digit), and the momentum equation is linear in density, so implied Lambda = 1.142 x -13,575 = -15,505. The offset in every earlier Case 3 run (14 %, all optimisers, seeds, engines and data grids) follows.
  The same code path is used by `counterflow_prem/src/main_ctf_pre_inv.py`, so the Phase 1 baseline has it too. Whether the upstream FlamePINN-1D repository has it has not been checked.
  Fix: `fast_pinn.py` resets the gas to 1 atm after the Case is built (first an opt-in `--fix-pressure`, **default since Tier 8**; `--legacy-pressure` reproduces the old runs; same flag in `main_ctf_pre_inv.py` and the benchmark runner). Test: `test_fix_pressure_resets_gas_to_one_atm`.
  Tier 8 (`solvers/runs/tier8_fixedP/`, 3 seeds, Tier 2 recipe) reruns Case 3 with the fix; results are in the next section when finished.
* Consequence for the write-up: do not describe 14 % as a "reference discretisation floor" or as weak identifiability. What is established is that it is the same for Adam, hybrid,
  every seed and both engines (so not an optimisation artefact) and that the reference Lambda itself is grid-converged to under 1 %.

## 5b-8. Tier 8: Case 3 hybrid with the pressure fixed (18 Nov 2026, code `28dc5d0`, RTX 4050 Laptop, seeds 42/43/44)

Same recipe as Tier 2 (v1 engine, Adam 500 then L-BFGS 5,000 iterations, 1,000 collocation points); the only change is the pressure reset (first the opt-in `--fix-pressure`; since 18 Nov it is the default, and `--legacy-pressure` restores the old behaviour).
Command: `python solvers/benchmark.py run --case case3 --seeds 42 43 44 --configs v1_hybrid --n-domain 1000 --adam-steps 500 --lbfgs-maxiter 5000 --iter-per-step 50 --out-root solvers/runs/tier8_fixedP`.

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

## 5b-9. Tier 9: full-length baseline and v1 + Adam reruns with the pressure fixed (18 Nov 2026, code `d63fc53`, RTX 4050 Laptop, seed 42, run one after the other)

Baseline: `python main_ctf_pre_inv.py --n_iter_s1 5000 --n_iter 50000 --seed 42 --ckpt_period 0 --results_root solvers/runs/tier9_baseline_fixedP` (pressure reset is the default since `d63fc53`). v1 + Adam: `benchmark.py run --case case3 --seeds 42 --configs v1_adam --n-iter 50000 --out-root solvers/runs/tier9_adam50k_fixedP`.

| Run (seed 42, 50,000 steps) | Lambda error | E_a error | wall-clock | field L2RE (501 pts) |
|---|---|---|---|---|
| Phase 1 baseline, as built (RESULTS 9A) | 13.82 % | 1.42 % | 26,555 s (7.4 h) | 0.0 to 1.4 % |
| **Phase 1 baseline, pressure fixed** | **0.089 %** | **0.678 %** | 27,974 s (7.8 h; Stage 2 27,923 s = 558.5 ms/step) | 0.02 to 1.24 % |
| v1 + Adam, as built (Tier 2) | 13.76 % | 1.47 % | 7,888 s (2.2 h) | |
| **v1 + Adam, pressure fixed** | **0.133 %** | **0.618 %** | 8,618 s (2.4 h) | 0.02 to 1.15 % |
| v1 + hybrid, pressure fixed (Tier 8, 3 seeds) | 0.072 % (0.072 to 0.073) | 0.84 % (0.82 to 0.85) | about 1,190 s (20 min) | 0.02 to 1.4 % |

* The pressure fix removes the Lambda error in the original code path as well as in ours (13.8 to 0.09 %), and lowers E_a error (1.42 to 0.68 %). Same steps, same seed.
* The engine speed-up holds: 3.25x end to end (27,974 s to 8,618 s) at 0.62 vs 0.68 % E_a and 0.13 vs 0.09 % Lambda; the earlier 3.39x was measured with a baseline that ran 5 % faster, i.e. run-to-run spread of the baseline is of that order (single runs).
* The hybrid is 23x faster than the baseline for 0.16 pp more E_a error and 0.02 pp less Lambda error (3 seeds against 1).

**Generalisation** (`generalization.py`, CPU; baseline loaded with `--checkpoint model_last-50000.pt`, parameters from `parameters_history.csv`; JSON in each run folder):

| Model | fresh-point PDE loss | train PDE loss | ratio | worst field vs 4,001-pt Cantera |
|---|---|---|---|---|
| Baseline, fixed | 0.0199 | 0.0083 | 2.4 | 2.88 % |
| v1 + Adam, fixed | 0.0151 | 0.0065 | 2.3 | 2.79 % |
| v1 + hybrid, fixed (3 seeds) | 0.0057 to 0.0072 | 0.0046 to 0.0053 | 1.2 to 1.4 | 2.99 % |

All fixed models hold the physics off their training points (ratio 1.2 to 2.4, against 8,500 for the 50k L-BFGS run) and agree to within 0.3 pp on the worst unseen-field error, which is set by the 501-point data (5b-8). The Adam models redraw points every 10 steps, so their train loss is on a recent batch and their ratio is higher than the hybrid's frozen-point one.
Caveats: one seed for the baseline and Adam runs; noise-free data.

## 5b-10. Tier 11: Case 3 warm-started ensemble at 2 % noise (18-19 Nov 2026, code `87f4a32`, RTX 4050 Laptop)

STAND-IN noise setup (relative 2 % Gaussian on the Case 3 observations, new draw per seed); the anchor (Tier 8 seed 42) was trained noise-free. Module 1's real Case 3 files are not yet available, so treat as indicative, one problem only.

| | warm (seeds 101-108) | scratch (seeds 201-203) |
|---|---|---|
| wall time per member | about 4.1-5.9 min | about 19-20 min |
| Lambda mean / sd | -13,635 / 104 (0.76 %) | -13,631 / 136 (1.00 %) |
| Lambda error of the mean | 0.085 % | 0.111 % |
| Ea mean / sd | 8.328e7 / 7.4e5 (0.89 %) | 8.335e7 / 1.0e6 (1.22 %) |
| Ea error of the mean | 0.47 % | 0.40 % |
| per-member Lambda error | 0.11-1.13 % | 0.03-1.15 % |
| per-member Ea error | 0.02-1.98 % | 0.40-1.61 % |
| truth inside mean +/- 2 sd | Lambda yes, Ea yes | Lambda yes, Ea yes |
| members within 2 sd of truth | 8/8 (Lambda), 7/8 (Ea) | 3/3, 3/3 |
| fresh-point PDE loss / train | 1.00-1.28 | 1.07-1.20 |
| worst unseen-field L2RE | 2.8-4.1 % | 3.4-3.5 % |

Reading: warm-started members are about 4-5x cheaper and give an ensemble as good as from-scratch members (spread and mean error comparable, n=3 for scratch so the comparison is weak). Generalisation holds (ratios near 1; field error is at the data-resolution level seen in Tier 9). The member spread (0.8-0.9 %) is the same size as the per-member error, so the ensemble spread is a usable error scale here, but 8 members on one problem is not a coverage study. Caveat: noise-free anchor. Data: `solvers/runs/tier11_case3_ensemble/generalization.json`.

## 5b-11. Tier 12: Case 3 pilot on a Module 1 dataset (19 Nov 2026, code `3b5b06b`, RTX 4050 Laptop)

Data: `case3_gaussian_n02_obs16.npz` (Gaussian 2 %, 16 sensors, u/V/T and 5 species, one fixed noise draw; Module 1, PR #5). Anchor and clean control trained from scratch (hybrid, 500 Adam + L-BFGS); 8 warm members (seeds 301-308, same data, new collocation points and initialisation).

| run | Lambda error | Ea error | fresh/train PDE ratio | worst unseen-field L2RE |
|---|---|---|---|---|
| clean control (same 16 sensors, noise-free values) | 0.017 % | 0.225 % | 1.30 | 1.45 % |
| noisy anchor | 0.077 % | 0.503 % | 1.20 | 3.35 % |
| 8 warm members, individual | 0.03-0.21 % | 0.24-0.90 % | 0.99-1.55 | 3.26-3.45 % |
| 8 warm members, ensemble mean | 0.108 % | 0.599 % | | |
| 8 warm members, sd (of the parameter) | 0.10 % | 0.20 % | | |

Time: anchor 20 min, warm members 4.0-4.8 min each, clean control 21.5 min.

Findings:
* The pipeline works end to end on Module 1 Case 3 files. The 2 % noise costs about 0.06 percentage points in Lambda and 0.28 pp in Ea relative to the clean control; the worst field error rises from 1.5 % to 3.3 %.
* **Under-coverage, as expected.** All members see the same noisy data, so their spread (0.10 % Lambda, 0.20 % Ea) is far smaller than the error of the ensemble mean (0.11 %, 0.60 %). Truth lies within the ensemble mean +/- 2 sd for Lambda (7 of 8 members within 2 sd) but only 1 of 8 members for Ea, and the Ea mean is about 3 sd from the truth. In Tier 11, where each member had its own noise draw, the spread (0.76 %, 0.89 %) matched the errors. So an ensemble that varies only the training (initialisation, collocation points) measures optimisation variance, not data-noise variance, and it under-covers. Members must see independent noise draws (needs several draws per file from Module 1), or the ensemble must be recalibrated (conformal layer, Module 3).
* Generalisation holds for every member (ratio 0.99-1.55).

Data and runs: `solvers/runs/tier12_case3_pilot/` (generalization.json, STATUS.txt, run_tier12.ps1).

## 5b-12. Tier 13: loss-balancing pilots and speed-table seeds (20-21 Nov 2026, code `c06e8c9`, RTX 4050 Laptop)

Protocol = Tier 12: Case 3, `case3_gaussian_n02_obs16.npz`, anchor seed 42 from scratch (500 Adam + L-BFGS up to 5,000) plus 8 warm members (seeds 301-308; 200 Adam at lr 3e-4 + L-BFGS up to 1,000). Only the data-term weights differ. Baseline row = Tier 12 (data weight 100).

| variant | anchor Lambda / Ea error | members: Lambda error mean (range) | members: Ea error mean (range) | member sd Lambda / Ea | worst unseen-field L2RE | fresh/train PDE ratio |
|---|---|---|---|---|---|---|
| fixed 100 (Tier 12) | 0.08 / 0.50 % | 0.13 (0.03-0.21) % | 0.60 (0.24-0.90) % | 0.10 / 0.20 % | 3.3-3.5 % | 0.99-1.55 (anchor 1.20) |
| `anneal-mean` (period 50, alpha 0.9, cap 1e4) | 0.28 / 1.37 % | 0.38 (0.20-0.61) % | 1.13 (0.95-1.40) % | 0.14 / 0.16 % | 3.7-3.9 % | 0.95-1.37 (anchor 1.23) |
| fixed 1000 | 0.47 / 0.21 % | 0.19 (0.01-0.34) % | 0.33 (0.05-0.63) % | 0.14 / 0.19 % | 3.9-4.0 % | 0.91-1.37 (anchor 4.26) |

Weights reached by `anneal-mean` at the end of the anchor's Adam phase (u, V, T, O2, H2O, CH4, CO2, N2): 215, 2201, 79, 176, 249, 332, 367, 490. Wall-clock per member and per anchor is unchanged (210 s, 1,031 s).

**Decision D1: keep the fixed weight 100.** Gate rule: adopt only if the mean E_a error improves by more than the member-to-member spread (0.2 pp) and Lambda and the field error do not get worse.
* `anneal-mean` is worse on every measure (E_a 1.13 vs 0.60 %, Lambda 0.38 vs 0.13 %, fields 3.7-3.9 vs 3.3 %). Its largest weight went to V (2,201).
* Fixed 1000 lowers the mean E_a error by 0.27 pp, but Lambda gets worse (0.19 vs 0.13 %), the field error against the 4,001-point Cantera solution gets worse (3.9-4.0 vs 3.3-3.5 %), and the anchor's fresh-point residual is 4.3 times its training residual: heavier data weights fit the noise in the 16 sensors. One noisy dataset cannot tell a better E_a from a noise-aligned one, so this is not adopted.
* Caveats: single noise draw; only `anneal-mean` with this period and alpha; the paper's max rule was not run because the CPU preview showed it saturates at the cap. Reported as a null result.

**Speed-table seeds (v1 + Adam, 50,000 steps):** seed 42 Lambda 0.133 % / E_a 0.618 % (2.39 h, ran while another job used the CPU), seed 43 0.136 % / 0.589 % (1.97 h), seed 44 0.052 % / 0.677 % (1.98 h). The Phase 1 baseline seeds 43 and 44 are still running.

Data: `solvers/runs/tier13_queue/` (balance_mean, fixed1000: `generalization.json`; adam50k).

## 5b-13. Tier 14: interval-method pilot (Case 1, 21 Nov 2026) and baseline seeds 43, 44

**Phase 1 baseline, fixed pressure, 3 seeds (50,000 Adam steps; RTX 4050 Laptop):**

| seed | Lambda error | E_a error | stage-2 wall-clock |
|---|---|---|---|
| 42 | 0.090 % | 0.678 % | 7.76 h |
| 43 | 0.053 % | 0.658 % | 8.30 h |
| 44 | 0.086 % | 0.665 % | 7.76 h |

Against the hybrid (Tier 8, 3 seeds, 0.32-0.34 h each; mean errors 0.07 % / 0.84 %) the hybrid is 23-26x faster for +0.17 pp E_a; v1 + Adam 50k (3 seeds, 2.0-2.4 h, 0.05-0.14 % / 0.59-0.68 %) is 3.3-4x faster at equal accuracy. Speed table complete on 3 seeds for every method.

**Interval-method pilot (decides how ensemble members get different data; plan gate D3).** Case 1, configuration Gaussian 5 %, 25 sensors. Anchor: seed 0 file (the library's own file), 30,000 Adam steps. 20 cases (data seeds 1-20, `solvers/draws.py`), K = 8 warm members each (2,000 Adam steps at lr 3e-4), three ways to give members different data: `boot` (sensors resampled with replacement), `param` (stored-sigma noise redrawn), `init` (same data; only the member seed differs). Truth = the reference parameters. Records: `solvers/runs/pilot_interval_records/`. CPU, 3 processes in parallel: a member takes 54-57 s (34 s alone).

| method | parameter | rmse of ensemble mean / mean member sd | 90 % / 95 % raw coverage (t, K=8) | mean-error bias |
|---|---|---|---|---|
| boot | sL | 0.96 | 0.95 / 0.95 | +0.05 % |
| boot | lambda | 0.97 | 0.80 / 0.90 | -4.3 % |
| boot | E_a | 0.94 | 0.75 / 0.85 | -0.8 % |
| param | sL | 1.15 | 0.90 / 0.95 | +0.01 % |
| param | lambda | 0.84 | 0.80 / 0.90 | -3.7 % |
| param | E_a | 0.93 | 0.85 / 0.85 | -0.6 % |
| init | all | 590-5500 | 0.00 / 0.00 | |

* **`init` collapses completely on Case 1:** the members have fixed (Hammersley) collocation points and start from one anchor, so with identical data they converge to the same values (sd 0.00 %). Tier 12's near-collapse on Case 3 (sd 0.1-0.2 %) is the same effect. Sharing the data across members gives no uncertainty.
* **`boot` and `param` give a correctly scaled spread:** rmse of the ensemble mean divided by the mean member sd is 0.84-1.15 for both. Raw coverage with the t quantile is 0.85-0.95 at the 95 % level (n = 20 cases, so +/- 0.1 binomial uncertainty), slightly low for lambda and E_a.
* **Spread does not rank the cases.** Spearman correlation between a case's member sd and its absolute error is +0.07 / +0.08 (boot, lambda / E_a) and +0.25 (sL), with n = 20 and a standard error of about 0.23, so we cannot tell it from zero. The spread is useful as a scale, not as a per-case difficulty indicator. A normalised conformal score is accordingly not better than the absolute one here: leave-one-out 95 % conformal widths relative to the true value are 6.6 / 50.7 / 8.4 % (absolute, boot: sL / lambda / E_a) against 7.3 / 234 / 17.0 % (normalised), with coverage 0.95 in both; the raw t interval is 6.6 / 59.9 / 9.5 %.
* **Decision D3: use `boot`** (closest to nominal coverage, no need for the stored sigma; ties with `param` are decided by simplicity). Lambda is poorly identified at 5 % noise (rmse 13.8 %), which is why its interval is wide whatever the method. The weak spread-error correlation does not trigger the plan's "conformalised point estimates" fallback yet, because n = 20 cannot establish it; the 40-case Tier A runs will.

## 5b-14. Tier 15: noisy Case 3 anchors overfit the frozen points; the fresh-point guard (21-22 Nov 2026, RTX 4050 Laptop)

Anchors for the coverage grid (seed 42, from scratch, 500 Adam + L-BFGS up to 5,000, 1,000 frozen points) on the official Module 1 files:

| anchor | Lambda / E_a error | fresh-point PDE loss / train loss | worst unseen-field L2RE |
|---|---|---|---|
| Gaussian 2 %, 16 sensors (Tier 12) | 0.08 / 0.50 % | 1.2 | 3.3 % |
| Gaussian 5 %, 25 sensors | 0.49 / 5.9 % | 1.0e6 | 6.9 % |
| Gaussian 10 %, 50 sensors | 1.4 / 5.1 % | 1.6e7 | 14.3 % |
| Laplace 5 %, 25 sensors | 1.9 / 1.4 % | 8.7e3 | 5.1 % |

At the end of the Adam phase the fresh-point loss of these anchors is moderate (3.8-7.8, measured at step 500); it explodes during L-BFGS on the frozen points, the same mechanism as the long noise-free run of Tier 3, now reached within 5,000 iterations because the noisy data are fitted harder. Warm members inherit it, so these anchors cannot start the grid unguarded.

**Fresh-point guard** (`solvers/fresh_guard.py`, `--fresh-guard`): during L-BFGS the objective on 1,000 points that are not training points (PDE residual + data terms, DeepXDE's `loss_test`) is logged at every outer step (50 iterations); L-BFGS stops when it stays above 3 times its best for 3 steps and the best state (weights and inferred parameters) is restored.

Gaussian 5 %, 25 sensors with the guard: best validation at step 1,250, stopped at step 2,500 (L-BFGS 2,000 iterations instead of 5,000), 10.6 min instead of 23 min. The validation objective is flat (11.1-12.0) from step 550 to 1,600 and then rises to 45 by 2,500 while the train loss keeps falling.

| Gaussian 5 %, 25 sensors | Lambda / E_a error | fresh/train ratio | worst unseen-field L2RE | time |
|---|---|---|---|---|
| unguarded (5,000 L-BFGS iterations) | 0.49 / 5.9 % | 1.0e6 | 6.9 % | 23 min |
| guarded | 1.59 / 4.99 % | 1.3 | 5.4 % | 10.6 min |

The guard restores generalisation (ratio 1.3), lowers the field error and halves the cost. It does not improve the parameters: the errors of 1.6 % and 5 % are of the size expected from this one noisy draw (Case 1 shows Lambda errors of 10-14 % at 5 % noise), and the unguarded Lambda of 0.49 % was luck of an overfitted model. 
**All four anchors guarded, plus the clean-sensor control** (22 Nov 2026; same recipe, seed 42; `solvers/runs/case3_grid/run_guard_anchors.ps1`):

| anchor | Lambda / E_a error | guard (best validation step, stop step) | best fresh-point objective | time |
|---|---|---|---|---|
| Gaussian 2 %, 16 sensors | 0.07 / 0.51 % | 4,050, never stopped | 1.36 | 19.6 min |
| Gaussian 5 %, 25 sensors | 1.59 / 4.99 % | 1,250, 2,500 | 11.1 | 10.6 min |
| Gaussian 10 %, 50 sensors | 5.30 / 1.44 % | 850, 1,750 | 42.9 | 5.8 min |
| Laplace 5 %, 25 sensors | 0.38 / 1.30 % | 1,850, 4,800 | 9.9 | 15.7 min |
| control: Gaussian 5 % sensors, noise-free values | 0.04 / 0.77 % | 5,200, never stopped | 0.019 | 23.1 min |

Reading: (i) the control uses the same 25 sensors and recipe as the Gaussian 5 % anchor and recovers Lambda to 0.04 % and E_a to 0.77 %, so the 1.6 % / 5 % errors of the noisy anchor come from the sensor noise, not from the optimiser; its fresh-point objective is about 500 times lower (0.019 vs 11), which is the noise floor of the data term. (ii) A single anchor's error is one noise draw: Gaussian 10 % with 50 sensors has a larger Lambda error (5.3 %) than the 5 % / 25-sensor case, so accuracy must be judged over many draws (the coverage grid). (iii) The Gaussian 2 % anchor never triggered the guard and ran all 5,000 L-BFGS iterations (about 2x the earlier time estimate). Fresh/train ratios and unseen-field L2RE were not recomputed for the new anchors (only the guard's validation objective is reported). Ensemble members for the grid use the same guard (`ensemble.RECIPES["case3"]`, `fresh_guard=True`).

## 5b-15. Tier 16: coverage grids, Case 1 (four configurations) and Case 3 (configuration G5-25) (22-23 Nov 2026)

Protocol. One configuration = (noise type, noise level, N_obs). One case = one independent noisy dataset (`data_seed` 1-20; seed 0 is the official file and is reserved for the anchor, so no case is seen by its anchor). Per configuration one anchor trained from scratch on the seed-0 file; per case 8 warm-started members (`--method boot`: each member sees the sensors resampled with replacement), K = 8. Case 1: CPU, anchor 30,000 Adam steps, members 2,000 Adam steps (about 60 s each with four jobs in parallel). Case 3: GPU, guarded anchor and guarded members (Tier 15), members 200 Adam + L-BFGS up to 1,000 (4.7 min each). Records: `data/records/case1_grid/`, `data/records/case3_grid/`; analysis: `solvers/grid_check.py` (uses `calibration/conformal.py`). Unit of analysis = one case; the case estimate is the mean of its members. 20 cases per configuration, so every coverage figure has a 95 % interval of about +-20 points.

Error of the ensemble mean (mean absolute, % of true) and 90 % absolute split-conformal interval width (% of true, leave-one-out, 19 calibration cases):

| config | s_L err / width | lambda err / width | E_a err / width |
|---|---|---|---|
| Case 1 G2-50 | 0.29 / 1.8 | 2.8 / 9.8 | 0.41 / 1.8 |
| Case 1 G2-25 | 0.36 / 1.5 | 4.6 / 19 | 0.75 / 2.7 |
| Case 1 G5-50 | 0.88 / 3.6 | 5.8 / 26 | 0.76 / 4.1 |
| Case 1 G5-25 | 1.18 / 4.4 | 11.8 / 46 | 1.82 / 7.8 |

| config | Lambda err / width | E_a err / width |
|---|---|---|
| Case 3 G2-16 (guarded) | 0.96 / 4.3 | 1.07 / 4.7 |
| Case 3 G5-25 (guarded) | 1.83 / 8.0 | 2.33 / 9.8 |
| Case 3 L5-25 (guarded) | 2.38 / 10.4 | 2.64 / 13.8 |
| Case 3 G10-50 (guarded) | 3.28 / 11.8 | 3.23 / 16.5 |

Case 3 (all four configurations, 20 cases each, pass 1 finished 24 Nov 20:50; 4.7 min per member while the CPU was shared, 3.5 min when it was free): raw 90 % coverage (mean +- 1.645 sd) for Lambda / E_a is 0.75 / 0.90 (G2-16), 0.80 / 0.70 (G5-25), 0.60 / 0.85 (L5-25), 0.70 / 0.75 (G10-50). The L5-25 and G10-50 Lambda values are significantly below nominal (Wilson 95 % intervals 0.39-0.78 and 0.48-0.85); in L5-25 the member spread (1.6 %) is well below the Lambda error (2.4 %, RMS ratio 1.60). Lambda carries a positive bias in three of the four configurations (+0.84 %, +1.30 %, +1.65 %; t = 1.8 to 2.2 each; -0.17 % in G2-16); it is not inherited from the anchors (the G10-50 anchor errs the other way, -5.3 %). More sensors do not offset more noise on Case 3: G10-50 (50 sensors) has larger errors than G5-25 (25 sensors). Leave-one-out conformal coverage is 0.90 / 0.95 on all eight parameter sets.

Findings.
1. **[Corrected 1 Dec 2026]** The leave-one-out coverage (0.90 / 0.95 on every set) is not evidence: with absolute scores it equals ceil(n(1-alpha))/n for any scores (Amritha, checked on normal, t2, uniform and bimodal scores and on ours), so it cannot fail. The real test is coverage on held-out cases: odd/even case splits and fresh seeds, see Tier 24 (`solvers/split_coverage.py`). The 50/50 random splits (0.91 +- 0.12 at 0.10) are a valid test. LOO widths remain valid.
2. Raw ensemble intervals (mean +- 1.645 sd of the members) cover 75-90 % at the 90 % level for Case 1 and 80 % (Lambda), 70 % (E_a) for Case 3 G5-25. All Case 1 values are within the 20-case uncertainty of 90 %; Case 3 E_a is below nominal beyond it (Wilson 95 % interval 0.48-0.85), because its residuals are heavy-tailed (sd of standardised residual 2.05, largest 6.0). The ratio RMS(error)/RMS(spread) is 0.79-1.42: the spread has the right size on average.
3. The spread does not say which cases are worse: Spearman(sd, |error|) is between -0.47 and +0.31 over the 14 configuration-parameter sets with no significant positive value (one significant negative, Case 1 G2-50 s_L, p = 0.03, one of 14 tests). Normalised conformal scores (error / spread) are therefore no tighter than absolute ones and are wider in nearly all cases (for example Case 1 G5-25 Lambda: 81 % vs 46 %). Use absolute scores.
4. Noise and data shortage are separable on this grid: at fixed noise, 25 -> 50 sensors roughly halves the Lambda error and interval width (G5: 46 -> 26 %; G2: 19 -> 10 %); at fixed sensors, 5 % -> 2 % noise does about the same.
5. Lambda is the weakly identified parameter: at G5-25 mean error 11.8 %, max 25 %, standardised residual sd 2.4 (largest 9.3); s_L and E_a are within 0.3-2.3 % everywhere.
6. K barely matters: subsampling the first 4, 6, 8 members changes mean error by under 0.2 points and raw coverage by 5-15 points (noise-level).

7. A fit-quality score does not rescue the normalised intervals (`solvers/residual_score.py`, Case 1, no new runs): the case score is the mean over members of the final training objective (PDE + data misfit). Spearman(score, |error|) over the 12 configuration-parameter sets is between -0.52 and +0.32, none significantly positive (one significant negative, G5-50 s_L, -0.52, p = 0.02, one of 12), and score-normalised conformal intervals are wider than absolute ones in 7 of 12 sets at alpha 0.10 and narrower in 5 (by 1-19 %: s_L G2-25 1.45 vs 1.49 %, Lambda G2-25 17.7 vs 19.3 %, s_L G2-50 1.42 vs 1.75 %, Lambda G2-50 9.7 vs 9.8 %, E_a G2-50 1.63 vs 1.77 %; all five are the two 2 %-noise configurations, which have little between-case variation in score); coverage is nominal in both. The final objective measures mainly the noise floor of the data term, which differs between configurations, not the parameter error of one case. Neither the member spread nor the final fit loss says which case is worse; calibrated absolute intervals remain the result.

Not shown here (open): from-scratch independent ensemble on the same cases (Tier 17, running), Case 3 configurations G2-16, G10-50, L5-25 (running), Laplace noise on Case 1, comparison with a classical reference.

## 5b-16. Tier 17: warm-started against from-scratch ensembles, Case 1 (23-24 Nov 2026)

Question: does starting the members from the configuration's anchor change the ensemble compared with training every member from scratch? Protocol: Case 1, configurations G5-25 and G5-50, cases 1-10 (the same cases as Tier 16), K = 8 members per case. Scratch member = 30,000 Adam steps from a random initialisation (the anchor recipe), warm member = 2,000 Adam steps from the anchor. For member m of case c the two ensembles use the same bootstrapped sensor set (same member seed), so only the initialisation differs. CPU, six processes in parallel (`solvers/runs/case1_scratch/`), `solvers/warm_vs_scratch.py`; records `data/records/case1_scratch/`.

| config | parameter | mean abs. error warm / scratch | mean spread warm / scratch | raw 90 % coverage warm / scratch | conformal 90 % width warm / scratch |
|---|---|---|---|---|---|
| G5-25 | s_L | 1.53 / 1.64 % | 1.41 / 1.45 % | 0.80 / 0.80 | 6.5 / 6.2 % |
| G5-25 | lambda | 11.71 / 11.72 % | 12.8 / 13.2 % | 0.80 / 0.80 | 46.2 / 44.6 % |
| G5-25 | E_a | 1.90 / 1.91 % | 2.09 / 2.10 % | 0.80 / 0.80 | 8.1 / 8.0 % |
| G5-50 | s_L | 1.10 / 1.09 % | 0.93 / 0.95 % | 0.60 / 0.60 | 4.0 / 3.9 % |
| G5-50 | lambda | 6.98 / 6.93 % | 8.7 / 8.9 % | 0.70 / 0.70 | 26.9 / 27.0 % |
| G5-50 | E_a | 0.87 / 0.87 % | 1.21 / 1.22 % | 0.90 / 0.90 | 4.1 / 4.1 % |

Cost: 60 s per warm member against 1,113-1,151 s per scratch member, 18.6 times (CPU, six parallel jobs).

Reading. (i) Warm and scratch ensembles agree in every metric: the paired difference in mean absolute error is between -0.05 and +0.11 percentage points, none significant (permutation p from 0.055 to 0.98; the smallest, G5-50 E_a, is a difference of 0.01 points). (ii) The per-case errors of the two ensembles are correlated at 0.99-1.00 and their means differ by 0.01-0.8 %: the error of a case is set by its noise draw, which both ensembles see, not by the initialisation. (iii) The spread is also unchanged, so the spread comes from the sensor resampling and not from the starting point. (iv) Hence the warm start gives the same intervals 18.6 times cheaper; this supports claim C-C for Case 1. Limits: 10 cases per configuration, two Gaussian configurations.

Case 3 (GPU, 25 Nov 2026): configuration G5-25, cases 1-6, K = 5 members per case, same protocol (scratch member = Stage 1 + 500 Adam + L-BFGS up to 5,000 with the fresh-point guard, 16.6 min; warm member = the grid member of the same member seed, 4.8 min; 3.5 times cheaper). Mean absolute error warm / scratch: Lambda 1.77 / 1.92 %, E_a 2.13 / 1.93 %; mean member spread 2.32 / 2.42 % and 2.11 / 2.32 %; paired difference in error +0.15 points (permutation p = 0.50) and -0.20 points (p = 0.19); the per-case errors of the two ensembles correlate at 0.95 and 0.99. Warm and scratch agree again, within the noise of six cases; with six cases a conformal width or a coverage figure cannot be computed (the 90 % band needs 9 calibration cases) and the raw coverage values (1.00 / 0.83 for Lambda, 0.67 / 0.67 for E_a) are not informative. The cost saving is smaller on Case 3 (3.5x) than on Case 1 (18.6x) because the scratch Case 3 member is already stopped early by the guard and a warm member still needs 200 Adam steps and up to 1,000 L-BFGS iterations.

Case 3 extended to 10 cases (GPU, 30 Nov 2026, `solvers/runs/gpu_queue5`): cases 7-10 of the scratch ensemble (K = 5, same recipe) finished; 20 further scratch members, 1,130 s per scratch member on average over the 50 members. On the 10 common cases (`warm_vs_scratch.py C3-G5-25 case3`): mean absolute error warm / scratch Lambda 1.85 / 1.86 % (paired difference +0.01 points, p = 0.94), E_a 2.00 / 1.92 % (-0.08 points, p = 0.40); mean spread 1.98 / 2.13 % and 2.02 / 2.30 %; error correlation between the two ensembles 0.96 and 0.99; leave-one-out conformal 90 % width 7.9 / 8.3 % (Lambda) and 8.1 / 8.7 % (E_a); raw 90 % coverage 0.90 / 0.80 (Lambda) and 0.70 / 0.70 (E_a). Cost 289 s per warm member against 1,130 s, **3.9 times cheaper** (warm = 26 % of scratch, the plan target was 25 %). The Case 3 statement of the six-case paragraph above is superseded by these ten-case numbers.

## 5b-17. Tier 18: Laplace and MC-dropout baselines against the warm ensemble, Case 3 G5-25, cases 1-6 (25 Nov 2026)

Baselines (both our adaptations, `solvers/laplace.py`, `solvers/mc_dropout.py`; one warm fine-tune per case, `solvers/laplace_baseline.py`, `solvers/mc_dropout_baseline.py`; comparison `solvers/baseline_compare.py`). Laplace: Gauss-Newton covariance of the inferred parameters, either alone (`params`) or together with the last layer's weights (`last_layer`); finite-difference Jacobian; training 4.7 min + Laplace 0.4 s (params) / 93 s (last layer) per case. MC dropout: p = 0.1 on the last hidden layer's features, shared mask; dropout active in the Adam phase of the anchor and the fine-tune and paused for L-BFGS (which needs a fixed objective); 30 masks, for each mask the network is frozen and the parameters are re-optimised; training 7.3 min + masks 2.4 min per case; no mask failed (0 of 30). Ensemble: the 8 warm grid members of the same case.

| parameter | method | mean abs. error | mean sd | RMS error / RMS sd | cover of mean +- 1.645 sd |
|---|---|---|---|---|---|
| Lambda | ensemble K = 8 | 1.38 % | 2.39 % | 0.63 | 1.00 |
| Lambda | Laplace last layer | 1.43 | 0.98 | 1.74 | 0.50 |
| Lambda | Laplace params only | 1.43 | 0.77 | 2.20 | 0.33 |
| Lambda | MC dropout (trained value) | 1.57 | 15.7 | 0.12 | 1.00 |
| E_a | ensemble K = 8 | 2.41 % | 1.82 % | 1.48 | 0.67 |
| E_a | Laplace last layer | 2.25 | 0.54 | 4.92 | 0.17 |
| E_a | Laplace params only | 2.25 | 0.04 | 64.6 | 0.00 |
| E_a | MC dropout (trained value) | 2.21 | 12.5 | 0.22 | 1.00 |

Reading (six cases, so the coverage figures are rough). (i) Point errors are the same for all methods (1.4-1.6 % and 2.2-2.4 %): the uncertainty method does not change the estimate. (ii) Laplace intervals are too narrow, the parameter-only version by a factor of 2 (Lambda) and 65 (E_a): with the network frozen, E_a is nearly fixed by the PDE terms and the Gauss-Newton covariance sees almost no freedom; adding the last layer helps but is still 1.7-4.9 times too narrow. (iii) MC dropout is the opposite: its standard deviation is 12-16 % of the true value against an error of 1.6-2.4 %, so the 100 % coverage is bought with intervals about ten times too wide and is not informative (RMS error / sd = 0.12-0.22); the mean of the masks is also less accurate than the trained value (2.7 against 1.6 % for Lambda). (iv) The ensemble is closest to the size of the error (0.63 and 1.48). This is the contrast the paper needs: the two cheaper baselines are mis-scaled in opposite directions. A fair comparison after conformal calibration needs at least 19 cases per baseline (6 here); that is the follow-up if the baselines are kept in the paper.

## 5b-18. Tier 19: Case 1 Tier B (eight more configurations, 40 cases each) and the baselines after calibration (26 Nov 2026)

**Case 1 Tier B** (CPU, 25-26 Nov; K = 8 boot members, warm from a per-configuration anchor, 40 cases each; `solvers/grid_check.py`). Mean absolute error of the ensemble mean, and the 90 % leave-one-out conformal width (absolute score), % of the true value:

| config | s_L err / width | lambda err / width | E_a err / width |
|---|---|---|---|
| G1-50 | 0.19 / 0.76 | 1.91 / 8.2 | 0.23 / 1.0 |
| G1-25 | 0.25 / 0.97 | 2.18 / 8.5 | 0.31 / 1.3 |
| G1-15 | 0.36 / 1.5 | 2.78 / 11.9 | 0.39 / 1.7 |
| L5-50 | 0.80 / 3.3 | 8.72 / 37.1 | 1.12 / 3.9 |
| L5-25 | 1.14 / 5.3 | 12.57 / 51.6 | 1.65 / 8.6 |
| G10-50 | 1.80 / 6.3 | 14.91 / 60.5 | 2.17 / 8.2 |
| G10-25 | 2.29 / 9.2 | 22.60 / 91.9 | 3.15 / 13.4 |
| G10-15 | 2.88 / 13.0 | 21.88 / 78.7 | 3.34 / 14.4 |

(together with Tier A: the lambda width is 8-12 % at 1 % noise, 10-20 % at 2 %, 27-47 % at 5 % and 60-92 % at 10 %; at fixed noise, more sensors narrow it, most clearly from 25 to 50 sensors at 2-10 % noise.) Raw 90 % coverage of mean +- 1.645 sd is 0.72-0.93 over the 24 configuration-parameter sets (most 0.78-0.90), RMS error / RMS sd 0.71-1.34. Spearman(sd, |error|) is positive in 19 of 24 sets with mean +0.12 (largest +0.38, lambda G10-25), so the spread carries at most a weak signal; score-normalised conformal intervals are narrower than the absolute ones in 4 of 24 sets (by 0.1-14 %) and wider in the other 20, so the absolute score stays the recommendation. Laplace-noise data (L5-25, L5-50) are about as wide as Gaussian 5 % data of the same sensor count; leave-one-out coverage is 0.90 / 0.95 everywhere.

**Baselines after calibration** (Case 3 G5-25, cases 1-20, `solvers/baseline_conformal.py`; the Laplace and dropout estimates are one fine-tune on the unresampled case data, the ensemble estimate is the mean of 8 members that each see a bootstrapped sensor set). Mean absolute error, raw 90 % coverage, Spearman(sd, |error|), and the 90 % leave-one-out conformal width with the absolute / normalised score (% of true):

| parameter | method | mean abs. error | raw cover | Spearman | width abs / norm |
|---|---|---|---|---|---|
| Lambda | ensemble K = 8 | 1.83 % | 0.80 | +0.02 | 7.97 / 8.14 |
| Lambda | Laplace last layer | 1.61 | 0.55 | -0.16 | 6.76 / 6.87 |
| Lambda | Laplace params only | 1.61 | 0.35 | -0.09 | 6.76 / 6.90 |
| Lambda | MC dropout | 1.86 | 1.00 | +0.01 | 9.77 / 10.26 |
| E_a | ensemble K = 8 | 2.33 | 0.70 | -0.06 | 9.79 / 20.33 |
| E_a | Laplace last layer | 2.42 | 0.15 | +0.36 | 9.50 / 8.22 |
| E_a | Laplace params only | 2.42 | 0.00 | +0.09 | 9.50 / 9.25 |
| E_a | MC dropout | 2.59 | 1.00 | -0.37 | 9.94 / 13.04 |

Reading. After conformal calibration the four methods give intervals of about the same width (Lambda 6.8-9.8 %, E_a 9.5-9.9 % with the absolute score): the width is set by the error of the point estimate, not by how the method scales its own uncertainty. The ensemble's advantage is limited to the raw scale of its spread (RMS error / sd about 1 where Laplace is 2-65 times too narrow and dropout 5-8 times too wide). The Laplace estimate is slightly more accurate than the ensemble mean (Lambda 1.61 against 1.83 %): the bootstrapped members fit fewer distinct sensors, which costs a little accuracy. The only hint that a method's sd carries information is Laplace last layer for E_a (Spearman +0.36, p about 0.1 with 20 cases); with its normalised score the E_a interval is 8.2 % against 9.8 % for the ensemble with the absolute score. One configuration, 20 cases. Consequence for the paper: by the rule of plan section 3.3 (spread uncorrelated with error, Spearman below 0.2) the ensemble should be presented as providing a raw uncertainty of the right scale and a calibrated interval through conformal prediction, not as a method that beats cheaper uncertainty estimates after calibration; the case for the ensemble then rests on the raw scale, on the noise / data-shortage analysis and on sensor placement from the ensemble variance (to be tested against Laplace-variance placement).

## 5b-19. Tier 20: sensor placement test, Case 1 (26-27 Nov 2026)

Protocol (`solvers/sensor_placement.py`, `solvers/placement_analysis.py`; records `data/records/placement/C1-G5.csv`). Gaussian 5 % noise; five replicates (a replicate = one noise realisation of the whole reference grid, so a sensor keeps its measurement when others are added); every trajectory starts from the same 10 evenly spaced sensors and adds one sensor at a time up to 25 (15 additions); after every addition an ensemble of K = 6 bootstrap members, warm from the C1-G5-25 anchor, is trained on the sensors so far (52 s per member). Rules for the next sensor, all with at least 25 grid points (of 10,000) between sensors except `uniform`: `variance` = largest normalised ensemble variance of the predicted T and u; `random`; `uniform` = middle of the largest gap; `gradient` = largest |dT/dx| of the ensemble-mean temperature. Same start, same noise and same member seeds for all rules of a replicate (paired). 5 replicates x 4 rules x 15 steps + 5 initial ensembles = 305 ensembles, 1,830 trainings, about 8 CPU-hours.

Mean over the 15 steps (11-25 sensors) and the 5 replicates, with the paired difference variance minus random (replicates in which variance is better, exact sign-flip p; with 5 replicates the smallest two-sided p is 0.0625):

| metric | uniform | random | gradient | variance | variance - random |
|---|---|---|---|---|---|
| lambda sd (% of true) | 16.3 | 20.3 | 17.0 | 16.5 | -3.8 (4/5, p = 0.13) |
| E_a sd (%) | 2.41 | 2.70 | 2.66 | 2.33 | -0.38 (5/5, p = 0.06) |
| s_L sd (%) | 1.63 | 1.46 | 1.77 | 1.79 | +0.33 (1/5, p = 0.19) |
| lambda abs. error (%) | 10.1 | 15.9 | 10.5 | 10.4 | -5.5 (4/5, p = 0.19) |
| E_a abs. error (%) | 1.64 | 2.23 | 1.62 | 1.51 | -0.72 (4/5, p = 0.19) |
| T L2 error (%) | 1.42 | 1.78 | 1.26 | 1.53 | -0.25 (3/5, p = 0.31) |

At 25 sensors the mean lambda sd is 9.4 % (variance), 10.8 (random), 11.6 (gradient), 12.3 (uniform) and the E_a sd 1.4-1.7 % for all rules. The rule with the lowest lambda sd differs from replicate to replicate (uniform, uniform, variance, gradient, random).

Reading. (i) Every rule that uses structure (uniform, gradient, variance) gives a lower lambda error and a lower or equal spread than random placement over the whole curve (lambda error 10.1-10.5 % against 15.9 %); (ii) variance guided by the ensemble is better than random in 4 of 5 replicates for lambda and 5 of 5 for E_a, but with five replicates the evidence is suggestive and not significant (p 0.06-0.19), and (iii) it is not better than the simple rules: the means of `uniform` and `variance` are within 0.2 percentage points of lambda sd and E_a sd and `gradient` has the lowest temperature error. The ensemble variance therefore works as a placement criterion, but this test does not show that it needs an ensemble: a space-filling or front-weighted rule does as well on this configuration. More replicates (the cost of one is 1.6 h on one CPU worker) and a placement rule from the Laplace variance would be the next tests; they are not part of the plan so far.

## 5b-20. Tier 21: Case 3 coverage grid complete, 40 cases per configuration (24-28 Nov 2026)

Pass 2 (cases 21-40) of the four Case 3 configurations finished on 27 Nov 23:07 (GPU, guarded anchors and members, K = 8 boot members, 320 members per configuration; member time 3.4-5.3 min). `solvers/grid_check.py`, 40 cases per configuration, leave-one-out conformal with 39 calibration cases:

| config | parameter | mean abs. error | bias (t) | raw 90 % cover | RMS err / RMS sd | Spearman | 90 % width abs / norm | 95 % width abs |
|---|---|---|---|---|---|---|---|---|
| G2-16 | Lambda | 0.89 % | -0.04 (-0.2) | 0.82 | 1.14 | -0.00 | 4.3 / 3.8 % | 5.6 % |
| G2-16 | E_a | 1.18 % | -0.08 (-0.3) | 0.78 | 1.28 | +0.07 | 4.8 / 8.5 | 5.8 |
| G5-25 | Lambda | 1.86 | +0.74 (+2.1) | 0.78 | 1.08 | -0.07 | 8.1 / 9.1 | 9.0 |
| G5-25 | E_a | 2.30 | +0.34 (+0.8) | 0.65 | 1.08 | +0.08 | 9.8 / 12.1 | 10.3 |
| L5-25 | Lambda | 2.23 | +1.34 (+3.6) | 0.62 | 1.38 | -0.11 | 8.4 / 12.4 | 10.5 |
| L5-25 | E_a | 2.39 | +0.15 (+0.3) | 0.82 | 1.17 | +0.45 | 9.9 / 12.3 | 14.2 |
| G10-50 | Lambda | 3.46 | +1.46 (+2.5) | 0.75 | 1.20 | +0.15 | 13.2 / 14.0 | 13.7 |
| G10-50 | E_a | 3.39 | +1.62 (+2.5) | 0.75 | 1.15 | +0.04 | 17.0 / 17.0 | 20.9 |

Reading. (i) [Corrected 1 Dec: LOO coverage is 0.90 / 0.95 by construction, see Tier 24; only the widths below are informative.] (ii) The raw ensemble interval under-covers on Case 3 (0.62-0.82 at the 90 % level, RMS error / RMS sd 1.08-1.38): the spread is 7-38 % too small. (iii) Lambda is biased upward when the data are noisy: +0.74, +1.34 and +1.46 % at 5 % Gaussian, 5 % Laplace and 10 % Gaussian noise (t = 2.1, 3.6, 2.5 with 40 cases), none at 2 % noise (-0.04 %); E_a has +1.62 % at 10 % noise (t = 2.5). The bias is not inherited from the anchors (the G10-50 anchor errs the other way) and grows with the noise, so it is a property of the noisy inverse problem; absolute conformal intervals centred on the estimate absorb it as extra width, and an interval corrected for the signed mean error of the calibration cases (or a conformal method with asymmetric intervals such as CQR) should be narrower: this is to be tested with the calibration code. (iv) The spread predicts the case error in one set only (L5-25 E_a, Spearman +0.45, p about 0.004, one of eight tests); the other seven are between -0.11 and +0.15, so the absolute score stays the choice (the normalised width is larger in seven of eight sets). (v) Case 3 widths for lambda: 4.3 % (2 % noise, 16 sensors), 8.1 % (5 %, 25), 8.4 % (Laplace 5 %, 25), 13.2 % (10 %, 50).

## 5b-21. Tier 22: fine-tune length ablation, PDE-only fresh ratio, clean-sensor control (28-30 Nov 2026)

**Ablation (GPU).** C3-G5-25, cases 1-6, K = 8 boot members, the member recipe changed through `run_study.py --adam-steps/--lbfgs-maxiter` (guard on, checkpoints dropped). The 200/1000 row is the grid itself on the same six cases.

| Adam / L-BFGS iterations | Lambda error of case mean | E_a error of case mean | Lambda spread (sd) | time per member |
|---|---|---|---|---|
| 50 / 500 | 1.61 % | 2.25 % | 2.50 % | 165 s |
| 100 / 1000 | 1.68 | 2.30 | 2.38 | 307 |
| 200 / 1000 (grid) | 1.38 | 2.41 | 2.39 | 284 |
| 200 / 2000 | 1.51 | 2.43 | 2.34 | 469 |

Reading. Longer fine-tuning does not improve the estimate: the four settings differ by about 0.3 percentage points in Lambda error, which is within the case-to-case variation of six cases. The shortest setting costs 42 % less per member than the grid recipe. Pilot result on one configuration; the grid recipe is kept (the grids were run with it), and the short setting is a candidate for a cost statement, not a changed protocol.

**PDE-only fresh-point ratio (CPU).** `solvers/pde_ratio_batch.py` (uses `solvers/generalization.py`; Case 3 only): mean squared residual of the 8 PDE equations on 3 draws of 1,000 new points divided by the PDE part of the final training loss, all 320 members of C3-G5-25. Median 1.12, mean 1.15, 95th percentile 1.43, range 0.93-2.26: the physics holds off the collocation points under the fresh-point guard. Records `data/records/pde_ratio/C3-G5-25.csv`. Case 1 is not covered (another residual engine).

**sigma = 0 clean-sensor control (CPU).** Case 1, noise level 0, K = 8 boot members, one case per N_obs (at level 0 all data seeds give the same file); anchors C1-G1-15, C1-G5-25, C1-G5-50 (`solvers/runs/cpu_extra/run_extra.ps1`). Error of the ensemble mean: Lambda 0.09 / 0.11 / 0.16 % and E_a 0.01 / 0.01 / 0.01 % at N_obs = 15 / 25 / 50. Without noise the error stays at about 0.1 %, the optimisation floor of the warm-started PINN (Case 1 has no Cantera pressure state), so the larger errors of the noisy grids come from the noise. One case per N_obs and a non-monotone floor (0.09 / 0.11 / 0.16 %): no trend is claimed. Records `data/records/sigma0_control/S0-{15,25,50}.csv`.

## 5b-22. Tier 23: partial observability, Case 1 G5-25 with T hidden (1 Dec 2026)

Protocol: only u observed (25 sensors, 5 % Gaussian noise), the T observation constraint removed (`solvers/noisy_data.py`, hidden-field rule; test `test_hidden_field_constraint_is_removed`), anchor retrained on the u-only official file (30,000 Adam steps, 09:04), then 20 cases x 8 warm boot members (`solvers/runs/partial_obs/run_partial.ps1`, 4 CPU workers, 69 s per member). Records `data/records/partial_obs/C1-G5-25-hideT.csv`. Same 20 cases of C1-G5-25 with T and u for comparison:

| parameter | mean abs. error T+u / u only | spread T+u / u only | raw 90 % cover T+u / u only | LOO conformal 90 % width T+u / u only |
|---|---|---|---|---|
| s_L | 1.18 / 1.60 % | 1.39 / 1.40 % | 0.90 / 0.75 | 4.4 / 5.4 % |
| lambda | 11.84 / 13.90 | 12.67 / 22.15 | 0.75 / 0.85 | 46.2 / 82.0 |
| E_a | 1.82 / 2.46 | 2.00 / 3.87 | 0.75 / 0.85 | 7.8 / 16.5 |

Reading. (i) Hiding T raises the error moderately (E_a 1.8 to 2.5 %) and the calibrated interval widths by 1.2 (s_L), 1.8 (lambda) and 2.1 (E_a) times; the leave-one-out conformal coverage of 0.90 is by construction (see Tier 24) and is not evidence; the widths are. Coverage on held-out cases was not measured for this set (20 cases; an odd/even split would use 10 calibration cases). (ii) The ensemble spread grows with the missing information (lambda 12.7 to 22.2 %, E_a 2.0 to 3.9 %) and its Spearman correlation with the error is +0.40 (p = 0.08, 20 cases), against +0.38 with T and u. (iii) Gopika's least-squares check (reference/, PR #8) finds u alone identifiable and T alone not (errors of about 50 % in s_L and lambda); the u-only PINN is therefore the informative test, and T-only was not run. (iv) Classical least squares with a known solver is much tighter than our intervals on Case 1 (u only: lambda 90 % half-width 4.3 %, E_a 0.57 %, against 41 and 8 % here); the PINN value lies in Case 3, in speed and in generality, not in Case 1 accuracy.

## 5b-23. Tier 24: correction of the coverage claim; coverage on held-out cases (1 Dec 2026)

**Correction.** Amritha pointed out that the leave-one-out conformal coverage reported in Tiers 16-23 equals ceil(n(1-alpha))/n for any set of absolute scores (each case is covered exactly when its rank among the n scores is at most k, and exactly k cases have such a rank), so 0.90 / 0.95 (e.g. 38/40 = 0.95) says nothing about the method. We reproduced this on simulated normal, t2 and bimodal scores (n = 20 and 40). The statements "conformal coverage is nominal on 44 sets" in Tiers 16, 19-21 and 23 are withdrawn as evidence; the leave-one-out **widths** are valid and stay. Real tests: (a) odd/even case split (calibrate on odd data seeds, test on even, and the reverse), (b) the fresh seeds 41-60 for C1-G5-25 and C1-G5-50. `grid_check.py` now labels its LOO coverage as by construction; the 50/50 random splits in its section 6 were already a valid test.

**(a) Odd/even splits, all 44 configuration-parameter sets (`solvers/split_coverage.py`, `data/records/split_coverage_oddeven.csv`).** Pooled over the two directions (40 test cases per set, 1,760 test cases per level): coverage **0.905** (95 % Clopper-Pearson 0.890-0.918) at alpha 0.10 and **0.958** (0.948-0.967) at alpha 0.05. Per set at 0.10: minimum 0.775, median 0.925, maximum 0.95; one of the 44 sets has an interval that excludes 0.90 (about the one or two expected by chance); at 0.05 none. Calibration on about 20 cases gives slightly conservative coverage, as expected from the ceil in the quantile.

## 5b-24. Tier 25: statistical audit of our own claims (1 Dec 2026, after Amritha's coverage correction)

Each item was checked on the records.

1. **Held-out coverage is an exchangeability check, not a test of the method (confirmed).** Every case of a configuration shares the same true parameters, sensor layout (`idx` identical across draws) and anchor; only the noise seed differs. Split conformal then gives expected coverage ceil((n+1)(1-alpha))/(n+1), e.g. 19/21 = 0.905 and 20/21 = 0.952 with 20 calibration cases; the odd/even results (0.905, 0.958) and the fresh-seed run test the pipeline (no leakage, no drift), not robustness. This is oracle, simulation-based calibration; a user does not know the true parameters. The missing experiment is calibration at one parameter point and testing at perturbed parameters (Gopika's Case 1 solver can generate such data); the noise-type and noise-level shift tests (A3) are the other meaningful tests.
2. **Pooled Clopper-Pearson intervals are too narrow (confirmed).** Over 1,760 test cases they assume independence; the two directions of the odd/even split share data, three parameters come from the same case, and the anchor is shared. Report the per-set range (0.775-0.95 at 0.10, median 0.925) and its consistency with theory.
3. **Baselines equal width after calibration is nearly a tautology and the cost claim must not be reversed (confirmed).** With the absolute score the width depends only on the point estimate, and all methods fine-tune from the same anchor. Per case on Case 3 G5-25: ensemble 8 x 275 s = 2,198 s; Laplace 381 s train + 70 s; MC dropout 380 s + 128 s, so the ensemble costs 4-5 times a baseline. The cost advantage is against scratch ensembles only. K = 8 against K = 1 (member 0 alone, LOO 90 % width): Case 3 G5-25 Lambda 8.13 vs 8.44 % (4 %), E_a 9.79 vs 10.76 % (9 %); G10-50 Lambda 13.2 vs 18.4 % (28 %); Case 1 G5-25 lambda 47.0 vs 49.5 %, E_a 8.4 vs 10.1 %; G10-25 lambda 91.9 vs 145.8 %. The ensemble pays most at high noise.
4. **Lambda bias is not anchor-specific (artefact not confirmed).** The from-scratch ensemble (no anchor) on the same 10 cases: signed Lambda bias +1.49 % (t = +2.79) against +1.47 % (t = +3.24) warm; E_a -1.21 % scratch (t = -1.76) against -1.08 % warm. The 40-case warm value is +0.74 % (t = +2.07). The t statistics come from eight sets (multiplicity), so the weakest are not significant after correction.
5. **Code version of the records (incorrect statement confirmed).** The grids were not produced with clean hash 6f425ec (28 Nov): the `git` column holds `-dirty` development hashes that differ between passes (e.g. C1-G5-25 cases 1-20 `ade8405-dirty`, 21-40 `81111e1-dirty`). Drift test, cases 1-20 against 21-40, 48 sets (Mann-Whitney on the absolute error): 3 with p < 0.05 (C1-G1-25 s_L, C1-G2-50 E_a, C1-G5-50 E_a), 2.4 expected by chance; no systematic shift.
6. **sigma = 0 floor attributed to the Cantera pressure state (incorrect, confirmed).** Case 1 has no Cantera state; the floor is the optimisation floor of the warm-started PINN. One case per N_obs and non-monotone (0.09 / 0.11 / 0.16 %): no trend or objective-4 claim from it.
7. **C-C cost target (miss confirmed).** 289 / 1,130 = 25.6 %, above the 25 % target; the saving is 3.9 times.
8. **Ablation timing (caveat confirmed).** 100/1000 took 307 s against 284 s for 200/1000, so the runs saw different machine load. The within-ablation ratios are the clean ones: 165 / 307 / 469 s for 50/500, 100/1000, 200/2000 (50/500 is 35 % of 200/2000); "42 % cheaper than the default" compares across runs and is flagged.
9. **Spread is weakly informative, not uninformative (confirmed).** Over the 44 sets Spearman(spread, error) has mean +0.12, median +0.10, positive in 34, p < 0.05 in 4, maximum +0.45; the standard error at n = 40 is about 0.16. Manuscript wording changed to "only weakly".
10. **Warm equals scratch rests on non-significant tests (confirmed).** 95 % CI of the paired |error| difference (scratch - warm) on the 10 Case 3 cases: Lambda +0.22 [-0.21, +0.65] points, E_a -0.25 [-0.65, +0.15] points; differences larger than about 0.7 points (a third of the error) are excluded. The error correlation between the two ensembles (0.96-0.99) is the stronger evidence.
11. **Placement claim wording (confirmed).** Variance against random over 10 replicates: spread lower in 9/10 (lambda) and 10/10 (E_a), error lower in 7/10 for both (two-sided sign test p = 0.34, not significant). Uniform (11.7 %) is as good as variance (10.9 %). Manuscript text and abstract changed; the claim that ensemble variance beats uniform sensors is not supported.
12. **PDE-ratio denominator (caveat confirmed).** The ratio divides by the last row of `losses_history.csv`; for 187 of 320 members this step differs from the guard's best step (median gap 50 iterations, maximum 950). The median ratio is 1.09 where they match and 1.15 where they do not, so the conclusion (physics holds off the training points) stands, with this caveat.
13. **Width against half-width (checked).** Tier 23 compares half-widths on both sides (ours: 82.0 / 2 = 41 %, 16.5 / 2 = 8.2 %; Gopika's least squares 4.3 and 0.57 %). The 1 Dec chat comparison of her half-widths with our full widths was inconsistent; the least-squares intervals have their own coverage of 0.775-0.95 (35 of 36 sets consistent with 0.90).

## 5b-25. Tier 26: fresh-seed coverage and calibration at theta0 tested at perturbed parameters (1 Dec 2026)

**Fresh seeds (CPU, `solvers/runs/case1_fresh`, `solvers/split_coverage.py --fresh`).** Cases 41-60 of C1-G5-25 and C1-G5-50 (K = 8 warm boot members, 160 members per configuration, new noise seeds, same anchors), tested with the absolute conformal quantile calibrated on the 40 grid cases (cases 1-40). Pooled over the 2 configurations x 3 parameters (120 test cases per level): coverage **0.933** (112/120; Clopper-Pearson 0.873-0.971) at alpha 0.10 and **0.975** (117/120; 0.929-0.995) at alpha 0.05. Per set at 0.10: s_L 0.95 / 0.95, lambda 1.00 / 0.80, E_a 1.00 / 0.90 (G5-25 / G5-50). Widths equal those of the grid (e.g. G5-25 lambda 47.1 %, E_a 8.4 %). As Tier 25 item 1 states, this checks the pipeline (no leakage, no drift between the grid and later runs).

**Calibration at theta0, test at perturbed parameters (CPU, `solvers/runs/case1_perturbed`, `solvers/perturbed_coverage.py`).** Data generated by the Case 1 reference solver (reference/case1_solver.py, Gopika) at the four corners lambda x {1.15, 0.85} and E_a x {1.05, 0.95} (the flame speed changes by about 6 %), 25 sensors, Gaussian 5 %, 10 cases per corner, K = 8 warm members from the unchanged G5-25 anchor trained at theta0; calibration on the 40 grid cases at theta0; the sensor layout follows the perturbed temperature gradient. The ensemble estimate shifts with the truth (signed errors lambda -7.3 to -1.9 %, E_a -1.5 to -0.3 %, s_L -0.5 to -0.2 %) and the mean absolute errors stay at the calibration level (lambda 8.6-12.6 % against 11.7 %, E_a 1.5-2.1 % against 1.9 %, s_L 1.4-1.6 % against 1.2 %). Coverage of the intervals calibrated at theta0, pooled over corners and parameters (40 test cases per parameter and level): absolute score 0.875 (105/120) at alpha 0.10 and 0.958 (115/120) at alpha 0.05; relative score (width proportional to the estimate) 0.858 and 0.933. Per parameter at 0.10, absolute: s_L 0.85, lambda 0.875, E_a 0.90. The Clopper-Pearson interval of 0.875 at n = 120 contains 0.90. Calibration done at one parameter point therefore carries over to parameters up to 15 % (lambda) and 5 % (E_a) away; larger shifts and the width at the perturbed points were not tested.

## 5b-26. Tier 27: calibration at theta0 tested at twice the shift, and where it breaks (1 Dec 2026)

> **Superseded for the corner (1.30, 0.90), 18 Dec 2026 (see Tier 32).** The failure of that corner was an artefact of a bug in the Case 1 reference solver (zero profiles after x = 1.355 mm); the table and the pooled numbers below for that corner and for the four-corner pooling are the original, wrong values. The three other corners are unchanged.

Same protocol as Tier 26 (Case 1 G5-25, data from `reference/case1_solver.py`, 10 cases per corner, K = 8 warm members from the unchanged theta0 anchor, calibration on the 40 grid cases) at the corners lambda x {1.30, 0.70} and E_a x {1.10, 0.90} (flame speed s_L from 0.22 to 0.51, against the theta0 value 0.34). CPU, 8 workers, `solvers/runs/case1_perturbed`, `solvers/perturbed_coverage.py case1_perturbed_large`, records `data/records/case1_perturbed_large/`.

| corner (lambda, E_a) | cases covered at 90 % (absolute): s_L / lambda / E_a | signed error of the mean, lambda / E_a | mean abs. error, lambda / E_a (calibration 11.7 / 1.9 %) |
|---|---|---|---|
| 0.70, 0.90 | 8 / 9 / 9 of 10 | -6.8 / -1.5 % | 12.3 / 2.2 % |
| 0.70, 1.10 | 10 / 10 / 9 | -1.3 / -0.6 | 10.6 / 1.6 |
| 1.30, 1.10 | 9 / 10 / 10 | -1.2 / -0.1 | 7.9 / 1.2 |
| **1.30, 0.90** | **1 / 0 / 1** | **-70.7 / +37.1** | **70.7 / 37.1** |

Pooled over the four corners: 0.717 (86/120) at alpha 0.10 and 0.742 at alpha 0.05 (absolute score). The failure is one corner. Over the three other corners the coverage is **0.933 (84/90) at 0.10 and 0.956 (86/90) at 0.05** (absolute score; relative score 0.900 and 0.933).

In the corner lambda x 1.30, E_a x 0.90 (s_L = 0.51, 49 % above theta0) the warm-started members do not converge to the truth (errors of 71 % in lambda and 37 % in E_a). The failure is flagged by the fit itself: the mean final training objective of the case is 6.1 (median; range 3.8-8.7) against a maximum of 0.177 over the 40 calibration cases, so **10 of 10 failing cases exceed the largest calibration score**, and none of the 30 cases of the other corners does except 1 of 10 in corner (0.70, 0.90) (0.195 against 0.177); the ensemble lambda spread is 30 % there against 9-14 %. The objective does not rank cases inside the calibration range (Tier 16 item 7, Tier 25), but it works as an out-of-range flag. A case whose training objective is above the largest value seen in calibration should not receive an interval.

## 5b-27. Tier 28: Case 3 calibrated at theta0 and tested at perturbed E_a; D-optimal and Laplace-variance placement (2 Dec 2026)

**Case 3 at perturbed E_a (GPU, `solvers/runs/gpu_queue6`, 07:34-21:20, 313-336 s per member).** Cantera counterflow flames at E_a x 0.95 and x 1.05 (`solvers/case3_perturbed.py`; Lambda follows from E_a: +8.0 % and -6.2 %; the generator reproduces the stored reference exactly at factor 1.0), Gaussian 5 %, 25 sensors, 10 cases per corner, K = 8 warm members from the unchanged G5-25 anchor, calibration on the 40 grid cases of C3-G5-25 at theta0 (`solvers/perturbed_coverage.py case3_perturbed`, records `data/records/case3_perturbed/`). Coverage of the absolute interval pooled over both corners (20 test cases per parameter): at alpha 0.10 Lambda 0.90 (18/20) and E_a 1.00 (20/20), together 0.95 (38/40); at alpha 0.05 Lambda 0.95 (19/20), E_a 1.00 (20/20). Mean absolute errors stay at the calibration level (Lambda 1.75 % in both corners against 1.86 % at theta0; E_a 1.75 and 1.49 % against 2.30 %); the signed Lambda error is +1.7 % in both corners, the same upward bias as at theta0 (Tier 25 item 4). The out-of-range flag of Tier 27 stays quiet: the mean fresh-point objective of the cases exceeds the largest of the 40 grid cases (13.6) in 1 of 10 cases at x 0.95 and in 0 of 10 at x 1.05 (train objective: 1 and 0), no failures to flag. The shifts are small (E_a 5 %, as in the Case 1 test of Tier 26); larger Case 3 shifts were not run.

**D-optimal and Laplace-variance placement (CPU, `solvers/runs/placement`, `solvers/placement_rules.py`, `solvers/placement_analysis.py`).** Replicates 0-4, 15 added sensors from 10 to 25, K = 6 members per step, paired with the four existing rules (same noise, same starting sensors). Mean over the 15 steps, then over the five replicates:

| quantity | uniform | random | gradient | variance | D-optimal | Laplace-var. |
|---|---|---|---|---|---|---|
| lambda ensemble sd (%) | 16.26 | 20.30 | 16.98 | 16.46 | 20.17 | 18.50 |
| E_a ensemble sd (%) | 2.41 | 2.70 | 2.66 | 2.33 | 3.10 | 2.86 |
| lambda abs. error (%) | 10.13 | 15.88 | 10.48 | 10.38 | 16.52 | 11.90 |
| E_a abs. error (%) | 1.64 | 2.23 | 1.62 | 1.51 | 2.50 | 1.91 |
| lambda sd at 25 sensors (%) | 17.41 | 16.51 | 11.55 | 8.49 | 14.41 | 8.99 |
| E_a sd at 25 sensors (%) | 2.26 | 2.17 | 1.77 | 1.36 | 2.04 | 1.35 |

Reading. (i) The classical D-optimal design is no better than random sensors (lambda error 16.5 against 15.9 %) and worse than uniform in 5 of 5 replicates (lambda error and E_a error), because it packs sensors at the flame front, where the linearised sensitivity at theta0 is largest, and leaves the burnt gas uncovered. (ii) The Laplace-variance rule, which needs no ensemble to choose a sensor, behaves like the ensemble-variance rule at the end of the trajectory (25 sensors: lambda sd 9.0 against 8.5 %, E_a sd 1.35 against 1.36 %, both far below uniform 17.4 / 2.26) but its error averaged over the steps (11.9 %) is above that of uniform and variance (10.1, 10.4 %). (iii) Only five replicates existed for these two rules at this point (sign-test two-sided p at best 0.06); the update below uses all ten and changes reading (ii).

**Update with all 10 replicates (3 Dec 2026, 21:17; replicates 5-9 of the two rules finished 15:38-18:57; `solvers/placement_analysis.py`, all six rules, 10 replicates, mean over the 15 steps, then over replicates). This supersedes the five-replicate table and reading above.**

| quantity | uniform | random | gradient | variance | D-optimal | Laplace-var. |
|---|---|---|---|---|---|---|
| lambda ensemble sd (%) | 17.28 | 21.74 | 17.74 | 14.08 | 20.84 | 20.08 |
| E_a ensemble sd (%) | 2.55 | 3.19 | 3.06 | 2.09 | 3.15 | 2.96 |
| lambda abs. error (%) | 11.74 | 15.92 | 12.52 | 10.86 | 13.77 | 13.54 |
| E_a abs. error (%) | 1.80 | 2.19 | 2.28 | 1.54 | 2.20 | 2.10 |
| lambda sd at 25 sensors (%) | 17.41 | 16.51 | 11.55 | 8.49 | 17.59 | 13.32 |
| E_a sd at 25 sensors (%) | 2.26 | 2.17 | 1.77 | 1.36 | 2.40 | 1.88 |

Paired differences (mean, replicates where the first rule is better): variance minus random, lambda sd -7.66 (9/10, p = 0.004), E_a sd -1.09 (10/10, p = 0.002), lambda error -5.06 (7/10, p = 0.084), E_a error -0.65 (7/10, p = 0.072); D-optimal minus uniform, lambda error +2.03 (better in 3/10), E_a error +0.40 (3/10); D-optimal minus variance, lambda error +2.91 (better in 3/10), lambda sd +6.76 (1/10).

Reading. (i) With ten replicates the ensemble-variance rule is the best of the six on both ensemble spreads, and the lowest on the errors; it ranks first in the per-replicate comparison of lambda sd in 6 of 10 replicates (uniform 2, gradient 1, random 1). (ii) The Laplace-variance rule does **not** match it: lambda sd at 25 sensors is 13.3 against 8.5 % (the five-replicate agreement of 9.0 against 8.5 % was a small-sample result), and its spread and error averaged over the steps are no better than random placement (lambda sd 20.1 against 21.7 %, error 13.5 against 15.9 %) and worse than uniform. (iii) The classical D-optimal design is worse than uniform in 7 of 10 replicates for the lambda error and is at the level of random placement (lambda error 13.8 against 15.9 %, sd 17.6 against 16.5 % at 25 sensors): it packs sensors at the flame front. (iv) Uniform sensors remain the strongest simple rule on the error: 11.7 % against 10.9 % for variance (p of the paired difference not significant); the claim that ensemble variance beats a space-filling layout is not supported by the error, only by the spread.

## 5b-28. Tier 29: Case 3 calibrated at theta0 and tested at twice the E_a shift (6 Dec 2026)

**Run (GPU, `solvers/runs/gpu_queue7`, 5 Dec 21:59 to 6 Dec 07:43, 308 s per member).** Cantera counterflow flames at E_a x 0.90 and x 1.10 (`solvers/case3_perturbed.py`; Lambda follows from E_a: pCurv -16168 and -12099 against -13646 at the true E_a, so Lambda moves by +18.5 % and -11.3 %), Gaussian 5 %, 25 sensors, 10 cases per corner, K = 8 warm members from the unchanged G5-25 anchor, calibration on the 40 grid cases of C3-G5-25 at theta0 (`solvers/perturbed_coverage.py case3_perturbed_large`, records `data/records/case3_perturbed_large/`, summary `case3_perturbed_large_coverage.csv`). 160 members, no failures.

| corner | parameter | coverage at alpha 0.10 (absolute) | signed error | mean abs. error (calibration) |
|---|---|---|---|---|
| x 0.90 | Lambda | 9/10 | +1.85 % | 1.95 % (1.86 %) |
| x 0.90 | E_a | 10/10 | +0.43 % | 1.94 % (2.30 %) |
| x 1.10 | Lambda | 10/10 | +1.60 % | 1.65 % (1.86 %) |
| x 1.10 | E_a | 9/10 | -0.86 % | 1.48 % (2.30 %) |

Pooled over the two corners: 19/20 = 0.95 for each parameter (Clopper-Pearson [0.75, 1.00]) at both alpha = 0.10 and 0.05, absolute intervals; the relative interval for Lambda at alpha 0.10 gives 18/20 (0.90).

**Reading.** (i) At twice the previous shift (E_a 10 %, Lambda +18.5 and -11.3 %) the absolute errors stay at the calibration level and the coverage is nominal for 20 cases per parameter, so the Case 3 result of Tier 28 holds at the larger shift. (ii) 20 cases per parameter and two coverage levels mean the Clopper-Pearson interval is wide ([0.75, 1.00]); this shows that coverage is not lost, not that it equals 0.90 or 0.95. (iii) The alpha = 0.10 and 0.05 numbers are nearly identical because with 10 cases per corner one miss decides the count; the two rows are not independent evidence. (iv) The signed error is +1.6 to +1.9 % for Lambda in both corners, in line with the positive Lambda bias already seen on Case 3 at noisy data (Tier 17), so it is not a shift effect. (v) The out-of-range flag (mean final training objective above the largest calibration value) was not evaluated on these records; the largest single-case error is 5.2 % (median 0.9-1.9 %), far from the failed Case 1 corner (errors 37-71 %), so a failed fit is not indicated. (vi) Cases share theta, sensors and anchor within a corner, as in Tier 28.

## 5b-29. Tier 30: partial observability control, Case 1 G5-25 with u hidden (only T observed) (6 Dec 2026)

**Run (CPU, `solvers/runs/partial_obs/run_partial_u.ps1`, 6 Dec 09:17 to 11:53, anchor 13 min, 160 members at about 70 s).** A T-only anchor was trained on the official G5-25 file stripped of u (30,000 Adam steps, seed 42; `data/draws_partial/anchor_case1_gaussian_n05_obs25_hideu.npz`), then 20 cases x 8 warm boot members (`--hide u`; the output constraints of the absent field are removed by the hook, as in Tier 23). Records `data/records/partial_obs/C1-G5-25-hideu.csv`.

| quantity (relative to truth) | all fields (40 cases) | T hidden, u only (20 cases) | u hidden, T only (20 cases) |
|---|---|---|---|
| s_L mean abs. error | 1.19 % | 1.60 % | 229 % (signed +229 %) |
| lambda mean abs. error | 11.7 % | 13.9 % | 118 % (signed +118 %) |
| E_a mean abs. error | 1.89 % | 2.46 % | 26.7 % (signed -26.7 %) |
| 90 % conformal half-width, s_L | 2.5 % | 2.7 % | 290 % |
| 90 % conformal half-width, lambda | 23.6 % | 41.5 % | 190 % |
| 90 % conformal half-width, E_a | 4.2 % | 8.7 % | 34.9 % |

**Reading.** (i) With T alone the warm-started fits do not recover the parameters: every case ends at the same wrong values (signed error equal to the absolute error), so this is a bias shared by all cases, not noise. The anchor itself is already there: s_L 1.277 (true 0.3435), lambda 0.0599 (0.026), E_a 85,702 (121,417), with the training objective down to 5e-3 and the T profile fitted. (ii) The calibrated half-widths (190-290 % for s_L and lambda) make the interval uninformative, which is the intended behaviour of calibration: it widens rather than claiming precision. (iii) What this does not show: Gopika's least squares (`reference/README.md`, G5-25, 40 cases) also identifies the parameters poorly from T alone (mean absolute error 54 % in s_L, 52 % in lambda, 8.5 % in E_a; 90 % half-widths 85, 83, 12.5 %), against 1.1, 2.6 and 0.27 % from u alone. The T-only failure is therefore expected from the problem itself (weak identifiability from T), not only from the PINN. The PINN errors here (229, 118, 27 %) are larger than the least-squares errors, so a local minimum of the single-seed anchor may add to it; one anchor seed and 30,000 steps cannot separate the two, a second anchor seed or a least-squares start from the anchor would. (Corrected 9 Dec: an earlier version of this item said least squares finds T alone sufficient, which is the opposite of her result.) (iv) Practical consequence for the paper: u must be measured; temperature alone is not enough for this pipeline. (v) The comparison of half-widths uses the 10 % conformal quantile of the 20 own cases (19th of 20 for the T-only runs), against the 40-case grid for all fields.

## 5b-30. Tier 31: Case 1 grid completed at 15 sensors; 18 configurations (7 Dec 2026)

**Run (CPU, `solvers/runs/case1_grid/run_grid15.ps1`, 7 Dec 07:38 to 18:36, 3 workers, one restart of worker 2 after a RAM stall from Windows Update).** C1-G5-15 and C1-G2-15, 40 cases x 8 warm members each (320 members per configuration, anchor 8-19 min, members about 60 s). Records merged from `data/records/_grid15_parts/` into `data/records/case1_grid/`. Case 1 now has 14 configurations (Gaussian 1, 2, 5, 10 % at 15, 25, 50 sensors; Laplace 5 % at 25, 50), Case 3 has 4: 18 in all, 50 parameter sets.

**Pooled results over 18 configurations (odd/even case split, 2,000 test decisions per level).** Coverage 0.904 [0.890, 0.917] at 90 % and 0.960 [0.950, 0.968] at 95 % (16 configurations before: 0.905 and 0.958). One of the 50 sets has a Clopper-Pearson interval that excludes 0.90. Raw ensemble interval: Case 1 coverage 0.70-0.93 (mean 0.82; below 0.90 in 37 of 42 sets), Case 3 0.62-0.82 (8 of 8 below 0.90); RMS error to RMS spread 0.71-1.35 (mean 1.00) and 1.08-1.38 (mean 1.19); Spearman correlation of spread with error mean +0.10 (median +0.08, positive in 38 of 50, 4 significant). Interval variants (50 sets): absolute 0.904 / 0.960, spread-scaled 0.903 / 0.955 (width 1.28 / 1.44 times the absolute), bias-corrected 0.904 / 0.956 (1.014 / 0.997), CQR 0.911 / 0.955 (1.081 / 1.060). New rows of Table `tab_case1`: G2-15 lambda error 5.35 %, width 23.4 %; G5-15 lambda error 14.56 %, width 62.6 %, E_a width 10.0 %.

**Scaling fit with 12 Gaussian configurations (`python -m calibration.scaling`).** Spread against noise level: exponent 0.99-1.05 (intervals contain 1). Spread against sensors: -0.50 to -0.66; the interval contains -0.5 for s_L and lambda but not for E_a (-0.66, [-0.78, -0.54]). RMS error and 95 % half-width: noise 0.93-1.03, sensors -0.34 to -0.64, R2 0.96-0.98.

**What did not change.** The fit-loss score (needs member objectives, not extracted for the two new configurations at the time; done on 18 configurations in Tier 32) and the Mondrian test 1 (10 configurations, 30 sets) were run on the earlier sets and are reported as such. The coverage figure `figures/coverage_vs_nominal` was regenerated with the 18 configurations (Case 1 conformal 0.902 / 0.961, Case 3 0.912 / 0.950).

## 5b-31. Tier 32: Case 1 reference-solver bug at the corner (1.30, 0.90); corner rerun; fit-loss score on 18 configurations (18 Dec 2026)

**Bug (Gopika, PR #20).** At lambda x 1.30, E_a x 0.90 the flame speed is 0.512. The shooting loop stopped on `bracket < 1e-16`, which cannot be met for numbers of about 0.5 (doubles are 1.1e-16 apart there), so it ran all 500 steps and left T = 0 and u = 0 from x = 1.355 mm to the outlet. In our 10 datasets of that corner (`data/draws_perturbed/..._pert1.30_0.90_s0001-10.npz`) 3 of the 25 sensors had zero clean values. The fix also stops when the bracket cannot be halved and raises if the steps run out; profiles for flame speeds below 0.5 are bit-identical (285 random points). The seven other shift corners (all level-1 corners and the three other level-2 corners) are unaffected. This was a bug-fix rerun after the experiment freeze.

**Rerun (CPU, 4 workers, cases 1-3, 4-6, 7-8, 9-10, `run_perturbed.ps1 -Tag lp_em -FLam 1.30 -FEa 0.90 -Study case1_perturbed_large`, 18 Dec 08:0x-08:51).** The old datasets, record, parts and run folders are kept in `data/superseded_lp_em_solver_bug/`. The regenerated datasets have no zero clean values (s_L 0.5121 as before). 10 cases x 8 members from the unchanged G5-25 anchor, calibration on the 40 grid cases.

| quantity (corner 1.30, 0.90) | before (bug) | after (fix) |
|---|---|---|
| cases covered at 90 %, s_L / lambda / E_a (of 10) | 1 / 0 / 1 | 7 / 7 / 9 |
| signed error of the mean, lambda / E_a | -70.7 / +37.1 % | -10.5 / -1.7 % |
| mean abs. error, lambda / E_a (calibration 11.7 / 1.9 %) | 70.7 / 37.1 % | 14.5 / 2.5 % |
| mean final training objective per case (calibration maximum 0.177) | 3.8-8.7 (10 of 10 above) | 0.14-0.27, median 0.20 (7 of 10 above) |

Pooled over the four corners (absolute score): **0.892 (107/120; Clopper-Pearson 0.822-0.941) at alpha 0.10 and 0.908 (109/120; 0.842-0.953) at alpha 0.05** (before: 0.717 and 0.742). By parameter at alpha 0.10: E_a 0.925, lambda 0.90, s_L 0.85 (34/40). The three other corners are unchanged (84/90 = 0.933 at 0.10). In the three other corners the training objective is above the calibration maximum in 1 of 30 cases (corner 0.70, 0.90: 1 of 10).

**Consequences.** (i) The reported breakdown of the method "at twice the shift" was an artefact of the data; the corrected result is a mild loss of coverage in the corner with the highest flame speed (+49 %), mostly in s_L and lambda. (ii) The out-of-range flag by the training objective is weak: 7 of 10 cases above the calibration maximum, but the median is only 1.1 times the maximum, and the T-only partial-observability failure (Tier 30) has a low objective (5e-3), so the objective cannot be offered as a general flag. The paper text (results, discussion, conclusion) was changed accordingly. (iii) A harder shift (for example lambda x 1.5 or E_a x 0.8) was not run; the flag claim is therefore dropped, not tested.

**Solver check on the regenerated files (`python -m reference.check_perturbed`).** Its `data_checks` and `recovery` functions were run on the 10 regenerated files of this corner (24 Dec): the stored clean T, clean u and s_L equal the solver output exactly; least squares recovers the corner with mean signed errors of -0.33 / -0.11 / +0.11 % (s_L / lambda / E_a), 90 % coverage 7 / 8 / 9 of 10 and chi2/dof 0.99. Gopika's solver checks pass at all eight corners (PR #20). The least-squares recovery of the other three level-2 corners was not run.

**Fit-loss score on 18 configurations (R9).** Member objectives exported for the two new 15-sensor configurations (`python solvers/export_member_objectives.py`, 5,760 members, no summaries missing); `python -m calibration.resid_normalised data/records/case1_grid data/records/case3_grid` over 50 sets. At 90 %: width 1.012 times the absolute width (narrower in 23 of 50), coverage 0.906 against 0.904; at 95 %: 0.997 (27 of 50), 0.958 against 0.960. Mean Spearman correlation of score and error +0.09 (Case 1 from -0.21 to +0.34, Case 3 -0.03 to +0.47). Case 3 fresh-point ratio: 0.990 times (4 of 8) at 90 %, 0.992 (5 of 8) at 95 %. As before, it does not improve on the absolute score.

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

## 6b. Plan after the Tier 9 reruns (updated 18 Nov 2026, evening)

Order, with what each one decides:

1. **After the v1+Adam 50k rerun (GPU free):** (a) `generalization.py` on the Phase 1 baseline and Adam reruns (add `--checkpoint`; the baseline writes `model_last-*.pt`, not `final-*.pt`, and check the column order of its `losses_history.csv`); (b) write 5b-9 and RESULTS 9B; (c) rerun the Case 3 warm-start ensemble with the fix (anchor: Tier 8 seed 42 `final-5500.pt`).
2. **Ensemble decision (needs a choice before step 1c):** Case 3 runs are noise-free, so members would differ only in collocation points and the spread would measure optimisation variance, not uncertainty. Either use built-in 2 % noise with a different noise seed per member until Module 1 delivers Case 3 files, or label the run a cost benchmark only.
3. **Module 1 hand-off:** `solvers/noisy_data.py` (observation hook for the `data/noisy/case1/*.npz` format, test `test_noisy_data.py`) is done; acceptance run against Module 1's own table in `solvers/runs/tier10_case1_noisy/`. Case 3 dataset spec sent to Module 1: 501-point 1 atm phi 0.8 reference, observe u, V, T and the five species, Lambda -13,646, E_a 8.368e7.
4. Then 2.3 adaptive collocation and 2.4 loss balancing (time-boxed to 29 Nov), tested with the fixed pressure.
