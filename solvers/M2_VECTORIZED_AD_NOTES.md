# Module 2: Vectorized Autodiff, Diagnostics, and Literature Status

**Project:** Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference (Group 8)
**Scope:** Module 2.1 (vectorized autodiff) work done in Phase 2, Week 1, plus the diagnostics, literature check and
decisions that led to it. Branch: `feat/phase2-week1-fast-trainer`. Last updated 16 Nov 2026.
**Companion files:** `solvers/SOLVER_BENCHMARK.md` (benchmark tables), `counterflow_prem/RESULTS.md` (Phase 1 baseline).

> **ACTION REQUIRED: update the project deck (`ppt v2.pdf`) and the architecture figure.**
> Slide 21 ("Module 2: Fast Trainer", Fig 3 training pipeline) does not mention vectorized autodiff. Neither does the
> system architecture on slide 19 (Fig 1). Both must be updated, and the guides told that the M2 scope changed (see
> Section 9). Do this before any review that uses the deck.

---

## 1. Status at a glance

| Item                                                                                       | State                                                                         | Evidence                           |
| :----------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------- | :--------------------------------- |
| Phase 1 Case 3 baseline numbers corrected in `RESULTS.md`                                  | Done                                                                          | Section 2                          |
| 50,000-step baseline rerun (seed 42)                                                       | **Done 17 Nov**: E_a 1.42% (paper 1.55%), Lambda 13.82%, 531 ms/step              | `.../inverse/.../2/`; `counterflow_prem/RESULTS.md` 9A |
| FP32 vs FP64 diagnostic                                                                    | Done (hypothesis rejected)                                                    | Section 3                          |
| Vectorized autodiff v0 and v1 (`solvers/vectorized_ad.py`)                                 | Done, CPU-validated                                                           | Sections 4, 5                      |
| Equivalence tests (`solvers/test_vectorized_ad.py`)                                        | Done, 6 tests passing                                                         | Section 5                          |
| **GPU step latency of the new engine**                                                     | **NOT measured** (GPU busy with the rerun)                                    | Section 6                          |
| Hybrid Adam + L-BFGS (`hybrid_lbfgs.py`)                                                   | Built; **mechanics tested on CPU only** (9 tests); no convergence/GPU results | Section 7                          |
| Engine verified inside `dde.data.PDE` (step-0 per-term loss vs original)                   | Done, rtol 1e-9                                                               | Section 7                          |
| `fast_pinn.py` v0 (engine + optimizer switches, Case 1 and Case 3, harness-format outputs) | Built; **CPU smoke/integration tested** (12 tests); no GPU runs               | Section 7.2                        |
| Benchmark runner + report generator (`solvers/benchmark.py`)                               | Built; CPU-tested (11 tests); **never run on the GPU**                        | Section 7.3                        |
| Literature / novelty check                                                                 | Partial; novelty **not** established                                          | Section 8                          |
| Commit                                                                                     | **Deliberately deferred until the GPU run completes** (user decision)         | n/a                                |

## 2. Corrections made to the Phase 1 report (`counterflow_prem/RESULTS.md`)

The raw files (`profiling_metrics.json`, `parameters_history.csv`) disagreed with parts of the report text. The raw
files were treated as correct.

| Item                           | Old text                                       | Corrected to                                                                       |
| :----------------------------- | :--------------------------------------------- | :--------------------------------------------------------------------------------- |
| Baseline Stage 2 latency       | 482.85 ms (some sections) / 725 ms (others)    | **725.19 ms/step** (the 482.85 ms came from an older 7k-step run no file supports) |
| Run size                       | 7,000 steps, 16.95 min                         | 5,000 warmup + 5,000 ODE steps, 61.31 min                                          |
| Run command                    | `--n_iter 2000`                                | `--n_iter 5000`                                                                    |
| Host RAM peak                  | 1,220 MB                                       | 620 MB per the JSON (profiler samples RSS; indicative only)                        |
| Lambda trajectory              | "jumps to -15,111 (10.73 %)"                   | -14,583 at step 100, plateau ~-15,200, final -15,245 (11.72 %)                     |
| E_a framing                    | "Consistent progression"                       | "Not yet matched": 10 % of the paper's step budget                                 |
| Full-run projection            | 6.7 h                                          | 10.1 h at 725 ms/step                                                              |
| Backprop share (457 ms / 63 %) | stated as measured                             | derived by subtraction; only the 259 ms forward time is measured                   |
| "L-BFGS cuts iterations 80 %"  | stated as fact                                 | marked as a hypothesis                                                             |
| Latency target                 | "< 150 ms" in RESULTS.md, "< 200 ms" in Task 2 | aligned to **< 200 ms**                                                            |

Also: `main_ctf_pre_inv.py` now takes `--seed` (default 42) and calls `utils.seed.set_seed` before the case and
network are built. The 50k rerun uses it.

## 3. Diagnostic: is FP64 the reason the step is slow?

Hypothesis: the code forces float64 and the RTX 4050 Laptop GPU has very low FP64 throughput, so precision explains the
725 ms/step (vs ~168 ms/step on the paper's RTX 3060). Test: `counterflow_prem/src/bench_precision.py`
(150 real Stage 2 steps per precision, FP32 child patches the module-level `dtype` globals).

|                  | FP32        | FP64                     |
| :--------------- | :---------- | :----------------------- |
| 4096x4096 matmul | 7.06 TFLOPS | 0.18 TFLOPS (39x slower) |
| Stage 2 step     | 761.0 ms    | 758.9 ms                 |

**Hypothesis rejected.** Step latency is identical although raw FP64 arithmetic is 39x slower, so the step is
launch/CPU-bound (many small kernels, 100 collocation points), not arithmetic-bound. Operation count is the lever.
Caveats: the FP32 patch was not verified to reach every tensor (final losses differed slightly, suggesting it did);
FP32 accuracy was not evaluated. The paper's code also hardcodes float64 (`utils/gas1d.py`), so the paper likely ran
FP64 too; the 4.3x gap to the paper's hardware is **still unexplained** (CPU single-thread speed and software stack are
candidates).

## 4. The technique employed (Module 2.1)

**Problem.** In `Case.ode`, 23 `dde.grad.jacobian` / `dde.grad.hessian` calls each run a separate reverse-mode
backward pass with `create_graph=True`. Phase 1 profiling: 98.7 % of Stage 2 step time is the physics residual.

**Technique: nested forward-mode automatic differentiation** (`torch.func.jvp`). The network input x is 1-D and every
collocation point depends only on its own x, so one jvp with a tangent of ones returns d/dx of **every output at every
point** in one sweep (reverse mode needs one backward per output). Second derivatives are a second, nested jvp.
(The task text suggested `vjp`/`vmap`; forward mode is a deliberate, documented deviation because input dimension is 1.)

- **v0** (`VectorizedCtfOde`): nested jvp over the whole bundle `[u, V, T, Ys, rho, mu, lam, Xs, W, D'km]`.
- **v1** (`VectorizedCtfOdeV1`): the double sweep is applied **only to the cheap part** `[u, V, T, Ys, Xs, W]`, which
  yields all first and second derivatives needed (V_xx, T_xx, Xs_xx). The expensive property functions
  `f(T, Ys) = [rho, mu, lam, D'km]` get a **single-level jvp** with tangent `(T_x, Ys_x)`. d(js)/dx is assembled with
  the product rule from `rho_x, W_x, D'km_x, Xs_x, Xs_xx`. Mathematically identical results, fewer operations,
  because mu, lam and D'km only ever need a first derivative.
- Thermochemistry that needs no derivative (`cps, cp, wdot, wTdot`) is evaluated once on primal values.
- Redundancy removed: rho, mu, lam, Xs, W and D'km are computed once instead of as separate sub-graphs per `dde.grad` call.

## 5. Correctness evidence

`python -m unittest solvers.test_vectorized_ad -v` (CPU, single thread, `CUDA_VISIBLE_DEVICES="-1"`, float64, real
`ModifiedMLP` network and real `Gas1D_1stepIr`):

- 6 tests (v0 and v1 x {random points, domain edges, perturbed weights and shifted pCurv/Ea}) all pass.
- Compared: all residuals **and** loss gradients for all 29 parameter tensors, including the two inferred physical
  parameters (Lambda via pCurv, E_a). Tolerance rtol 1e-9; observed agreement about 1e-15.
- The in-place write in `Gas1D.cal_Dkms_apo` (`gas1d.py:211`) did not break forward-mode tangents.
- **Negative controls** (a test that cannot fail proves nothing): a 1e-6 relative error injected into one residual makes
  all tests fail; a 1e-6 error injected into v1's `js_x` (the new product-rule path) makes all 3 v1 tests fail.
  (A first control attempt was invalid because the test runner re-ran `setUpClass` and replaced the broken engine; it was
  redone correctly.)

## 6. Performance evidence (CPU proxy only)

One residual evaluation plus loss backward, 100 points, single CPU thread, `torch.profiler` op counts:

| Engine                       | aten/autograd op calls   | CPU median        |
| :--------------------------- | :----------------------- | :---------------- |
| Original (23 dde.grad calls) | 70,929                   | 514 ms            |
| v0                           | 33,590 (2.1x fewer)      | 198 ms (2.6x)     |
| **v1**                       | **19,436 (3.65x fewer)** | **120 ms (4.3x)** |

Primal forward op counts (no derivatives), for reference: net 175, cal_mu 123, cal_Dkms_apo 113, cal_cps 100,
omegaT_dot 191, omega_dot_mass 78, cal_lam 71, cal_rho 15, cal_Xs 14, cal_W 12 (about 1,000 total).

**Expectation, NOT a measurement.** If the GPU step is launch-bound, the op ratio predicts about 725 / 3.65 = ~200 ms
(CPU-time ratio: ~170 ms), i.e. v1 sits **right at the 200 ms target**. The GPU measurement decides, and cannot be
taken until the 50k rerun finishes (concurrent GPU use would corrupt both timings). If still above target: cheaper
`gas1d` calls (precomputed constants), CUDA graphs, or `torch.compile`.

## 7. Module 2.2 (Adam + L-BFGS): design notes only, from DeepXDE 1.15.1 source

- `compile("L-BFGS")` uses `torch.optim.LBFGS`, strong-Wolfe line search when `maxls > 0`
  (`dde.optimizers.set_LBFGS_options`; defaults maxcor 100, gtol 1e-8, maxiter 15000, maxls 50).
- `external_trainable_variables` (pCurv, E_a) **are** added to the L-BFGS parameter list.
- For L-BFGS the `iterations` argument of `train()` is ignored; the budget is `maxiter`.
- `PDEPointResampler(period=10)` changes the objective between outer loops and would invalidate curvature history:
  **freeze collocation points during the L-BFGS phase.**
- Plan: Adam (lr 1e-3, decay 0.95/1000, as in the paper) for 500 steps, then a fresh `compile("L-BFGS")`.
- `main_ctf_pre_inv.py` restores the best-loss checkpoint after training; this is unreliable with L-BFGS and may
  leave the network and the external parameters (Lambda, E_a) from different steps. The hybrid trainer must report
  final-iterate parameters. (In the Phase 1 run the reported parameters equal the final logged row, so no rollback
  of the parameters occurred there.)
- Case 1's `ode()` has one output with only two derivative calls (T_x and T_xx), so a vectorized version gains little;
  `fast_pinn.py` should take the ODE engine as a pluggable callable per case.

### 7.1 Implementation (`solvers/hybrid_lbfgs.py`, `solvers/test_hybrid_lbfgs.py`)

`train_hybrid(model, cfg, ...)` runs Adam for `adam_steps` (default 500; these are Stage 2 physics steps, the 5,000-step
data-only Stage 1 warmup is unchanged and precedes it), then a fresh `compile("L-BFGS")`. Extra DeepXDE 1.15.1 findings
that the trainer handles (each verified by a test and a negative control):

- **`set_LBFGS_options` does not update `iter_per_step` / `fun_per_step`.** They are computed once at import
  (min(1000, 15000)). Without an explicit override every `opt.step` runs up to 1000 iterations regardless of `maxiter`
  (confirmed: disabling the override breaks the switch-step test). The trainer sets both after `set_LBFGS_options`.
- **Callbacks fire once per outer loop**, so `iter_per_step` is the L-BFGS logging granularity. The parameter logger and
  checkpoint periods are set to 1 for the L-BFGS phase. The **same `VariableSaver` instance is reused** (a second
  instance would append a second CSV header mid-file). Expect one duplicate parameter row at the switch step.
- **Any `PDEPointResampler` is removed for the L-BFGS phase** (changing the objective invalidates curvature history);
  points stay frozen at the last Adam sample. Confirmed by a test (a resample during L-BFGS fails it).
- `model_restore_path` is applied to the Adam phase only; final-iterate parameters are reported, not best-checkpoint.
- **`dde.data.PDE` binds the ODE function at construction**: pass `make_ode(case, net, "v1")` to the data object;
  assigning `case.ode` afterwards has no effect. `make_ode` returns a plain two-argument function because DeepXDE
  chooses how to call the PDE from its argument count.
- **Cost accounting:** `EvalCounter` counts PDE-function calls per phase; the summary also holds wall-clock. L-BFGS
  iterations undercount cost (line-search evaluations; one extra evaluation per outer loop; `_test` adds train and test
  evaluations each outer loop), so the benchmark must report wall-clock and PDE calls, not iterations alone.

Tests (CPU): toy inverse ODE for mechanics (switch step, per-step override, external variable moves, one CSV header,
frozen points, loss decreases, cost accounting) and a Case 3 check that v0 and v1 give the same **step-0 per-term loss
vector as the original inside `dde.data.PDE`** (rtol 1e-9), plus a short Case 3 smoke run (5 Adam + 10 L-BFGS
iterations with the v1 engine). These do **not** show that hybrid converges faster than Adam-only.

**Known risks to examine in the GPU benchmark:** L-BFGS on 100 frozen points can overfit them (log the test loss, which
is recorded each outer loop); strong-Wolfe line search may take many evaluations per iteration on this stiff problem.

### 7.2 `solvers/fast_pinn.py` v0 (integration)

One entry point for both testbeds. **Engine** (`orig`/`v0`/`v1`) and **optimizer** (`adam`/`hybrid`) are independent
switches so the three benchmark runs (orig+adam = baseline, v1+adam = effect of 2.1, v1+hybrid = 2.1 + 2.2) go through
one code path. Case 3 mirrors the Phase 1 setup (5,000-step ScaledDataSet warmup, 16 observations, 100 pseudo
collocation points resampled every 10 steps, 100 test points, loss weights `[1]*8 + [100]*n_obs`); Case 1 mirrors its
script (1,001 Hammersley + 4 boundary points, noise 0.02, no warmup/resampler) and supports `orig` only. Output is a
harness-format run folder plus `run_config.json` (seed, `git describe --dirty`, hardware) and `summary.json`
(per-phase wall-clock and PDE calls, final parameters and errors). Final-iterate reporting, no best-checkpoint restore.
No shared code (`utils/`, case `configs/`, `main_*.py`) was modified.

Verified on CPU (`python -m unittest solvers.test_fast_pinn -v`): both cases run in one process (the two `configs`
packages do not collide, because Case 1's modules are loaded by file path); run folders are read by
`utils/harness.py` for both cases; **the harness checkpoint helpers round-trip a real network** (Amritha's README said
they had never been run on a real model); same seed reproduces final parameters to rtol 1e-12 and a different seed
does not; run folders are never overwritten; Case 1 rejects a vectorized engine; the observation hook runs before
training. End-to-end engine check: orig vs v1 on Case 3 through the hybrid path agree to ~4e-16 in the final L-BFGS loss.

**Two findings worth keeping**

- **Adam-only cannot test gradient correctness end to end.** Early Adam steps are about lr\*sign(gradient), so even a
  1e-3 error in T_xx changed Lambda by only 1e-15 after 3 steps (the first version of this test could not fail). The
  trajectory test therefore runs through L-BFGS, which uses gradient values: injected 1e-3 errors in T_xx, js_x and
  mu_x show up at 1.5e-8, 1.2e-7 and 9e-11 in the final loss, against 4e-16 for a correct engine; all three make the
  test fail. The unit-level equivalence tests (Section 5) remain the primary correctness evidence.
- **Hiding the GPU on Windows: use `CUDA_VISIBLE_DEVICES=-1`, not an empty string.** With an empty value torch reports
  `cuda.is_available() == True` but `device_count() == 0`, which crashes code that trusts `is_available()` (e.g. the
  profiler). Earlier CPU-only runs were unaffected (zero devices were visible, so the GPU was never used), but all
  tests and docs now use `-1`.

**Not done / limits.** No GPU latency or convergence numbers. The default L-BFGS budget (5,000 iterations, 50 per
outer loop) is a placeholder to be tuned in the benchmark. `data/noisy/` (Module 1) is not implemented: the
`observation_hook` is the interface, and the file format must be agreed with the data-library owner. `set_seed` requests
deterministic algorithms, which may change GPU timings relative to the unseeded Phase 1 run; the benchmark should
compare like with like (all benchmark runs seeded).

### 7.3 Benchmark runner (`solvers/benchmark.py`) and progress logging

`ProgressLogger` (in `hybrid_lbfgs.py`, used by `fast_pinn`) writes `progress.csv` per run: step, wall-clock (with a
CUDA synchronize), PDE-call count, last logged loss and the physical parameter values, so error-vs-wall-clock and
error-vs-PDE-calls curves are measured, not interpolated. `benchmark.py run` executes baseline / v1_adam / v1_hybrid
as separate processes with the order rotated per seed, refuses to run on the GPU while another training process is
active, and `benchmark.py report` produces the tables and curves (latency and speedup vs 200 ms, L-BFGS cost per
iteration, final accuracy, cost to reach and stay below error levels). Tests (`python -m unittest solvers.test_benchmark`)
check the arithmetic on synthetic runs with hand-computed answers (e.g. 710 / 210 = 3.38x), the "transient dip does not
count" rule, run-order rotation, the GPU-busy safeguard and one real tiny end-to-end pass.
A CPU demo (Case 3, 20 steps, 2 seeds) exercised the whole pipeline; its numbers are not results. It did confirm that
baseline and v1_adam end at identical accuracy (as expected: same gradients, sign-like early Adam).

### 7.4 Resumable runs (`solvers/resume.py`, `solvers/test_resume.py`)

**Why.** The first 50,000-step baseline was stopped at step 17,600 (Nov 16, 12:53) because the machine had to be shut
down for a battery replacement at about 16:00 and the run needed about 10.6 h (695 ms/step). DeepXDE's own checkpoint
(`Model.save`) holds only network weights and optimizer state, so that run could not be continued. Its folder
(`.../inverse/dmn100_ob16-.../3/`, `parameters_history.csv` up to step 17,600) was deleted afterwards to avoid confusion.
The baseline that was finally used ran **without** the resume code (`--ckpt_period 0`, run folder `/2/`), because the
shutdown ended up being short enough; see `counterflow_prem/RESULTS.md` section 9A. The resume feature is built and
tested but has not been used for any reported result. Its cost on a real GPU run was not measured (microbenchmarks say
about 0.003%, but one checkpointed attempt appeared slower, about 0.98 s/step, for reasons not isolated).

**What is saved** every `--ckpt_period` Stage 2 steps (default 500, about 6 minutes), atomically (temp file, fsync,
`os.replace`, previous generation kept in `resume/resume_state.prev.pt`): network, optimizer, lr scheduler, external
variables (pCurv, E_a), iteration/step, Python/NumPy/torch/CUDA RNG state, the cached collocation points, loss history,
best-loss bookkeeping and the counters of ModelCheckpoint / PDEPointResampler / VariableSaver. Files live in
`<run>/resume/` (outside `models/`, which the post-processing lists to pick the best checkpoint). A run also saves at the
end, so a finished run can be extended.

**Using it** (baseline script):

```powershell
python main_ctf_pre_inv.py --n_iter_s1 5000 --n_iter 50000 --seed 42          # new run
New-Item "<run folder>\STOP"                                                  # optional: save and stop at the next step
python main_ctf_pre_inv.py --n_iter_s1 5000 --n_iter 50000 --seed 42 --resume "<run folder>"   # continue (n_iter = TOTAL)
```

A hard kill or power loss costs at most `--ckpt_period` steps. On resume: Stage 1 is skipped; checkpoints and CSV rows
written after the saved step are removed so the run is one trajectory; the CSV gets no second header; the code
fingerprint (sha256 of all `.py` under `solvers/`, `utils/`, `counterflow_prem/src`) is compared with the one stored in
the state and a warning is printed (and recorded in `resume_log.json`) if it changed.

**Evidence** (`python -m unittest solvers.test_resume`, CPU, float64):

- Toy problem (resampler period 4 against a save period of 10, lr halves every 3 steps): a run killed at step 25 and
  resumed from step 20 ends **bit-identical** to an uninterrupted 40-step run in weights, external variable, learning
  rate, collocation points, `parameters_history.csv`, the set of `model_better` files and the loss history.
- Negative controls: dropping the scheduler state, or the RNG state, makes the same comparison fail.
- A real hard kill (`os._exit(137)` in a subprocess, no cleanup) followed by a resume in a new process matches the
  uninterrupted run; a truncated newest state file falls back to the previous generation; the STOP file saves and stops.
- The real Case 3 baseline script (`main_ctf_pre_inv.py`, killed at step 110, resumed from 100, compared with an
  uninterrupted 120-step run, CPU, 145 s): **passes**. `parameters_history.csv`, the set of checkpoint files, final
  weights, external variables (pCurv, E_a) and scheduler state are identical, a stale checkpoint planted past the save
  point is removed, and `resume_log.json` records the resume. (GPU runs are not bitwise-reproducible; see limits.)

**Limits (state them in any report that uses a resumed run).**

- Bit-identical resumption is shown on CPU. On a GPU, kernels can be non-deterministic, so a resumed GPU run is
  statistically equivalent, not bitwise equal.
- `profiling_metrics.json` of a resumed run covers the last segment only. **Latency numbers must come from
  uninterrupted runs.** For this reason `fast_pinn.py` / `benchmark.py` runs are NOT made resumable: a resumed benchmark
  run would give an invalid latency. The benchmark runs have to be left uninterrupted.
- Only the Adam phase is resumable. L-BFGS history is not restored.
- The first (killed) segment's code and the resumed segment's code should be identical; the fingerprint warns if not.
- `main_ctf_pre_inv.py` was changed for this (new flags `--resume`, `--ckpt_period`, `--results_root`; Stage 1 guarded;
  one extra callback). The default behaviour of a fresh run is unchanged apart from the new checkpoint file every
  500 steps. This file is outside `utils/`; no change was made to `utils/`.

## 8. Is the technique from a paper? Did FlamePINN-1D do it? (literature status)

### 8.1 The general technique is published prior art (do not claim it as novel)

Forward-mode AD for cheaper PINN residual derivatives:

- Cho et al., _Separable Physics-Informed Neural Networks_, NeurIPS 2023: proposes forward-mode AD to cut residual cost.
  Their earlier arXiv version warns that naive forward mode on conventional (multi-input) PINNs can increase
  computation. **Our regime differs: one input dimension, many outputs.** (This regime argument is our own reasoning,
  not taken from their paper; confirm before citing.)
- Uriarte et al. 2025, _Optimizing Variational PINNs Using Least Squares_: forward mode up to 100x faster than backward.
- Mandl et al. 2024, _Separable physics-informed DeepONet_; Li et al. 2024, _DOF_ (forward propagation for second-order
  operators); Taylor-mode AD and STDE (NeurIPS 2024; only secondary summaries read: _check the originals_).
- Alternatives that attack the same AD bottleneck differently (cite as related work): CAN-PINN (Chiu et al. 2022),
  DT-PINN (Sharma & Shankar 2022), SK-PINN (Pan et al. 2025), which replace some AD derivatives with numerical
  discretizations.

### 8.2 FlamePINN-1D did not do this (direct evidence)

All 17 Python files of the public `CAME-THU/FlamePINN-1D` repository (main branch, checked 16 Nov 2026) contain **zero**
occurrences of `jvp`, `jacfwd`, `jacrev`, `vjp`, `vmap`, `torch.func`, `functorch` or forward-mode AD. Derivatives use only DeepXDE's
reverse-mode `dde.grad.jacobian` / `hessian` (`case_ctf_pre.py`: 9 + 2 call sites; `case_free.py`: 7 + 1;
`case_free_simple.py`: 2 + 1). The paper text also never mentions forward mode, vectorization or AD cost.
Limits: the repo is described as "partially available"; other branches and the authors' follow-up work were not checked.

### 8.3 Combustion novelty: NOT established

Four Consensus searches (about 60 papers surfaced) and two web searches found **no** combustion or flame PINN paper that
applies forward-mode AD / jvp. Nearby combustion work attacks other problems (RF-PINNs, pseudo-time-stepping PTS-PINNs,
PINN/FPV tabulation, CRK-PINN kinetics surrogates, Pyrometheus differentiable thermochemistry). **This is absence of
evidence, not proof**: Consensus searches abstracts only, a Methods-only use would be missed, Google Scholar /
Semantic Scholar full text and the 2025 combustion PIML review (arXiv 2509.03347) were not searched or read.

**Safe wording for the paper:** "To our knowledge, forward-mode AD has not previously been applied to residual
evaluation in combustion PINNs", with citations to the non-combustion forward-mode work, **after** the guides confirm a
full-text search. Do not claim forward-mode AD itself as a contribution; the contribution is its adaptation to the
stiff, multi-species counterflow problem (v1 design: cheap-part double sweep, single-sweep properties, product-rule flux
derivative) validated to ~1e-15 against the original code, plus measured wall-clock gains (still to be measured).

### 8.4 Warning for Module 4 (UQ)

Conformal prediction for PINNs already exists: Podina et al. 2024 (_Conformalized PINNs_), Yu et al. 2026 (_A conformal
prediction framework for UQ in PINNs_, J. Comput. Phys.), Jacob et al. 2026 (_E-PINNs_). Flame-specific UQ by
Sengupta et al. 2020 uses Bayesian NN ensembles, not PINNs. The project's own gap is the combination (warm-started
ensembles + conformal calibration for combustion parameter inference); **verify that gap the same way before claiming it.**

## 9. Deck and architecture updates required (to do)

The deck predates the Phase 1 profiling and does not contain this work.

| Deck location                                               | What it says now                                                              | Required change                                                                                                                                                                                              |
| :---------------------------------------------------------- | :---------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Slide 21, "Module 2: Fast Trainer", Fig 3 training pipeline | network setup, warmup, Adam, L-BFGS, adaptive sampling, adaptive loss weights | **Add a "vectorized physics residual (forward-mode AD)" block**, placed in the pipeline before / inside the Adam and L-BFGS training stages, marked "added in this project" (red, per the deck's convention) |
| Slide 19, Fig 1 system architecture                         | Module 2 appears as the fast trainer                                          | Add the vectorized-residual component to the Module 2 box and the dependency on the shared harness/seed utility                                                                                              |
| Slide 18, Objective 1                                       | "Reduce FlamePINN-1D training time while keeping its accuracy"                | Add measurable target: step latency 725 ms to < 200 ms (Case 3), with E_a error matching the 50k-step baseline. **Measured (17 Nov): 689.5 to 167.2 ms/step (4.12x), 50k run 7.4 h to 2.2 h, E_a 1.42 to 1.47 %** |
| Slide 16, Research gaps                                     | "Slow, hand-tuned training ... Adam only"                                     | Add: "physics-residual autodiff dominates cost (98.7 % of step time in Case 3)" with the Phase 1 profile as evidence                                                                                         |
| Slide 26, timeline                                          | M2: Nov 9 to Nov 29                                                           | Note that M2.1/2.2 work started Nov 4 (Task Assignment 2)                                                                                                                                                    |
| Methods / literature slides                                 | no AD-efficiency references                                                   | Add Cho et al. 2023 and the forward-mode / Taylor-mode papers of Section 8.1                                                                                                                                 |
| New slide after slide 21 (results) | not present | **Add "Module 2 results"**: op count 70,929 to 19,436 (3.65x); 689.5 to 167.2 ms/step (4.12x, target 200 ms); 50k run 7.4 h to 2.2 h (3.39x) at E_a 1.42 to 1.47 %, Lambda 13.82 to 13.76 %; hybrid Adam + L-BFGS about 21 min at E_a 1.70 %, Lambda 14.05 % (3 seeds within 0.03 pp). Source: `solvers/SOLVER_BENCHMARK.md` 5b-2 to 5b-4 |
| New slide (finding) | not present | **Add the L-BFGS finding**: 100 frozen points overfit (fresh-point loss up to 2,025); 1,000 points fix it; 50k L-BFGS reaches E_a 0.06 % but fresh-point residual is 8,500x train loss, so rejected. Motivates Module 2.3 (adaptive points) |
| Slide 21 (Fig 3), L-BFGS stage | L-BFGS in the pipeline | Note: collocation points frozen during L-BFGS; budget capped at 5,000 iterations; 1,000 points |
| Results / limitations slides | Lambda error about 14 % shown as a method error, attributed (paper sec. 3.4) to Cantera discretisation | **Replace**: "Lambda about 14 %" is a setup inconsistency, not a method error: the Cantera gas object is left at 1.142 atm by `Case.__init__` (density 1.14221x), so the PINN solves at the wrong pressure. Remove any "Cantera discretisation floor" wording. Evidence: residual of the PINN's equations on exact Cantera fields, implied Lambda -15,504 (as built) vs -13,577 (fixed), Cantera -13,575 |
| **New slide (finding, our contribution)** | not present | **"We found and fixed the cause of the 14 % Lambda error"**: the bug (gas 115,735 Pa vs 101,325 Pa), the proof (implied Lambda table; momentum residual 0.47 to 2.3e-5), the effect (hybrid, 3 seeds: **Lambda 14.05 % to 0.07 %, E_a 1.70 % to 0.84 %**, same 20 min) and the ruled-out causes (reference grid 4,001 vs 501, optimiser, engine, seed). Source: SOLVER_BENCHMARK 5b-7, 5b-8; CONTRIBUTIONS.md C-A |
| New slide (generalisation) | not present | **"The fixed models generalise"**: fresh-point PDE loss 1.2 to 1.4x train (vs 8,500x for 50k L-BFGS), 0.006 vs 0.03 as built; fields 0.02 to 1.4 % from their data, 3 % from the 4,001-point solution (the 501-point data are themselves 0.7 to 1.9 % from it). Source: SOLVER_BENCHMARK 5b-8 |
| Slide 18 (Objectives), Slide 16 (Research gaps), contributions slide | "Reduce training time"; no parameter-accuracy contribution | Add contribution: "Identified and removed the cause of the 14 % Lambda error; Lambda is now a usable inferred parameter (0.07 %)". Update every earlier "Lambda about 14 %" figure on slides 7 to 12 and in the baseline-results slides to "14 % as published, 0.07 % after the fix" |
| Module 2 results slide (added above) | Lambda 13.82 to 13.76 %, hybrid Lambda 14.05 % | Add the fixed-pressure column: hybrid Lambda 0.07 %, E_a 0.84 %; full-length reruns with the fix (5b-9): Phase 1 baseline **Lambda 0.089 %, E_a 0.678 %** (7.8 h), v1 + Adam **0.133 % / 0.618 %** (2.4 h, 3.25x faster), hybrid **0.072 % / 0.84 %** (20 min); all fixed models generalise (fresh-point loss 1.2 to 2.4x train) |

Also tell the project guides (Prof. Nimisha Abraham, Prof. Neethu Mathew) that the M2 scope was extended based on the
profiling result, and why. The deck was read as extracted text; the red/black "from base paper vs added" colour coding
could not be checked, so verify against the rendered slides when editing.

## 10. Design decisions still open (recommendations from the Phase 2 review)

| Conflict                                                                                  | Recommendation                                                                                          |
| :---------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------ |
| Coverage target 90 % (README/deck) vs 95 % (Task 2)                                       | Headline 90 %, report 80 / 90 / 95 % as a sweep                                                         |
| Noise: 0/1/2 % Gaussian (deck) vs 1/2/5/10 % Gaussian + Laplace, gradient-scaled (Task 2) | Use Task 2 design plus a 0 % control; the 0/1/2 % settings stay as a subset for direct paper comparison |
| N_obs 5-25 (deck) vs 10-50 (Task 2)                                                       | N_obs 10/15/25/50; keep 16 for the Case 3 reproduction                                                  |
| Timeline (deck vs Task 2)                                                                 | Follow Task 2; treat the deck as superseded                                                             |
| Latency target 150 vs 200 ms                                                              | 200 ms (done)                                                                                           |
| What "same accuracy" means for Module 2                                                   | Match the paper's 50k-step result, hence the full rerun first                                           |

## 11. Reproduction commands

```powershell
# From the repo root, in a standalone PowerShell (not the IDE terminal) for long GPU runs:
.\env\Scripts\Activate.ps1; $env:DDE_BACKEND="pytorch"

# Equivalence tests: CPU only, safe while a GPU run is active
$env:CUDA_VISIBLE_DEVICES="-1"; python -m unittest solvers.test_vectorized_ad -v

# FP32 vs FP64 diagnostic (needs the GPU free)
cd counterflow_prem\src; python bench_precision.py

# 50,000-step baseline rerun (about 10 h; needs the GPU). Resumable: see section 7.4
python main_ctf_pre_inv.py --n_iter_s1 5000 --n_iter 50000 --seed 42
python main_ctf_pre_inv.py --n_iter_s1 5000 --n_iter 50000 --seed 42 --resume "<run folder>"   # after an interruption

# Resume tests (CPU only; the last one runs the real baseline script, ~3 min)
$env:CUDA_VISIBLE_DEVICES="-1"; python -m unittest solvers.test_resume -v

# fast_pinn benchmark trio (GPU; needs the GPU free). From the repo root:
python solvers/fast_pinn.py --case case3 --engine orig --optimizer adam   --n-iter 50000
python solvers/fast_pinn.py --case case3 --engine v1   --optimizer adam   --n-iter 50000
python solvers/fast_pinn.py --case case3 --engine v1   --optimizer hybrid --lbfgs-maxiter 5000
```

Hardware for all numbers: NVIDIA RTX 4050 Laptop (6 GB), i5-13420H, 16 GB, Windows 11, Python 3.13, PyTorch
2.6.0+cu124, DeepXDE 1.15.1, Cantera 3.2.0, float64. CPU diagnostics: single thread, `CUDA_VISIBLE_DEVICES="-1"`, run
while the baseline job was active (small timing noise possible).

## 12. References (as surfaced by the searches; verify before citing)

Only first authors, years and venues as shown in the search results are given. **Full author lists, volume/page
numbers and DOIs were not retrieved and must be taken from the original papers before they go into the bibliography.**

- Wu, J., et al. FlamePINN-1D: Physics-informed neural networks to solve forward and inverse problems of 1D laminar
  flames. _Combustion and Flame_ 273, 113964 (2025). arXiv:2406.09071. Code: https://github.com/CAME-THU/FlamePINN-1D
- Cho, J., et al. Separable Physics-Informed Neural Networks. NeurIPS 2023 (arXiv version 2022).
- Uriarte, C., et al. Optimizing Variational Physics-Informed Neural Networks Using Least Squares.
  _Computers & Mathematics with Applications_ (2025).
- Mandl, L., et al. Separable physics-informed DeepONet: Breaking the curse of dimensionality in physics-informed
  machine learning. _Computer Methods in Applied Mechanics and Engineering_ (2024).
- Li, R., et al. DOF: Accelerating High-order Differential Operators with Forward Propagation. arXiv (2024).
- Stochastic Taylor Derivative Estimator (STDE), NeurIPS 2024; related Taylor-mode work arXiv:2312.14499. Only
  secondary summaries were read; authors not confirmed. Check the originals.
- Chiu, P.-H., et al. CAN-PINN. _CMAME_ (2022). Sharma, R., et al. Accelerated Training of PINNs Using Meshless
  Discretizations (DT-PINN). NeurIPS 2022. Pan, C., et al. SK-PINN. _CMAME_ (2025).
- Podina, L., et al. Conformalized Physics-Informed Neural Networks. arXiv (2024). Yu, Y., et al. A conformal prediction
  framework for uncertainty quantification in physics-informed neural networks. _Journal of Computational Physics_
  (2026). Jacob, B., et al. E-PINNs: epistemic physics-informed neural networks. _Machine Learning for Computational
  Science and Engineering_ (2026).
- Sengupta, U., et al. Real-time parameter inference in reduced-order flame models with heteroscedastic Bayesian
  neural network ensembles. arXiv (2020).
- Cisneros-Garibay, E., et al. Pyrometheus: Symbolic abstractions for XPU and automatically differentiated computation
  of combustion kinetics and thermodynamics. _Computer Physics Communications_ (2025).
- Review: Physics-informed machine learning for combustion: A review. arXiv:2509.03347 (not read).
