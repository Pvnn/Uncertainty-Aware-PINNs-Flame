# Week 1 Task Assignment: 4 to 10 November 2026

**Project:** Uncertainty-Aware PINNs for Trustworthy Flame Parameter Inference (Group 8) **Scope:** Week 1 of Phase 2 only **Deadline:** Tuesday 10 November 2026 (Week 1 sync) **Team:** Gopika, Pavan, Amritha

## 1. Week 1 Goal

By the Week 1 sync we need two things in the repo that everyone else builds on: the noisy dataset library (Gopika) and the first working version of the fast trainer (Pavan). Amritha builds the calibration foundation in parallel, using synthetic data until the real datasets arrive.

## 2. At a Glance

| Member | Focus this week | Main deliverable | Due |
| --- | --- | --- | --- |
| Gopika | M1: realistic data pipeline | `data/noisy/` dataset library with manifest | 10 Nov (small sample by 6 Nov) |
| Pavan | M2.1 and M2.2: vectorized autodiff and hybrid optimizer | `solvers/fast_pinn.py` v0 with benchmark | 10 Nov |
| Amritha | M4 foundations: metrics and conformal skeleton | `calibration/metrics.py` and working `conformal.py` draft | 10 Nov |

## 3. Gopika: Realistic Data Pipeline (Module 1)

**Testbed:** Case 1 **Directory:** `data_generation/`, `data/noisy/`

### Tasks

1. Write `data_generation/noise_models.py`: Gaussian and Laplace noise with a scale that follows the local temperature gradient, sigma(x) = sigma\_floor + alpha times the absolute value of dT/dx. Support noise levels of 1%, 2%, 5% and 10%.
2. Write `data_generation/sensor_grids.py`: non-uniform subsampling masks for N\_obs of 10, 15, 25 and 50, with a fixed seed per mask.
3. Add the partial-observability option: a switch that hides OH, O and H from the observed data.
4. Generate the dataset library from the Case 1 Cantera/reference profiles into `data/noisy/`, one file per (noise type, noise level, N\_obs) combination.
5. Run the Phase 1 Case 1 inverse baseline on at least two noisy configurations (for example 5% noise with N\_obs 25, and 10% noise with N\_obs 10) to confirm the data is usable.

### Deliverables

- **By Fri 6 Nov:** a small sample set (2 to 3 files) in `data/noisy/` so Amritha can start testing on real data.
- **By Tue 10 Nov:** the full `data/noisy/` library plus `manifest.csv` listing seed, noise type, noise level, N\_obs and file name for every file.
- Unit tests for the noise models and sensor masks: correct shapes, reproducible with a fixed seed, noise scale grows with the gradient.
- A short `data_generation/README.md` with usage examples.
- A one-table summary of the two baseline runs from step 5 (parameter error for s\_L, lambda and E\_a).

### Acceptance criteria

- Any file in `data/noisy/` can be loaded in the shared harness format without extra code.
- Regenerating a file from the manifest gives identical data.

## 4. Pavan: Fast Trainer v0 (Modules 2.1 and 2.2)

**Testbed:** Case 3 (counterflow) **Directory:** `solvers/`, `counterflow_prem/src/`

### Tasks

1. Write `solvers/vectorized_ad.py`: replace the 23-call iterative `torch.autograd.grad` loop in `case_ctf_pre.py` with vectorized vector-Jacobian products (`torch.func.vjp` / `vmap`), and remove redundant evaluation of the shared thermal-conductivity and species-diffusion sub-graphs.
2. Write an equivalence test: residuals and gradients from the new engine match the original loop within a stated tolerance on the same inputs.
3. Write `solvers/hybrid_lbfgs.py`: Adam for the first 500 steps, then an automatic switch to L-BFGS with strong-Wolfe line search.
4. Assemble `solvers/fast_pinn.py` v0 combining 2.1 and 2.2 behind one config, using the shared checkpoint and logging interface.
5. Benchmark against the Phase 1 baseline on Case 3.

### Deliverables

- **By Fri 6 Nov:** `solvers/vectorized_ad.py` with its equivalence test passing, and a first step-latency measurement.
- **By Tue 10 Nov:** `solvers/fast_pinn.py` v0 (2.1 and 2.2 integrated).
- A benchmark table in `solvers/SOLVER_BENCHMARK.md` (draft): step latency before and after (baseline 725 ms, target under 200 ms), E\_a error vs steps for Adam-only and hybrid, hardware and seeds.
- Short note on what remains for 2.3 (adaptive collocation) and 2.4 (loss balancing), to start in Week 2.

### Acceptance criteria

- Equivalence test passes.
- Step latency target met, or the gap documented with profiler evidence.
- `fast_pinn.py` runs end to end on Case 1 as well as Case 3, so Gopika's ensembles can use it next week.

## 5. Amritha: Calibration Foundations (Module 4 start)

**Testbed:** shared evaluation harness **Directory:** `calibration/`

### Tasks

1. Write `calibration/metrics.py`: PICP against nominal confidence, MPIW, and ECE for the inferred parameters (E\_a, Lambda, s\_L).
2. Test the metrics on synthetic data where the true coverage is known (for example Gaussian predictions with known variance), and check they recover it.
3. Write a first version of `calibration/conformal.py`: split conformal prediction, with non-conformity scores from residual magnitudes on a calibration split and a target coverage of 95%.
4. Test the conformal draft on synthetic data first, then on the sample files from Gopika as soon as they land (6 Nov).
5. Review the shared harness and confirm that Gopika's and Pavan's outputs plug into it without changes.

### Deliverables

- `calibration/metrics.py` with unit tests, due Tue 10 Nov.
- `calibration/conformal.py` draft that produces 95% bands on synthetic data and on at least one sample file from `data/noisy/`.
- A short note (half a page) on the calibration/validation split design: how many points go to calibration, and how it works with only 10 to 50 sensor points.
- Harness check: a list of any interface changes needed, agreed with Gopika and Pavan before 10 Nov.

### Acceptance criteria

- Metrics recover the known coverage on synthetic data to within a stated tolerance.
- Conformal draft reaches at least 95% empirical coverage on synthetic held-out data.

## 6. Day-by-Day Checkpoints

| Date | Checkpoint |
| --- | --- |
| Wed 4 Nov | Kickoff: branches `phase2/<name>` created; file formats and config names agreed |
| Fri 6 Nov | Gopika: sample noisy files shared. Pavan: `vectorized_ad.py` and equivalence test done. Amritha: metrics tested on synthetic data |
| Sun 8 Nov | Draft complete; open pull requests for review |
| Mon 9 Nov | Cross-review: each member reviews one other member's pull request |
| Tue 10 Nov | Week 1 sync: deliverables handed over; Week 2 plan confirmed |

## 7. Working Rules for the Week

- Post a short progress note in the group channel on Fri 6 Nov.
- If a hand-off slips, say so immediately and agree on a stub so others keep working.
- Record commands, seeds and hardware in a `RESULTS.md` next to each deliverable.
- Changes to shared code in `utils/` go through Amritha.

## 8. Definition of Done for Week 1

- Gopika: full `data/noisy/` library, manifest, tests and README merged.
- Pavan: `solvers/fast_pinn.py` v0 merged, equivalence test passing, benchmark draft written.
- Amritha: `calibration/metrics.py` and `conformal.py` draft merged with tests.
- Each member has reviewed one other pull request.
