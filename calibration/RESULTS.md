# RESULTS: Calibration foundations (Amritha, Week 1)

Branch: `phase2/amritha`

## Environment
- CPU: 12th Gen Intel Core i5-12450H, 16 GB RAM, CPU only
- Python 3.11, numpy 2.4.6, scipy 1.17.1 (venv)

## Run commands (from the repo root)
```
python -m unittest calibration.test_metrics calibration.test_conformal -v
python calibration/small_n_simulation.py
```

## Results
- 18 tests, all pass (0.085 s): 9 for `metrics.py`, 9 for `conformal.py`.
- `metrics.py` recovers known coverage on Gaussian synthetic data (N = 20,000): PICP within 0.01
  of the nominal level at 50, 80, 90, 95 and 99 %; ECE below 0.01 when calibrated; an
  overconfident predictor (std halved) gives PICP about 0.675 at the 95 % level; MPIW matches the analytic width.
- `conformal.py`: average held-out coverage over 300 random splits (300 calibration points) is at
  least 0.945 and below 0.97 (nominal 0.95). A single 50/50 split of 40,000 points reaches at least 0.945.
  Normalized scores make coverage more uniform between easy (small sigma) and hard (large sigma) cases.
- With fewer than 19 calibration points the 95 % band is infinite by construction.
- Small-sample behaviour (`small_n_simulation.py`, seed 0): see table in `SPLIT_DESIGN.md`.

## Seeds
- `test_metrics.py`: data seed 0, report test seed 3, sample-interval test seed 1.
- `test_conformal.py`: data seeds 0, 1, 2, 3; split seeds 0 to 299 (repeated-split test) and 5 (reproducibility test).
- `small_n_simulation.py`: seed 0.

## Not done yet
- Not yet run on real files from `data/noisy/` (waiting for Gopika's sample set).
- The 0.01 / 0.005 test tolerances are chosen from binomial standard error, not from the project's accuracy target.
- Harness interface check (list of changes for Gopika and Pavan) still open.