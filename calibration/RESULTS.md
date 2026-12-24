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
- Harness interface check: done on Case 1, 2 and 3 (see "Harness check" below). Still to agree the list with Gopika and Pavan.

## Harness check (Week 1)
Checked on: Pavan's Case 3 inverse run, Gopika's Case 1 inverse run (seed 42), my Case 2 forward run.
- Case 1: all 6 fields (T, u, rho, YF, omega, p) and the 3 parameter errors agree with metrics.txt
  after the field-discovery patch (before it, YF, omega and p were skipped).
- Case 2: unchanged by the patch, all 8 fields still match metrics.txt.
- Case 3: all 9 fields (T, Y_O2, Y_H2O, Y_CH4, Y_CO2, Y_N2, u, rho, V) agree with metrics.txt
  after the patch (before it, V was skipped). Parameters in the CSV: pCurv, Ea1.
- Interface change made (commit 9539369): fields are read from data/*_1D_predicted.npy instead of a
  fixed Case 2 list.
- Convention: `--true` keys must match the parameters_history.csv column names
  (Case 1: sL, lam, Ea; Case 2: sL; Case 3: pCurv, Ea1).
- Known limit: parameter errors from the CSV keep 5 significant digits, so they can differ from
  metrics.txt in the third digit. Quote metrics.txt.
- Every run folder should contain seed.txt (Gopika's runs do).

## Conformal on finished runs (stand-in for data/noisy/, not yet available)
`python calibration/conformal_on_run.py <run_dir>`: split conformal on grid-point residuals
|reference - prediction|, 95 % target, 200 random 50/50 splits.
- Random splits: mean coverage 0.950 (std 0.006) for every field of Case 1 inverse (Gopika, 6 fields),
  Case 2 forward (mine, 8 fields) and Case 3 inverse (Pavan, 9 fields). The method's guarantee holds;
  this checks the code, not the PINN.
- Blocked split (calibrate on one half of the domain, test on the other): coverage is far from 0.95,
  e.g. rho 0.050 (Case 2, right to left), Y_CH4 0.071 (Case 3, right to left), rho 0.425 (Case 1).
  Left to right is 1.000 for almost all fields. Grid points are spatially correlated and the error varies
  along the domain, so they are not exchangeable.
- Consequence: calibrate parameters per inversion experiment (see SPLIT_DESIGN.md). Spatial bands need
  position-dependent (normalized) scores. This is not the parameter-level test on data/noisy/.


## Conformal on the Case 1 noisy library (Gopika's data/noisy/case1, PR #5)
`python calibration/conformal_on_noisy.py <folder>`: 95 % split conformal on the sensors of each
file, score = |noisy - clean| (absolute) or divided by the stored sigma (normalized); 500 random
sensor splits per file. The .npz format (x, idx, T, u, T_clean, u_clean, sigma_T, sigma_u, meta)
loads with plain np.load and needs no extra code.
- Skipped: the 16 files with N_obs 10 and 15 (fewer than 19 calibration points).
- N_obs = 25 (19 calibration / 6 test sensors): coverage 0.945 to 0.957 over all rows, theory 19/20 = 0.950.
- N_obs = 50 (25 / 25): coverage 0.958 to 0.967, theory 25/26 = 0.962.
- Mean over files (8 per row): normalized 0.954 to 0.959, absolute 0.955 to 0.958, naive +/-1.96 sigma
  0.936 to 0.949. The differences between the three are within the sampling noise of 8 files
  (25 to 50 sensors each), so this does not show that one band is better.
- This is a measurement-level check inside ONE noise realisation per configuration. It does not
  test parameter-level calibration, which needs many inversion cases per configuration
  (see SPLIT_DESIGN.md).


## Sample-size study (A2)
`python -m calibration.sample_size data/records/case1_grid data/records/case3_grid --fresh data/records/case1_fresh --repeats 500`
(output in `sample_size_output.txt`; numpy `default_rng` seed 0, 500 random calibration draws per cell; Windows,
i5-12450H, 16 GB; Python 3.11, numpy 2.4.6, scipy 1.17.1)

Absolute-score conformal, residual |truth - mean of 8 members|. n calibration cases are drawn from the 40 grid
cases and tested on the 20 fresh cases (seeds 41-60) of C1-G5-25 and C1-G5-50 (6 sets):

| level | n cal | coverage (mean) | sd across draws | width / abs(truth) |
|---|---|---|---|---|
| 0.90 | 5 | no finite band (needs 9 or more) | | |
| 0.90 | 10 | 0.941 | 0.060 | 0.179 |
| 0.90 | 20 | 0.939 | 0.034 | 0.170 |
| 0.90 | 30 | 0.934 | 0.020 | 0.162 |
| 0.90 | 40 | 0.933 (112/120) | single set | 0.160 |
| 0.95 | 5, 10 | no finite band (needs 19 or more) | | |
| 0.95 | 20 | 0.973 | 0.028 | 0.204 |
| 0.95 | 30 | 0.986 | 0.014 | 0.216 |
| 0.95 | 40 | 0.975 (117/120) | single set | 0.210 |

At n = 40 the Clopper-Pearson 95 % intervals are [0.873, 0.971] (level 0.90) and [0.929, 0.995] (level 0.95).
- A finite band needs at least 9 calibration cases at the 90 % level and 19 at the 95 % level.
- The spread of coverage across calibration draws falls with n (0.060, 0.034, 0.020 at level 0.90). The 95 % band
  does not get narrower with n: with 20 or 30 cases it is set by the largest calibration residual.
- Inside the 40-case grid (44 sets, test = the cases not drawn) the mean coverage equals k/(n+1) (0.910, 0.904,
  0.904 at 0.90; 0.952, 0.967 at 0.95). That is a counting identity for random subsets, so it cannot validate
  calibration, and its spread column is dominated by the small test set.
- The "covered/tested" counts in `sample_size_output.txt` for n < 40 (for example 56483/60000) pool 500 calibration draws over the
  same 120 fresh decisions, so they are repeated tests of the same cases. The evidence is the 120 decisions of the n = 40 row.
- Only two Case 1 configurations have fresh cases, and the 3 parameters of one case are correlated, so the pooled
  counts are optimistic.

  ## Mondrian test 1 (A2): negative result
`python -m calibration.mondrian_test1 data/records/case1_grid data/records/case3_grid`
(output in `mondrian_test1_output.txt`; 500 draws, seed 0, level 0.90 only). Pass rule fixed in SPLIT_DESIGN.md before the run.

Category = noise level, pool = other Gaussian configurations of the same case and noise level, relative errors, 10 own cases
(plus pool) as calibration, the other 30 own cases as test. Case 1 only (30 sets); Case 3 has no pool.

| | own-only (10 cases) | Mondrian |
|---|---|---|
| pooled coverage | 0.910 | 0.884 (CP 0.862-0.905, n_eff 900, indicative) |
| mean width ratio | 1 | 1.028 |

Verdict: FAIL (coverage below 0.90 and no narrower). Per-cell results depend on the number of sensors: at 15 sensors
the pooled band is 30-40 % too narrow (coverage 0.75-0.85), at 50 sensors it is 1.1-1.9 times wider (coverage
0.96-1.00). Pooling across sensor counts mixes error scales; noise level alone is not a valid Mondrian category.
(Observation made after the run, exploratory.)

## Scaling of spread, error and band width (A3, objective 4 / C-E)
`python -m calibration.scaling data/records/case1_grid --control data/records/sigma0_control`
(output in `scaling_output.txt`). Case 1 Gaussian grid, 10 configurations x 3 parameters; per-configuration relative quantities
(mean member spread, rmse, 95 % absolute-score conformal half-width over all 40 cases). OLS of log y on log sigma and log N_obs, 95 % t intervals, df = 7.

Spread is proportional to sigma (exponent 0.98 to 1.05, intervals contain 1 for all three parameters) and falls as about N_obs^-0.5
(exponent -0.52 to -0.64, intervals contain -0.5); R2 0.993 to 0.996. rmse and width95 give consistent exponents with wider
intervals (sigma 0.92 to 1.05, N_obs -0.40 to -0.71, R2 0.96 to 0.99). Caveats: 10 points per fit, 15 sensors only at 1 % and 10 % noise,
no interaction term tested.

Clean-sensor control (sigma = 0, one case x 8 members per sensor count; spread uncertain by about +/-25 %): the member spread is 0.3 to 5 % of the
spread at 1 % noise (E_a 0.019, 0.012, 0.009 % at 15, 25, 50 sensors), and the relative error is at most 0.16 %. Within this grid the spread is
almost entirely noise-driven; fewer sensors enlarge it by amplifying noise, not through a separate noise-independent term.

## Noise-level shift test (A3, C-H)
`python -m calibration.shift_noise_level data/records/case1_grid data/records/case3_grid`
(output in `shift_noise_level_output.txt`). Pass rule fixed in SPLIT_DESIGN.md (commit 97d50d5) before the run.

Source = all 40 cases of one Gaussian configuration, target = all 40 cases of another configuration of the same case (ordered pairs,
relative errors, 3 parameters pooled). Scale-normalised score |rel. err| / s with s = sigma / sqrt(N_obs); exponents (1, -1/2) fixed in advance, not refitted
(the scaling fit had already shown them consistent). Primary set: Case 1, same N_obs, different noise level (26 ordered pairs x 3 parameters).

| level | direction | unscaled coverage | scaled coverage | scaled / own width |
|---|---|---|---|---|
| 0.90 | harder | 0.370 | 0.917 | 1.07 |
| 0.90 | easier | 0.999 | 0.884 | 0.97 |
| 0.95 | harder | 0.463 | 0.966 | 1.06 |
| 0.95 | easier | 0.999 | 0.943 | 1.01 |

Verdict: PASS (every scaled coverage within +/-0.03 of nominal, mean width ratio 1.02 and 1.03). The unscaled band fails in both directions: calibrated on a lower
noise level it covers 37 % at the 90 % level, calibrated on a higher one it covers about 100 % with a band 4.6 to 4.9 times wider than needed.
Weakest cells: targets at 1 % noise reached from higher noise (G10-50 to G1-50 0.808, G2-50 to G1-50 0.792 at 90 %); not explained.
Shifts in N_obs at fixed sigma give 0.895 to 0.954 scaled coverage. Case 3 (6 cells, sigma and N_obs both change): 0.887 to 0.958, exploratory.
Limitation: the target noise level must be known or estimated. Clopper-Pearson intervals are indicative because decisions share calibration and test cases.


Rule v2 (adopted after the run, on review; see SPLIT_DESIGN.md, so post-run and not pre-registered): the Clopper-Pearson 95 % interval for the scaled
coverage contains the nominal level (n_eff = 40 x 7 target configurations = 280 per direction) and the point coverage is at least nominal - 0.05.
Result: PASS in all four cells (0.90 harder 0.917 [0.879, 0.947], easier 0.884 [0.843, 0.921]; 0.95 harder 0.966 [0.935, 0.983], easier 0.943 [0.909, 0.967]),
width ratios 1.020 and 1.032 as before. Both verdicts are reported: v1 (+/-0.03, fixed before the run) PASS, v2 PASS.
The asymmetry (harder above nominal, easier below) has the direction expected from fitted sigma exponents slightly below 1 (stated after the run, so descriptive).


### Scaling on the 12-configuration Case 1 grid (additional run)
`python -m calibration.scaling data/records/case1_grid data/records/case1_grid_15sensor --control data/records/sigma0_control`
(output in `scaling_output_ext.txt`). Same fit with the two 15-sensor configurations C1-G2-15 and C1-G5-15 added (12 configurations, df = 9); the
10-configuration result above is unchanged and stays the original run.

Noise exponent: 0.93 to 1.05 for all nine parameter-response combinations, every interval contains 1. Sensor exponent: spread -0.50 to -0.66, rmse -0.41 to -0.56, width95 -0.34 to -0.64.
The sensor-exponent interval contains -0.5 in eight of nine combinations; the exception is the E_a spread (-0.661, [-0.778, -0.543]). For the error scale
(rmse, width95), the quantities the conformal band follows, -0.5 lies inside all intervals, although the E_a point estimates are steeper (-0.56, -0.64).
The clean-sensor control is unchanged.


### Mondrian test 1 on the 12-configuration Case 1 grid (additional run)
`python -m calibration.mondrian_test1 data/records/case1_grid data/records/case1_grid_15sensor data/records/case3_grid`
(output in `mondrian_test1_output_ext.txt`). Same pass rule as the original run (SPLIT_DESIGN.md); 36 sets. The original 30-set run above stays the headline result.
Pooled: own-only 0.909, Mondrian 0.893 (CP 0.873-0.910 with n_eff = sets x 30 = 1080 as in the rule; indicative), mean width ratio 1.038. Verdict: FAIL (coverage below 0.90 and no narrower).
By noise level (coverage, width ratio): 0.01 0.901, 0.978; 0.02 0.889, 1.115; 0.05 0.885, 1.082; 0.10 0.895, 0.976.
C1-G5-15 is under-covered by the pooled band (0.871, 0.730, 0.723 for sL, lam, Ea; bands 15 to 36 % too narrow), consistent with the explanation that pooling mixes
sensor counts (observation made after the run).

### Noise-level shift on the 12-configuration Case 1 grid (additional run)
`python -m calibration.shift_noise_level data/records/case1_grid data/records/case1_grid_15sensor data/records/case3_grid`
(output in `shift_noise_level_output_ext.txt`). Same code and rules as the first run (v1 fixed before the first run, v2 post-run); the 15-sensor pairs are added, the Case 3 rows are unchanged.
Scaled coverage: 0.90 harder 0.919, easier 0.878; 0.95 harder 0.961, easier 0.944; mean scaled/own width ratio 1.026 and 1.029. Unscaled: 0.411 and 0.999 at 0.90, 0.493 and 0.999 at 0.95.
v1: PASS. v2: PASS with n_eff = 40 x 9 target configurations = 360 per direction (CP intervals [0.886, 0.945], [0.839, 0.910] at 0.90; [0.936, 0.979], [0.916, 0.966] at 0.95).
The easier direction is again slightly below nominal, the direction expected from the fitted sigma exponents.


## Mondrian test 2 (A2): scale-normalised pooling
`python -m calibration.mondrian_test2 data/records/case1_grid data/records/case1_grid_15sensor`
(output in `mondrian_test2_output.txt`; 500 draws, seed 0, level 0.90 only). Pass rule fixed in SPLIT_DESIGN.md (commit 4610dc1) before the run; code 0b21040.

12 Gaussian Case 1 configurations (36 sets). Score |relative error| / s with s = sigma / sqrt(N_obs) for all three parameters (exponents fixed in advance, not refitted);
pool = all 40 cases of the other 11 configurations; calibration = 10 own cases + pool; test = the other 30 own cases.

Pooled: own-only 0.909, Mondrian-2 0.900 (CP 0.864-0.929, n_eff = 30 x 12 = 360, indicative), mean width ratio 0.938. Verdict: PASS (interval contains 0.90, point coverage >= 0.85, width ratio <= 1.0).
Mondrian test 1 (noise level only, no scaling) failed under its own rule (0.884 and 1.028 on the original grid, 0.893 and 1.038 on 12 configurations).

| sensors | parameter | Mondrian-2 coverage | width ratio |
|---|---|---|---|
| 15 | sL / lam / Ea | 0.899 / 0.920 / 0.903 | 0.948 / 1.027 / 0.937 |
| 25 | sL / lam / Ea | 0.931 / 0.880 / 0.876 | 0.935 / 0.879 / 0.823 |
| 50 | sL / lam / Ea | 0.867 / 0.900 / 0.927 | 0.845 / 1.030 / 1.015 |

Expected before the run: for E_a the fitted sensor exponent is steeper than -0.5, so its band should be too narrow at 15 sensors and too wide at 50. Observed: 0.903 at 15 (not below nominal),
0.876 at 25, 0.927 at 50 (above). One standard error per cell is about 0.03 (120 test decisions), so no pattern is claimed. Secondary, outside the verdict: E_a with exponent -2/3
gives coverage 0.900 and width ratio 0.934 overall (15: 0.925, 25: 0.882, 50: 0.895), flatter across sensor counts, not better overall.
Limitations: sigma and N_obs of the target must be known; the exponents come from the scaling fit on the same records (rounded theoretical values, rule fixed before the run);
n_eff is indicative because parameters and draws share cases. The Case 3 configurations have no partner with matching noise and sensors and are not part of this test.


#### Mondrian test 2: post-run checks (after the verdict; the rule and verdict above are unchanged)
`python -m calibration.mondrian_test2 data/records/case1_grid data/records/case1_grid_15sensor --post-run`
(output in `mondrian_test2_postrun_output.txt`). Added on review (Pavan, 9 Dec); the checks are listed in SPLIT_DESIGN.md before this run and are reported as post-run.

1. Leakage. The 40 cases are the same true parameter sets in every configuration, so the pool "all 40 cases of the other 11 configurations" contains the test cases at other noise levels.
   Restricting the pool to the same 10 case indices as the calibration cases (110 pool scores + 10 own) gives the same result: coverage 0.900 (CP 0.864-0.929),
   no visible leakage effect (per-sensor cells change by at most 0.015).
2. Width. The rule used the mean of the per-draw ratios (0.938; 0.937 with the restricted pool). The mean Mondrian-2 width over the mean own-only width per cell, averaged over the 36 cells, is 0.877 (0.879).
   The own-only band from 10 cases is the largest of 10 scores and varies a lot, which pushes the per-draw ratio up.
3. Coverage by sensor count (restricted pool; full pool in brackets):

| parameter | 15 sensors | 25 sensors | 50 sensors |
|---|---|---|---|
| E_a | 0.898 (0.903) | 0.875 (0.876) | 0.927 (0.927) |
| lam | 0.915 (0.920) | 0.886 (0.880) | 0.902 (0.900) |
| sL | 0.902 (0.899) | 0.916 (0.931) | 0.877 (0.867) |

Prediction written before the check: for E_a, coverage below nominal at 15 sensors and above at 50. Not borne out at 15 (nominal) and borne out at 50 (0.927). Each cell has 4 sets x 30 test cases,
one standard error is about 0.03, all cells are within about one standard error of 0.90; no pattern is claimed.
Caveat: all configurations share the same 40 true parameter sets and data seeds; the absolute errors of two configurations at the same N_obs and different sigma correlate at about 0.2 (Pavan), at different N_obs at 0.02 to 0.07.
The n_eff of 360 is therefore slightly optimistic, and the Clopper-Pearson intervals are indicative; the verdict does not depend on it, because a wider interval would also contain 0.90.


## Partial observability (A3, C-H)
`python -m calibration.partial_obs_widths data/records/case1_grid data/records/partial_obs`
(output in `partial_obs_widths_output.txt`). Descriptive; the design is fixed in SPLIT_DESIGN.md before the run (commit 6709b51), with no pass rule. C1-G5-25 (5 % Gaussian noise, 25 sensors),
20 cases (data seeds 1-20) x 8 members per configuration; the all-field reference is the same configuration restricted to the same seeds. Widths are in percent of the true value.
Coverage is not reported: with 10 calibration cases the 0.90 band is the largest of 10 scores, so coverage is about 0.91 by construction.

Temperature hidden (only u observed), against all fields:

| parameter | rmse % (all -> hidden) | member spread % | 90 % band (odd/even) % | ratio | 20-case band ratio [bootstrap 95 %] |
|---|---|---|---|---|---|
| sL | 1.43 -> 1.78 | 1.39 -> 1.40 | 2.59 -> 3.16 | 1.22 | 1.23 [0.68, 1.96] |
| lam | 13.79 -> 18.79 | 12.67 -> 22.15 | 24.51 -> 42.47 | 1.73 | 1.76 [0.65, 2.31] |
| E_a | 2.15 -> 3.50 | 2.00 -> 3.87 | 4.10 -> 8.82 | 2.15 | 2.16 [0.78, 3.34] |

Hiding the temperature raises the error by 1.24, 1.36 and 1.63 times (rmse) and the calibrated 90 % band by about 1.2, 1.7-1.8 and 2.2 times (sL, lam, E_a). With 20 cases the paired bootstrap
intervals contain 1 for all three parameters, so a width increase is not established for any parameter individually (indicative, 2000 resamples). The member spread grows for lam (1.75 times)
and E_a (1.93 times) but not for sL (1.01 times), so the ensemble itself reflects the loss of information for lam and E_a.
Velocity hidden (only T observed) is a control: the estimates are far from the truth in every case (rmse 233 %, 129 %, 27 % for sL, lam, E_a; between-case sd 45 %, 53 %, 5 %; bias in the same direction), so the velocity
must be measured; the width ratios (8 to 117 times) are not meaningful and no coverage or width claim is made.
Limitations: one configuration, 20 cases, no coverage statement; other noise levels and sensor counts were not run.