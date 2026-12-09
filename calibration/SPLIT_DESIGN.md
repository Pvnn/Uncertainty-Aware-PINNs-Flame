# Calibration / validation split design (draft, Week 1)

Author: Amritha. Status: draft, to be agreed with Gopika and Pavan before 10 Nov.

## Proposal
**The calibration unit is one inversion experiment, not one sensor point.** A case is one dataset
(one file in `data/noisy/`) for which the true parameters (E_a, Lambda, s_L) are known, together
with the parameter estimate (and ensemble std) from the inverse run on it. Conformal scores are
`|true - estimate|` per parameter (or the same divided by the ensemble std).

Why not split the 10 to 50 sensor points of one experiment: with N_obs = 10 there are too few
points (a 95 % band needs at least 19 calibration points), and a held-out sensor residual is not
the error of the inferred parameter, which is the quantity we want a band for.

## How many calibration cases
Split-conformal gives at least 95 % coverage on average, but a single calibration set is noisy
(Gaussian residuals, 2000 random calibration sets per size, `small_n_simulation.py`):

| Calibration cases | Mean coverage | Std of coverage |
|---|---|---|
| 19 | 0.949 | 0.049 |
| 25 | 0.962 | 0.037 |
| 40 | 0.952 | 0.032 |
| 100 | 0.951 | 0.022 |

- Hard minimum: 19 cases for 95 % (the band is infinite below that).
- Recommended: at least 40 per configuration, 100 if the budget allows.
- Suggested split of the cases: 50 % calibration, 50 % held out to report coverage.
  With few cases, calibrate on all and report coverage by repeated random splits.

## Conditions for the guarantee
- Calibrate **within one (noise type, noise level, N_obs) configuration**. Residual size depends
  on them, so mixing configurations breaks exchangeability (or use normalized scores with the
  ensemble std).
- Cases must differ only by the noise seed (and, if wanted, the true parameter values), and all
  cases must be inferred with the same trainer settings.
- Cost: each case is one inverse run. At the Case 1 baseline (about 2.5 min per run) 40 cases
  per configuration is about 100 min. This is the reason to use the fast trainer and the warm-started ensemble.

## Open questions
## Update after Gopika's library (PR #5, data/noisy/case1)
- The library has 32 files, one per (noise type, level, N_obs), all generated from ONE reference flame:
  the true parameters (s_L, lambda, E_a) are the same in every file, and there is ONE noise seed per
  configuration (manifest column `noise_seed`).
- Consequence: within a configuration there is one case, so parameter-level calibration is not possible
  with the library as it stands. It needs many noise seeds per configuration (for example 40 for
  Gaussian 5 %, N_obs 50), each followed by an inverse run.
- Measurement-level check done (conformal_on_noisy.py, RESULTS.md): coverage matches theory for files
  with at least 25 sensors. Files with 10 or 15 sensors cannot give a 95 % band on their own
  (fewer than 19 calibration sensors).
- Cost: Gopika's library runs take 171 to 180 s each, so 40 seeds is about 2 hours per
  configuration on one CPU. Her baseline errors show the parameters are hard to identify from noisy
  data (Gaussian 5 %, N_obs 25: lambda +10.7 %; Gaussian 10 %, N_obs 10: lambda -14.2 %), so
  parameter bands will be wide, and that is what the calibration should expose.

## Open questions
1. Can `build_library` produce N noise seeds for one configuration (`--seeds N`)?
2. Does the ensemble give a per-parameter std to use as the normalizing scale?
3. Which configurations first (suggestion: Gaussian 5 %, N_obs 50, then Laplace 5 %, N_obs 50)?

## Mondrian test 1 (A2): pass rule, fixed before the run

Category = noise level. Pool for a target configuration = all 40 cases of every other Gaussian configuration
of the same case at the same noise level (Laplace excluded). Scores are |relative error|. For each of 500 random
draws, 10 own cases are the calibration set; the other 30 own cases are the test set and enter no calibration set.
Compared at the 90 % level: own-only band (10 own cases) against Mondrian band (10 own + pool).
Case 3 has no pool and is reported as not applicable.

Pass if, pooled over all tested configuration x parameter sets:
(a) Mondrian mean coverage >= 0.90, and
(b) the mean ratio (Mondrian half-width / own-only half-width) <= 1.
Otherwise it is reported as a negative result. The Clopper-Pearson interval (n_eff = sets x 30 test cases),
per-noise-level results and per-set results are reported but do not change the verdict. The 95 % level is not tested.

## Noise-level shift test (A3, C-H): pass rule, fixed before the run

Source = all 40 cases of one Gaussian configuration, target = all 40 cases of another of the same case (ordered pairs, relative errors,
levels 0.90 and 0.95). Kinds: noise (same N_obs, different sigma; 26 ordered pairs in Case 1), nobs (same sigma), both.
Direction "harder" = target scale larger than source scale, with scale s = sigma / sqrt(N_obs).
Unscaled band: conformal quantile of |relative error|. Scaled band: quantile of |relative error| / s, multiplied by s of the target.
The exponents (1, -1/2) are fixed in advance and not fitted here.

Pass (primary set: Case 1 noise shifts), at each of the levels 0.90 and 0.95:
(a) pooled scaled coverage within +/-0.03 of nominal for harder shifts and for easier shifts separately, and
(b) mean ratio (scaled band / the target's own 40-case band) <= 1.25.
Otherwise a negative result. Unscaled coverage is reported alongside. The nobs and both kinds and Case 3 are exploratory and do not
change the verdict. Clopper-Pearson intervals are indicative (decisions share calibration and test cases).


### Noise-level shift test: rule v2 (adopted after the run, on review by Pavan)

Order of events: rule v1 (+/-0.03) committed 97d50d5, test run, output committed 8a48756 (verdict PASS under v1). Review then showed that
+/-0.03 is too tight for the number of test cases: with about 120 independent cases a perfectly calibrated band falls outside +/-0.03 of
0.90 about 27 % of the time (13 % at 0.95), and four checks are made. v2 is therefore applied to the existing results and is post-run;
it is not a pre-registered rule for this test, and both verdicts are reported.

v2: at each level (0.90, 0.95) and each direction (harder, easier), (a) the Clopper-Pearson 95 % interval for the scaled coverage contains the
nominal level, with n_eff = 40 x the number of distinct target configurations in that direction and hits = round(coverage x n_eff), and (b) the
point coverage is not below nominal - 0.05. Width: mean scaled/own width ratio <= 1.25 (unchanged). Over-coverage is limited by (a) and the width rule.

Expected asymmetry (stated after the run, so descriptive): the fitted error exponents for sigma (0.92 to 0.99) are slightly below 1, so a band
calibrated at the easier level and tested at the harder level should over-cover slightly, and the reverse should under-cover slightly.
Only the sigma exponent matters here (same N_obs on both sides); the N_obs exponent is first tested in Mondrian test 2, whose rule
must be fixed in advance with rounded exponents (1, -1/2).


## Mondrian test 2 (A2): pass rule, fixed before the run

Data: the 12 Gaussian Case 1 configurations C1-G{1,2,5,10}-{15,25,50} (folders case1_grid and case1_grid_15sensor); Case 3 and Laplace excluded.
Score: |relative error| / s with s = sigma / sqrt(N_obs) for all three parameters (exponents 1 and -1/2, fixed in advance, not refitted).
Pool for a target = all 40 cases of the other 11 configurations (all noise levels and sensor counts).
For each of 500 random draws (seed 0): 10 own cases + pool give the scaled 90 % band (quantile of the scaled scores times s of the target);
the other 30 own cases are the test set and enter no calibration set. Comparator: own-only band from the 10 own cases (unscaled), as in Mondrian test 1.

Pass, pooled over 36 configuration x parameter sets:
(a) the Clopper-Pearson 95 % interval for the Mondrian-2 coverage contains 0.90 (n_eff = 30 x 12 target configurations = 360, hits = round(coverage x n_eff);
    indicative, because parameters and draws share cases) and the point coverage is at least 0.85;
(b) the mean ratio (Mondrian-2 half-width / own-only half-width) is at most 1.0.
Otherwise it is reported as a negative result. Level 0.90 only (10 own cases give no finite 95 % band).

Expected before the run: for E_a the fitted sensor exponent is steeper than -0.5 (spread -0.66, rmse -0.56), so the E_a scaled band should be somewhat too
narrow at 15 sensors (coverage below nominal) and too wide at 50 (above). Secondary, outside the verdict: E_a with exponent -2/3, reported separately.


### Mondrian test 2: post-run checks (added after the verdict, on review by Pavan)

The rule above is unchanged (commit 4610dc1) and the verdict stands (run after commit 0b21040): PASS. The following are descriptive checks made after the verdict and are reported as post-run:
1. Leakage: the 40 cases are the same true parameter sets in every configuration, so the pool "all 40 cases of the other 11 configurations" includes the test cases at other noise levels. Check: pool restricted to the same 10 case indices as the calibration cases (110 pool scores + 10 own).
2. Width: the rule used the mean of the per-draw ratios (Mondrian half-width / own-only half-width). Also reported: mean Mondrian width / mean own-only width over draws (per cell, then averaged over the 36 cells), because the own-only band from 10 cases is the largest of 10 scores and varies a lot.
3. Sensor count: coverage per N_obs (15, 25, 50) for each parameter. Prediction written first, before this check: for E_a the sensor exponent is steeper than -1/2, so coverage below nominal at 15 sensors and above at 50. The first run did not bear this out (0.903 at 15, 0.927 at 50); no pattern is claimed.


## Partial observability (A3, C-H): descriptive analysis, fixed before the run

Data: data/records/partial_obs (C1-G5-25-hideT: temperature hidden, only u observed; C1-G5-25-hideu: u hidden, only T observed), 20 cases (data seeds 1-20) x 8 members, Gaussian 5 %, 25 sensors.
Reference: all-field C1-G5-25, restricted to the same seeds 1-20 (paired cases). Score |relative error|. With 20 cases an odd/even split gives 10 calibration cases, so the 0.90 band is the largest of 10 scores and the coverage is about 0.91 by construction; coverage is therefore not reported.
Reported per parameter: rmse, mean member spread, the standard deviation of the case estimates across cases, the 90 % band width (mean of the odd and even calibration bands), the 90 % band from all 20 cases (19th smallest score),
and the ratio of both widths to the all-field widths (the 20-case ratio with a paired bootstrap 95 % interval, 2000 resamples, seed 0, indicative).
No pass rule. hideT is the result; hideu is a control showing that the velocity must be measured (the fits collapse), and carries no coverage or width claim.