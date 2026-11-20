# Novelty literature check: search queries

Claims to test (each query set maps to one):

| ID | Claim we may want to make | Query set |
| :--- | :--- | :--- |
| C1 | Calibrated uncertainty for parameters inferred by PINNs in combustion or flame problems | S1, I1, L1 |
| C2 | Conformal calibration of PINN-inferred parameters | S2, I2, L2 |
| C3 | Cheap ensembles by warm-starting from an anchor PINN | S3, I3, L3 |
| C4 | Coverage measured over many repeated noisy datasets, noise levels and sensor counts | S4, I4, L4 |
| C5 | Ensemble-variance sensor placement for PINN parameter inference | S5, I5, L5 |
| C6 | Training speed-ups for reacting-flow PINNs (forward-mode AD, hybrid Adam + L-BFGS) | S6, I6, L6 |
| C7 | Identifiability or systematic bias of Lambda (pressure curvature) in counterflow inference | S7, L7 |

## Scopus (Advanced search; set date range 2018 to present, document types article, conference paper, review)

```
S1  TITLE-ABS-KEY(("physics-informed" OR "PINN*") AND (flame* OR combustion OR "premixed" OR "reacting flow*") AND (uncertaint* OR "confidence interval*" OR "credible interval*" OR calibrat* OR conformal OR ensemble* OR bayesian))

S2  TITLE-ABS-KEY(("physics-informed" W/3 (neural OR network*) OR "PINN*") AND conformal*)

S3  TITLE-ABS-KEY(("physics-informed" OR "PINN*") AND ensemble* AND ("warm start*" OR "warm-start*" OR "transfer learning" OR "fine-tun*" OR "pre-train*" OR "meta-learning") AND (uncertaint* OR calibrat*))

S4  TITLE-ABS-KEY(("physics-informed" OR "PINN*") AND ("inverse problem*" OR "parameter inference" OR "parameter estimation" OR "parameter identification") AND (coverage OR "PICP" OR "reliability diagram*" OR "expected calibration error" OR "empirical coverage" OR "prediction interval*"))

S5  TITLE-ABS-KEY(("physics-informed" OR "PINN*") AND ("sensor placement" OR "sensor location*" OR "optimal experimental design" OR "active learning" OR "next measurement") AND (uncertaint* OR variance))

S6  TITLE-ABS-KEY(("physics-informed" OR "PINN*") AND ("forward-mode" OR "forward mode" OR "taylor-mode" OR "L-BFGS" OR "second-order optimi*" OR "hybrid optimi*" OR "collocation point*") AND (flame* OR combustion OR "reacting flow*" OR "chemical kinetic*" OR stiff))

S7  TITLE-ABS-KEY(("physics-informed" OR "PINN*") AND (counterflow OR "counter-flow" OR "pressure curvature" OR "flame speed" OR "activation energy") AND (identifiab* OR "ill-posed*" OR sensitivity OR bias))
```

Export for each: CSV and RIS with *Citation information, Bibliographical information, Abstract and keywords* ticked (all results; Scopus allows up to 20,000 in CSV).

## IEEE Xplore (Command Search)

```
I1  ("All Metadata":"physics-informed" OR "All Metadata":"PINN") AND ("All Metadata":flame OR "All Metadata":combustion OR "All Metadata":premixed) AND ("All Metadata":uncertainty OR "All Metadata":calibrat* OR "All Metadata":conformal OR "All Metadata":ensemble)

I2  ("All Metadata":"physics-informed") AND ("All Metadata":"conformal prediction")

I3  ("All Metadata":"physics-informed") AND ("All Metadata":ensemble) AND ("All Metadata":"warm start" OR "All Metadata":"transfer learning" OR "All Metadata":"fine-tuning" OR "All Metadata":"meta-learning") AND ("All Metadata":uncertainty)

I4  ("All Metadata":"physics-informed") AND ("All Metadata":"inverse problem" OR "All Metadata":"parameter estimation") AND ("All Metadata":coverage OR "All Metadata":"prediction interval" OR "All Metadata":calibration)

I5  ("All Metadata":"physics-informed") AND ("All Metadata":"sensor placement" OR "All Metadata":"optimal experimental design" OR "All Metadata":"active learning") AND ("All Metadata":uncertainty)

I6  ("All Metadata":"physics-informed") AND ("All Metadata":"L-BFGS" OR "All Metadata":"forward-mode" OR "All Metadata":"automatic differentiation") AND ("All Metadata":"training cost" OR "All Metadata":speedup OR "All Metadata":efficient)
```

Filters: years 2018 to 2026, content types Journals and Conferences. Export CSV (IEEE caps a single export at 2,000 records; split by year if exceeded). I did not verify operator support in the live interface: if a query is rejected, drop the parentheses around single terms first.

## Leapspace deep-research prompts (each under 500 characters; lengths checked)

**L1 combustion UQ** (364 chars)

```
Find peer-reviewed work (2019-2026) that applies physics-informed neural networks to inverse problems in combustion or flames and reports uncertainty quantification or calibrated intervals for inferred parameters (activation energy, flame speed, transport coefficients). List method, uncertainty type, test cases, whether coverage was checked, and what is missing.
```

**L2 conformal PINN** (360 chars)

```
Find all papers combining conformal prediction (split, local, physics-residual nonconformity scores) with physics-informed neural networks or neural PDE solvers for parameter estimation or inverse problems. For each: guarantee type, calibration data, coverage results, application domain. State clearly whether any targets combustion, flames or reacting flows.
```

**L3 warm ensembles** (326 chars)

```
Find papers that train ensembles of PINNs cheaply via warm starts, transfer learning, fine-tuning from an anchor network, or meta-learning initialisation, and measure cost against independent training. Report cost ratios, accuracy, and whether uncertainty coverage was validated. Flag any applying this to parameter inference.
```

**L4 coverage protocol** (360 chars)

```
Find studies that evaluate empirical coverage (PICP, MPIW, ECE, reliability diagrams) of uncertainty intervals for parameters inferred by PINNs, across many repeated noisy datasets and noise levels or sensor counts. Summarise protocols, noise models, sensor numbers, and whether intervals under-cover. Include Bayesian PINN, ensemble and conformal comparisons.
```

**L5 sensor placement** (361 chars)

```
Find work using ensemble variance, posterior variance, or information gain from PINNs to choose where to place the next sensor or measurement (active learning, optimal experimental design), especially for inverse problems in fluids, heat transfer or combustion. Report criteria, demonstrations, and measured reduction in interval width versus uniform placement.
```

**L6 PINN speed** (362 chars)

```
Find papers reducing PINN training cost via forward-mode or Taylor-mode automatic differentiation, vectorised derivatives, hybrid Adam then L-BFGS, or collocation resampling, with measured speedups on stiff or multi-species problems such as reacting flows. Report speedups, hardware, accuracy retained, and any overfitting of L-BFGS on frozen collocation points.
```

**L7 identifiability** (354 chars)

```
Find work on identifiability and systematic bias of inferred parameters in PINN inverse problems, including eigenvalue or pressure-curvature parameters in counterflow flames and cases where inferred values differ from a grid-converged reference. Report causes proposed (model form, weak sensitivity, discretisation) and diagnostics such as loss profiles.
```

Export from Leapspace whatever it offers (RIS, BibTeX or CSV) plus its written summary as a text or markdown file.
