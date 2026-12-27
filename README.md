# Uncertainty-aware physics-informed neural networks for trustworthy flame parameter inference

Code, data and records for the paper of the same name by Pavan Raj, Amritha Krishna S, Gopika M, Nimisha Abraham and Neethu Mathew (Mar Athanasius College of Engineering).

A physics-informed neural network (PINN) can estimate flame parameters from a few noisy sensor readings, but it gives no error bar. This repository adds one. A small ensemble is fine-tuned from one trained network, and split conformal prediction sets the width of the interval from errors on simulated cases with known truth. The coverage of the intervals is then measured over many noisy datasets.

![Overview of the method](figures/architecture.png)

## Main results

- Over 18 settings of noise and sensor count, the intervals cover 90.4 % and 96.0 % of held-out cases at the 90 % and 95 % levels.
- Fine-tuned ensembles cost 3.9 to 18.6 times less than ensembles trained from scratch.
- A forward-mode trainer with L-BFGS cuts one counterflow inversion from 7.8 h to about 20 min.
- Resetting the gas pressure in the public FlamePINN-1D code lowers the error of the pressure curvature from 14 % to about 0.1 %.
- A slightly wrong reaction order in the flame model breaks the intervals. Calibrating on cases that include this error restores the coverage.

All data are simulated. Where a fast solver exists, as it does for both flames here, classical least squares gives much narrower intervals.

## Flames

| | Folder | Unknown parameters |
|---|---|---|
| Case 1: freely propagating premixed flame, one-step chemistry, constant properties | `freely_prop_simple/` | flame speed s_L, thermal conductivity λ, activation energy E_a |
| Case 3: counterflow premixed methane-air flame | `counterflow_prem/` | pressure curvature Λ, activation energy E_a |

The case numbers are those of FlamePINN-1D. Case 2 (`freely_prop/`) comes from that code and is not used in the paper.

## Setup

Tested with Python 3.13, PyTorch 2.6, DeepXDE 1.15 and Cantera 3.2 on Windows 11.

```bash
git clone -c core.longpaths=true https://github.com/Pvnn/Uncertainty-Aware-PINNs-Flame.git
cd Uncertainty-Aware-PINNs-Flame
pip install -r requirements.txt
```

The `core.longpaths` option is needed on Windows, where some result files have long paths.

1. Tell DeepXDE to use PyTorch: `export DDE_BACKEND=pytorch` (PowerShell: `$env:DDE_BACKEND = "pytorch"`).
2. Case 3 only: copy `1S_CH4_MP1.yaml` into the `data` folder of the installed Cantera package.
3. Optional: `pip install emcee` for the MCMC reference, and `pip install numba` to compile the Case 1 solver. Without numba a least-squares fit takes about a minute instead of a second. Numba may require an older NumPy, so use a separate environment.

## Reproducing the results of the paper

Run all commands from the repository root. These read the stored records and need no training:

| Result | Command |
|---|---|
| Coverage on held-out cases (Section 5.3) | `python solvers/split_coverage.py` and `python solvers/split_coverage.py --fresh` |
| Figure 2, coverage against nominal level | `python -m calibration.fig_coverage data/records/case1_grid data/records/case3_grid` |
| Tables 2 and 3, errors and interval widths | `python -m calibration.param_calibration data/records/case1_grid data/records/case3_grid --alpha 0.10` |
| Figure 3, scaling with noise and sensors | `python -m calibration.fig_scaling data/records/case1_grid` |
| Warm-started against from-scratch ensembles (Section 5.2) | `python solvers/warm_vs_scratch.py C1-G5-25` and `python solvers/warm_vs_scratch.py C3-G5-25 case3` |
| Laplace and dropout baselines (Table 4) | `python solvers/baseline_compare.py case3 C3-G5-25 20` and `python solvers/baseline_conformal.py case3 C3-G5-25 20` (likewise for the other configurations) |
| Sensor placement (Table 5) | `python solvers/placement_analysis.py` |
| Other true parameters (Section 5.7) | `python solvers/perturbed_coverage.py` |
| Random true parameters (Section 5.7) | `python -m calibration.random_truth` |
| Other noise type (Section 5.7) | `python -m calibration.shift_noise_type data/records/case1_grid data/records/case3_grid` |
| Figure 4, other noise level | `python -m calibration.fig_noise_shift data/records/case1_grid` |
| Joint coverage, other sensor count, resampling intervals (Sections 5.3, 5.5, 5.7) | `python -m calibration.review_checks` |
| Least-squares widths with a free pre-exponential factor or with air (Section 5.8) | `python -m reference.case1_design` |
| Model error, least-squares columns (Table 6) | `python -m calibration.model_error_lsq_recalibrated` |

The model-error test for the PINN is in `calibration/model_error.py`; its output is stored in `solvers/runs/case1_model_error/analysis_output.txt`. The classical estimates (Section 5.8) are described in `reference/README.md`.

### Running new inversions

The noisy datasets are generated from fixed seeds. This writes the 40 cases of one configuration (Case 1, 5 % Gaussian noise, 25 sensors):

```bash
python solvers/draws.py --case case1 --noise gaussian --level 0.05 --n-obs 25 --seeds 1 40 --out data/draws
```

`solvers/fast_pinn.py` trains one network (the anchor), and `solvers/run_study.py` fine-tunes an ensemble from it for a range of cases. The header of each script lists its options. On a laptop, an eight-member ensemble takes about 8 minutes per case on Case 1 (CPU) and 40 minutes on Case 3 (RTX 4050).

### Tests

```bash
python -m unittest discover -s calibration -p "test_*.py"
python -m unittest discover -s solvers -p "test_*.py"
```

The first takes seconds, the second several minutes because it trains small networks.

## Folders

| Folder | Content |
|---|---|
| `data/records/` | results of every ensemble member, one CSV file per configuration |
| `data/noisy/`, `data_generation/` | noisy sensor data and the code that generates and verifies it |
| `solvers/` | faster trainer, warm-started ensembles, baselines, sensor placement; `solvers/runs/` holds run scripts and logs |
| `calibration/` | conformal calibration, robustness tests and paper figures |
| `reference/` | least-squares, MCMC and Cantera reference estimates |
| `figures/` | figures of the paper |
| `utils/` | networks, gas properties and callbacks, based on FlamePINN-1D |

The `RESULTS.md` files and notes in the folders are working notes from the project. Where they differ from the paper, the paper is correct.

## Licence and credit

MIT licence, see `LICENSE`. The PINN code builds on [FlamePINN-1D](https://github.com/CAME-THU/FlamePINN-1D):

> J. Wu, S. Zhang, Y. Wu, G. Zhang, X. Li, H. Zhang, FlamePINN-1D: Physics-informed neural networks to solve forward and inverse problems of 1D laminar flames, Combustion and Flame 273 (2025) 113964. https://doi.org/10.1016/j.combustflame.2025.113964
