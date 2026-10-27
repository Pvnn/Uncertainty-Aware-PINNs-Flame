# Uncertainty-Aware Physics-Informed Neural Networks for Trustworthy Flame Parameter Inference

An uncertainty-aware, cost-efficient Physics-Informed Neural Network (PINN) framework for inferring chemical kinetic and transport parameters from sparse, noisy 1D laminar flame measurements with calibrated confidence intervals.

---

## 📌 Project Overview

Inferring chemical kinetic parameters (such as activation energy $E_a$, laminar flame speed $s_L$, and pressure curvature parameter $\Lambda$) from optical flame diagnostics is central to combustion modeling and cleaner energy systems. 

While recent physics-informed neural network approaches (e.g., **FlamePINN-1D**) successfully infer flame parameters in a mesh-free manner, they are **purely deterministic**—providing single-point estimates with no confidence bounds and requiring heavy training times.

This project introduces an end-to-end framework that:
1. **Accelerates Training**: Combines Modified MLPs, residual-adaptive collocation sampling, adaptive loss weighting, and Adam + L-BFGS optimization.
2. **Quantifies Epistemic Uncertainty Efficiently**: Replaces costly 10-member training with an **Anchor PINN + Warm-Started Ensemble** fine-tuned on bootstrapped sensor data.
3. **Guarantees Calibrated Error Bars**: Applies **Conformal Prediction** to mathematically ensure 90% empirical coverage on inferred parameters without retraining.
4. **Active Learning (Sensor Placement)**: Recommends optimal coordinates for subsequent laboratory diagnostic probes by tracking spatial predictive variance along the flame axis.

---

## 👥 Project Team & Mentorship

* **Institution**: Department of Computer Science and Engineering, Mar Athanasius College of Engineering (Autonomous), Kothamangalam (MACE)
* **Team (Group 8)**:
  * Amritha Krishna S (`MAC23CS012`)
  * Gopika M (`MAC23CS031`)
  * Pavan Raj (`MAC23CS055`)
* **Project Guides**:
  * Prof. Nimisha Abraham
  * Prof. Neethu Mathew

---

## 📂 Repository Structure

```
.
├── 1S_CH4_MP1.yaml / .cti       # 1-step methane-air reaction mechanism (5 species)
├── ppt v2.pdf                   # Project proposal & architecture presentation
├── freely_prop_simple/          # Case 1: Simplified freely-propagating premixed flame
│   ├── ref_solution/            # Numerical reference solver (shooting/bisection)
│   └── src/                     # PINN training scripts (forward & inverse inference)
├── freely_prop/                 # Case 2: Detailed freely-propagating premixed flame
│   ├── ref_solution/            # Cantera FreeFlame reference generator
│   └── src/                     # Multi-stage PINN forward training
├── counterflow_prem/            # Case 3: Detailed counterflow premixed flame
│   ├── ref_solution/            # Cantera CounterflowPremixedFlame reference generator
│   └── src/                     # PINN inverse solver (inferring pCurv, Ea)
├── utils/                       # Core engine
│   ├── gas1d.py                 # Fully differentiable combustion kinetics & transport in PyTorch
│   ├── networks.py              # ModifiedMLP & DebuggedFNN architectures
│   ├── linear_factorized.py     # Random Weight Factorization (RWF) linear layer
│   ├── icbcs.py                 # Scaled PointSet and boundary condition operators
│   └── callbacks_modi.py        # Variable and parameter tracking callbacks
└── pics/                        # Schematic diagrams and flame illustrations
```

---

## ⚙️ Prerequisites & Setup

### Environment Requirements
* Python 3.9+
* [PyTorch](https://pytorch.org/) (GPU recommended)
* [DeepXDE](https://deepxde.readthedocs.io/) (with PyTorch backend)
* [Cantera](https://cantera.org/) (for chemical kinetics and reference generation)
* NumPy, SciPy, Matplotlib

### Mechanism Configuration
Copy the reaction mechanism file `1S_CH4_MP1.yaml` to your Cantera data directory (e.g. `...\site-packages\cantera\data\`).

---

## 🔬 Benchmark Flame Cases

* **Case 1: Simplified Premixed Flame (`freely_prop_simple/`)**:
  Infers laminar flame speed $s_L$, thermal conductivity $\lambda$, and activation energy $E_a$ (~2.5 min baseline).
  
  <img alt="Case 1" height="180" src="./pics/Case1_freely_prop_simple.png"/>

* **Case 3: Detailed Counterflow Premixed Flame (`counterflow_prem/`)**:
  Solves coupled continuity, radial momentum, energy, and multi-component species equations to infer radial pressure curvature $\Lambda$ and activation energy $E_a$.

  <img alt="Case 3" height="180" src="./pics/Case3_counterflow_prem.png"/>

---

## 📜 Acknowledgements & Baseline

This work builds upon the baseline repository and physics formulation of:
> J. Wu, S. Zhang, Y. Wu, G. Zhang, X. Li, and H. Zhang, *"FlamePINN-1D: Physics-informed neural networks to solve forward and inverse problems of 1D laminar flames"*, **Combustion and Flame**, vol. 273, Art. no. 113964, 2025. [DOI: 10.1016/j.combustflame.2025.113964](https://doi.org/10.1016/j.combustflame.2025.113964) | [arXiv:2406.09071](https://arxiv.org/abs/2406.09071).
