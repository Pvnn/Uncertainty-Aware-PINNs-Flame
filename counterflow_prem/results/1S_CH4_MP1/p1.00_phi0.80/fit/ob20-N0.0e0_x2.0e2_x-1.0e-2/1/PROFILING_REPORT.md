# Performance & Deployment Profiling Report: Counterflow_Fit_1S_CH4_MP1_p1.00_phi0.80

## 1. System & Execution Metadata
| Metric | Value |
| :--- | :--- |
| **Compute Device** | `NVIDIA GeForce RTX 4050 Laptop GPU` (Compute Capability 8.9) |
| **Total Device VRAM** | 6140.5 MB |
| **PyTorch Version** | `2.6.0+cu124` |
| **CUDA Enabled** | `True` |
| **Host CPU Cores** | Physical: 8, Logical: 16 |

## 2. Compute Latency & Throughput
| Metric | Value |
| :--- | :--- |
| **Total Wall-Clock Time** | **190.76 s** (3.18 min) |
| **Compilation / Graph Setup** | 2.37 s |
| **Pure Training Time** | **186.5 s** (3.11 min) |
| **Total Steps / Iterations** | 20,000 |
| **Overall Latency per Step** | **9.325 ms/step** |
| **Overall Throughput** | **107.24 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 1.0 MB | **73.0 MB** | 17.8 MB |
| **GPU VRAM Reserved** | 2.0 MB | **84.0 MB** | Utilization: 1.4% |
| **Host RAM (RSS)** | 726.1 MB | **1218.3 MB** | +492.2 MB |
| **Model Checkpoint Size** | — | **0.54 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 8.3618e+01 |
| **Final Loss** | 8.5356e-06 |
| **Best Checkpoint Step** | Step 19700 (Loss: 8.2362e-06) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **5.100%** |
| **V** | `V` | **1.643%** |
| **T** | `T` | **4.235%** |
| **Y_O2** | `Y_O2` | **5.548%** |
| **Y_H2O** | `Y_H2O` | **7.708%** |
| **Y_CH4** | `Y_CH4` | **7.088%** |
| **Y_CO2** | `Y_CO2` | **4.842%** |
| **Y_N2** | `Y_N2` | **1.619%** |
| **rho** | `rho` | **5.180%** |
