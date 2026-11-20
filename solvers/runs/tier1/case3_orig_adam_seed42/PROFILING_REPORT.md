# Performance & Deployment Profiling Report: fast_pinn_case3_orig_adam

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
| **Total Wall-Clock Time** | **368.47 s** (6.14 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **356.42 s** (5.94 min) |
| **Total Steps / Iterations** | 500 |
| **Overall Latency per Step** | **712.84 ms/step** |
| **Overall Throughput** | **1.4 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 500 | 8.95 s | **17.9 ms** | **55.87 it/s** |
| **Stage 2 (Physics ODE + Data)** | 500 | 356.42 s | **712.84 ms** | **1.4 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `17.90 ms` | **2.5%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `257.25 ms` | **36.1%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `437.69 ms` | **61.4%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `694.94 ms` | **97.5%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **213.8 MB** | 17.3 MB |
| **GPU VRAM Reserved** | 2.0 MB | **286.0 MB** | Utilization: 4.7% |
| **Host RAM (RSS)** | 715.1 MB | **1393.1 MB** | +678.0 MB |
| **Model Checkpoint Size** | — | **0.54 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 5.3265e+02 |
| **Final Loss** | 3.9921e+00 |
| **Best Checkpoint Step** | Step 500 (Loss: 3.9921e+00) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.4468e+04** | **6.02%** | REVIEW |
| **Ea_1** | 8.3680e+07 | **1.0078e+08** | **20.44%** | REVIEW |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **11.755%** |
| **V** | `V` | **1.216%** |
| **T** | `T` | **4.893%** |
| **Y_O2** | `Y_O2` | **4.477%** |
| **Y_H2O** | `Y_H2O` | **6.302%** |
| **Y_CH4** | `Y_CH4` | **4.798%** |
| **Y_CO2** | `Y_CO2` | **7.076%** |
| **Y_N2** | `Y_N2` | **0.393%** |
| **rho** | `rho` | **9.979%** |
