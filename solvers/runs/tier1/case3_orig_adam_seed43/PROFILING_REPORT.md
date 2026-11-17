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
| **Total Wall-Clock Time** | **355.21 s** (5.92 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **347.24 s** (5.79 min) |
| **Total Steps / Iterations** | 500 |
| **Overall Latency per Step** | **694.482 ms/step** |
| **Overall Throughput** | **1.44 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 500 | 5.61 s | **11.22 ms** | **89.13 it/s** |
| **Stage 2 (Physics ODE + Data)** | 500 | 347.24 s | **694.48 ms** | **1.44 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `11.22 ms` | **1.6%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `252.07 ms` | **36.3%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `431.19 ms` | **62.1%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `683.26 ms` | **98.4%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **213.8 MB** | 17.3 MB |
| **GPU VRAM Reserved** | 2.0 MB | **286.0 MB** | Utilization: 4.7% |
| **Host RAM (RSS)** | 714.7 MB | **1390.8 MB** | +676.1 MB |
| **Model Checkpoint Size** | — | **0.54 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 4.5525e+02 |
| **Final Loss** | 7.5408e+00 |
| **Best Checkpoint Step** | Step 500 (Loss: 7.5408e+00) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.4515e+04** | **6.36%** | REVIEW |
| **Ea_1** | 8.3680e+07 | **1.0139e+08** | **21.16%** | REVIEW |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **14.797%** |
| **V** | `V` | **1.461%** |
| **T** | `T` | **5.851%** |
| **Y_O2** | `Y_O2` | **6.633%** |
| **Y_H2O** | `Y_H2O` | **8.406%** |
| **Y_CH4** | `Y_CH4` | **6.358%** |
| **Y_CO2** | `Y_CO2` | **9.108%** |
| **Y_N2** | `Y_N2` | **0.447%** |
| **rho** | `rho` | **10.699%** |
