# Performance & Deployment Profiling Report: fast_pinn_case3_v1_hybrid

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
| **Total Wall-Clock Time** | **1184.36 s** (19.74 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **1131.52 s** (18.86 min) |
| **Total Steps / Iterations** | 5,500 |
| **Overall Latency per Step** | **205.73 ms/step** |
| **Overall Throughput** | **4.86 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 5,000 | 49.94 s | **9.988 ms** | **100.12 it/s** |
| **Stage 2 (Physics ODE + Data)** | 5,500 | 1131.52 s | **205.731 ms** | **4.86 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `9.99 ms` | **4.8%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `70.82 ms` | **34.4%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `124.93 ms` | **60.7%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `195.74 ms` | **95.2%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **140.4 MB** | 51.4 MB |
| **GPU VRAM Reserved** | 2.0 MB | **220.0 MB** | Utilization: 3.6% |
| **Host RAM (RSS)** | 715.4 MB | **1387.6 MB** | +672.2 MB |
| **Model Checkpoint Size** | — | **34.53 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 5.0727e+02 |
| **Final Loss** | 1.2963e+00 |
| **Best Checkpoint Step** | Step 5500 (Loss: 1.2963e+00) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.3636e+04** | **0.08%** | PASS (<3%) |
| **Ea_1** | 8.3680e+07 | **8.3259e+07** | **0.50%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **1.850%** |
| **V** | `V` | **0.592%** |
| **T** | `T` | **0.776%** |
| **Y_O2** | `Y_O2` | **1.366%** |
| **Y_H2O** | `Y_H2O` | **2.261%** |
| **Y_CH4** | `Y_CH4` | **0.872%** |
| **Y_CO2** | `Y_CO2` | **0.824%** |
| **Y_N2** | `Y_N2` | **0.198%** |
| **rho** | `rho` | **0.662%** |
