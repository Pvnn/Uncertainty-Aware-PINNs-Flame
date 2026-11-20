# Performance & Deployment Profiling Report: fast_pinn_case3_v1_adam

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
| **Total Wall-Clock Time** | **8617.05 s** (143.62 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **8562.45 s** (142.71 min) |
| **Total Steps / Iterations** | 50,000 |
| **Overall Latency per Step** | **171.249 ms/step** |
| **Overall Throughput** | **5.84 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 5,000 | 51.24 s | **10.248 ms** | **97.58 it/s** |
| **Stage 2 (Physics ODE + Data)** | 50,000 | 8562.45 s | **171.249 ms** | **5.84 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `10.25 ms` | **6.0%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `71.62 ms` | **41.8%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `89.38 ms` | **52.2%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `161.00 ms` | **94.0%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **72.2 MB** | 17.3 MB |
| **GPU VRAM Reserved** | 2.0 MB | **112.0 MB** | Utilization: 1.8% |
| **Host RAM (RSS)** | 715.1 MB | **260.6 MB** | +-454.5 MB |
| **Model Checkpoint Size** | — | **0.54 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 4.8335e+02 |
| **Final Loss** | 1.1863e-02 |
| **Best Checkpoint Step** | Step 46600 (Loss: 9.3130e-03) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.3628e+04** | **0.13%** | PASS (<3%) |
| **Ea_1** | 8.3680e+07 | **8.3163e+07** | **0.62%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **0.896%** |
| **V** | `V` | **0.107%** |
| **T** | `T` | **0.937%** |
| **Y_O2** | `Y_O2` | **0.700%** |
| **Y_H2O** | `Y_H2O` | **1.039%** |
| **Y_CH4** | `Y_CH4` | **0.847%** |
| **Y_CO2** | `Y_CO2` | **1.150%** |
| **Y_N2** | `Y_N2` | **0.017%** |
| **rho** | `rho` | **0.547%** |
