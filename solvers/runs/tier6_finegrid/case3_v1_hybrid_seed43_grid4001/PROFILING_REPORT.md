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
| **Total Wall-Clock Time** | **1057.38 s** (17.62 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **1005.85 s** (16.76 min) |
| **Total Steps / Iterations** | 5,500 |
| **Overall Latency per Step** | **182.882 ms/step** |
| **Overall Throughput** | **5.47 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 5,000 | 49.45 s | **9.89 ms** | **101.11 it/s** |
| **Stage 2 (Physics ODE + Data)** | 5,500 | 1005.85 s | **182.882 ms** | **5.47 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `9.89 ms` | **5.4%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `59.68 ms` | **32.6%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `113.32 ms` | **62.0%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `172.99 ms` | **94.6%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **140.4 MB** | 51.4 MB |
| **GPU VRAM Reserved** | 2.0 MB | **220.0 MB** | Utilization: 3.6% |
| **Host RAM (RSS)** | 721.9 MB | **1312.2 MB** | +590.3 MB |
| **Model Checkpoint Size** | — | **34.53 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 4.4918e+02 |
| **Final Loss** | 1.9766e-02 |
| **Best Checkpoint Step** | Step 5500 (Loss: 1.9766e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3575e+04 | **-1.5472e+04** | **13.97%** | REVIEW |
| **Ea_1** | 8.3680e+07 | **8.2782e+07** | **1.07%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **1.685%** |
| **V** | `V` | **0.254%** |
| **T** | `T` | **1.568%** |
| **Y_O2** | `Y_O2` | **1.268%** |
| **Y_H2O** | `Y_H2O` | **1.855%** |
| **Y_CH4** | `Y_CH4` | **1.534%** |
| **Y_CO2** | `Y_CO2` | **2.293%** |
| **Y_N2** | `Y_N2` | **0.025%** |
| **rho** | `rho` | **0.510%** |
