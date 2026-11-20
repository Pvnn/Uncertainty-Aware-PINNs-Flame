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
| **Total Wall-Clock Time** | **1363.42 s** (22.72 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **1298.31 s** (21.64 min) |
| **Total Steps / Iterations** | 5,500 |
| **Overall Latency per Step** | **236.055 ms/step** |
| **Overall Throughput** | **4.24 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 5,000 | 61.96 s | **12.392 ms** | **80.7 it/s** |
| **Stage 2 (Physics ODE + Data)** | 5,500 | 1298.31 s | **236.056 ms** | **4.24 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `12.39 ms` | **5.2%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `80.04 ms` | **33.9%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `143.62 ms` | **60.8%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `223.66 ms` | **94.8%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **569.1 MB** | 51.0 MB |
| **GPU VRAM Reserved** | 2.0 MB | **678.0 MB** | Utilization: 11.0% |
| **Host RAM (RSS)** | 715.1 MB | **1284.2 MB** | +569.1 MB |
| **Model Checkpoint Size** | — | **34.53 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 3.9842e+02 |
| **Final Loss** | 3.5893e-02 |
| **Best Checkpoint Step** | Step 5500 (Loss: 3.5893e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.5572e+04** | **14.11%** | REVIEW |
| **Ea_1** | 8.3680e+07 | **8.2239e+07** | **1.72%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **2.380%** |
| **V** | `V` | **0.400%** |
| **T** | `T` | **2.248%** |
| **Y_O2** | `Y_O2` | **1.764%** |
| **Y_H2O** | `Y_H2O` | **2.574%** |
| **Y_CH4** | `Y_CH4` | **2.132%** |
| **Y_CO2** | `Y_CO2` | **3.151%** |
| **Y_N2** | `Y_N2` | **0.050%** |
| **rho** | `rho` | **1.142%** |
