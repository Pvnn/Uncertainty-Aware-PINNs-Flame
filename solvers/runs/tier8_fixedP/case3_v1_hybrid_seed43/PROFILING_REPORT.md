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
| **Total Wall-Clock Time** | **1162.24 s** (19.37 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **1107.68 s** (18.46 min) |
| **Total Steps / Iterations** | 5,500 |
| **Overall Latency per Step** | **201.397 ms/step** |
| **Overall Throughput** | **4.97 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 5,000 | 51.96 s | **10.392 ms** | **96.23 it/s** |
| **Stage 2 (Physics ODE + Data)** | 5,500 | 1107.68 s | **201.396 ms** | **4.97 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `10.39 ms` | **5.2%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `68.55 ms` | **34.0%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `122.45 ms` | **60.8%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `191.00 ms` | **94.8%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **140.4 MB** | 51.4 MB |
| **GPU VRAM Reserved** | 2.0 MB | **220.0 MB** | Utilization: 3.6% |
| **Host RAM (RSS)** | 715.5 MB | **1297.4 MB** | +581.8 MB |
| **Model Checkpoint Size** | — | **34.53 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 2.1961e+02 |
| **Final Loss** | 7.0422e-03 |
| **Best Checkpoint Step** | Step 5500 (Loss: 7.0422e-03) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.3656e+04** | **0.07%** | PASS (<3%) |
| **Ea_1** | 8.3680e+07 | **8.2991e+07** | **0.82%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **1.088%** |
| **V** | `V` | **0.119%** |
| **T** | `T` | **1.026%** |
| **Y_O2** | `Y_O2` | **0.774%** |
| **Y_H2O** | `Y_H2O` | **1.139%** |
| **Y_CH4** | `Y_CH4` | **0.937%** |
| **Y_CO2** | `Y_CO2` | **1.354%** |
| **Y_N2** | `Y_N2` | **0.017%** |
| **rho** | `rho` | **0.638%** |
