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
| **Total Wall-Clock Time** | **1160.22 s** (19.34 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **1106.87 s** (18.45 min) |
| **Total Steps / Iterations** | 5,500 |
| **Overall Latency per Step** | **201.249 ms/step** |
| **Overall Throughput** | **4.97 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 5,000 | 50.49 s | **10.098 ms** | **99.03 it/s** |
| **Stage 2 (Physics ODE + Data)** | 5,500 | 1106.87 s | **201.249 ms** | **4.97 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `10.10 ms` | **5.0%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `68.73 ms` | **34.2%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `122.42 ms` | **60.8%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `191.15 ms` | **95.0%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **140.4 MB** | 51.4 MB |
| **GPU VRAM Reserved** | 2.0 MB | **220.0 MB** | Utilization: 3.6% |
| **Host RAM (RSS)** | 714.7 MB | **1303.4 MB** | +588.7 MB |
| **Model Checkpoint Size** | — | **34.53 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 4.7126e+02 |
| **Final Loss** | 1.3976e+00 |
| **Best Checkpoint Step** | Step 5500 (Loss: 1.3976e+00) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.3642e+04** | **0.03%** | PASS (<3%) |
| **Ea_1** | 8.3680e+07 | **8.4371e+07** | **0.83%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **1.882%** |
| **V** | `V` | **1.220%** |
| **T** | `T` | **1.629%** |
| **Y_O2** | `Y_O2` | **1.624%** |
| **Y_H2O** | `Y_H2O` | **2.490%** |
| **Y_CH4** | `Y_CH4` | **0.761%** |
| **Y_CO2** | `Y_CO2` | **1.808%** |
| **Y_N2** | `Y_N2` | **0.304%** |
| **rho** | `rho` | **0.772%** |
