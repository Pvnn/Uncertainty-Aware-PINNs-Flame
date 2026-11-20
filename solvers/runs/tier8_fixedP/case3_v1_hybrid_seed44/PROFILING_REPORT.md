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
| **Total Wall-Clock Time** | **1223.84 s** (20.4 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **1168.25 s** (19.47 min) |
| **Total Steps / Iterations** | 5,500 |
| **Overall Latency per Step** | **212.41 ms/step** |
| **Overall Throughput** | **4.71 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 5,000 | 53.32 s | **10.664 ms** | **93.77 it/s** |
| **Stage 2 (Physics ODE + Data)** | 5,500 | 1168.25 s | **212.409 ms** | **4.71 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `10.66 ms` | **5.0%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `72.75 ms` | **34.3%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `128.99 ms` | **60.7%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `201.75 ms` | **95.0%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **140.4 MB** | 51.4 MB |
| **GPU VRAM Reserved** | 2.0 MB | **220.0 MB** | Utilization: 3.6% |
| **Host RAM (RSS)** | 714.9 MB | **1427.8 MB** | +712.9 MB |
| **Model Checkpoint Size** | — | **34.53 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 3.4327e+02 |
| **Final Loss** | 8.4426e-03 |
| **Best Checkpoint Step** | Step 5500 (Loss: 8.4426e-03) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.3656e+04** | **0.07%** | PASS (<3%) |
| **Ea_1** | 8.3680e+07 | **8.2977e+07** | **0.84%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **1.091%** |
| **V** | `V` | **0.118%** |
| **T** | `T` | **1.027%** |
| **Y_O2** | `Y_O2` | **0.778%** |
| **Y_H2O** | `Y_H2O` | **1.137%** |
| **Y_CH4** | `Y_CH4` | **0.944%** |
| **Y_CO2** | `Y_CO2` | **1.366%** |
| **Y_N2** | `Y_N2` | **0.018%** |
| **rho** | `rho` | **0.641%** |
