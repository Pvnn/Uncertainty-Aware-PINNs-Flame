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
| **Total Wall-Clock Time** | **1183.38 s** (19.72 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **1126.8 s** (18.78 min) |
| **Total Steps / Iterations** | 5,500 |
| **Overall Latency per Step** | **204.873 ms/step** |
| **Overall Throughput** | **4.88 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 5,000 | 53.57 s | **10.714 ms** | **93.34 it/s** |
| **Stage 2 (Physics ODE + Data)** | 5,500 | 1126.8 s | **204.873 ms** | **4.88 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `10.71 ms` | **5.2%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `69.75 ms` | **34.0%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `124.40 ms` | **60.7%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `194.16 ms` | **94.8%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **140.4 MB** | 51.4 MB |
| **GPU VRAM Reserved** | 2.0 MB | **220.0 MB** | Utilization: 3.6% |
| **Host RAM (RSS)** | 721.3 MB | **1431.2 MB** | +709.9 MB |
| **Model Checkpoint Size** | — | **34.53 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 5.8587e+02 |
| **Final Loss** | 1.9915e-02 |
| **Best Checkpoint Step** | Step 5500 (Loss: 1.9915e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3575e+04 | **-1.5478e+04** | **14.01%** | REVIEW |
| **Ea_1** | 8.3680e+07 | **8.2735e+07** | **1.13%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **1.675%** |
| **V** | `V` | **0.299%** |
| **T** | `T` | **1.570%** |
| **Y_O2** | `Y_O2` | **1.275%** |
| **Y_H2O** | `Y_H2O` | **1.862%** |
| **Y_CH4** | `Y_CH4` | **1.546%** |
| **Y_CO2** | `Y_CO2` | **2.309%** |
| **Y_N2** | `Y_N2` | **0.032%** |
| **rho** | `rho` | **0.516%** |
