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
| **Total Wall-Clock Time** | **7887.9 s** (131.47 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **7828.04 s** (130.47 min) |
| **Total Steps / Iterations** | 50,000 |
| **Overall Latency per Step** | **156.561 ms/step** |
| **Overall Throughput** | **6.39 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 5,000 | 56.76 s | **11.352 ms** | **88.09 it/s** |
| **Stage 2 (Physics ODE + Data)** | 50,000 | 7828.04 s | **156.561 ms** | **6.39 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `11.35 ms` | **7.2%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `64.33 ms` | **41.1%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `80.88 ms` | **51.7%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `145.21 ms` | **92.8%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **72.2 MB** | 17.3 MB |
| **GPU VRAM Reserved** | 2.0 MB | **112.0 MB** | Utilization: 1.8% |
| **Host RAM (RSS)** | 714.9 MB | **569.7 MB** | +-145.2 MB |
| **Model Checkpoint Size** | — | **0.54 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 5.4496e+02 |
| **Final Loss** | 4.9885e-02 |
| **Best Checkpoint Step** | Step 47800 (Loss: 3.2326e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.5524e+04** | **13.76%** | REVIEW |
| **Ea_1** | 8.3680e+07 | **8.2452e+07** | **1.47%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **2.171%** |
| **V** | `V` | **0.326%** |
| **T** | `T` | **2.148%** |
| **Y_O2** | `Y_O2` | **1.662%** |
| **Y_H2O** | `Y_H2O` | **2.448%** |
| **Y_CH4** | `Y_CH4` | **2.032%** |
| **Y_CO2** | `Y_CO2` | **2.908%** |
| **Y_N2** | `Y_N2` | **0.040%** |
| **rho** | `rho` | **0.949%** |
