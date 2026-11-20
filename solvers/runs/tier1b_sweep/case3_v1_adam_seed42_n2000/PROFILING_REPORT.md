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
| **Total Wall-Clock Time** | **104.3 s** (1.74 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **95.4 s** (1.59 min) |
| **Total Steps / Iterations** | 500 |
| **Overall Latency per Step** | **190.796 ms/step** |
| **Overall Throughput** | **5.24 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 500 | 6.12 s | **12.24 ms** | **81.7 it/s** |
| **Stage 2 (Physics ODE + Data)** | 500 | 95.4 s | **190.8 ms** | **5.24 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `12.24 ms` | **6.4%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `79.02 ms` | **41.4%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `99.54 ms` | **52.2%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `178.56 ms` | **93.6%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **184.8 MB** | 17.3 MB |
| **GPU VRAM Reserved** | 2.0 MB | **202.0 MB** | Utilization: 3.3% |
| **Host RAM (RSS)** | 715.1 MB | **1410.9 MB** | +695.8 MB |
| **Model Checkpoint Size** | — | **0.54 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 6.7501e+02 |
| **Final Loss** | 4.1467e+00 |
| **Best Checkpoint Step** | Step 500 (Loss: 4.1467e+00) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.4604e+04** | **7.02%** | REVIEW |
| **Ea_1** | 8.3680e+07 | **1.0093e+08** | **20.61%** | REVIEW |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **11.210%** |
| **V** | `V` | **0.769%** |
| **T** | `T` | **4.330%** |
| **Y_O2** | `Y_O2` | **4.781%** |
| **Y_H2O** | `Y_H2O` | **6.157%** |
| **Y_CH4** | `Y_CH4` | **4.603%** |
| **Y_CO2** | `Y_CO2` | **6.561%** |
| **Y_N2** | `Y_N2` | **0.415%** |
| **rho** | `rho` | **9.283%** |
