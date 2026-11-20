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
| **Total Wall-Clock Time** | **1360.69 s** (22.68 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **1299.85 s** (21.66 min) |
| **Total Steps / Iterations** | 5,500 |
| **Overall Latency per Step** | **236.337 ms/step** |
| **Overall Throughput** | **4.23 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 5,000 | 57.68 s | **11.536 ms** | **86.69 it/s** |
| **Stage 2 (Physics ODE + Data)** | 5,500 | 1299.85 s | **236.336 ms** | **4.23 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `11.54 ms` | **4.9%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `80.34 ms` | **34.0%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `144.46 ms` | **61.1%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `224.80 ms` | **95.1%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **569.1 MB** | 51.0 MB |
| **GPU VRAM Reserved** | 2.0 MB | **678.0 MB** | Utilization: 11.0% |
| **Host RAM (RSS)** | 714.5 MB | **1402.7 MB** | +688.2 MB |
| **Model Checkpoint Size** | — | **34.53 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 4.1770e+02 |
| **Final Loss** | 3.7209e-02 |
| **Best Checkpoint Step** | Step 5500 (Loss: 3.7209e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.5556e+04** | **14.00%** | REVIEW |
| **Ea_1** | 8.3680e+07 | **8.2264e+07** | **1.69%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **2.318%** |
| **V** | `V` | **0.341%** |
| **T** | `T` | **2.234%** |
| **Y_O2** | `Y_O2` | **1.756%** |
| **Y_H2O** | `Y_H2O` | **2.561%** |
| **Y_CH4** | `Y_CH4` | **2.130%** |
| **Y_CO2** | `Y_CO2` | **3.099%** |
| **Y_N2** | `Y_N2` | **0.034%** |
| **rho** | `rho` | **1.115%** |
