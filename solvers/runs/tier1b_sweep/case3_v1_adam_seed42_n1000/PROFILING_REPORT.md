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
| **Total Wall-Clock Time** | **101.96 s** (1.7 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **93.39 s** (1.56 min) |
| **Total Steps / Iterations** | 500 |
| **Overall Latency per Step** | **186.77 ms/step** |
| **Overall Throughput** | **5.35 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 500 | 5.71 s | **11.42 ms** | **87.57 it/s** |
| **Stage 2 (Physics ODE + Data)** | 500 | 93.39 s | **186.78 ms** | **5.35 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `11.42 ms` | **6.1%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `77.72 ms` | **41.6%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `97.64 ms` | **52.3%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `175.36 ms` | **93.9%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **105.1 MB** | 17.3 MB |
| **GPU VRAM Reserved** | 2.0 MB | **182.0 MB** | Utilization: 3.0% |
| **Host RAM (RSS)** | 715.0 MB | **1396.5 MB** | +681.5 MB |
| **Model Checkpoint Size** | — | **0.54 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 6.4694e+02 |
| **Final Loss** | 4.0236e+00 |
| **Best Checkpoint Step** | Step 500 (Loss: 4.0236e+00) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.4556e+04** | **6.67%** | REVIEW |
| **Ea_1** | 8.3680e+07 | **1.0101e+08** | **20.71%** | REVIEW |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **11.059%** |
| **V** | `V` | **0.709%** |
| **T** | `T` | **4.482%** |
| **Y_O2** | `Y_O2` | **4.991%** |
| **Y_H2O** | `Y_H2O` | **6.471%** |
| **Y_CH4** | `Y_CH4` | **4.819%** |
| **Y_CO2** | `Y_CO2` | **7.095%** |
| **Y_N2** | `Y_N2` | **0.410%** |
| **rho** | `rho` | **9.350%** |
