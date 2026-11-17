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
| **Total Wall-Clock Time** | **1335.38 s** (22.26 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **1273.81 s** (21.23 min) |
| **Total Steps / Iterations** | 5,500 |
| **Overall Latency per Step** | **231.603 ms/step** |
| **Overall Throughput** | **4.32 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 5,000 | 58.13 s | **11.626 ms** | **86.01 it/s** |
| **Stage 2 (Physics ODE + Data)** | 5,500 | 1273.81 s | **231.602 ms** | **4.32 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `11.63 ms` | **5.0%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `77.85 ms` | **33.6%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `142.13 ms` | **61.4%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `219.98 ms` | **95.0%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **569.1 MB** | 51.0 MB |
| **GPU VRAM Reserved** | 2.0 MB | **678.0 MB** | Utilization: 11.0% |
| **Host RAM (RSS)** | 715.1 MB | **1285.0 MB** | +569.9 MB |
| **Model Checkpoint Size** | — | **34.53 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 2.6026e+02 |
| **Final Loss** | 3.4229e-02 |
| **Best Checkpoint Step** | Step 5500 (Loss: 3.4229e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.5563e+04** | **14.05%** | REVIEW |
| **Ea_1** | 8.3680e+07 | **8.2254e+07** | **1.70%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **2.358%** |
| **V** | `V` | **0.349%** |
| **T** | `T` | **2.235%** |
| **Y_O2** | `Y_O2` | **1.753%** |
| **Y_H2O** | `Y_H2O` | **2.571%** |
| **Y_CH4** | `Y_CH4` | **2.127%** |
| **Y_CO2** | `Y_CO2` | **3.110%** |
| **Y_N2** | `Y_N2` | **0.038%** |
| **rho** | `rho` | **1.120%** |
