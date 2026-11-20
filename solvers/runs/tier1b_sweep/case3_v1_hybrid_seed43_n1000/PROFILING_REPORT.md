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
| **Total Wall-Clock Time** | **214.58 s** (3.58 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **205.43 s** (3.42 min) |
| **Total Steps / Iterations** | 1,000 |
| **Overall Latency per Step** | **205.434 ms/step** |
| **Overall Throughput** | **4.87 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 500 | 6.19 s | **12.38 ms** | **80.78 it/s** |
| **Stage 2 (Physics ODE + Data)** | 1,000 | 205.43 s | **205.43 ms** | **4.87 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `12.38 ms` | **6.0%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `77.58 ms` | **37.8%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `115.47 ms` | **56.2%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `193.05 ms` | **94.0%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **277.6 MB** | 68.3 MB |
| **GPU VRAM Reserved** | 2.0 MB | **366.0 MB** | Utilization: 6.0% |
| **Host RAM (RSS)** | 715.3 MB | **1399.1 MB** | +683.8 MB |
| **Model Checkpoint Size** | — | **34.53 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 5.3316e+02 |
| **Final Loss** | 8.2174e-02 |
| **Best Checkpoint Step** | Step 1000 (Loss: 8.2174e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.5547e+04** | **13.93%** | REVIEW |
| **Ea_1** | 8.3680e+07 | **8.2504e+07** | **1.40%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **2.311%** |
| **V** | `V` | **0.397%** |
| **T** | `T` | **2.127%** |
| **Y_O2** | `Y_O2` | **1.654%** |
| **Y_H2O** | `Y_H2O` | **2.407%** |
| **Y_CH4** | `Y_CH4` | **2.022%** |
| **Y_CO2** | `Y_CO2` | **2.774%** |
| **Y_N2** | `Y_N2` | **0.033%** |
| **rho** | `rho` | **0.872%** |
