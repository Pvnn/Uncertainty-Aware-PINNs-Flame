# Performance & Deployment Profiling Report: Counterflow_Inverse_1S_CH4_MP1_p1.00_phi0.80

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
| **Total Wall-Clock Time** | **3678.35 s** (61.31 min) |
| **Compilation / Graph Setup** | 1.52 s |
| **Pure Training Time** | **3625.96 s** (60.43 min) |
| **Total Steps / Iterations** | 10,000 |
| **Overall Latency per Step** | **362.596 ms/step** |
| **Overall Throughput** | **2.76 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 5,000 | 45.67 s | **9.134 ms** | **109.48 it/s** |
| **Stage 2 (Physics ODE + Data)** | 5,000 | 3625.96 s | **725.192 ms** | **1.38 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `9.13 ms` | **1.3%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `258.97 ms` | **35.7%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `457.09 ms` | **63.0%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `716.06 ms` | **98.7%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 1.0 MB | **214.6 MB** | 18.1 MB |
| **GPU VRAM Reserved** | 2.0 MB | **286.0 MB** | Utilization: 4.7% |
| **Host RAM (RSS)** | 727.4 MB | **620.3 MB** | +-107.1 MB |
| **Model Checkpoint Size** | — | **0.54 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 5.4771e+02 |
| **Final Loss** | 6.4511e-01 |
| **Best Checkpoint Step** | Step 3500 (Loss: 3.4719e-01) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.5245e+04** | **11.72%** | REVIEW |
| **Ea_1** | 8.3680e+07 | **8.8642e+07** | **5.93%** | REVIEW |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **5.243%** |
| **V** | `V` | **0.441%** |
| **T** | `T` | **1.438%** |
| **Y_O2** | `Y_O2` | **0.442%** |
| **Y_H2O** | `Y_H2O` | **0.925%** |
| **Y_CH4** | `Y_CH4` | **0.246%** |
| **Y_CO2** | `Y_CO2` | **0.617%** |
| **Y_N2** | `Y_N2` | **0.075%** |
| **rho** | `rho` | **3.345%** |
