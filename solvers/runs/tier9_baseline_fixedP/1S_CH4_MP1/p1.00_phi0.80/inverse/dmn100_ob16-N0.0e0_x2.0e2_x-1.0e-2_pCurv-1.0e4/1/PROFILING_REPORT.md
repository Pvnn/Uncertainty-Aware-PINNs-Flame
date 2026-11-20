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
| **Total Wall-Clock Time** | **27981.8 s** (466.36 min) |
| **Compilation / Graph Setup** | 1.27 s |
| **Pure Training Time** | **27923.48 s** (465.39 min) |
| **Total Steps / Iterations** | 55,000 |
| **Overall Latency per Step** | **507.7 ms/step** |
| **Overall Throughput** | **1.97 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 5,000 | 50.71 s | **10.142 ms** | **98.6 it/s** |
| **Stage 2 (Physics ODE + Data)** | 50,000 | 27923.48 s | **558.47 ms** | **1.79 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `10.14 ms` | **1.8%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `203.23 ms` | **36.4%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `345.10 ms` | **61.8%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `548.33 ms` | **98.2%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 1.0 MB | **214.6 MB** | 18.1 MB |
| **GPU VRAM Reserved** | 2.0 MB | **286.0 MB** | Utilization: 4.7% |
| **Host RAM (RSS)** | 726.6 MB | **384.4 MB** | +-342.1 MB |
| **Model Checkpoint Size** | — | **0.54 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 1.0304e+02 |
| **Final Loss** | 1.3017e-02 |
| **Best Checkpoint Step** | Step 47000 (Loss: 8.4952e-03) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.3634e+04** | **0.09%** | PASS (<3%) |
| **Ea_1** | 8.3680e+07 | **8.3113e+07** | **0.68%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **0.916%** |
| **V** | `V` | **0.103%** |
| **T** | `T` | **0.904%** |
| **Y_O2** | `Y_O2` | **0.702%** |
| **Y_H2O** | `Y_H2O` | **0.967%** |
| **Y_CH4** | `Y_CH4` | **0.866%** |
| **Y_CO2** | `Y_CO2` | **1.243%** |
| **Y_N2** | `Y_N2` | **0.016%** |
| **rho** | `rho` | **0.551%** |
