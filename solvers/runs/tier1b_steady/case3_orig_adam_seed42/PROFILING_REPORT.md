# Performance & Deployment Profiling Report: fast_pinn_case3_orig_adam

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
| **Total Wall-Clock Time** | **2077.15 s** (34.62 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **2068.43 s** (34.47 min) |
| **Total Steps / Iterations** | 3,000 |
| **Overall Latency per Step** | **689.476 ms/step** |
| **Overall Throughput** | **1.45 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 500 | 5.65 s | **11.3 ms** | **88.5 it/s** |
| **Stage 2 (Physics ODE + Data)** | 3,000 | 2068.43 s | **689.477 ms** | **1.45 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `11.30 ms` | **1.6%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `249.05 ms` | **36.1%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `429.13 ms` | **62.2%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `678.18 ms` | **98.4%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **213.8 MB** | 17.3 MB |
| **GPU VRAM Reserved** | 2.0 MB | **286.0 MB** | Utilization: 4.7% |
| **Host RAM (RSS)** | 714.9 MB | **897.4 MB** | +182.5 MB |
| **Model Checkpoint Size** | — | **0.54 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 5.3265e+02 |
| **Final Loss** | 6.7192e-01 |
| **Best Checkpoint Step** | Step 2900 (Loss: 6.6229e-01) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.5156e+04** | **11.07%** | REVIEW |
| **Ea_1** | 8.3680e+07 | **9.0398e+07** | **8.03%** | REVIEW |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **6.627%** |
| **V** | `V` | **0.562%** |
| **T** | `T` | **1.775%** |
| **Y_O2** | `Y_O2` | **0.484%** |
| **Y_H2O** | `Y_H2O` | **1.167%** |
| **Y_CH4** | `Y_CH4` | **0.336%** |
| **Y_CO2** | `Y_CO2` | **0.618%** |
| **Y_N2** | `Y_N2` | **0.072%** |
| **rho** | `rho` | **4.244%** |
