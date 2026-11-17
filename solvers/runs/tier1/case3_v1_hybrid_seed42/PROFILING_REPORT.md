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
| **Total Wall-Clock Time** | **219.36 s** (3.66 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **209.05 s** (3.48 min) |
| **Total Steps / Iterations** | 1,000 |
| **Overall Latency per Step** | **209.047 ms/step** |
| **Overall Throughput** | **4.78 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 500 | 6.6 s | **13.2 ms** | **75.76 it/s** |
| **Stage 2 (Physics ODE + Data)** | 1,000 | 209.05 s | **209.05 ms** | **4.78 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `13.20 ms` | **6.3%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `78.68 ms` | **37.6%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `117.17 ms` | **56.0%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `195.85 ms` | **93.7%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **244.0 MB** | 68.3 MB |
| **GPU VRAM Reserved** | 2.0 MB | **274.0 MB** | Utilization: 4.5% |
| **Host RAM (RSS)** | 715.5 MB | **1393.2 MB** | +677.7 MB |
| **Model Checkpoint Size** | — | **34.53 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 5.3265e+02 |
| **Final Loss** | 6.6799e-02 |
| **Best Checkpoint Step** | Step 1000 (Loss: 6.6799e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.5516e+04** | **13.70%** | REVIEW |
| **Ea_1** | 8.3680e+07 | **8.1730e+07** | **2.33%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **2.273%** |
| **V** | `V` | **0.417%** |
| **T** | `T` | **1.973%** |
| **Y_O2** | `Y_O2` | **1.714%** |
| **Y_H2O** | `Y_H2O` | **1.933%** |
| **Y_CH4** | `Y_CH4` | **2.085%** |
| **Y_CO2** | `Y_CO2` | **2.689%** |
| **Y_N2** | `Y_N2` | **0.085%** |
| **rho** | `rho` | **0.984%** |
