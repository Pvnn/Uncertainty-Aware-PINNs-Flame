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
| **Total Wall-Clock Time** | **1278.61 s** (21.31 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **1214.0 s** (20.23 min) |
| **Total Steps / Iterations** | 5,500 |
| **Overall Latency per Step** | **220.728 ms/step** |
| **Overall Throughput** | **4.53 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 5,000 | 61.57 s | **12.314 ms** | **81.21 it/s** |
| **Stage 2 (Physics ODE + Data)** | 5,500 | 1214.0 s | **220.727 ms** | **4.53 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `12.31 ms` | **5.6%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `75.20 ms` | **34.1%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `133.22 ms` | **60.4%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `208.41 ms` | **94.4%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **140.4 MB** | 51.4 MB |
| **GPU VRAM Reserved** | 2.0 MB | **220.0 MB** | Utilization: 3.6% |
| **Host RAM (RSS)** | 715.0 MB | **1410.0 MB** | +695.0 MB |
| **Model Checkpoint Size** | — | **34.53 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 5.0413e+02 |
| **Final Loss** | 2.1766e-02 |
| **Best Checkpoint Step** | Step 5500 (Loss: 2.1766e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.3648e+04** | **0.02%** | PASS (<3%) |
| **Ea_1** | 8.3680e+07 | **8.3492e+07** | **0.22%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **0.872%** |
| **V** | `V` | **0.143%** |
| **T** | `T` | **0.512%** |
| **Y_O2** | `Y_O2` | **0.386%** |
| **Y_H2O** | `Y_H2O` | **0.696%** |
| **Y_CH4** | `Y_CH4` | **0.478%** |
| **Y_CO2** | `Y_CO2` | **0.646%** |
| **Y_N2** | `Y_N2` | **0.018%** |
| **rho** | `rho` | **0.801%** |
