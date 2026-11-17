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
| **Total Wall-Clock Time** | **10532.41 s** (175.54 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **10468.12 s** (174.47 min) |
| **Total Steps / Iterations** | 50,500 |
| **Overall Latency per Step** | **207.289 ms/step** |
| **Overall Throughput** | **4.82 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 5,000 | 60.81 s | **12.162 ms** | **82.22 it/s** |
| **Stage 2 (Physics ODE + Data)** | 50,500 | 10468.12 s | **207.29 ms** | **4.82 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `12.16 ms` | **5.9%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `66.66 ms` | **32.2%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `128.46 ms` | **62.0%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `195.13 ms` | **94.1%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **2024.7 MB** | 290.8 MB |
| **GPU VRAM Reserved** | 2.0 MB | **2232.0 MB** | Utilization: 36.3% |
| **Host RAM (RSS)** | 714.4 MB | **375.5 MB** | +-338.9 MB |
| **Model Checkpoint Size** | — | **34.53 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 3.9842e+02 |
| **Final Loss** | 8.9104e-03 |
| **Best Checkpoint Step** | Step 50500 (Loss: 8.9104e-03) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.5514e+04** | **13.69%** | REVIEW |
| **Ea_1** | 8.3680e+07 | **8.3731e+07** | **0.06%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **1.558%** |
| **V** | `V` | **0.395%** |
| **T** | `T` | **1.436%** |
| **Y_O2** | `Y_O2` | **1.150%** |
| **Y_H2O** | `Y_H2O` | **1.805%** |
| **Y_CH4** | `Y_CH4` | **1.412%** |
| **Y_CO2** | `Y_CO2` | **2.035%** |
| **Y_N2** | `Y_N2` | **0.059%** |
| **rho** | `rho` | **1.246%** |
