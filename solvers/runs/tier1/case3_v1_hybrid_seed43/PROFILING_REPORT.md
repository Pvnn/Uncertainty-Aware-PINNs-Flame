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
| **Total Wall-Clock Time** | **217.55 s** (3.63 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **208.86 s** (3.48 min) |
| **Total Steps / Iterations** | 1,000 |
| **Overall Latency per Step** | **208.865 ms/step** |
| **Overall Throughput** | **4.79 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 500 | 5.76 s | **11.52 ms** | **86.81 it/s** |
| **Stage 2 (Physics ODE + Data)** | 1,000 | 208.86 s | **208.86 ms** | **4.79 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `11.52 ms` | **5.5%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `77.35 ms` | **37.0%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `119.99 ms` | **57.4%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `197.34 ms` | **94.5%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **244.0 MB** | 68.3 MB |
| **GPU VRAM Reserved** | 2.0 MB | **274.0 MB** | Utilization: 4.5% |
| **Host RAM (RSS)** | 714.7 MB | **1379.4 MB** | +664.7 MB |
| **Model Checkpoint Size** | — | **34.53 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 4.5525e+02 |
| **Final Loss** | 8.2608e-02 |
| **Best Checkpoint Step** | Step 1000 (Loss: 8.2608e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.5387e+04** | **12.76%** | REVIEW |
| **Ea_1** | 8.3680e+07 | **1.0822e+08** | **29.32%** | REVIEW |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **1.256%** |
| **V** | `V` | **0.545%** |
| **T** | `T` | **2.044%** |
| **Y_O2** | `Y_O2` | **2.180%** |
| **Y_H2O** | `Y_H2O` | **2.490%** |
| **Y_CH4** | `Y_CH4` | **4.772%** |
| **Y_CO2** | `Y_CO2` | **2.380%** |
| **Y_N2** | `Y_N2` | **0.414%** |
| **rho** | `rho` | **2.057%** |
