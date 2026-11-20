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
| **Total Wall-Clock Time** | **1123.33 s** (18.72 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **1069.06 s** (17.82 min) |
| **Total Steps / Iterations** | 5,500 |
| **Overall Latency per Step** | **194.374 ms/step** |
| **Overall Throughput** | **5.14 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 5,000 | 51.83 s | **10.366 ms** | **96.47 it/s** |
| **Stage 2 (Physics ODE + Data)** | 5,500 | 1069.06 s | **194.375 ms** | **5.14 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `10.37 ms` | **5.3%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `67.23 ms` | **34.6%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `116.78 ms` | **60.1%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `184.01 ms` | **94.7%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **140.4 MB** | 51.4 MB |
| **GPU VRAM Reserved** | 2.0 MB | **220.0 MB** | Utilization: 3.6% |
| **Host RAM (RSS)** | 714.9 MB | **1270.7 MB** | +555.8 MB |
| **Model Checkpoint Size** | — | **34.53 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 7.4922e+02 |
| **Final Loss** | 1.1472e+00 |
| **Best Checkpoint Step** | Step 5500 (Loss: 1.1472e+00) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.3761e+04** | **0.84%** | PASS (<3%) |
| **Ea_1** | 8.3680e+07 | **8.2336e+07** | **1.61%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **1.575%** |
| **V** | `V` | **1.912%** |
| **T** | `T` | **1.687%** |
| **Y_O2** | `Y_O2` | **0.995%** |
| **Y_H2O** | `Y_H2O` | **1.831%** |
| **Y_CH4** | `Y_CH4` | **1.528%** |
| **Y_CO2** | `Y_CO2` | **2.024%** |
| **Y_N2** | `Y_N2` | **0.201%** |
| **rho** | `rho` | **0.828%** |
