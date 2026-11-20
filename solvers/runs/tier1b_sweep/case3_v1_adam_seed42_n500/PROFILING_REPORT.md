# Performance & Deployment Profiling Report: fast_pinn_case3_v1_adam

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
| **Total Wall-Clock Time** | **103.1 s** (1.72 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **93.82 s** (1.56 min) |
| **Total Steps / Iterations** | 500 |
| **Overall Latency per Step** | **187.631 ms/step** |
| **Overall Throughput** | **5.33 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 500 | 6.37 s | **12.74 ms** | **78.49 it/s** |
| **Stage 2 (Physics ODE + Data)** | 500 | 93.82 s | **187.64 ms** | **5.33 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `12.74 ms` | **6.8%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `78.37 ms` | **41.8%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `96.53 ms` | **51.4%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `174.90 ms` | **93.2%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **72.2 MB** | 17.3 MB |
| **GPU VRAM Reserved** | 2.0 MB | **132.0 MB** | Utilization: 2.1% |
| **Host RAM (RSS)** | 715.4 MB | **1386.1 MB** | +670.7 MB |
| **Model Checkpoint Size** | — | **0.54 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 5.5627e+02 |
| **Final Loss** | 3.4297e+00 |
| **Best Checkpoint Step** | Step 500 (Loss: 3.4297e+00) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.4719e+04** | **7.87%** | REVIEW |
| **Ea_1** | 8.3680e+07 | **1.0074e+08** | **20.39%** | REVIEW |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **11.100%** |
| **V** | `V` | **0.864%** |
| **T** | `T` | **3.917%** |
| **Y_O2** | `Y_O2` | **4.162%** |
| **Y_H2O** | `Y_H2O` | **5.805%** |
| **Y_CH4** | `Y_CH4` | **4.144%** |
| **Y_CO2** | `Y_CO2` | **6.532%** |
| **Y_N2** | `Y_N2` | **0.325%** |
| **rho** | `rho` | **8.539%** |
