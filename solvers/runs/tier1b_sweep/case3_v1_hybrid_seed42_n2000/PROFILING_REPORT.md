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
| **Total Wall-Clock Time** | **211.1 s** (3.52 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **202.41 s** (3.37 min) |
| **Total Steps / Iterations** | 1,000 |
| **Overall Latency per Step** | **202.415 ms/step** |
| **Overall Throughput** | **4.94 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 500 | 5.63 s | **11.26 ms** | **88.81 it/s** |
| **Stage 2 (Physics ODE + Data)** | 1,000 | 202.41 s | **202.41 ms** | **4.94 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `11.26 ms` | **5.6%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `75.70 ms` | **37.4%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `115.45 ms` | **57.0%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `191.15 ms` | **94.4%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **357.3 MB** | 68.3 MB |
| **GPU VRAM Reserved** | 2.0 MB | **378.0 MB** | Utilization: 6.2% |
| **Host RAM (RSS)** | 715.1 MB | **1403.8 MB** | +688.7 MB |
| **Model Checkpoint Size** | — | **34.53 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 6.7501e+02 |
| **Final Loss** | 7.3750e-02 |
| **Best Checkpoint Step** | Step 1000 (Loss: 7.3750e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.5582e+04** | **14.18%** | REVIEW |
| **Ea_1** | 8.3680e+07 | **8.2166e+07** | **1.81%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **2.567%** |
| **V** | `V` | **0.374%** |
| **T** | `T` | **2.202%** |
| **Y_O2** | `Y_O2` | **1.715%** |
| **Y_H2O** | `Y_H2O` | **2.550%** |
| **Y_CH4** | `Y_CH4` | **2.127%** |
| **Y_CO2** | `Y_CO2` | **3.024%** |
| **Y_N2** | `Y_N2` | **0.024%** |
| **rho** | `rho` | **1.071%** |
