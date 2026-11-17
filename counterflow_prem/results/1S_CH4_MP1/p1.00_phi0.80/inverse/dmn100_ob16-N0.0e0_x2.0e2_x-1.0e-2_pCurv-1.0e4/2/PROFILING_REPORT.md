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
| **Total Wall-Clock Time** | **26641.66 s** (444.03 min) |
| **Compilation / Graph Setup** | 2.58 s |
| **Pure Training Time** | **26554.66 s** (442.58 min) |
| **Total Steps / Iterations** | 55,000 |
| **Overall Latency per Step** | **482.812 ms/step** |
| **Overall Throughput** | **2.07 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 (Data Warmup)** | 5,000 | 78.52 s | **15.704 ms** | **63.68 it/s** |
| **Stage 2 (Physics ODE + Data)** | 50,000 | 26554.66 s | **531.093 ms** | **1.88 it/s** |

### Computational Bottleneck Breakdown (Physics Residual vs Network)
| Component | Time (ms/step) | Latency Share (%) | Operational Description |
| :--- | :--- | :--- | :--- |
| **Network Forward/Backward Pass** | `15.70 ms` | **3.0%** | Baseline MLP evaluation and parameter backpropagation |
| **Physics Residual Forward Evaluation** | `201.55 ms` | **38.0%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |
| **Physics Graph Backpropagation** | `313.84 ms` | **59.1%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |
| **Total Physics Overhead** | `515.39 ms` | **97.0%** | Total compute burden introduced by physical governing laws |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 1.0 MB | **214.6 MB** | 18.1 MB |
| **GPU VRAM Reserved** | 2.0 MB | **286.0 MB** | Utilization: 4.7% |
| **Host RAM (RSS)** | 726.3 MB | **399.8 MB** | +-326.4 MB |
| **Model Checkpoint Size** | — | **0.54 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 1.1637e+02 |
| **Final Loss** | 5.4417e-02 |
| **Best Checkpoint Step** | Step 37900 (Loss: 3.5626e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.5532e+04** | **13.82%** | REVIEW |
| **Ea_1** | 8.3680e+07 | **8.2494e+07** | **1.42%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **2.000%** |
| **V** | `V` | **0.178%** |
| **T** | `T` | **2.058%** |
| **Y_O2** | `Y_O2` | **1.616%** |
| **Y_H2O** | `Y_H2O` | **2.345%** |
| **Y_CH4** | `Y_CH4` | **1.998%** |
| **Y_CO2** | `Y_CO2` | **2.869%** |
| **Y_N2** | `Y_N2` | **0.020%** |
| **rho** | `rho` | **0.917%** |
