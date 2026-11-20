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
| **Total Wall-Clock Time** | **242.51 s** (4.04 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **241.34 s** (4.02 min) |
| **Total Steps / Iterations** | 1,200 |
| **Overall Latency per Step** | **201.116 ms/step** |
| **Overall Throughput** | **4.97 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 1,200 | 241.34 s | **201.117 ms** | **4.97 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **140.4 MB** | 51.0 MB |
| **GPU VRAM Reserved** | 2.0 MB | **220.0 MB** | Utilization: 3.6% |
| **Host RAM (RSS)** | 715.3 MB | **1471.1 MB** | +755.8 MB |
| **Model Checkpoint Size** | — | **34.53 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 3.0572e+00 |
| **Final Loss** | 1.7601e+00 |
| **Best Checkpoint Step** | Step 1200 (Loss: 1.7601e+00) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.3621e+04** | **0.18%** | PASS (<3%) |
| **Ea_1** | 8.3680e+07 | **8.3697e+07** | **0.02%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **1.542%** |
| **V** | `V` | **1.490%** |
| **T** | `T` | **1.887%** |
| **Y_O2** | `Y_O2` | **0.798%** |
| **Y_H2O** | `Y_H2O` | **1.628%** |
| **Y_CH4** | `Y_CH4` | **1.362%** |
| **Y_CO2** | `Y_CO2` | **1.669%** |
| **Y_N2** | `Y_N2` | **0.123%** |
| **rho** | `rho` | **0.519%** |
