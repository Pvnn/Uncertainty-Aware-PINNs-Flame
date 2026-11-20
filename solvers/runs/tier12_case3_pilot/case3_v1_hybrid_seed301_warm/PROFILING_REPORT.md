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
| **Total Wall-Clock Time** | **239.94 s** (4.0 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **239.0 s** (3.98 min) |
| **Total Steps / Iterations** | 1,200 |
| **Overall Latency per Step** | **199.17 ms/step** |
| **Overall Throughput** | **5.02 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 1,200 | 239.0 s | **199.167 ms** | **5.02 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.2 MB | **140.4 MB** | 51.0 MB |
| **GPU VRAM Reserved** | 2.0 MB | **220.0 MB** | Utilization: 3.6% |
| **Host RAM (RSS)** | 715.1 MB | **1501.7 MB** | +786.5 MB |
| **Model Checkpoint Size** | — | **34.53 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 1.3823e+00 |
| **Final Loss** | 1.2799e+00 |
| **Best Checkpoint Step** | Step 1200 (Loss: 1.2799e+00) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Lambda** | -1.3646e+04 | **-1.3624e+04** | **0.16%** | PASS (<3%) |
| **Ea_1** | 8.3680e+07 | **8.3313e+07** | **0.44%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **u** | `u` | **1.816%** |
| **V** | `V` | **0.610%** |
| **T** | `T` | **0.800%** |
| **Y_O2** | `Y_O2` | **1.320%** |
| **Y_H2O** | `Y_H2O` | **2.278%** |
| **Y_CH4** | `Y_CH4` | **0.856%** |
| **Y_CO2** | `Y_CO2` | **0.859%** |
| **Y_N2** | `Y_N2` | **0.191%** |
| **rho** | `rho` | **0.717%** |
