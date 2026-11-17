# Performance & Deployment Profiling Report: fast_pinn_case1_orig_adam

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
| **Total Wall-Clock Time** | **28.06 s** (0.47 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **27.49 s** (0.46 min) |
| **Total Steps / Iterations** | 2,000 |
| **Overall Latency per Step** | **13.747 ms/step** |
| **Overall Throughput** | **72.74 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 2,000 | 27.49 s | **13.745 ms** | **72.75 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **32.1 MB** | 16.5 MB |
| **GPU VRAM Reserved** | 2.0 MB | **62.0 MB** | Utilization: 1.0% |
| **Host RAM (RSS)** | 653.8 MB | **1204.1 MB** | +550.4 MB |
| **Model Checkpoint Size** | — | **0.21 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 1.9484e-02 |
| **Final Loss** | 1.5050e-02 |
| **Best Checkpoint Step** | Step 2000 (Loss: 1.5050e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.3917e-01** | **1.27%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.4575e-02** | **5.48%** | REVIEW |
| **Ea** | 1.2142e+05 | **1.2088e+05** | **0.44%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **0.453%** |
| **YF** | `YF` | **0.834%** |
| **u** | `u` | **1.317%** |
| **rho** | `rho` | **1.465%** |
| **omega** | `omega` | **3.873%** |
| **p** | `p` | **2.644%** |
