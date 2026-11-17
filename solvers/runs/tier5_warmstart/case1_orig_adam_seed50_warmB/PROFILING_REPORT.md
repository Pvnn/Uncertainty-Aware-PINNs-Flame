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
| **Total Wall-Clock Time** | **27.99 s** (0.47 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **27.38 s** (0.46 min) |
| **Total Steps / Iterations** | 2,000 |
| **Overall Latency per Step** | **13.689 ms/step** |
| **Overall Throughput** | **73.05 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 2,000 | 27.38 s | **13.69 ms** | **73.05 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **32.1 MB** | 16.5 MB |
| **GPU VRAM Reserved** | 2.0 MB | **62.0 MB** | Utilization: 1.0% |
| **Host RAM (RSS)** | 653.8 MB | **1204.6 MB** | +550.8 MB |
| **Model Checkpoint Size** | — | **0.21 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 6.0518e-02 |
| **Final Loss** | 2.1959e-02 |
| **Best Checkpoint Step** | Step 2000 (Loss: 2.1959e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.4969e-01** | **1.79%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.9515e-02** | **13.52%** | REVIEW |
| **Ea** | 1.2142e+05 | **1.2326e+05** | **1.52%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **1.285%** |
| **YF** | `YF` | **2.363%** |
| **u** | `u` | **2.034%** |
| **rho** | `rho` | **1.988%** |
| **omega** | `omega` | **12.897%** |
| **p** | `p` | **3.649%** |
