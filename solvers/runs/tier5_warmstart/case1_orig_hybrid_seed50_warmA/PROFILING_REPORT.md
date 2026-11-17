# Performance & Deployment Profiling Report: fast_pinn_case1_orig_hybrid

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
| **Total Wall-Clock Time** | **16.69 s** (0.28 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **16.07 s** (0.27 min) |
| **Total Steps / Iterations** | 507 |
| **Overall Latency per Step** | **31.69 ms/step** |
| **Overall Throughput** | **31.56 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 507 | 16.07 s | **31.696 ms** | **31.55 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **46.0 MB** | 29.7 MB |
| **GPU VRAM Reserved** | 2.0 MB | **76.0 MB** | Utilization: 1.2% |
| **Host RAM (RSS)** | 653.4 MB | **1218.5 MB** | +565.2 MB |
| **Model Checkpoint Size** | — | **13.29 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 6.0518e-02 |
| **Final Loss** | 2.1963e-02 |
| **Best Checkpoint Step** | Step 507 (Loss: 2.1963e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.4969e-01** | **1.79%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.9523e-02** | **13.55%** | REVIEW |
| **Ea** | 1.2142e+05 | **1.2326e+05** | **1.52%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **1.285%** |
| **YF** | `YF` | **2.364%** |
| **u** | `u` | **2.034%** |
| **rho** | `rho` | **1.959%** |
| **omega** | `omega` | **12.903%** |
| **p** | `p` | **3.640%** |
