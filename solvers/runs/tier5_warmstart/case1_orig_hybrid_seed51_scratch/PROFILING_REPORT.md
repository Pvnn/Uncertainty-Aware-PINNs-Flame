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
| **Total Wall-Clock Time** | **203.04 s** (3.38 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **202.33 s** (3.37 min) |
| **Total Steps / Iterations** | 5,500 |
| **Overall Latency per Step** | **36.787 ms/step** |
| **Overall Throughput** | **27.18 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 5,500 | 202.33 s | **36.787 ms** | **27.18 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **45.8 MB** | 29.7 MB |
| **GPU VRAM Reserved** | 2.0 MB | **76.0 MB** | Utilization: 1.2% |
| **Host RAM (RSS)** | 653.3 MB | **1181.5 MB** | +528.2 MB |
| **Model Checkpoint Size** | — | **13.29 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 9.9161e+00 |
| **Final Loss** | 1.1545e-02 |
| **Best Checkpoint Step** | Step 5500 (Loss: 1.1545e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.4125e-01** | **0.67%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.5671e-02** | **1.26%** | PASS (<3%) |
| **Ea** | 1.2142e+05 | **1.2144e+05** | **0.02%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **0.434%** |
| **YF** | `YF` | **0.798%** |
| **u** | `u` | **1.009%** |
| **rho** | `rho` | **0.268%** |
| **omega** | `omega` | **1.693%** |
| **p** | `p` | **1.702%** |
