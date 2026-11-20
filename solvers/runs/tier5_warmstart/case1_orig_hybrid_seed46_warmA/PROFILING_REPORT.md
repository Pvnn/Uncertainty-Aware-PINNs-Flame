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
| **Total Wall-Clock Time** | **43.9 s** (0.73 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **43.22 s** (0.72 min) |
| **Total Steps / Iterations** | 1,200 |
| **Overall Latency per Step** | **36.02 ms/step** |
| **Overall Throughput** | **27.76 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 1,200 | 43.22 s | **36.017 ms** | **27.76 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **45.9 MB** | 29.7 MB |
| **GPU VRAM Reserved** | 2.0 MB | **76.0 MB** | Utilization: 1.2% |
| **Host RAM (RSS)** | 653.9 MB | **1195.9 MB** | +542.0 MB |
| **Model Checkpoint Size** | — | **13.29 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 2.2203e-02 |
| **Final Loss** | 8.9690e-03 |
| **Best Checkpoint Step** | Step 1200 (Loss: 8.9690e-03) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.4436e-01** | **0.24%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.8024e-02** | **7.78%** | REVIEW |
| **Ea** | 1.2142e+05 | **1.2286e+05** | **1.19%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **0.558%** |
| **YF** | `YF` | **1.027%** |
| **u** | `u` | **0.549%** |
| **rho** | `rho` | **2.098%** |
| **omega** | `omega` | **5.723%** |
| **p** | `p` | **0.646%** |
