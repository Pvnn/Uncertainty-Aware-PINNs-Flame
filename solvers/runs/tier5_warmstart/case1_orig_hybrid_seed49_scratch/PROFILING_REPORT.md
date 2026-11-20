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
| **Total Wall-Clock Time** | **164.67 s** (2.74 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **163.98 s** (2.73 min) |
| **Total Steps / Iterations** | 4,309 |
| **Overall Latency per Step** | **38.056 ms/step** |
| **Overall Throughput** | **26.28 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 4,309 | 163.98 s | **38.055 ms** | **26.28 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **45.9 MB** | 29.7 MB |
| **GPU VRAM Reserved** | 2.0 MB | **76.0 MB** | Utilization: 1.2% |
| **Host RAM (RSS)** | 653.7 MB | **1180.5 MB** | +526.9 MB |
| **Model Checkpoint Size** | — | **13.29 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 1.1752e+01 |
| **Final Loss** | 1.2455e-02 |
| **Best Checkpoint Step** | Step 4309 (Loss: 1.2455e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.4364e-01** | **0.03%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.4327e-02** | **6.43%** | REVIEW |
| **Ea** | 1.2142e+05 | **1.2000e+05** | **1.16%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **0.769%** |
| **YF** | `YF` | **1.414%** |
| **u** | `u` | **0.784%** |
| **rho** | `rho` | **1.545%** |
| **omega** | `omega` | **8.205%** |
| **p** | `p` | **0.798%** |
