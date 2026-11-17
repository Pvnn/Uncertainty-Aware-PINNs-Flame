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
| **Total Wall-Clock Time** | **45.86 s** (0.76 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **45.24 s** (0.75 min) |
| **Total Steps / Iterations** | 1,200 |
| **Overall Latency per Step** | **37.701 ms/step** |
| **Overall Throughput** | **26.52 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 1,200 | 45.24 s | **37.7 ms** | **26.53 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **45.9 MB** | 29.7 MB |
| **GPU VRAM Reserved** | 2.0 MB | **76.0 MB** | Utilization: 1.2% |
| **Host RAM (RSS)** | 653.7 MB | **1219.2 MB** | +565.5 MB |
| **Model Checkpoint Size** | — | **13.29 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 2.3190e-02 |
| **Final Loss** | 1.1884e-02 |
| **Best Checkpoint Step** | Step 1200 (Loss: 1.1884e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.4234e-01** | **0.35%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.6050e-02** | **0.19%** | PASS (<3%) |
| **Ea** | 1.2142e+05 | **1.2176e+05** | **0.29%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **0.495%** |
| **YF** | `YF` | **0.910%** |
| **u** | `u` | **0.355%** |
| **rho** | `rho` | **1.412%** |
| **omega** | `omega` | **2.457%** |
| **p** | `p` | **0.531%** |
