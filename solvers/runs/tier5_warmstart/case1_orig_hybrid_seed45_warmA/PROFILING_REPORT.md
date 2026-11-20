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
| **Total Wall-Clock Time** | **44.39 s** (0.74 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **43.76 s** (0.73 min) |
| **Total Steps / Iterations** | 1,200 |
| **Overall Latency per Step** | **36.467 ms/step** |
| **Overall Throughput** | **27.42 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 1,200 | 43.76 s | **36.467 ms** | **27.42 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **45.9 MB** | 29.7 MB |
| **GPU VRAM Reserved** | 2.0 MB | **76.0 MB** | Utilization: 1.2% |
| **Host RAM (RSS)** | 648.1 MB | **1212.6 MB** | +564.5 MB |
| **Model Checkpoint Size** | — | **13.29 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 1.9484e-02 |
| **Final Loss** | 1.5011e-02 |
| **Best Checkpoint Step** | Step 1200 (Loss: 1.5011e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.3918e-01** | **1.27%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.4561e-02** | **5.53%** | REVIEW |
| **Ea** | 1.2142e+05 | **1.2088e+05** | **0.45%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **0.454%** |
| **YF** | `YF` | **0.834%** |
| **u** | `u` | **1.312%** |
| **rho** | `rho` | **1.505%** |
| **omega** | `omega` | **3.896%** |
| **p** | `p` | **2.639%** |
