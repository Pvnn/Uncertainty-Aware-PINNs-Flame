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
| **Total Wall-Clock Time** | **201.05 s** (3.35 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **200.37 s** (3.34 min) |
| **Total Steps / Iterations** | 5,239 |
| **Overall Latency per Step** | **38.247 ms/step** |
| **Overall Throughput** | **26.15 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 5,239 | 200.37 s | **38.246 ms** | **26.15 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **45.9 MB** | 29.7 MB |
| **GPU VRAM Reserved** | 2.0 MB | **76.0 MB** | Utilization: 1.2% |
| **Host RAM (RSS)** | 653.7 MB | **1179.5 MB** | +525.8 MB |
| **Model Checkpoint Size** | — | **13.29 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 1.0885e+01 |
| **Final Loss** | 1.5002e-02 |
| **Best Checkpoint Step** | Step 5239 (Loss: 1.5002e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.3918e-01** | **1.27%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.4560e-02** | **5.54%** | REVIEW |
| **Ea** | 1.2142e+05 | **1.2088e+05** | **0.45%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **0.453%** |
| **YF** | `YF` | **0.833%** |
| **u** | `u` | **1.313%** |
| **rho** | `rho` | **1.466%** |
| **omega** | `omega` | **3.895%** |
| **p** | `p` | **2.635%** |
