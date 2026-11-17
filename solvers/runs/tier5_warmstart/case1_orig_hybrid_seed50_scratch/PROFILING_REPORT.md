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
| **Total Wall-Clock Time** | **220.82 s** (3.68 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **220.03 s** (3.67 min) |
| **Total Steps / Iterations** | 5,500 |
| **Overall Latency per Step** | **40.006 ms/step** |
| **Overall Throughput** | **25.0 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 5,500 | 220.03 s | **40.005 ms** | **25.0 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **45.8 MB** | 29.7 MB |
| **GPU VRAM Reserved** | 2.0 MB | **76.0 MB** | Utilization: 1.2% |
| **Host RAM (RSS)** | 653.7 MB | **1180.8 MB** | +527.1 MB |
| **Model Checkpoint Size** | — | **13.29 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 1.4904e+01 |
| **Final Loss** | 1.8828e-02 |
| **Best Checkpoint Step** | Step 5500 (Loss: 1.8828e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.5166e-01** | **2.36%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **3.0121e-02** | **15.85%** | REVIEW |
| **Ea** | 1.2142e+05 | **1.2344e+05** | **1.66%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **1.522%** |
| **YF** | `YF` | **2.799%** |
| **u** | `u` | **2.201%** |
| **rho** | `rho` | **2.121%** |
| **omega** | `omega` | **14.877%** |
| **p** | `p` | **4.324%** |
