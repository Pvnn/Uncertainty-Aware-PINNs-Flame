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
| **Total Wall-Clock Time** | **46.93 s** (0.78 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **46.3 s** (0.77 min) |
| **Total Steps / Iterations** | 1,200 |
| **Overall Latency per Step** | **38.587 ms/step** |
| **Overall Throughput** | **25.92 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 1,200 | 46.3 s | **38.583 ms** | **25.92 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **45.9 MB** | 29.7 MB |
| **GPU VRAM Reserved** | 2.0 MB | **76.0 MB** | Utilization: 1.2% |
| **Host RAM (RSS)** | 653.5 MB | **1218.6 MB** | +565.2 MB |
| **Model Checkpoint Size** | — | **13.29 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 2.8002e-02 |
| **Final Loss** | 1.5134e-02 |
| **Best Checkpoint Step** | Step 1200 (Loss: 1.5134e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.4392e-01** | **0.11%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.7350e-02** | **5.19%** | REVIEW |
| **Ea** | 1.2142e+05 | **1.2243e+05** | **0.84%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **0.666%** |
| **YF** | `YF` | **1.225%** |
| **u** | `u` | **0.671%** |
| **rho** | `rho` | **1.049%** |
| **omega** | `omega` | **6.116%** |
| **p** | `p` | **0.729%** |
