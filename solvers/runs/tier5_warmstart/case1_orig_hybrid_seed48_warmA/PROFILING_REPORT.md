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
| **Total Wall-Clock Time** | **37.47 s** (0.62 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **36.74 s** (0.61 min) |
| **Total Steps / Iterations** | 990 |
| **Overall Latency per Step** | **37.11 ms/step** |
| **Overall Throughput** | **26.95 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 990 | 36.74 s | **37.111 ms** | **26.95 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **45.9 MB** | 29.7 MB |
| **GPU VRAM Reserved** | 2.0 MB | **76.0 MB** | Utilization: 1.2% |
| **Host RAM (RSS)** | 653.6 MB | **1217.8 MB** | +564.3 MB |
| **Model Checkpoint Size** | — | **13.29 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 5.2315e-02 |
| **Final Loss** | 2.6280e-02 |
| **Best Checkpoint Step** | Step 990 (Loss: 2.6280e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.4803e-01** | **1.31%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.9399e-02** | **13.07%** | REVIEW |
| **Ea** | 1.2142e+05 | **1.2326e+05** | **1.51%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **1.334%** |
| **YF** | `YF` | **2.453%** |
| **u** | `u` | **1.459%** |
| **rho** | `rho` | **1.265%** |
| **omega** | `omega` | **13.739%** |
| **p** | `p` | **2.447%** |
