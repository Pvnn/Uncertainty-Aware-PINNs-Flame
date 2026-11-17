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
| **Total Wall-Clock Time** | **47.57 s** (0.79 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **46.93 s** (0.78 min) |
| **Total Steps / Iterations** | 1,200 |
| **Overall Latency per Step** | **39.105 ms/step** |
| **Overall Throughput** | **25.57 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 1,200 | 46.93 s | **39.108 ms** | **25.57 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **45.9 MB** | 29.7 MB |
| **GPU VRAM Reserved** | 2.0 MB | **76.0 MB** | Utilization: 1.2% |
| **Host RAM (RSS)** | 654.3 MB | **1219.2 MB** | +565.0 MB |
| **Model Checkpoint Size** | — | **13.29 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 2.3825e-02 |
| **Final Loss** | 1.4743e-02 |
| **Best Checkpoint Step** | Step 1200 (Loss: 1.4743e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.4172e-01** | **0.53%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.6224e-02** | **0.86%** | PASS (<3%) |
| **Ea** | 1.2142e+05 | **1.2193e+05** | **0.42%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **0.607%** |
| **YF** | `YF` | **1.117%** |
| **u** | `u` | **0.664%** |
| **rho** | `rho` | **0.741%** |
| **omega** | `omega` | **5.136%** |
| **p** | `p` | **1.075%** |
