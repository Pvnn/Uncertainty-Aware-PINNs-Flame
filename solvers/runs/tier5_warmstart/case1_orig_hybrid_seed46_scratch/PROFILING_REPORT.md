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
| **Total Wall-Clock Time** | **216.48 s** (3.61 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **215.74 s** (3.6 min) |
| **Total Steps / Iterations** | 5,500 |
| **Overall Latency per Step** | **39.226 ms/step** |
| **Overall Throughput** | **25.49 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 5,500 | 215.74 s | **39.225 ms** | **25.49 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **45.8 MB** | 29.7 MB |
| **GPU VRAM Reserved** | 2.0 MB | **76.0 MB** | Utilization: 1.2% |
| **Host RAM (RSS)** | 653.5 MB | **1182.6 MB** | +529.0 MB |
| **Model Checkpoint Size** | — | **13.29 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 1.2291e+01 |
| **Final Loss** | 7.9926e-03 |
| **Best Checkpoint Step** | Step 5500 (Loss: 7.9926e-03) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.4535e-01** | **0.53%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.8374e-02** | **9.13%** | REVIEW |
| **Ea** | 1.2142e+05 | **1.2293e+05** | **1.25%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **0.663%** |
| **YF** | `YF` | **1.219%** |
| **u** | `u` | **0.644%** |
| **rho** | `rho` | **1.965%** |
| **omega** | `omega` | **6.625%** |
| **p** | `p` | **0.980%** |
