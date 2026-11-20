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
| **Total Wall-Clock Time** | **280.09 s** (4.67 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **279.34 s** (4.66 min) |
| **Total Steps / Iterations** | 5,500 |
| **Overall Latency per Step** | **50.788 ms/step** |
| **Overall Throughput** | **19.69 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 5,500 | 279.34 s | **50.789 ms** | **19.69 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **183.9 MB** | 30.0 MB |
| **GPU VRAM Reserved** | 2.0 MB | **216.0 MB** | Utilization: 3.5% |
| **Host RAM (RSS)** | 654.0 MB | **1159.1 MB** | +505.1 MB |
| **Model Checkpoint Size** | — | **13.29 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 1.4598e+01 |
| **Final Loss** | 8.7504e-03 |
| **Best Checkpoint Step** | Step 5500 (Loss: 8.7504e-03) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.3583e-01** | **2.24%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.5830e-02** | **0.65%** | PASS (<3%) |
| **Ea** | 1.2142e+05 | **1.2228e+05** | **0.71%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **0.430%** |
| **YF** | `YF` | **0.792%** |
| **u** | `u` | **1.955%** |
| **rho** | `rho` | **1.152%** |
| **omega** | `omega` | **2.975%** |
| **p** | `p` | **4.178%** |
