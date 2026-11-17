# Performance & Deployment Profiling Report: fast_pinn_case1_orig_adam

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
| **Total Wall-Clock Time** | **27.66 s** (0.46 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **27.03 s** (0.45 min) |
| **Total Steps / Iterations** | 2,000 |
| **Overall Latency per Step** | **13.515 ms/step** |
| **Overall Throughput** | **73.99 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 2,000 | 27.03 s | **13.515 ms** | **73.99 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **32.1 MB** | 16.5 MB |
| **GPU VRAM Reserved** | 2.0 MB | **62.0 MB** | Utilization: 1.0% |
| **Host RAM (RSS)** | 653.3 MB | **1180.6 MB** | +527.3 MB |
| **Model Checkpoint Size** | — | **0.21 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 2.2203e-02 |
| **Final Loss** | 8.9710e-03 |
| **Best Checkpoint Step** | Step 2000 (Loss: 8.9710e-03) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.4436e-01** | **0.24%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.8021e-02** | **7.77%** | REVIEW |
| **Ea** | 1.2142e+05 | **1.2285e+05** | **1.18%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **0.557%** |
| **YF** | `YF` | **1.025%** |
| **u** | `u` | **0.548%** |
| **rho** | `rho` | **2.090%** |
| **omega** | `omega` | **5.710%** |
| **p** | `p` | **0.651%** |
