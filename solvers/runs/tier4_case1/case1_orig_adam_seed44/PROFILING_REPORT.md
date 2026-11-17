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
| **Total Wall-Clock Time** | **383.11 s** (6.39 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **382.48 s** (6.37 min) |
| **Total Steps / Iterations** | 30,000 |
| **Overall Latency per Step** | **12.749 ms/step** |
| **Overall Throughput** | **78.43 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 30,000 | 382.48 s | **12.749 ms** | **78.44 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **32.1 MB** | 16.5 MB |
| **GPU VRAM Reserved** | 2.0 MB | **62.0 MB** | Utilization: 1.0% |
| **Host RAM (RSS)** | 653.8 MB | **1152.4 MB** | +498.7 MB |
| **Model Checkpoint Size** | — | **0.21 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 1.1032e+01 |
| **Final Loss** | 1.4120e-02 |
| **Best Checkpoint Step** | Step 30000 (Loss: 1.4120e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.4486e-01** | **0.39%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.7633e-02** | **6.28%** | REVIEW |
| **Ea** | 1.2142e+05 | **1.2253e+05** | **0.91%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **0.757%** |
| **YF** | `YF` | **1.392%** |
| **u** | `u` | **0.770%** |
| **rho** | `rho` | **1.237%** |
| **omega** | `omega` | **7.091%** |
| **p** | `p` | **0.959%** |
