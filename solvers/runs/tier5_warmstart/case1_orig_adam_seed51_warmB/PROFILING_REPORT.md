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
| **Total Wall-Clock Time** | **27.24 s** (0.45 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **26.59 s** (0.44 min) |
| **Total Steps / Iterations** | 2,000 |
| **Overall Latency per Step** | **13.296 ms/step** |
| **Overall Throughput** | **75.21 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 2,000 | 26.59 s | **13.295 ms** | **75.22 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **32.1 MB** | 16.5 MB |
| **GPU VRAM Reserved** | 2.0 MB | **62.0 MB** | Utilization: 1.0% |
| **Host RAM (RSS)** | 654.0 MB | **1180.7 MB** | +526.7 MB |
| **Model Checkpoint Size** | — | **0.21 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 1.8687e-02 |
| **Final Loss** | 1.1744e-02 |
| **Best Checkpoint Step** | Step 2000 (Loss: 1.1744e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.4110e-01** | **0.71%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.5607e-02** | **1.51%** | PASS (<3%) |
| **Ea** | 1.2142e+05 | **1.2142e+05** | **0.00%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **0.396%** |
| **YF** | `YF` | **0.728%** |
| **u** | `u` | **0.990%** |
| **rho** | `rho` | **0.235%** |
| **omega** | `omega` | **1.664%** |
| **p** | `p` | **1.707%** |
