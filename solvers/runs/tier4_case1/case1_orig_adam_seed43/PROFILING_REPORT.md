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
| **Total Wall-Clock Time** | **412.13 s** (6.87 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **411.44 s** (6.86 min) |
| **Total Steps / Iterations** | 30,000 |
| **Overall Latency per Step** | **13.715 ms/step** |
| **Overall Throughput** | **72.91 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 30,000 | 411.44 s | **13.715 ms** | **72.91 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **32.1 MB** | 16.5 MB |
| **GPU VRAM Reserved** | 2.0 MB | **62.0 MB** | Utilization: 1.0% |
| **Host RAM (RSS)** | 653.5 MB | **1153.6 MB** | +500.1 MB |
| **Model Checkpoint Size** | — | **0.21 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 1.0704e+01 |
| **Final Loss** | 1.4740e-02 |
| **Best Checkpoint Step** | Step 30000 (Loss: 1.4740e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.4173e-01** | **0.53%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.6216e-02** | **0.83%** | PASS (<3%) |
| **Ea** | 1.2142e+05 | **1.2192e+05** | **0.42%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **0.606%** |
| **YF** | `YF` | **1.115%** |
| **u** | `u` | **0.663%** |
| **rho** | `rho` | **0.796%** |
| **omega** | `omega` | **5.130%** |
| **p** | `p` | **1.081%** |
