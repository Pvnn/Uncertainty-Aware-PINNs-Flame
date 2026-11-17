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
| **Total Wall-Clock Time** | **462.63 s** (7.71 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **461.65 s** (7.69 min) |
| **Total Steps / Iterations** | 30,000 |
| **Overall Latency per Step** | **15.388 ms/step** |
| **Overall Throughput** | **64.98 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 30,000 | 461.65 s | **15.388 ms** | **64.98 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **32.1 MB** | 16.5 MB |
| **GPU VRAM Reserved** | 2.0 MB | **62.0 MB** | Utilization: 1.0% |
| **Host RAM (RSS)** | 653.9 MB | **1140.9 MB** | +487.0 MB |
| **Model Checkpoint Size** | — | **0.21 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 1.4598e+01 |
| **Final Loss** | 8.7594e-03 |
| **Best Checkpoint Step** | Step 30000 (Loss: 8.7594e-03) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.3583e-01** | **2.24%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.5834e-02** | **0.64%** | PASS (<3%) |
| **Ea** | 1.2142e+05 | **1.2228e+05** | **0.71%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **0.429%** |
| **YF** | `YF` | **0.790%** |
| **u** | `u` | **1.957%** |
| **rho** | `rho` | **1.204%** |
| **omega** | `omega` | **2.976%** |
| **p** | `p` | **4.193%** |
