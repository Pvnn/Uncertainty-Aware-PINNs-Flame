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
| **Total Wall-Clock Time** | **148.41 s** (2.47 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **147.53 s** (2.46 min) |
| **Total Steps / Iterations** | 3,250 |
| **Overall Latency per Step** | **45.394 ms/step** |
| **Overall Throughput** | **22.03 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 3,250 | 147.53 s | **45.394 ms** | **22.03 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **165.1 MB** | 29.8 MB |
| **GPU VRAM Reserved** | 2.0 MB | **196.0 MB** | Utilization: 3.2% |
| **Host RAM (RSS)** | 654.1 MB | **1170.1 MB** | +516.0 MB |
| **Model Checkpoint Size** | — | **13.29 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 1.0704e+01 |
| **Final Loss** | 1.4735e-02 |
| **Best Checkpoint Step** | Step 3250 (Loss: 1.4735e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.4172e-01** | **0.53%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.6214e-02** | **0.82%** | PASS (<3%) |
| **Ea** | 1.2142e+05 | **1.2192e+05** | **0.42%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **0.607%** |
| **YF** | `YF` | **1.116%** |
| **u** | `u` | **0.663%** |
| **rho** | `rho` | **0.766%** |
| **omega** | `omega` | **5.119%** |
| **p** | `p` | **1.079%** |
