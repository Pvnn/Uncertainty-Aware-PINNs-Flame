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
| **Total Wall-Clock Time** | **130.93 s** (2.18 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **130.25 s** (2.17 min) |
| **Total Steps / Iterations** | 3,620 |
| **Overall Latency per Step** | **35.98 ms/step** |
| **Overall Throughput** | **27.79 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 3,620 | 130.25 s | **35.981 ms** | **27.79 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **45.9 MB** | 29.7 MB |
| **GPU VRAM Reserved** | 2.0 MB | **76.0 MB** | Utilization: 1.2% |
| **Host RAM (RSS)** | 653.9 MB | **1181.2 MB** | +527.3 MB |
| **Model Checkpoint Size** | — | **13.29 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 1.7429e+01 |
| **Final Loss** | 2.6269e-02 |
| **Best Checkpoint Step** | Step 3620 (Loss: 2.6269e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.4805e-01** | **1.31%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.9391e-02** | **13.04%** | REVIEW |
| **Ea** | 1.2142e+05 | **1.2325e+05** | **1.51%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **1.333%** |
| **YF** | `YF` | **2.451%** |
| **u** | `u` | **1.458%** |
| **rho** | `rho` | **1.241%** |
| **omega** | `omega` | **13.735%** |
| **p** | `p` | **2.448%** |
