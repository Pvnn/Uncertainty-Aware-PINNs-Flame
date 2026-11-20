# Performance & Deployment Profiling Report: fast_pinn_case1_orig_adam

## 1. System & Execution Metadata
| Metric | Value |
| :--- | :--- |
| **Compute Device** | `CPU` (Compute Capability N/A) |
| **Total Device VRAM** | 0.0 MB |
| **PyTorch Version** | `2.6.0+cu124` |
| **CUDA Enabled** | `False` |
| **Host CPU Cores** | Physical: 8, Logical: 16 |

## 2. Compute Latency & Throughput
| Metric | Value |
| :--- | :--- |
| **Total Wall-Clock Time** | **398.05 s** (6.63 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **397.44 s** (6.62 min) |
| **Total Steps / Iterations** | 30,000 |
| **Overall Latency per Step** | **13.248 ms/step** |
| **Overall Throughput** | **75.48 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 30,000 | 397.44 s | **13.248 ms** | **75.48 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.0 MB | **0.0 MB** | 0.0 MB |
| **GPU VRAM Reserved** | 0.0 MB | **0.0 MB** | Utilization: 0% |
| **Host RAM (RSS)** | 491.1 MB | **615.9 MB** | +124.8 MB |
| **Model Checkpoint Size** | — | **0.21 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 1.7479e+01 |
| **Final Loss** | 4.0391e-01 |
| **Best Checkpoint Step** | Step 30000 (Loss: 4.0391e-01) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.6836e-01** | **7.22%** | REVIEW |
| **lambda** | 2.6000e-02 | **2.2324e-02** | **14.14%** | REVIEW |
| **Ea** | 1.2142e+05 | **1.1845e+05** | **2.44%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **3.001%** |
| **YF** | `YF` | **5.520%** |
| **u** | `u` | **8.651%** |
| **rho** | `rho` | **13.928%** |
| **omega** | `omega` | **30.099%** |
| **p** | `p` | **16.208%** |
