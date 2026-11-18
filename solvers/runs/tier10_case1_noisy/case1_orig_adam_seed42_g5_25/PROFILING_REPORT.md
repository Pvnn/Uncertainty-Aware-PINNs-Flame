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
| **Total Wall-Clock Time** | **457.12 s** (7.62 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **456.53 s** (7.61 min) |
| **Total Steps / Iterations** | 30,000 |
| **Overall Latency per Step** | **15.218 ms/step** |
| **Overall Throughput** | **65.71 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 30,000 | 456.53 s | **15.218 ms** | **65.71 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.0 MB | **0.0 MB** | 0.0 MB |
| **GPU VRAM Reserved** | 0.0 MB | **0.0 MB** | Utilization: 0% |
| **Host RAM (RSS)** | 491.7 MB | **616.0 MB** | +124.2 MB |
| **Model Checkpoint Size** | — | **0.21 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 1.4449e+01 |
| **Final Loss** | 2.0079e-01 |
| **Best Checkpoint Step** | Step 30000 (Loss: 2.0079e-01) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.5089e-01** | **2.14%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.8768e-02** | **10.65%** | REVIEW |
| **Ea** | 1.2142e+05 | **1.2235e+05** | **0.76%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **1.841%** |
| **YF** | `YF` | **3.385%** |
| **u** | `u` | **2.672%** |
| **rho** | `rho` | **2.471%** |
| **omega** | `omega` | **17.925%** |
| **p** | `p` | **4.566%** |
