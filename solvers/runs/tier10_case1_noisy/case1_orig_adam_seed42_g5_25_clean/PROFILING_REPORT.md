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
| **Total Wall-Clock Time** | **413.92 s** (6.9 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **413.4 s** (6.89 min) |
| **Total Steps / Iterations** | 30,000 |
| **Overall Latency per Step** | **13.78 ms/step** |
| **Overall Throughput** | **72.57 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 30,000 | 413.4 s | **13.78 ms** | **72.57 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.0 MB | **0.0 MB** | 0.0 MB |
| **GPU VRAM Reserved** | 0.0 MB | **0.0 MB** | Utilization: 0% |
| **Host RAM (RSS)** | 492.1 MB | **595.5 MB** | +103.4 MB |
| **Model Checkpoint Size** | — | **0.21 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 1.3421e+01 |
| **Final Loss** | 7.9953e-06 |
| **Best Checkpoint Step** | Step 30000 (Loss: 7.9953e-06) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.4355e-01** | **0.00%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.6007e-02** | **0.03%** | PASS (<3%) |
| **Ea** | 1.2142e+05 | **1.2141e+05** | **0.00%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **0.025%** |
| **YF** | `YF` | **0.045%** |
| **u** | `u` | **0.025%** |
| **rho** | `rho` | **0.695%** |
| **omega** | `omega` | **0.036%** |
| **p** | `p` | **0.081%** |
