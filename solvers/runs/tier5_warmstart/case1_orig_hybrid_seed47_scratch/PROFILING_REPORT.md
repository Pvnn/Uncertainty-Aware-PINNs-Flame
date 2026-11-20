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
| **Total Wall-Clock Time** | **182.41 s** (3.04 min) |
| **Compilation / Graph Setup** | 0.0 s |
| **Pure Training Time** | **181.63 s** (3.03 min) |
| **Total Steps / Iterations** | 4,446 |
| **Overall Latency per Step** | **40.853 ms/step** |
| **Overall Throughput** | **24.48 it/s** |

### Stage-Wise Latency Decomposition
| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2 (Physics ODE + Data)** | 4,446 | 181.63 s | **40.852 ms** | **24.48 it/s** |

## 3. Memory & Hardware Resource Footprint
| Metric | Baseline | Peak | Delta / Active |
| :--- | :--- | :--- | :--- |
| **GPU VRAM Allocated** | 0.1 MB | **46.0 MB** | 29.7 MB |
| **GPU VRAM Reserved** | 2.0 MB | **76.0 MB** | Utilization: 1.2% |
| **Host RAM (RSS)** | 654.1 MB | **1181.2 MB** | +527.2 MB |
| **Model Checkpoint Size** | — | **13.29 MB** | (Serialized `.pt` weights) |

## 4. Optimization & Convergence
| Metric | Value |
| :--- | :--- |
| **Initial Loss** | 1.0432e+01 |
| **Final Loss** | 1.0529e-02 |
| **Best Checkpoint Step** | Step 4446 (Loss: 1.0529e-02) |

## 5. Inferred Flame Physical Parameters
| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |
| :--- | :--- | :--- | :--- | :--- |
| **sL** | 3.4354e-01 | **3.4377e-01** | **0.07%** | PASS (<3%) |
| **lambda** | 2.6000e-02 | **2.6487e-02** | **1.87%** | PASS (<3%) |
| **Ea** | 1.2142e+05 | **1.2192e+05** | **0.42%** | PASS (<3%) |

## 6. Field Reconstruction Relative L2 Errors ($L_2\text{RE}$)
| Field Variable | Symbol | L2 Relative Error (%) |
| :--- | :--- | :--- |
| **T** | `T` | **0.505%** |
| **YF** | `YF` | **0.929%** |
| **u** | `u` | **0.501%** |
| **rho** | `rho` | **1.398%** |
| **omega** | `omega` | **3.676%** |
| **p** | `p` | **0.534%** |
