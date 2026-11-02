"""
Production & Deployment Hardware-Aware Profiler for FlamePINNs.
Measures high-resolution compute timings, GPU VRAM allocation/reservation,
host RAM footprints, throughput, physics residual vs network latency decomposition,
and convergence/accuracy metrics.
"""

import time
import os
import json
import torch
import numpy as np
import psutil
from typing import Dict, Any, Optional, List


class DeploymentProfiler:
    def __init__(self, run_name: str, output_dir: str):
        self.run_name = run_name
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.process = psutil.Process(os.getpid())
        self.has_cuda = torch.cuda.is_available()

        # System metadata
        self.device_name = torch.cuda.get_device_name(0) if self.has_cuda else "CPU"
        self.cuda_capability = torch.cuda.get_device_capability(0) if self.has_cuda else None
        self.total_gpu_mem_mb = (
            torch.cuda.get_device_properties(0).total_memory / (1024 ** 2) if self.has_cuda else 0.0
        )
        self.metadata = {
            "run_name": run_name,
            "device": self.device_name,
            "cuda_capability": f"{self.cuda_capability[0]}.{self.cuda_capability[1]}" if self.cuda_capability else "N/A",
            "total_gpu_vram_mb": round(self.total_gpu_mem_mb, 1),
            "cuda_available": self.has_cuda,
            "torch_version": torch.__version__,
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "cpu_count_physical": psutil.cpu_count(logical=False),
        }

        # Memory baselines
        self.initial_host_ram_mb = self.process.memory_info().rss / (1024 ** 2)
        if self.has_cuda:
            torch.cuda.reset_peak_memory_stats()
            self.initial_gpu_alloc_mb = torch.cuda.memory_allocated() / (1024 ** 2)
            self.initial_gpu_res_mb = torch.cuda.memory_reserved() / (1024 ** 2)
        else:
            self.initial_gpu_alloc_mb = 0.0
            self.initial_gpu_res_mb = 0.0

        # Timing anchors
        self.start_wall_time = None
        self.end_wall_time = None
        self.compile_sec = 0.0
        self.train_start_time = None
        self.train_end_time = None

        # Stage profiling
        self.stages: Dict[str, Dict[str, Any]] = {}
        self.current_stage = None

        # Physics residual timing accumulator
        self.ode_eval_count = 0
        self.ode_total_sec = 0.0

        self.total_iterations = 0
        self.metrics: Dict[str, Any] = {}

    def start_run(self):
        self.start_wall_time = time.perf_counter()
        if self.has_cuda:
            torch.cuda.reset_peak_memory_stats()

    def record_compile_time(self, duration_sec: float):
        self.compile_sec = duration_sec

    def start_stage(self, stage_name: str, n_iter: int):
        self.current_stage = stage_name
        if self.has_cuda:
            torch.cuda.synchronize()
        self.stages[stage_name] = {
            "iterations": n_iter,
            "start_time": time.perf_counter(),
            "end_time": None,
            "duration_sec": 0.0,
            "ms_per_step": 0.0,
            "steps_per_sec": 0.0,
        }

    def end_stage(self, stage_name: Optional[str] = None):
        name = stage_name or self.current_stage
        if not name or name not in self.stages:
            return
        if self.has_cuda:
            torch.cuda.synchronize()
        end_t = time.perf_counter()
        s = self.stages[name]
        s["end_time"] = end_t
        s["duration_sec"] = round(end_t - s["start_time"], 2)
        n = s["iterations"]
        if n > 0 and s["duration_sec"] > 0:
            s["ms_per_step"] = round((s["duration_sec"] / n) * 1000, 3)
            s["steps_per_sec"] = round(n / s["duration_sec"], 2)
        self.current_stage = None

    def start_training(self, n_iter: int):
        self.total_iterations = n_iter
        if self.has_cuda:
            torch.cuda.synchronize()
        self.train_start_time = time.perf_counter()

    def end_training(self):
        if self.has_cuda:
            torch.cuda.synchronize()
        self.train_end_time = time.perf_counter()

    def end_run(self):
        self.end_wall_time = time.perf_counter()

    def record_ode_eval(self, duration_sec: float):
        self.ode_eval_count += 1
        self.ode_total_sec += duration_sec

    def extract_loss_stats(self, losshistory) -> Dict[str, Any]:
        """Extract initial, final, and best loss from DeepXDE losshistory."""
        stats = {
            "initial_loss": None,
            "final_loss": None,
            "best_loss": None,
            "best_step": None,
        }
        if losshistory is None:
            return stats

        loss_train = np.array(losshistory.loss_train) if hasattr(losshistory, "loss_train") else None
        steps = np.array(losshistory.steps) if hasattr(losshistory, "steps") else None

        if loss_train is not None and len(loss_train) > 0:
            total_losses = np.sum(loss_train, axis=1)
            stats["initial_loss"] = float(total_losses[0])
            stats["final_loss"] = float(total_losses[-1])
            best_idx = int(np.argmin(total_losses))
            stats["best_loss"] = float(total_losses[best_idx])
            if steps is not None and len(steps) > best_idx:
                stats["best_step"] = int(steps[best_idx])
        return stats

    def record_convergence(
        self,
        initial_loss: Optional[float] = None,
        final_loss: Optional[float] = None,
        best_loss: Optional[float] = None,
        best_step: Optional[int] = None,
        inferred_params: Optional[Dict[str, Dict[str, float]]] = None,
        field_errors: Optional[Dict[str, float]] = None,
        checkpoint_path: Optional[str] = None,
        share_physics_percent: Optional[float] = None,
        losshistory=None,
    ):
        if self.end_wall_time is None:
            self.end_run()

        # If losshistory provided, pull exact stats
        if losshistory is not None:
            l_stats = self.extract_loss_stats(losshistory)
            initial_loss = initial_loss or l_stats["initial_loss"]
            final_loss = final_loss or l_stats["final_loss"]
            best_loss = best_loss or l_stats["best_loss"]
            best_step = best_step or l_stats["best_step"]

        # Calculate time metrics
        total_wall_sec = self.end_wall_time - self.start_wall_time if self.start_wall_time else 0.0
        train_sec = (self.train_end_time - self.train_start_time) if (self.train_start_time and self.train_end_time) else total_wall_sec

        ms_per_iter = (train_sec / self.total_iterations * 1000) if self.total_iterations > 0 else 0.0
        iters_per_sec = (self.total_iterations / train_sec) if train_sec > 0 else 0.0

        # Calculate memory metrics
        peak_host_ram_mb = self.process.memory_info().rss / (1024 ** 2)
        if self.has_cuda:
            peak_gpu_alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            peak_gpu_res_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)
            final_gpu_alloc_mb = torch.cuda.memory_allocated() / (1024 ** 2)
        else:
            peak_gpu_alloc_mb = 0.0
            peak_gpu_res_mb = 0.0
            final_gpu_alloc_mb = 0.0

        # Model size on disk
        ckpt_size_mb = 0.0
        if checkpoint_path and os.path.exists(checkpoint_path):
            ckpt_size_mb = os.path.getsize(checkpoint_path) / (1024 ** 2)

        # Physics residual breakdown
        physics_info = {}
        if self.ode_eval_count > 0:
            avg_ode_ms = (self.ode_total_sec / self.ode_eval_count) * 1000
            physics_info = {
                "ode_eval_count": self.ode_eval_count,
                "ode_total_sec": round(self.ode_total_sec, 2),
                "avg_ode_fwd_ms": round(avg_ode_ms, 3),
            }
        if share_physics_percent is not None:
            physics_info["share_physics_percent"] = round(share_physics_percent, 2)
            physics_info["share_network_percent"] = round(100.0 - share_physics_percent, 2)

        self.metrics = {
            "metadata": self.metadata,
            "timing": {
                "total_wall_clock_sec": round(total_wall_sec, 2),
                "compile_sec": round(self.compile_sec, 2),
                "training_sec": round(train_sec, 2),
                "training_min": round(train_sec / 60.0, 2),
                "ms_per_step": round(ms_per_iter, 3),
                "steps_per_sec": round(iters_per_sec, 2),
                "total_iterations": self.total_iterations,
                "stages": self.stages,
                "physics_breakdown": physics_info,
            },
            "memory": {
                "initial_gpu_vram_allocated_mb": round(self.initial_gpu_alloc_mb, 2),
                "initial_gpu_vram_reserved_mb": round(self.initial_gpu_res_mb, 2),
                "peak_gpu_vram_allocated_mb": round(peak_gpu_alloc_mb, 2),
                "peak_gpu_vram_reserved_mb": round(peak_gpu_res_mb, 2),
                "final_gpu_vram_allocated_mb": round(final_gpu_alloc_mb, 2),
                "initial_host_ram_mb": round(self.initial_host_ram_mb, 2),
                "peak_host_ram_mb": round(peak_host_ram_mb, 2),
                "host_ram_delta_mb": round(peak_host_ram_mb - self.initial_host_ram_mb, 2),
            },
            "optimization": {
                "initial_loss": initial_loss,
                "final_loss": final_loss,
                "best_loss": best_loss,
                "best_step": best_step,
                "checkpoint_size_mb": round(ckpt_size_mb, 3),
            },
            "parameters": inferred_params or {},
            "field_errors_l2re": field_errors or {},
        }

        self._save_reports()

    def _save_reports(self):
        # 1. Save JSON
        json_path = os.path.join(self.output_dir, "profiling_metrics.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(self.metrics, f, indent=4)

        # 2. Save Markdown Table Report
        md_path = os.path.join(self.output_dir, "PROFILING_REPORT.md")
        md_text = self._generate_markdown()
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_text)

    def _generate_markdown(self) -> str:
        t = self.metrics["timing"]
        m = self.metrics["memory"]
        meta = self.metrics["metadata"]
        opt = self.metrics["optimization"]
        p = self.metrics["parameters"]
        fe = self.metrics["field_errors_l2re"]
        stages = t.get("stages", {})
        phys = t.get("physics_breakdown", {})

        lines = [
            f"# Performance & Deployment Profiling Report: {self.run_name}",
            "",
            "## 1. System & Execution Metadata",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| **Compute Device** | `{meta['device']}` (Compute Capability {meta['cuda_capability']}) |",
            f"| **Total Device VRAM** | {meta['total_gpu_vram_mb']} MB |",
            f"| **PyTorch Version** | `{meta['torch_version']}` |",
            f"| **CUDA Enabled** | `{meta['cuda_available']}` |",
            f"| **Host CPU Cores** | Physical: {meta['cpu_count_physical']}, Logical: {meta['cpu_count_logical']} |",
            "",
            "## 2. Compute Latency & Throughput",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| **Total Wall-Clock Time** | **{t['total_wall_clock_sec']} s** ({round(t['total_wall_clock_sec']/60, 2)} min) |",
            f"| **Compilation / Graph Setup** | {t['compile_sec']} s |",
            f"| **Pure Training Time** | **{t['training_sec']} s** ({t['training_min']} min) |",
            f"| **Total Steps / Iterations** | {t['total_iterations']:,} |",
            f"| **Overall Latency per Step** | **{t['ms_per_step']} ms/step** |",
            f"| **Overall Throughput** | **{t['steps_per_sec']} it/s** |",
            "",
        ]

        if stages:
            lines.extend([
                "### Stage-Wise Latency Decomposition",
                "| Stage | Iterations | Duration (s) | Latency (ms/step) | Throughput (it/s) |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ])
            for st_name, st_val in stages.items():
                lines.append(
                    f"| **{st_name}** | {st_val['iterations']:,} | {st_val['duration_sec']} s | "
                    f"**{st_val['ms_per_step']} ms** | **{st_val['steps_per_sec']} it/s** |"
                )
            lines.append("")

        if phys and "share_physics_percent" in phys:
            ode_fwd_ms = phys.get("avg_ode_fwd_ms", 0.0)
            st2 = stages.get("Stage 2 (Physics ODE + Data)", {})
            total_st2_ms = st2.get("ms_per_step", 0.0)
            st1 = stages.get("Stage 1 (Data Warmup)", {})
            net_ms = st1.get("ms_per_step", 0.0)
            backprop_ode_ms = max(0.0, total_st2_ms - net_ms - ode_fwd_ms)

            lines.extend([
                "### Computational Bottleneck Breakdown (Physics Residual vs Network)",
                "| Component | Time (ms/step) | Latency Share (%) | Operational Description |",
                "| :--- | :--- | :--- | :--- |",
                f"| **Network Forward/Backward Pass** | `{net_ms:.2f} ms` | **{phys['share_network_percent']:.1f}%** | Baseline MLP evaluation and parameter backpropagation |",
                f"| **Physics Residual Forward Evaluation** | `{ode_fwd_ms:.2f} ms` | **{(ode_fwd_ms / total_st2_ms * 100) if total_st2_ms else 0:.1f}%** | Forward Cantera kinetics, transport property evaluation & 1st/2nd order autodiff jacobians |",
                f"| **Physics Graph Backpropagation** | `{backprop_ode_ms:.2f} ms` | **{(backprop_ode_ms / total_st2_ms * 100) if total_st2_ms else 0:.1f}%** | Reverse-mode automatic differentiation through the composite thermo-kinetic graph |",
                f"| **Total Physics Overhead** | `{(ode_fwd_ms + backprop_ode_ms):.2f} ms` | **{phys['share_physics_percent']:.1f}%** | Total compute burden introduced by physical governing laws |",
                "",
            ])

        lines.extend([
            "## 3. Memory & Hardware Resource Footprint",
            "| Metric | Baseline | Peak | Delta / Active |",
            "| :--- | :--- | :--- | :--- |",
            f"| **GPU VRAM Allocated** | {m['initial_gpu_vram_allocated_mb']:.1f} MB | **{m['peak_gpu_vram_allocated_mb']:.1f} MB** | {m['final_gpu_vram_allocated_mb']:.1f} MB |",
            f"| **GPU VRAM Reserved** | {m['initial_gpu_vram_reserved_mb']:.1f} MB | **{m['peak_gpu_vram_reserved_mb']:.1f} MB** | Utilization: {round((m['peak_gpu_vram_reserved_mb']/meta['total_gpu_vram_mb'])*100, 1) if meta['total_gpu_vram_mb'] > 0 else 0}% |",
            f"| **Host RAM (RSS)** | {m['initial_host_ram_mb']:.1f} MB | **{m['peak_host_ram_mb']:.1f} MB** | +{m['host_ram_delta_mb']:.1f} MB |",
            f"| **Model Checkpoint Size** | — | **{opt['checkpoint_size_mb']:.2f} MB** | (Serialized `.pt` weights) |",
            "",
            "## 4. Optimization & Convergence",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| **Initial Loss** | {opt['initial_loss']:.4e} |" if opt['initial_loss'] is not None else "| Initial Loss | — |",
            f"| **Final Loss** | {opt['final_loss']:.4e} |" if opt['final_loss'] is not None else "| Final Loss | — |",
            f"| **Best Checkpoint Step** | Step {opt['best_step']} (Loss: {opt['best_loss']:.4e}) |" if opt['best_step'] is not None else "| Best Step | — |",
            "",
        ])

        if p:
            lines.extend([
                "## 5. Inferred Flame Physical Parameters",
                "| Parameter | Ground Truth | Inferred | Relative Error (%) | Status |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ])
            for name, val in p.items():
                ref = val.get("true", 0.0)
                pred = val.get("inferred", 0.0)
                err = val.get("error_percent", 0.0)
                status = "PASS (<3%)" if err < 3.0 else ("ACCEPTABLE (<5%)" if err < 5.0 else "REVIEW")
                lines.append(f"| **{name}** | {ref:.4e} | **{pred:.4e}** | **{err:.2f}%** | {status} |")
            lines.append("")

        if fe:
            lines.extend([
                "## 6. Field Reconstruction Relative L2 Errors ($L_2\\text{RE}$)",
                "| Field Variable | Symbol | L2 Relative Error (%) |",
                "| :--- | :--- | :--- |",
            ])
            for name, err in fe.items():
                lines.append(f"| **{name}** | `{name}` | **{err:.3f}%** |")
            lines.append("")

        return "\n".join(lines)
