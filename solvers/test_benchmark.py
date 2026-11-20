"""Tests for solvers/benchmark.py: report arithmetic on synthetic runs with known answers, run planning and the
GPU-busy safeguard, and one real tiny end-to-end pass (CPU). Safe while a GPU run is active.
    PowerShell:  $env:CUDA_VISIBLE_DEVICES="-1"; $env:DDE_BACKEND="pytorch"
                 python -m unittest solvers.test_benchmark -v        (from the repo root)
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # must precede torch import
os.environ.setdefault("DDE_BACKEND", "pytorch")

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest

import numpy as np

from solvers import benchmark as B  # noqa: E402


# ------------------------------------------------------------------------------------ synthetic run folders
def write_run(root, case, name, seed, *, adam_steps, adam_wall, lbfgs=None, git="abc123", device="NVIDIA GPU",
              ea_err_curve, ea_true=100.0, lam_true=-1000.0):
    """ea_err_curve: list of (step, wall_s, pde_calls, Ea error %). Writes summary/run_config/progress."""
    engine, opt = {"baseline": ("orig", "adam"), "v1_adam": ("v1", "adam"), "v1_hybrid": ("v1", "hybrid")}[name]
    d = os.path.join(root, f"{case}_{engine}_{opt}_seed{seed}")
    os.makedirs(d)
    final_err = ea_err_curve[-1][3]
    summary = {"adam": {"steps": adam_steps, "wall_s": adam_wall}, "lbfgs": lbfgs,
               "param_columns": ["pCurv", "Ea1"], "param_true": [lam_true, ea_true],
               "inferred_params": {"Lambda": {"true": lam_true, "inferred": lam_true, "error_percent": 0.0},
                                   "Ea_1": {"true": ea_true, "inferred": ea_true * (1 + final_err / 100),
                                            "error_percent": final_err}}}
    json.dump(summary, open(os.path.join(d, "summary.json"), "w"))
    json.dump({"config": {"case": case, "engine": engine, "optimizer": opt, "seed": seed},
               "git": {"describe": git}, "device": device, "torch": "2.6.0"}, open(os.path.join(d, "run_config.json"), "w"))
    with open(os.path.join(d, "progress.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "wall_s", "pde_calls", "loss_train", "pCurv", "Ea1"])
        for st, t, c, e in ea_err_curve:
            w.writerow([st, t, c, 1.0, lam_true, ea_true * (1 + e / 100)])


class CostToThreshold(unittest.TestCase):
    def _run(self, errs):
        rows = [(i * 100, i * 10.0, i * 100, e) for i, e in enumerate(errs)]
        with tempfile.TemporaryDirectory() as t:
            write_run(t, "case3", "baseline", 1, adam_steps=100, adam_wall=70, ea_err_curve=rows)
            return B.load_runs(t)[0]

    def test_transient_dip_does_not_count(self):
        r = self._run([20, 4, 9, 6, 4.5, 4.0])  # dips to 4 at index 1, rises to 9, settles <=5 from index 4
        self.assertEqual(B.cost_to_threshold(r, "Ea1", 5.0), (400.0, 40.0, 400.0))

    def test_never_settles(self):
        self.assertIsNone(B.cost_to_threshold(self._run([20, 12, 9, 7, 6]), "Ea1", 5.0))

    def test_ends_above_threshold_after_dip(self):
        self.assertIsNone(B.cost_to_threshold(self._run([20, 4, 6]), "Ea1", 5.0))

    def test_settled_from_the_start(self):
        self.assertEqual(B.cost_to_threshold(self._run([2, 2, 1]), "Ea1", 5.0), (0.0, 0.0, 0.0))

    def test_unknown_parameter(self):
        self.assertIsNone(B.cost_to_threshold(self._run([2, 1]), "nope", 5.0))


class ReportArithmetic(unittest.TestCase):
    def test_tables_and_warnings(self):
        with tempfile.TemporaryDirectory() as t:
            curve_slow = [(0, 0, 0, 20), (500, 350, 600, 12), (1000, 700, 1200, 6), (1500, 1050, 1800, 4)]
            curve_fast = [(0, 0, 0, 20), (500, 100, 600, 12), (1000, 200, 1200, 4), (1500, 300, 1800, 2)]
            # baseline: 700 / 720 ms per step; v1_adam: 200 / 220; v1_hybrid: 100 / 120
            for seed, bw, vw, hw in ((42, 70, 20, 10), (43, 72, 22, 12)):
                write_run(t, "case3", "baseline", seed, adam_steps=100, adam_wall=bw, ea_err_curve=curve_slow)
                write_run(t, "case3", "v1_adam", seed, adam_steps=100, adam_wall=vw, ea_err_curve=curve_slow)
                write_run(t, "case3", "v1_hybrid", seed, adam_steps=100, adam_wall=hw,
                          lbfgs={"iterations": 100, "wall_s": 50.0, "pde_calls": 250}, ea_err_curve=curve_fast)
            path, warnings = B.build_report(t)
            text = open(path, encoding="utf-8").read()
            # latency: baseline median 710, v1_adam median 210 -> 3.38x (not < 200), hybrid median 110 -> 6.45x (yes)
            self.assertIn("| case3 | baseline | orig | adam | 710.0 (700.0 to 720.0) | n/a | no |", text)
            self.assertIn("| case3 | v1_adam | v1 | adam | 210.0 (200.0 to 220.0) | 3.38x | no |", text)
            self.assertIn("| case3 | v1_hybrid | v1 | hybrid | 110.0 (100.0 to 120.0) | 6.45x | yes |", text)
            # L-BFGS phase: 250 PDE calls / 100 iterations = 2.50; 50 s / 100 = 500 ms/iteration
            self.assertIn("2.50", text)
            self.assertIn("500.0", text)
            # cost to <=5 % (Ea1): the slow curve settles at step 1500 (4 %), the fast one at step 1000 (4 %)
            self.assertIn("1000 / 200.0 s / 1200", text)   # hybrid reaches <=5 % at step 1000
            self.assertIn("1500 / 1050.0 s / 1800", text)  # baseline reaches <=5 % only at step 1500
            self.assertTrue(os.path.exists(os.path.join(t, "benchmark_summary.json")))
            self.assertTrue(os.path.exists(os.path.join(t, "benchmark_error_curves.png")))
            self.assertEqual(warnings, [])  # 2 seeds, GPU, clean git: nothing to warn about

    def test_warnings_cpu_dirty_single_seed(self):
        with tempfile.TemporaryDirectory() as t:
            c = [(0, 0, 0, 20), (100, 10, 100, 4)]
            write_run(t, "case3", "baseline", 42, adam_steps=100, adam_wall=70, ea_err_curve=c,
                      git="abc-dirty", device="CPU")
            _, warnings = B.build_report(t)
            joined = " ".join(warnings)
            self.assertIn("CPU", joined)
            self.assertIn("dirty", joined)
            self.assertIn("single seed", joined)


class RunPlanning(unittest.TestCase):
    def _plan(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            B.main(argv)
        return buf.getvalue()

    def test_dry_run_rotates_order_and_passes_options(self):
        with tempfile.TemporaryDirectory() as t:
            out = self._plan(["run", "--case", "case3", "--seeds", "42", "43", "--out-root", t, "--dry-run",
                              "--allow-cpu", "--n-iter", "1234", "--lbfgs-maxiter", "777"])
        cmds = [l.strip() for l in out.splitlines() if l.strip().startswith(sys.executable)
                or "fast_pinn.py" in l]
        self.assertEqual(len(cmds), 6)
        engines_opt = [(c.split("--engine ")[1].split()[0], c.split("--optimizer ")[1].split()[0]) for c in cmds]
        self.assertEqual(engines_opt[0], ("orig", "adam"))            # seed 42 starts with the baseline
        self.assertEqual(engines_opt[3], ("v1", "adam"))              # seed 43 starts with the next config (rotated)
        self.assertIn("--n-iter 1234", cmds[0])
        self.assertIn("--lbfgs-maxiter 777", [c for c in cmds if "hybrid" in c][0])
        self.assertNotIn("--n-iter", [c for c in cmds if "hybrid" in c][0])
        self.assertEqual(sum(1 for c in cmds if "--seed 43" in c), 3)

    def test_configs_flag_selects_and_validates(self):
        with tempfile.TemporaryDirectory() as t:
            out = self._plan(["run", "--case", "case3", "--seeds", "42", "43", "--out-root", t, "--dry-run",
                              "--allow-cpu", "--configs", "v1_adam", "baseline"])
            cmds = [l for l in out.splitlines() if "fast_pinn.py" in l]
            self.assertEqual(len(cmds), 4)                       # 2 configs x 2 seeds
            self.assertFalse(any("hybrid" in c for c in cmds))   # v1_hybrid not selected
            first_seed = [c.split("--engine ")[1].split()[0] for c in cmds[:2]]
            second_seed = [c.split("--engine ")[1].split()[0] for c in cmds[2:]]
            self.assertEqual(first_seed, ["orig", "v1"])         # kept in CONFIGS order for seed 42
            self.assertEqual(second_seed, ["v1", "orig"])        # rotated for seed 43
            with self.assertRaises(SystemExit):
                self._plan(["run", "--case", "case3", "--out-root", t, "--dry-run", "--allow-cpu",
                            "--configs", "nonsense"])

    def test_refuses_without_gpu_unless_allowed(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(SystemExit) as cm:
                self._plan(["run", "--case", "case3", "--out-root", t, "--dry-run"])
        self.assertIn("No CUDA device", str(cm.exception))

    def test_refuses_while_another_training_process_runs_on_gpu(self):
        orig_gpu, orig_comp = B._gpu_visible, B._competing_processes
        try:
            B._gpu_visible = lambda: True
            B._competing_processes = lambda: [(1234, "python main_ctf_pre_inv.py --n_iter 50000")]
            with tempfile.TemporaryDirectory() as t:
                with self.assertRaises(SystemExit) as cm:
                    self._plan(["run", "--case", "case3", "--out-root", t, "--dry-run"])
                self.assertIn("pid 1234", str(cm.exception))
                out = self._plan(["run", "--case", "case3", "--out-root", t, "--dry-run", "--force"])  # override works
                self.assertIn("fast_pinn.py", out)
        finally:
            B._gpu_visible, B._competing_processes = orig_gpu, orig_comp


class EndToEndTiny(unittest.TestCase):
    def test_case1_run_then_report(self):
        with tempfile.TemporaryDirectory() as t:
            B.main(["run", "--case", "case1", "--seeds", "42", "--out-root", t, "--allow-cpu", "--n-iter", "5",
                    "--adam-steps", "5", "--lbfgs-maxiter", "10", "--iter-per-step", "5"])
            runs = B.load_runs(t)
            self.assertEqual({(r["engine"], r["optimizer"]) for r in runs}, {("orig", "adam"), ("orig", "hybrid")})
            for r in runs:
                self.assertIsNotNone(r["progress"])
                self.assertEqual(r["summary"]["adam"]["steps"], 5)
            path, warnings = B.build_report(t)
            text = open(path, encoding="utf-8").read()
            self.assertIn("| case1 | baseline |", text)
            self.assertIn("| case1 | orig_hybrid |", text)
            self.assertTrue(any("CPU" in w for w in warnings))


if __name__ == "__main__":
    unittest.main()
