"""Tests for solvers/resume.py (CPU only; safe while a GPU job runs).

The strong claim under test: a run that is stopped at step k and resumed from its saved state ends in exactly the same
state as an uninterrupted run (weights, external variable, lr, CSV rows, loss history, collocation points).
    PowerShell:  $env:CUDA_VISIBLE_DEVICES="-1"; $env:DDE_BACKEND="pytorch"
                 python -m unittest solvers.test_resume -v          (from the repo root)
"""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # must precede torch import
os.environ.setdefault("DDE_BACKEND", "pytorch")

import csv
import json
import shutil
import subprocess
import sys
import tempfile
import unittest

import deepxde as dde
import numpy as np
import torch

torch.set_num_threads(1)

from solvers import resume as R  # noqa: E402
from solvers.fast_pinn import ROOT  # noqa: E402

EXTRA = "pCurv"  # name of the single external variable of the toy problem
N_TOTAL, PERIOD, DISPLAY = 40, 10, 10


def build_toy(run_dir, seed=0, resumable_saver=False):
    """y' = -k y with an inferred k; observations from y = exp(-2x). Decay every 3 steps so the lr visibly changes."""
    dde.config.real.set_float64()
    torch.manual_seed(seed)
    np.random.seed(seed)
    k = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    geom = dde.geometry.Interval(0, 1)
    obs_x = np.linspace(0, 1, 6)[:, None]
    ob = dde.icbc.PointSetBC(obs_x, np.exp(-2 * obs_x), component=0)

    def pde(x, y):
        return dde.grad.jacobian(y, x) + k * y

    data = dde.data.PDE(geom, pde, [ob], num_domain=20, num_boundary=0, train_distribution="pseudo", num_test=10)
    net = dde.nn.FNN([1, 8, 8, 1], "tanh", "Glorot normal")
    model = dde.Model(data, net)
    model.compile("adam", 1e-2, decay=("step", 3, 0.5), external_trainable_variables=[k])
    os.makedirs(os.path.join(run_dir, "models"), exist_ok=True)
    csv_path = os.path.join(run_dir, "parameters_history.csv")
    header_exists = os.path.exists(csv_path)
    if resumable_saver:
        vs = R.ResumableVariableSaver({EXTRA: k}, {EXTRA: 1.0}, period=PERIOD, filename=csv_path,
                                      header_exists=header_exists)
    else:
        vs = R.VariableSaver({EXTRA: k}, {EXTRA: 1.0}, period=PERIOD, filename=csv_path)
    ms = dde.callbacks.ModelCheckpoint(os.path.join(run_dir, "models", "model_better"), save_better_only=True,
                                       period=PERIOD)
    rs = dde.callbacks.PDEPointResampler(period=4)  # not a divisor of PERIOD: its counter is mid-cycle at a save
    tracked = {"model_saver": ms, "resampler": rs, "var_saver": vs}
    rc = R.ResumeCheckpoint(run_dir, model, [k], tracked=tracked, period=PERIOD, meta={"code_fingerprint": "x"})
    return model, k, [ms, rs, vs, rc], tracked, rc


class _Killed(Exception):
    pass


class _Killer(dde.callbacks.Callback):
    """In-process stand-in for a kill: abort at an iteration without any of the normal end-of-training handling
    (the subprocess test below does the real os._exit)."""

    def __init__(self, at):
        super().__init__()
        self.at = at

    def on_epoch_end(self):
        if self.model.train_state.iteration == self.at:
            raise _Killed()


def fresh_run(run_dir, n=N_TOTAL, stop_after=None):
    model, k, cbs, tracked, rc = build_toy(run_dir)
    if stop_after:
        cbs = cbs + [_Killer(stop_after)]
    try:
        model.train(iterations=n, display_every=DISPLAY, callbacks=cbs)
    except _Killed:
        pass
    return model, k


def resumed_run(run_dir, n=N_TOTAL, skip_scheduler=False, skip_rng=False):
    path = R.find_state(run_dir)
    assert path, "no state"
    st = R._load(path)
    info = R.prepare_run_dir(run_dir, st["iteration"])
    model, k, cbs, tracked, rc = build_toy(run_dir, seed=123, resumable_saver=True)  # different seed: restore must win
    if skip_scheduler:
        st = dict(st, sched=None)
        model.lr_scheduler = None  # negative control: pretend the scheduler state was never restored
    if skip_rng:
        st = dict(st, rng={**st["rng"], "numpy": np.random.get_state(), "torch": torch.get_rng_state()})
    it = R.restore(model, st, [k], tracked=tracked)
    model.train(iterations=n - it, display_every=DISPLAY, callbacks=cbs, model_restore_path=None)
    return model, k, it, info


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.reader(f))


class StateIsComplete(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.t, ignore_errors=True)

    def _compare(self, ref_dir, res_dir, m_ref, k_ref, m_res, k_res, check_lr=True):
        for (n1, p1), (n2, p2) in zip(m_ref.net.state_dict().items(), m_res.net.state_dict().items()):
            torch.testing.assert_close(p2, p1, rtol=0, atol=0, msg=f"weights differ at {n1}")
        self.assertEqual(k_res.item(), k_ref.item(), "external variable differs")
        if check_lr:
            self.assertEqual(m_res.opt.param_groups[0]["lr"], m_ref.opt.param_groups[0]["lr"], "lr differs")
        self.assertEqual(m_res.train_state.iteration, m_ref.train_state.iteration)
        np.testing.assert_array_equal(m_res.data.train_x_all, m_ref.data.train_x_all, err_msg="collocation points")
        self.assertEqual(read_csv(os.path.join(res_dir, "parameters_history.csv")),
                         read_csv(os.path.join(ref_dir, "parameters_history.csv")), "parameters_history.csv differs")
        self.assertEqual(sorted(os.listdir(os.path.join(res_dir, "models"))),
                         sorted(os.listdir(os.path.join(ref_dir, "models"))), "set of model_better files differs")
        a, b = m_ref.losshistory, m_res.losshistory
        self.assertEqual(list(b.steps), list(a.steps))
        np.testing.assert_array_equal(np.array(b.loss_train), np.array(a.loss_train))

    def test_resume_equals_uninterrupted(self):
        ref, run = os.path.join(self.t, "ref"), os.path.join(self.t, "run")
        m_ref, k_ref = fresh_run(ref)
        # "kill": train only 25 steps (saves exist at 10 and 20), throw everything away, resume from the files
        fresh_run(run, stop_after=25)
        shutil.rmtree(os.path.join(run, "resume", R.PREV_NAME), ignore_errors=True)
        m_res, k_res, it, info = resumed_run(run)
        self.assertEqual(it, 20, "must resume from the last save before the kill")
        self._compare(ref, run, m_ref, k_ref, m_res, k_res)

    def test_stale_files_from_killed_segment_are_removed(self):
        run = os.path.join(self.t, "run")
        fresh_run(run, stop_after=25)
        st = R._load(R.find_state(run))
        # fake a stale checkpoint from beyond the save point
        open(os.path.join(run, "models", "model_better-9999.pt"), "wb").close()
        info = R.prepare_run_dir(run, st["iteration"])
        self.assertIn("model_better-9999.pt", info["removed_checkpoints"])
        self.assertFalse(os.path.exists(os.path.join(run, "models", "model_better-9999.pt")))
        rows = read_csv(os.path.join(run, "parameters_history.csv"))
        self.assertEqual(sum(1 for r in rows if r and r[0] == "epoch"), 1)
        self.assertTrue(all(float(r[0]) < st["iteration"] for r in rows[1:]))

    def test_no_second_csv_header_after_resume(self):
        run = os.path.join(self.t, "run")
        fresh_run(run, stop_after=25)
        resumed_run(run)
        rows = read_csv(os.path.join(run, "parameters_history.csv"))
        self.assertEqual(sum(1 for r in rows if r and r[0] == "epoch"), 1)
        epochs = [float(r[0]) for r in rows[1:]]
        self.assertEqual(epochs, sorted(set(epochs)), "rows duplicated or out of order")

    def test_negative_control_missing_scheduler_is_detected(self):
        """If the lr schedule were not restored the comparison must fail (it is what the test is for)."""
        ref, run = os.path.join(self.t, "ref"), os.path.join(self.t, "run")
        m_ref, k_ref = fresh_run(ref)
        fresh_run(run, stop_after=25)
        m_res, k_res, _, _ = resumed_run(run, skip_scheduler=True)
        with self.assertRaises(AssertionError):
            self._compare(ref, run, m_ref, k_ref, m_res, k_res)

    def test_negative_control_missing_rng_is_detected(self):
        ref, run = os.path.join(self.t, "ref"), os.path.join(self.t, "run")
        m_ref, k_ref = fresh_run(ref)
        fresh_run(run, stop_after=25)
        m_res, k_res, _, _ = resumed_run(run, skip_rng=True)
        with self.assertRaises(AssertionError):
            self._compare(ref, run, m_ref, k_ref, m_res, k_res)

    def test_truncated_newest_state_falls_back_to_previous(self):
        run = os.path.join(self.t, "run")
        fresh_run(run, stop_after=25)  # saves at 10 and 20 -> newest=20, prev=10
        newest = os.path.join(run, "resume", R.STATE_NAME)
        with open(newest, "r+b") as f:
            f.truncate(100)  # a power cut mid-write
        path = R.find_state(run)
        self.assertTrue(path.endswith(R.PREV_NAME))
        self.assertEqual(R._load(path)["iteration"], 10)

    def test_stop_file_saves_at_once_and_stops(self):
        run = os.path.join(self.t, "run")
        model, k, cbs, tracked, rc = build_toy(run)
        open(os.path.join(run, R.STOP_NAME), "w").close()
        model.train(iterations=N_TOTAL, display_every=DISPLAY, callbacks=cbs)
        self.assertEqual(R._load(R.find_state(run))["iteration"], 1)  # stopped after the first step, state saved

    def test_log_resume_flags_changed_code(self):
        run = os.path.join(self.t, "run")
        os.makedirs(run)
        rec = R.log_resume(run, 20, {"meta": {"code_fingerprint": "old", "saved_at": "t"}}, root=ROOT)
        self.assertTrue(rec["code_changed_since_state"])
        rec2 = R.log_resume(run, 30, {"meta": {"code_fingerprint": rec["code_fingerprint"], "saved_at": "t"}},
                            root=ROOT)
        self.assertFalse(rec2["code_changed_since_state"])
        self.assertEqual(len(json.load(open(os.path.join(run, R.LOG_NAME)))), 2)


class HardKillSubprocess(unittest.TestCase):
    """A real hard kill (os._exit mid-training, no cleanup), resumed in a new process, versus an uninterrupted run."""

    SCRIPT = (
        "import os,sys\n"
        "os.environ['CUDA_VISIBLE_DEVICES']='-1'; os.environ['DDE_BACKEND']='pytorch'\n"
        "sys.path.insert(0, {root!r})\n"
        "import torch; torch.set_num_threads(1)\n"
        "from solvers import test_resume as T, resume as R\n"
        "run={run!r}\n"
        "if {resume}:\n"
        "    m,k,it,info=T.resumed_run(run)\n"
        "else:\n"
        "    T.fresh_run(run)\n"
        "    m=None\n"
        "import json\n"
        "json.dump({{'done':True}}, open(os.path.join(run,'done.json'),'w'))\n"
    )

    def _run(self, run, resume, die_at=None):
        env = dict(os.environ)
        env.pop("RESUME_TEST_DIE_AT", None)
        if die_at:
            env["RESUME_TEST_DIE_AT"] = str(die_at)
        return subprocess.run([sys.executable, "-c", self.SCRIPT.format(root=ROOT, run=run, resume=resume)],
                              env=env, capture_output=True, text=True, timeout=300, cwd=ROOT)

    def test_kill_then_resume_matches_uninterrupted(self):
        t = tempfile.mkdtemp()
        try:
            ref, run = os.path.join(t, "ref"), os.path.join(t, "run")
            self.assertEqual(self._run(ref, False).returncode, 0)
            r = self._run(run, False, die_at=27)
            self.assertEqual(r.returncode, 137, r.stderr[-800:])          # died hard
            self.assertFalse(os.path.exists(os.path.join(run, "done.json")))
            self.assertEqual(R._load(R.find_state(run))["iteration"], 20)
            r = self._run(run, True)
            self.assertEqual(r.returncode, 0, r.stderr[-1500:])
            self.assertEqual(read_csv(os.path.join(run, "parameters_history.csv")),
                             read_csv(os.path.join(ref, "parameters_history.csv")))
            self.assertEqual(sorted(os.listdir(os.path.join(run, "models"))),
                             sorted(os.listdir(os.path.join(ref, "models"))))
            # final states equal bit for bit (the last saved state is written at train end by both runs)
            a, b = R._load(os.path.join(ref, "resume", R.STATE_NAME)), R._load(os.path.join(run, "resume", R.STATE_NAME))
            for key in a["net"]:
                torch.testing.assert_close(b["net"][key], a["net"][key], rtol=0, atol=0)
            torch.testing.assert_close(b["ext_vars"][0], a["ext_vars"][0], rtol=0, atol=0)
            self.assertEqual(b["iteration"], a["iteration"])
        finally:
            shutil.rmtree(t, ignore_errors=True)


class MainScriptHardKill(unittest.TestCase):
    """The real Case 3 baseline script (counterflow_prem/src/main_ctf_pre_inv.py): hard-kill at step 110, resume with
    --resume, compare with an uninterrupted run of the same length. ~3 minutes on one CPU thread."""

    SRC = os.path.join(ROOT, "counterflow_prem", "src")
    N_S1, N_ITER, DIE = 5, 120, 110

    def _main(self, results_root, extra, die_at=None):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", DDE_BACKEND="pytorch", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
        env.pop("RESUME_TEST_DIE_AT", None)
        if die_at:
            env["RESUME_TEST_DIE_AT"] = str(die_at)
        cmd = [sys.executable, "main_ctf_pre_inv.py", "--n_iter_s1", str(self.N_S1), "--n_iter", str(self.N_ITER),
               "--seed", "42", "--ckpt_period", "100", "--results_root", results_root, *extra]
        return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1500, cwd=self.SRC,
                              encoding="utf-8", errors="replace")

    @staticmethod
    def _run_folder(results_root):
        hits = []
        for dp, dn, fn in os.walk(results_root):
            if "parameters_history.csv" in fn:
                hits.append(dp)
        assert len(hits) == 1, hits
        return hits[0]

    def test_baseline_script_kill_and_resume(self):
        t = tempfile.mkdtemp()
        try:
            ref_root, run_root = os.path.join(t, "ref"), os.path.join(t, "run")
            r = self._main(ref_root, [])
            self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-2500:])
            r = self._main(run_root, [], die_at=self.DIE)
            self.assertEqual(r.returncode, 137, (r.stdout + r.stderr)[-2500:])
            run = self._run_folder(run_root)
            self.assertEqual(R._load(R.find_state(run))["iteration"], 100)
            # a stale checkpoint from beyond the save point must disappear on resume
            open(os.path.join(run, "models", "model_better-110.pt"), "wb").close()
            r = self._main(run_root, ["--resume", run])
            self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-2500:])
            self.assertIn("[resume] continuing", r.stdout)
            ref = self._run_folder(ref_root)
            self.assertEqual(read_csv(os.path.join(run, "parameters_history.csv")),
                             read_csv(os.path.join(ref, "parameters_history.csv")))
            models = lambda d: sorted(f for f in os.listdir(os.path.join(d, "models")))  # noqa: E731
            self.assertEqual(models(run), models(ref))
            a, b = R._load(os.path.join(ref, "resume", R.STATE_NAME)), R._load(os.path.join(run, "resume", R.STATE_NAME))
            self.assertEqual((a["iteration"], b["iteration"]), (self.N_ITER, self.N_ITER))
            for key in a["net"]:
                torch.testing.assert_close(b["net"][key], a["net"][key], rtol=0, atol=0)
            for x, y in zip(a["ext_vars"], b["ext_vars"]):
                torch.testing.assert_close(y, x, rtol=0, atol=0)
            self.assertEqual(a["sched"], b["sched"])
            log = json.load(open(os.path.join(run, R.LOG_NAME)))
            self.assertEqual(log[0]["from_iteration"], 100)
            self.assertFalse(log[0]["code_changed_since_state"])
        finally:
            shutil.rmtree(t, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
