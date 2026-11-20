"""Resumable training for DeepXDE (PyTorch backend): survive a hard kill, a shutdown or a crash.

Why this exists
    DeepXDE's own checkpoint (``Model.save``) holds only network weights and optimizer state. A run killed at step
    17,600 of 50,000 cannot continue from it: the learning-rate schedule, the external variables (pCurv, E_a), the step
    counter, the random-number state, the current collocation points, the loss history and the callbacks' counters are
    all lost. This module saves all of them and puts them back.

What is saved (every ``period`` steps, atomically, previous generation kept)
    network, optimizer, lr scheduler, external variables, iteration/step, Python/NumPy/torch/CUDA RNG, the cached
    training points of ``dde.data.PDE``, loss history, best-loss bookkeeping, and the counters of ModelCheckpoint /
    PDEPointResampler / VariableSaver.

What a resume does NOT claim
    * Bit-identical results are proven on CPU (see test_resume.py). On a GPU, kernels can be non-deterministic, so a
      resumed run is statistically equivalent, not bitwise equal.
    * Only the Adam phase is resumable. L-BFGS history is not restored (a kill during L-BFGS restarts it from the
      post-Adam state; see fast_pinn).
    * ``profiling_metrics.json`` of a resumed run covers the final segment only (latency numbers from a resumed run must
      not be used as the headline benchmark).

Files live in ``<run_dir>/resume/`` (outside ``models/``: the post-processing scripts list ``models/`` to find the
best checkpoint).

Operational: create a file named ``STOP`` in the run folder. The run then saves its state and stops at the very next
step (it does not wait for the next checkpoint period), which makes it the clean way to pause before a shutdown.
A hard kill is also safe: at most ``period`` steps are lost.
"""
import copy
import csv
import hashlib
import json
import os
import random
import subprocess
import time

import deepxde as dde
import numpy as np
import torch

from utils.callbacks_modi import VariableSaver

STATE_NAME = "resume_state.pt"
PREV_NAME = "resume_state.prev.pt"
LOG_NAME = "resume_log.json"
STOP_NAME = "STOP"
FORMAT_VERSION = 1

# attributes of the standard callbacks that decide when they act next
_CALLBACK_ATTRS = {
    "ModelCheckpoint": ("epochs_since_last_save", "best"),
    "PDEPointResampler": ("epochs_since_last_resample",),
    "VariableSaver": ("epochs_since_last", "value_history"),
    "ResumableVariableSaver": ("epochs_since_last", "value_history"),
}
_DATA_ATTRS = ("train_x_all", "train_x_bc", "train_x", "train_y", "train_aux_vars", "num_bcs")


# ------------------------------------------------------------------------------------------------ provenance
def code_fingerprint(root, subdirs=("solvers", "utils", os.path.join("counterflow_prem", "src"))):
    """sha256 over the contents of every .py file below ``subdirs`` (sorted), so a resume can tell that the code
    changed between segments. Not a security feature."""
    h = hashlib.sha256()
    for sub in subdirs:
        base = os.path.join(root, sub)
        for dp, dn, fn in os.walk(base):
            dn[:] = sorted(d for d in dn if d not in ("__pycache__", "results", "runs"))
            for name in sorted(fn):
                if name.endswith(".py"):
                    p = os.path.join(dp, name)
                    h.update(os.path.relpath(p, root).replace("\\", "/").encode())
                    with open(p, "rb") as f:
                        h.update(f.read())
    return h.hexdigest()[:16]


def git_describe(root):
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty"], cwd=root, capture_output=True, text=True,
                              timeout=20).stdout.strip() or None
    except Exception:
        return None


# ------------------------------------------------------------------------------------------------ files
def resume_dir(run_dir):
    return os.path.join(run_dir, "resume")


def find_state(run_dir):
    """Newest readable state file, or None. Falls back to the previous generation if the newest is unreadable."""
    for name in (STATE_NAME, PREV_NAME):
        p = os.path.join(resume_dir(run_dir), name)
        if os.path.exists(p):
            try:
                _load(p)
                return p
            except Exception as e:  # truncated by a power cut mid-write
                print(f"[resume] {p} unreadable ({type(e).__name__}); trying the previous generation")
    return None


def _load(path):
    # Our own file (contains numpy arrays and RNG tuples), so full unpickling is needed. Never load a state file from
    # an untrusted source.
    return torch.load(path, map_location="cpu", weights_only=False)


def _atomic_save(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    if os.path.exists(path):
        os.replace(path, os.path.join(os.path.dirname(path), PREV_NAME))
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ the callback
class ResumeCheckpoint(dde.callbacks.Callback):
    """Save the full training state every ``period`` iterations. Put it LAST in the callback list so every other
    callback has already finished its work for the current step when the snapshot is taken.

    tracked: dict name -> callback whose counters must survive (model_saver, resampler, var_saver ...).
    """

    def __init__(self, run_dir, model, ext_vars, tracked=None, period=500, meta=None):
        super().__init__()
        self.run_dir = run_dir
        self.ext_vars = list(ext_vars)
        self.tracked = dict(tracked or {})
        self.period = int(period)
        self.meta = dict(meta or {})
        self.path = os.path.join(resume_dir(run_dir), STATE_NAME)
        self.n_saved = 0
        self._model_ref = model
        self._die_at = int(os.environ["RESUME_TEST_DIE_AT"]) if os.environ.get("RESUME_TEST_DIE_AT") else None

    def snapshot(self):
        m = self._model_ref
        ts = m.train_state
        data = m.data
        lh = m.losshistory
        state = {
            "version": FORMAT_VERSION,
            "iteration": int(ts.iteration), "step": int(ts.step),
            "net": m.net.state_dict(),
            "opt": m.opt.state_dict(),
            "sched": m.lr_scheduler.state_dict() if m.lr_scheduler is not None else None,
            "ext_vars": [v.detach().cpu().clone() for v in self.ext_vars],
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available()
                    and torch.cuda.device_count() > 0 else None},
            "data": {a: copy.deepcopy(getattr(data, a, None)) for a in _DATA_ATTRS},
            "losshistory": {"steps": list(lh.steps), "loss_train": copy.deepcopy(lh.loss_train),
                            "loss_test": copy.deepcopy(lh.loss_test), "metrics_test": copy.deepcopy(lh.metrics_test)},
            "best": {"best_step": ts.best_step, "best_loss_train": ts.best_loss_train,
                     "best_loss_test": ts.best_loss_test},
            "callbacks": {name: {a: copy.deepcopy(getattr(cb, a)) for a in _CALLBACK_ATTRS.get(type(cb).__name__, ())
                                 if hasattr(cb, a)} for name, cb in self.tracked.items()},
            "meta": {**self.meta, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")},
        }
        return state

    def save(self):
        _atomic_save(self.snapshot(), self.path)
        self.n_saved += 1

    def on_train_begin(self):
        k = getattr(self._model_ref, "_resume_dedupe_step", None)
        lh = self._model_ref.losshistory
        if k is not None and len(lh.steps) >= 2 and lh.steps[-1] == k and lh.steps[-2] == k:
            for lst in (lh.steps, lh.loss_train, lh.loss_test, lh.metrics_test):
                lst.pop()  # keep the entry that was recorded in the original trajectory
        self._model_ref._resume_dedupe_step = None

    def on_epoch_end(self):
        it = int(self._model_ref.train_state.iteration)
        stop =os.path.exists(os.path.join(self.run_dir, STOP_NAME))
        if self.period > 0 and (it % self.period == 0 or stop):
            self.save()
        if stop:
            print(f"[resume] STOP file found: state saved at iteration {it}, stopping. Resume with --resume.")
            self._model_ref.stop_training = True
        if self._die_at is not None and it == self._die_at:  # test hook: a real hard kill, no cleanup, no flush
            os._exit(137)

    def on_train_end(self):
        if self.period > 0:
            self.save()


class ResumableVariableSaver(VariableSaver):
    """VariableSaver that does not write a second CSV header when it continues an existing file."""

    def __init__(self, var_dict, scale_dict, period=1, filename=None, header_exists=False):
        if not header_exists:
            super().__init__(var_dict, scale_dict, period=period, filename=filename)
            return
        dde.callbacks.Callback.__init__(self)
        self.var_dict, self.scale_dict, self.period, self.filename = var_dict, scale_dict, period, filename
        self.value_dict, self.value_history, self.epochs_since_last = {}, [], 0


# ------------------------------------------------------------------------------------------------ restore
def prepare_run_dir(run_dir, iteration):
    """Remove everything the killed segment wrote beyond the checkpoint, so the continued run is one trajectory."""
    removed = []
    models = os.path.join(run_dir, "models")
    if os.path.isdir(models):
        for name in os.listdir(models):
            if name.startswith("model_better-") and name.endswith(".pt"):
                if int(name.split("-")[1][:-3]) > iteration:
                    os.remove(os.path.join(models, name))
                    removed.append(name)
    csv_path = os.path.join(run_dir, "parameters_history.csv")
    n_dropped = 0
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            rows = list(csv.reader(f))
        keep = [r for r in rows[:1]]  # header
        for r in rows[1:]:
            if r and float(r[0]) < iteration:  # the row at ``iteration`` is rewritten by the resumed run
                keep.append(r)
            else:
                n_dropped += 1
        with open(csv_path, "w", newline="") as f:
            csv.writer(f).writerows(keep)
    return {"removed_checkpoints": removed, "dropped_csv_rows": n_dropped}


def restore(model, state_or_path, ext_vars, tracked=None, root=None):
    """Put a saved state back into a model that has just been compiled with the same network, data and callbacks.
    Returns the iteration to continue from. The caller then trains for ``n_total - iteration`` more steps and passes
    ``model_restore_path=None`` (a restore path would overwrite what is restored here)."""
    st = state_or_path if isinstance(state_or_path, dict) else _load(state_or_path)
    if st.get("version") != FORMAT_VERSION:
        raise ValueError(f"unsupported resume-state version {st.get('version')}")
    model.net.load_state_dict(st["net"])
    model.opt.load_state_dict(st["opt"])
    if st["sched"] is not None:
        if model.lr_scheduler is None:
            raise ValueError("saved state has an lr scheduler but the compiled model has none (different decay)")
        model.lr_scheduler.load_state_dict(st["sched"])
    if len(ext_vars) != len(st["ext_vars"]):
        raise ValueError("number of external variables differs from the saved state")
    with torch.no_grad():
        for v, s in zip(ext_vars, st["ext_vars"]):
            v.copy_(s.to(v.device, v.dtype))

    k = st["iteration"]
    model.train_state.iteration, model.train_state.step = k, st["step"]
    for a, v in st["best"].items():
        setattr(model.train_state, a, v)
    lh = st["losshistory"]
    keep = [i for i, s in enumerate(lh["steps"]) if s <= k]
    # train() evaluates once more at ``k`` before its first step, on the already-resampled points, which would put a
    # second, different entry at step ``k``. ResumeCheckpoint.on_train_begin drops that duplicate.
    model._resume_dedupe_step = k if any(lh["steps"][i] == k for i in keep) else None
    model.losshistory.steps = [lh["steps"][i] for i in keep]
    model.losshistory.loss_train = [lh["loss_train"][i] for i in keep]
    model.losshistory.loss_test = [lh["loss_test"][i] for i in keep]
    model.losshistory.metrics_test = [lh["metrics_test"][i] for i in keep]
    for a, v in st["data"].items():
        setattr(model.data, a, copy.deepcopy(v))
    for name, attrs in st["callbacks"].items():
        cb = (tracked or {}).get(name)
        if cb is None:
            raise ValueError(f"saved state tracks callback {name!r} but the resumed run does not provide it")
        for a, v in attrs.items():
            setattr(cb, a, copy.deepcopy(v))
    rng = st["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None and torch.cuda.is_available() and torch.cuda.device_count() > 0:
        torch.cuda.set_rng_state_all(rng["cuda"])
    return k


def log_resume(run_dir, iteration, state, root=None, extra=None):
    """Append a provenance record; warns loudly when the code differs from the segment that wrote the state."""
    meta = state.get("meta", {}) if isinstance(state, dict) else {}
    now = {"resumed_at": time.strftime("%Y-%m-%d %H:%M:%S"), "from_iteration": int(iteration),
           "state_saved_at": meta.get("saved_at"), "code_fingerprint": code_fingerprint(root) if root else None,
           "git": git_describe(root) if root else None, **(extra or {})}
    then = meta.get("code_fingerprint")
    now["code_changed_since_state"] = bool(then and now["code_fingerprint"] and then != now["code_fingerprint"])
    if now["code_changed_since_state"]:
        print("[resume] WARNING: the code differs from the segment that wrote this state "
              f"({then} -> {now['code_fingerprint']}). The run is no longer one clean trajectory; say so in the report.")
    path = os.path.join(run_dir, LOG_NAME)
    log = json.load(open(path)) if os.path.exists(path) else []
    log.append(now)
    with open(path, "w") as f:
        json.dump(log, f, indent=2)
    return now
