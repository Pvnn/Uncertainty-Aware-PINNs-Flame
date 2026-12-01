"""Module 2.2: hybrid Adam -> L-BFGS (strong-Wolfe) trainer for DeepXDE PINN models.

Schedule
    The caller's Stage 1 (data-only warmup, e.g. 5,000 Adam steps) is unchanged and happens before this function.
    ``train_hybrid`` covers the physics-informed stage ("Stage 2"):
        1. Adam for ``adam_steps`` (default 500) with the paper's schedule lr = 1e-3 * 0.95**floor(k/1000);
        2. an automatic switch to L-BFGS with strong-Wolfe line search (fresh ``compile("L-BFGS")``).

DeepXDE 1.15.1 behaviours this module deals with explicitly (found by reading the source)
    * ``dde.optimizers.set_LBFGS_options`` does NOT update ``iter_per_step`` / ``fun_per_step``; those are computed
      once at import (min(1000, default maxiter)). Without an override every ``opt.step`` runs up to 1000 iterations,
      whatever ``maxiter`` says. We set both explicitly, after ``set_LBFGS_options`` and before ``compile``.
    * Callbacks (parameter logger, checkpointing, point resampler) fire once per OUTER loop, i.e. once per
      ``iter_per_step`` L-BFGS iterations, so ``iter_per_step`` sets the logging granularity of the L-BFGS phase.
    * ``train(iterations=...)`` is ignored for L-BFGS; the budget is ``maxiter`` (total inner iterations).
    * The L-BFGS loop calls ``data.train_next_batch`` each outer loop; with a resampler callback the objective would
      change between outer loops and invalidate the curvature history. Any ``PDEPointResampler`` is therefore
      REMOVED from the callback list for the L-BFGS phase (collocation points are frozen at their last Adam sample).
    * ``model_restore_path`` is applied to the Adam phase only; passing it to the L-BFGS ``train`` would roll the
      network back.
    * Each ``opt.step`` begins with one extra closure evaluation, so a small ``iter_per_step`` has a small overhead.
    * The network checkpoint does not contain external variables (e.g. Lambda, E_a). Report the final iterate; do not
      "restore the best checkpoint" after L-BFGS.

Cost accounting
    One L-BFGS iteration can cost several closure evaluations (line search), so iteration counts flatter L-BFGS.
    ``EvalCounter`` wraps the PDE function and counts calls; the returned summary reports wall-clock and PDE calls
    per phase. (A call count includes the extra train/test evaluations ``Model._test`` makes when it logs, so use it
    as a relative cost measure together with wall-clock, not as an exact closure-evaluation count.)
"""
import time
from dataclasses import dataclass

import deepxde as dde
from deepxde.optimizers import config as _opt_config


class EvalCounter:
    """Wrap a PDE function ``f(x, outputs)`` and count calls. Pass ``counter.wrap(f)`` to ``dde.data.PDE``."""

    def __init__(self):
        self.n = 0

    def wrap(self, fn):
        def counted(x, outputs):
            self.n += 1
            return fn(x, outputs)

        return counted


class ProgressLogger(dde.callbacks.Callback):
    """Record (step, wall-clock, PDE calls, loss, physical parameter values) during training.

    Gives the benchmark true error-vs-wall-clock and error-vs-PDE-calls curves instead of interpolating from the
    parameter history. Wall-clock is measured from ``reset_clock()`` (``train_hybrid`` calls it at the start of the
    Adam phase) and drains queued GPU work before reading the clock. ``period`` counts callback calls: 100 Adam
    steps in the Adam phase; ``train_hybrid`` sets it to 1 (one row per outer loop) for the L-BFGS phase.

    variables: dict name -> (dde.Variable, scale); logged values are variable / scale (physical units).
    ``loss_train`` is the last value DeepXDE computed when logging (every ``display_every`` steps in Adam, every
    outer loop in L-BFGS), so between those points it can be stale.
    """

    def __init__(self, variables, counter=None, period=100):
        super().__init__()
        self.variables = dict(variables)
        self.counter = counter
        self.period = period
        self.t0 = None
        self.rows = []
        self._since = 0

    def reset_clock(self):
        self.t0 = _now()

    def _row(self):
        ts = self.model.train_state
        if self.t0 is None:
            self.reset_clock()
        loss = float("nan") if ts.loss_train is None else float(sum(ts.loss_train))
        self.rows.append([ts.step, _now() - self.t0, -1 if self.counter is None else self.counter.n, loss] +
                         [float(v.detach().item()) / sc for v, sc in self.variables.values()])

    def on_train_begin(self):
        self._row()

    def on_epoch_end(self):
        self._since += 1
        if self._since >= self.period:
            self._since = 0
            self._row()

    def on_train_end(self):
        if self._since != 0:
            self._since = 0
            self._row()

    def save(self, path):
        import csv
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "wall_s", "pde_calls", "loss_train"] + list(self.variables.keys()))
            for r in self.rows:
                w.writerow([r[0], f"{r[1]:.6f}", r[2], f"{r[3]:.8e}"] + [f"{v:.10e}" for v in r[4:]])


@dataclass
class HybridConfig:
    adam_steps: int = 500
    adam_lr: float = 1e-3
    adam_decay: tuple = ("step", 1000, 0.95)
    lbfgs_maxiter: int = 5000        # total L-BFGS inner iterations
    lbfgs_iter_per_step: int = 50    # iterations per outer loop = callback / logging granularity
    lbfgs_fun_ratio: float = 2.0     # fun_per_step = ratio * iter_per_step (room for line-search evaluations)
    lbfgs_maxcor: int = 100          # history size
    lbfgs_maxls: int = 50            # >0 selects strong-Wolfe line search
    lbfgs_gtol: float = 1e-8
    lbfgs_ftol: float = 0.0
    display_every: int = 100         # Adam phase only; L-BFGS logs every outer loop


def _now():
    """perf_counter after draining queued GPU work, so short timing windows are not under-reported."""
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def _params_snapshot(variables):
    return [float(v.detach().item()) for v in variables]


def configure_lbfgs(cfg):
    """Set DeepXDE's global L-BFGS options, including the import-time-only per-step values."""
    dde.optimizers.set_LBFGS_options(
        maxcor=cfg.lbfgs_maxcor, ftol=cfg.lbfgs_ftol, gtol=cfg.lbfgs_gtol,
        maxiter=cfg.lbfgs_maxiter, maxls=cfg.lbfgs_maxls)
    ips = min(cfg.lbfgs_iter_per_step, cfg.lbfgs_maxiter)
    _opt_config.LBFGS_options["iter_per_step"] = ips
    _opt_config.LBFGS_options["fun_per_step"] = max(int(cfg.lbfgs_fun_ratio * ips), ips + 1)
    return dict(_opt_config.LBFGS_options)


def train_hybrid(model, cfg=None, loss_weights=None, external_trainable_variables=None, callbacks=None,
                 var_saver=None, eval_counter=None, model_restore_path=None, model_save_path=None,
                 adam_verbose=1, lbfgs_verbose=1, run_lbfgs=True, progress=None):
    """Run Adam then L-BFGS on an already-constructed ``dde.Model`` (data + net bound).

    callbacks: list used for the Adam phase; for the L-BFGS phase the same list minus any PDEPointResampler.
    var_saver: optional ``utils.callbacks_modi.VariableSaver`` that is also in ``callbacks``. It is reused for both
        phases (its constructor appends a CSV header, so a second instance would corrupt the file); its ``period``
        is set to 1 during L-BFGS (one row per outer loop) and restored afterwards.
    progress: optional ``ProgressLogger`` (also in ``callbacks``); its clock is reset at the start and its period is
        set to 1 for the L-BFGS phase, like ``var_saver``.
    run_lbfgs: if False only the Adam phase runs (``cfg.adam_steps`` is then the whole budget). This gives an
        Adam-only baseline through exactly the same code path, which the benchmark needs for a fair comparison.
    Returns a summary dict (steps, wall-clock, PDE-call counts, parameter and loss values at the switch and the end).
    """
    cfg = cfg or HybridConfig()
    ext = list(external_trainable_variables or [])
    callbacks = list(callbacks or [])
    summary = {"config": cfg.__dict__.copy()}

    def pde_calls():
        return None if eval_counter is None else eval_counter.n

    # ---------------------------------------------------------------- phase 1: Adam
    if progress is not None:
        progress.reset_clock()
    model.compile("adam", cfg.adam_lr, decay=cfg.adam_decay, loss_weights=loss_weights,
                  external_trainable_variables=ext)
    t0, c0 = _now(), pde_calls()
    model.train(iterations=cfg.adam_steps, display_every=cfg.display_every,
                callbacks=[c for c in callbacks if not getattr(c, "lbfgs_only", False)],
                disregard_previous_best=False, model_restore_path=model_restore_path,
                model_save_path=model_save_path, verbose=adam_verbose)
    t1, c1 = _now(), pde_calls()
    step_switch = model.train_state.step
    summary["adam"] = {"steps": cfg.adam_steps, "wall_s": t1 - t0,
                       "pde_calls": None if c0 is None else c1 - c0,
                       "step_at_end": step_switch,
                       "loss_train": float(sum(model.train_state.loss_train)),
                       "params": _params_snapshot(ext)}

    if not run_lbfgs:
        summary["lbfgs"] = None
        summary["resampler_removed_for_lbfgs"] = False
        summary["final_params"] = summary["adam"]["params"]
        return summary

    # ---------------------------------------------------------------- phase 2: L-BFGS
    lbfgs_options = configure_lbfgs(cfg)
    lbfgs_callbacks = [c for c in callbacks if not isinstance(c, dde.callbacks.PDEPointResampler) and not getattr(c, "adam_only", False)]
    summary["resampler_removed_for_lbfgs"] = len(lbfgs_callbacks) != len(callbacks)
    old_period = old_progress_period = None
    if var_saver is not None:
        old_period, var_saver.period = var_saver.period, 1
    if progress is not None:
        old_progress_period, progress.period = progress.period, 1
    for c in lbfgs_callbacks:  # checkpoint callbacks save only when the loss improves; check every outer loop
        if isinstance(c, dde.callbacks.ModelCheckpoint):
            c.period = 1

    model.compile("L-BFGS", loss_weights=loss_weights, external_trainable_variables=ext)
    t2, c2 = _now(), pde_calls()
    model.train(display_every=1, callbacks=lbfgs_callbacks, disregard_previous_best=False,
                model_save_path=model_save_path, verbose=lbfgs_verbose)  # NOTE: no model_restore_path here
    t3, c3 = _now(), pde_calls()
    if var_saver is not None:
        var_saver.period = old_period
    if progress is not None:
        progress.period = old_progress_period

    summary["lbfgs"] = {"options": lbfgs_options, "iterations": model.train_state.step - step_switch,
                        "wall_s": t3 - t2, "pde_calls": None if c2 is None else c3 - c2,
                        "step_at_end": model.train_state.step,
                        "loss_train": float(sum(model.train_state.loss_train)),
                        "loss_test": float(sum(model.train_state.loss_test)),
                        "params": _params_snapshot(ext)}
    summary["final_params"] = summary["lbfgs"]["params"]
    return summary
