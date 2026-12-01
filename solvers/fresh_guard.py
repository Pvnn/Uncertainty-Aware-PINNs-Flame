"""Overfitting guard for the L-BFGS phase on frozen collocation points.

Observed (Tier 3, and the noisy Case 3 anchors of 21 Nov): with frozen points and many L-BFGS iterations the train loss keeps
falling while the PDE residual on NEW points explodes (up to 1e7 times the train loss at 5-10 % noise) and the parameters can
degrade. DeepXDE already evaluates ``loss_test`` on a fixed set of points that are not training points at every outer step; this
callback uses it as a validation objective (fresh-point PDE residual + data terms):

  * every outer step it logs the validation objective to ``history_path``;
  * it keeps a copy of the network weights and inferred parameters at the best (lowest) validation objective;
  * it stops L-BFGS when the objective stays above ``factor`` x best for ``patience`` consecutive outer steps;
  * at the end of training it restores the best state (``on_train_end`` runs before DeepXDE saves the model).

It is active only in the L-BFGS phase (``lbfgs_only``; ``train_hybrid`` leaves it out of the Adam phase). Use a validation set of
about 1,000 points (``FastPinnConfig.n_test``).
"""
import copy
import csv

import deepxde as dde
import numpy as np
import torch


class FreshPointGuard(dde.callbacks.Callback):
    lbfgs_only = True

    def __init__(self, ext_vars, factor=3.0, patience=3, history_path=None):
        super().__init__()
        self.ext_vars = list(ext_vars)
        self.factor, self.patience = float(factor), int(patience)
        self.history_path = history_path
        self.best = np.inf
        self.best_step = None
        self._state = None
        self._bad = 0
        self.stopped_at = None
        self.rows = []
        if history_path:
            with open(history_path, "w", newline="") as f:
                csv.writer(f).writerow(["step", "validation", "train"])

    def on_epoch_end(self):
        ts = self.model.train_state
        val = float(np.sum(ts.loss_test))
        trn = float(np.sum(ts.loss_train))
        self.rows.append((ts.step, val, trn))
        if self.history_path:
            with open(self.history_path, "a", newline="") as f:
                csv.writer(f).writerow([ts.step, f"{val:.6g}", f"{trn:.6g}"])
        if not np.isfinite(val):
            self._bad = self.patience
        elif val < self.best:
            self.best, self.best_step = val, ts.step
            self._state = (copy.deepcopy(self.model.net.state_dict()), [v.detach().clone() for v in self.ext_vars])
            self._bad = 0
        elif val > self.factor * self.best:
            self._bad += 1
        else:
            self._bad = 0
        if self._bad >= self.patience:
            self.stopped_at = ts.step
            self.model.stop_training = True

    def on_train_end(self):
        if self._state is None:
            return
        net_state, ext = self._state
        self.model.net.load_state_dict(net_state)
        with torch.no_grad():
            for v, s in zip(self.ext_vars, ext):
                v.copy_(s)

    def summary(self):
        return {"best_step": self.best_step, "best_validation": None if self._state is None else self.best,
                "stopped_at": self.stopped_at, "factor": self.factor, "patience": self.patience,
                "last_validation": self.rows[-1][1] if self.rows else None}
