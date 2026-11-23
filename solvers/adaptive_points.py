"""Residual-adaptive collocation points for the Adam phase (RAR and RAD).

Every ``period`` Adam steps a pool of ``n_cand`` fresh random points is drawn from the domain, the PDE residual of the current
network is evaluated on it, and ``n_add`` of them are added to the training set as DeepXDE "anchors". Anchors survive the
random resampling of the other collocation points (``PDEPointResampler``) and are part of the frozen point set that L-BFGS
receives, so the L-BFGS objective stays fixed. The callback therefore runs in the Adam phase only (``adam_only``).

Score of a point: sum over the equations of |residual_eq| / mean_pool(|residual_eq|), so that no equation dominates because of
its units.

    rar  residual-based adaptive refinement (Lu et al., SIAM Review 63(1), 208, 2021): the ``n_add`` points with the largest score.
    rad  residual-based adaptive distribution (Wu et al., Comput. Methods Appl. Mech. Eng. 403, 115671, 2023): ``n_add`` points
         drawn without replacement with probability proportional to  score^k1 / mean(score^k1) + k2  (k1 = 1, k2 = 1 default).

Anchors are capped at ``max_anchors`` (when reached nothing more is added), so the training set stays bounded.
"""
import csv

import deepxde as dde
import numpy as np


def residual_scores(model, X, chunk=2000):
    """Per-point score of the PDE residual of ``model`` at the points X (array (N, d)); see module docstring."""
    parts = []
    for i in range(0, len(X), chunk):
        r = model.predict(X[i:i + chunk], operator=model.data.pde)
        r = r if isinstance(r, (list, tuple)) else [r]
        parts.append(np.hstack([np.abs(np.asarray(a)).reshape(len(X[i:i + chunk]), -1) for a in r]))
    R = np.vstack(parts)
    return (R / (R.mean(axis=0, keepdims=True) + 1e-30)).sum(axis=1)


def select_points(scores, n_add, mode="rar", k1=1.0, k2=1.0, rng=None):
    """Indices of the points to add. Deterministic for rar; for rad ``rng`` (numpy Generator) is required."""
    n_add = min(n_add, len(scores))
    if mode == "rar":
        return np.argsort(-scores, kind="stable")[:n_add]
    if mode == "rad":
        p = scores ** k1
        p = p / p.mean() + k2
        p = p / p.sum()
        return rng.choice(len(scores), size=n_add, replace=False, p=p)
    raise ValueError("mode must be 'rar' or 'rad'")


class AdaptivePoints(dde.callbacks.Callback):
    adam_only = True  # train_hybrid drops callbacks with this flag for the L-BFGS phase (the point set must be frozen there)

    def __init__(self, mode="rar", period=100, n_cand=5000, n_add=50, max_anchors=500, k1=1.0, k2=1.0, seed=0, history_path=None):
        super().__init__()
        if mode not in ("rar", "rad"):
            raise ValueError("mode must be 'rar' or 'rad'")
        self.mode, self.period, self.n_cand, self.n_add, self.max_anchors = mode, period, n_cand, n_add, max_anchors
        self.k1, self.k2 = k1, k2
        self.rng = np.random.default_rng(seed)
        self.history_path = history_path
        self.history = []
        self.since = 0
        if history_path:
            with open(history_path, "w", newline="") as f:
                csv.writer(f).writerow(["step", "anchors", "pool_mean_score", "added_mean_score"])

    def on_epoch_end(self):
        self.since += 1
        if self.since < self.period:
            return
        self.since = 0
        self.refine()

    def refine(self):
        data = self.model.data
        have = 0 if data.anchors is None else len(data.anchors)
        if have >= self.max_anchors:
            return
        n_add = min(self.n_add, self.max_anchors - have)
        X = data.geom.random_points(self.n_cand, random="pseudo")
        s = residual_scores(self.model, X)
        idx = select_points(s, n_add, self.mode, self.k1, self.k2, self.rng)
        data.add_anchors(X[idx])
        ts = self.model.train_state
        ts.set_data_train(data.train_x, data.train_y, data.train_aux_vars)
        row = (ts.step, have + len(idx), float(s.mean()), float(s[idx].mean()))
        self.history.append(row)
        if self.history_path:
            with open(self.history_path, "a", newline="") as f:
                csv.writer(f).writerow(row)

    def summary(self):
        return {"mode": self.mode, "period": self.period, "n_cand": self.n_cand, "n_add": self.n_add,
                "max_anchors": self.max_anchors, "anchors": self.history[-1][1] if self.history else 0,
                "rounds": len(self.history)}
