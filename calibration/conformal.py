"""
Split conformal prediction for inferred parameters (draft v0).

Idea
----
Hold out a calibration set where the true parameter is known. For each calibration
case compute a non-conformity score from the residual, then take the
ceil((n+1)(1-alpha))-th smallest score q. For a new case the
interval is  prediction +/- q  (or  +/- q * scale  for the normalized variant).
Under exchangeability this covers the truth with probability >= 1 - alpha
(marginal, on average over calibration draws), with no distributional assumption.

Scores
------
absolute    s = |y - y_hat|                  constant-width bands
normalized  s = |y - y_hat| / scale          width follows a per-case uncertainty
            (scale = ensemble std, say), so wider where the model is less sure.

Small calibration sets: with n points the rank k exceeds n when n < 1/alpha - 1
(n < 19 for 95 %). The band is then infinite; see min_calibration_points().
"""
import math

import numpy as np


def min_calibration_points(alpha=0.05):
    """Smallest n for which the split-conformal band is finite: ceil(1/alpha) - 1."""
    return math.ceil(1.0 / alpha) - 1


def conformal_quantile(scores, alpha=0.05):
    """Finite-sample-corrected (1 - alpha) quantile of the calibration scores."""
    s = np.asarray(scores, dtype=float).ravel()
    n = s.size
    if n == 0:
        raise ValueError("no calibration scores")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    k = math.ceil((n + 1) * (1.0 - alpha))      # rank of the quantile score
    if k > n:
        return float("inf")
    return float(np.sort(s)[k - 1])             # k-th smallest score


def split_indices(n, cal_fraction=0.5, seed=0):
    """Random calibration / test split. Returns (cal_idx, test_idx)."""
    if not 0.0 < cal_fraction < 1.0:
        raise ValueError("cal_fraction must be in (0, 1)")
    perm = np.random.default_rng(seed).permutation(n)
    k = int(round(cal_fraction * n))
    return perm[:k], perm[k:]


class SplitConformal:
    """
    cp = SplitConformal(alpha=0.05, normalized=False)
    cp.fit(y_cal, pred_cal, scale_cal=None)
    lower, upper = cp.predict_interval(pred_new, scale_new=None)
    """

    def __init__(self, alpha=0.05, normalized=False):
        self.alpha = alpha
        self.normalized = normalized
        self.q_ = None
        self.n_cal_ = 0

    def fit(self, y_cal, pred_cal, scale_cal=None):
        y = np.asarray(y_cal, dtype=float).ravel()
        p = np.asarray(pred_cal, dtype=float).ravel()
        if y.size != p.size:
            raise ValueError("y_cal and pred_cal differ in size")
        res = np.abs(y - p)
        if self.normalized:
            if scale_cal is None:
                raise ValueError("normalized=True needs scale_cal")
            sc = np.asarray(scale_cal, dtype=float).ravel()
            if sc.size != y.size or np.any(sc <= 0):
                raise ValueError("scale_cal must be positive and match y_cal")
            res = res / sc
        self.n_cal_ = y.size
        self.q_ = conformal_quantile(res, self.alpha)
        return self

    def predict_interval(self, pred, scale=None):
        if self.q_ is None:
            raise RuntimeError("call fit first")
        p = np.asarray(pred, dtype=float).ravel()
        if self.normalized:
            if scale is None:
                raise ValueError("normalized=True needs scale")
            sc = np.asarray(scale, dtype=float).ravel()
            if sc.size != p.size:
                raise ValueError("scale and pred differ in size")
            half = self.q_ * sc
        else:
            half = np.full_like(p, self.q_)
        return p - half, p + half

    def coverage(self, y, pred, scale=None):
        lo, hi = self.predict_interval(pred, scale)
        y = np.asarray(y, dtype=float).ravel()
        return float(np.mean((y >= lo) & (y <= hi)))


def evaluate_split(y, pred, scale=None, alpha=0.05, cal_fraction=0.5, seed=0,
                   normalized=False):
    """Split once, fit on the calibration part, report held-out coverage and width."""
    y, pred = np.asarray(y, float).ravel(), np.asarray(pred, float).ravel()
    sc = None if scale is None else np.asarray(scale, float).ravel()
    ci, ti = split_indices(y.size, cal_fraction, seed)
    cp = SplitConformal(alpha, normalized).fit(
        y[ci], pred[ci], None if sc is None else sc[ci])
    lo, hi = cp.predict_interval(pred[ti], None if sc is None else sc[ti])
    cov = float(np.mean((y[ti] >= lo) & (y[ti] <= hi)))
    return {"coverage": cov, "nominal": 1 - alpha, "mean_width": float(np.mean(hi - lo)),
            "q": cp.q_, "n_cal": ci.size, "n_test": ti.size}