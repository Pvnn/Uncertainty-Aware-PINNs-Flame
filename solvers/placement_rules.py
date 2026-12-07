"""Model-based sensor placement rules for Case 1: D-optimal and Laplace-variance (CPU, no PINN training needed to choose a sensor).

Both rules use the sensitivities of the observed fields T and u to the two parameters (lambda, E_a), computed once with the Case 1 reference
solver (reference/case1_solver.py, Gopika) by central differences in log-parameters (step 1e-2, as in reference/case1_lsq.py) and smoothed over
``smooth`` grid points (the solver profile has up to ~10 K of round-off jitter in the last 0.3 mm). With g_f(x) = d field_f / d ln(theta) (2-vector)
and sigma_f(x) the noise standard deviation of the replicate, the information of a sensor at x is

    F(x) = sum_f g_f(x) g_f(x)^T / sigma_f(x)^2         (T and u are both measured at a sensor)

and the information of a sensor set S is I(S) = sum_{x in S} F(x).

  doptimal  next sensor = argmax_x log det( I(S) + F(x) )                  (classical D-optimal greedy design)
  laplace   next sensor = argmax_x sum_f g_f(x)^T I(S)^{-1} g_f(x) / range_f^2
            the predicted variance of the fields at x implied by the Laplace (Gauss-Newton) covariance I(S)^{-1} of the parameters, normalised
            like the ensemble-variance rule (range of T and of u); it plays the role of ``variance`` without training an ensemble.

``I(S)`` gets a small ridge (1e-9 of its trace) so that it is invertible with few sensors. Both rules keep the minimum separation of the other rules.
"""
import os
import sys

import numpy as np
from scipy.ndimage import uniform_filter1d

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FD_STEP = 1e-2


class Model:
    """Sensitivities g (per field: (n, 2)) and noise std sigma (per field: (n,)) on the library grid."""

    def __init__(self, g, sigma, ranges):
        self.g, self.sigma, self.ranges = g, sigma, ranges
        self.F = sum(g[f][:, :, None] * g[f][:, None, :] / (sigma[f][:, None, None] ** 2) for f in g)  # (n, 2, 2)

    def information(self, idx):
        return self.F[list(idx)].sum(axis=0)


def build(ref, smooth=25):
    """Model for a ``sensor_placement.Reference`` (library grid, noise sigma per field)."""
    from reference import case1_solver as S
    lam0, ea0 = ref.true["lam"], ref.true["Ea"]
    x0, T0, u0, _ = S.solve(lam0, ea0)
    if len(x0) != ref.n or not np.allclose(x0, ref.x):
        raise ValueError("the reference solver grid differs from the library grid")
    cols = {"T": [], "u": []}
    for p in (0, 1):
        up = [lam0, ea0]
        dn = [lam0, ea0]
        up[p] *= np.exp(FD_STEP)
        dn[p] *= np.exp(-FD_STEP)
        _, Tp, up_u, _ = S.solve(*up)
        _, Tm, dn_u, _ = S.solve(*dn)
        cols["T"].append((Tp - Tm) / (2 * FD_STEP))
        cols["u"].append((up_u - dn_u) / (2 * FD_STEP))
    g = {f: uniform_filter1d(np.stack(cols[f], axis=1), size=smooth, axis=0, mode="nearest") for f in cols}
    sigma = {f: np.maximum(np.asarray(ref.sigma[f], dtype=float), 1e-12) for f in cols}
    ranges = {"T": float(np.ptp(ref.ref["T"])), "u": float(np.ptp(ref.ref["u"]))}
    return Model(g, sigma, ranges)


def choose_model_based(strategy, idx, model, ok):
    """Next sensor (library grid index) among the allowed positions ``ok`` (boolean mask)."""
    I = model.information(idx)
    I = I + np.eye(2) * 1e-9 * max(np.trace(I), 1e-30)
    if strategy == "doptimal":
        M = I[None, :, :] + model.F
        det = M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0]
        score = np.log(np.maximum(det, 1e-300))
    elif strategy == "laplace":
        C = np.linalg.inv(I)
        score = sum(np.einsum("ni,ij,nj->n", model.g[f], C, model.g[f]) / model.ranges[f] ** 2 for f in model.g)
    else:
        raise ValueError(strategy)
    score = np.where(ok, score, -np.inf)
    return int(np.argmax(score))
