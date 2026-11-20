"""
Calibration metrics for inferred parameters (E_a, Lambda, s_L).

Conventions
-----------
* Every function takes plain numpy arrays, one entry per test case / experiment.
* An "interval" is (lower, upper). A Gaussian prediction is (mean, std).
* "confidence" is the nominal central coverage, e.g. 0.95.

Metrics
-------
PICP  prediction-interval coverage probability: fraction of true values inside
      their interval. Compare with the nominal confidence.
MPIW  mean prediction-interval width (smaller is better at equal coverage).
ECE   expected calibration error for regression: mean over a grid of nominal
      levels of |empirical coverage - nominal level| (Kuleshov et al., 2018).
"""
import numpy as np
from scipy.stats import norm


def _arr(x, name):
    a = np.asarray(x, dtype=float).ravel()
    if a.size == 0:
        raise ValueError(f"{name} is empty")
    return a


def _check_same(*pairs):
    sizes = {n: a.size for n, a in pairs}
    if len(set(sizes.values())) != 1:
        raise ValueError(f"size mismatch: {sizes}")


def _check_conf(confidence):
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")


# ---- building intervals ----------------------------------------------------
def gaussian_interval(mean, std, confidence=0.95):
    """Central interval of N(mean, std^2)."""
    _check_conf(confidence)
    mean, std = _arr(mean, "mean"), _arr(std, "std")
    _check_same(("mean", mean), ("std", std))
    if np.any(std < 0):
        raise ValueError("std must be non-negative")
    z = norm.ppf(0.5 + confidence / 2.0)
    return mean - z * std, mean + z * std


def interval_from_samples(samples, confidence=0.95):
    """
    Empirical central interval from ensemble/posterior samples.
    samples: shape (n_members, n_cases). Returns (lower, upper), each (n_cases,).
    """
    _check_conf(confidence)
    s = np.asarray(samples, dtype=float)
    if s.ndim != 2 or s.shape[0] < 2:
        raise ValueError("samples must have shape (n_members >= 2, n_cases)")
    a = (1.0 - confidence) / 2.0
    return np.quantile(s, a, axis=0), np.quantile(s, 1.0 - a, axis=0)


# ---- core metrics ----------------------------------------------------------
def picp(y_true, lower, upper):
    """Fraction of y_true inside [lower, upper]."""
    y, lo, hi = _arr(y_true, "y_true"), _arr(lower, "lower"), _arr(upper, "upper")
    _check_same(("y_true", y), ("lower", lo), ("upper", hi))
    if np.any(lo > hi):
        raise ValueError("lower must not exceed upper")
    return float(np.mean((y >= lo) & (y <= hi)))


def mpiw(lower, upper, normalize_by=None):
    """
    Mean interval width. normalize_by: optional scalar (e.g. the parameter's
    true value or prior range) to get a dimensionless width.
    """
    lo, hi = _arr(lower, "lower"), _arr(upper, "upper")
    _check_same(("lower", lo), ("upper", hi))
    if np.any(lo > hi):
        raise ValueError("lower must not exceed upper")
    w = float(np.mean(hi - lo))
    return w / abs(normalize_by) if normalize_by else w


def coverage_curve(y_true, mean, std, levels=None):
    """Empirical coverage of Gaussian intervals at each nominal level."""
    if levels is None:
        levels = np.linspace(0.05, 0.99, 20)
    levels = np.asarray(levels, dtype=float)
    emp = np.array([picp(y_true, *gaussian_interval(mean, std, c)) for c in levels])
    return levels, emp


def ece(y_true, mean, std, levels=None):
    """Mean |empirical coverage - nominal level| over a grid of levels."""
    levels, emp = coverage_curve(y_true, mean, std, levels)
    return float(np.mean(np.abs(emp - levels)))


# ---- one-call report -------------------------------------------------------
def evaluate_parameters(truth, mean, std, confidence=0.95):
    """
    truth, mean, std: dicts  name -> array over cases, e.g. keys "Ea", "Lambda", "sL".
    Returns dict name -> {picp, nominal, gap, mpiw, mpiw_rel, ece}.
    mpiw_rel is the width divided by mean |truth| (dimensionless).
    """
    out = {}
    for k in truth:
        lo, hi = gaussian_interval(mean[k], std[k], confidence)
        p = picp(truth[k], lo, hi)
        scale = float(np.mean(np.abs(_arr(truth[k], k))))
        out[k] = {
            "picp": p,
            "nominal": confidence,
            "gap": p - confidence,
            "mpiw": mpiw(lo, hi),
            "mpiw_rel": mpiw(lo, hi, normalize_by=scale) if scale > 0 else float("nan"),
            "ece": ece(truth[k], mean[k], std[k]),
        }
    return out


def format_report(report):
    lines = [f"{'param':<8}{'PICP':>8}{'nominal':>9}{'gap':>9}{'MPIW':>12}{'MPIW/|y|':>10}{'ECE':>8}"]
    for k, v in report.items():
        lines.append(f"{k:<8}{v['picp']:>8.3f}{v['nominal']:>9.2f}{v['gap']:>+9.3f}"
                     f"{v['mpiw']:>12.4g}{v['mpiw_rel']:>10.3f}{v['ece']:>8.3f}")
    return "\n".join(lines)