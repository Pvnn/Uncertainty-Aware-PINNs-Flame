"""Gradient-dependent measurement noise for 1D flame profiles (Module 1).

The noise standard deviation follows the local temperature gradient:

    sigma(x) = sigma_floor(x) + alpha * |dT/dx|

    sigma_floor(x) = level * |f(x)|                       relative noise, as in Phase 1 and the paper
    alpha          = gamma * level * mean(|f|) / max|dT/dx|

f is the observed field (T, u, ...) and level is 0.01, 0.02, 0.05 or 0.10.
Away from the flame front the noise is plain relative noise of size `level`,
so levels mean the same thing as the paper's noise levels. In the flame front
the alpha term adds up to gamma * level * mean(|f|) on top (gamma = 1 by
default), because probe-position error and spatial averaging grow with the
gradient.

The floor is relative to the local value, not a constant: a constant floor
sized to mean(|T|) gives about 100 % noise at the 298 K inlet at the 10 % level.
"""
import numpy as np

NOISE_TYPES = ("gaussian", "laplace")
NOISE_LEVELS = (0.01, 0.02, 0.05, 0.10)
DEFAULT_GAMMA = 1.0


def temperature_gradient(x, T):
    """|dT/dx| on the reference grid (second-order central differences)."""
    return np.abs(np.gradient(np.asarray(T, float), np.asarray(x, float)))


def noise_std(x, T, field, level, gamma=DEFAULT_GAMMA):
    """Per-point noise std for `field`, shaped by the temperature gradient.

    x, T, field: reference profiles on the same grid, shape (n,).
    Returns (sigma, sigma_floor, alpha): sigma and sigma_floor have shape (n,),
    alpha is a scalar.
    """
    if level < 0:
        raise ValueError("level must be >= 0")
    if gamma < 0:
        raise ValueError("gamma must be >= 0")
    field = np.asarray(field, float)
    grad = temperature_gradient(x, T)
    gmax = grad.max()
    sigma_floor = level * np.abs(field)
    alpha = gamma * level * np.mean(np.abs(field)) / gmax if gmax > 0 else 0.0
    return sigma_floor + alpha * grad, sigma_floor, alpha


def sample_noise(sigma, noise_type, rng):
    """Zero-mean noise with std `sigma` (array). Laplace scale b = sigma / sqrt(2)."""
    sigma = np.asarray(sigma, float)
    if noise_type == "gaussian":
        return rng.normal(0.0, 1.0, sigma.shape) * sigma
    if noise_type == "laplace":
        return rng.laplace(0.0, 1.0 / np.sqrt(2.0), sigma.shape) * sigma
    raise ValueError(f"unknown noise_type {noise_type!r}; use one of {NOISE_TYPES}")


def add_noise(values, sigma, noise_type, seed):
    """Return values + noise. Same seed, same inputs -> identical output."""
    rng = np.random.default_rng(seed)
    return np.asarray(values, float) + sample_noise(sigma, noise_type, rng)
