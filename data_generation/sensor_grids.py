"""Non-uniform sensor placement masks (Module 1).

A mask is a sorted array of unique indices into the reference grid. Sensor
density mixes a uniform part with the temperature-gradient profile, so the
flame front gets more sensors than the flat pre-heat and burnt regions:

    density(x) ~ uniform_frac + (1 - uniform_frac) * |dT/dx| / max|dT/dx|

Placement is stratified: the cumulative density is cut into equal bands and
one sensor goes at a random position inside each band (inverse-CDF with
jitter). Plain random draws leave the front almost empty in some 10-sensor
masks; stratifying keeps the front's share stable while the exact positions
still vary with the seed.

The inlet and outlet points are always included by default. Each N_obs has its
own fixed seed (1000 + N_obs), so a mask is fully determined by
(N_obs, seed, uniform_frac, include_ends) and the reference grid.
"""
import numpy as np

from .noise_models import temperature_gradient

N_OBS_LEVELS = (10, 15, 25, 50)
DEFAULT_UNIFORM_FRAC = 0.3
MASK_SEED_BASE = 1000


def mask_seed(n_obs):
    """Fixed seed per mask: 1000 + N_obs (1010, 1015, 1025, 1050)."""
    return MASK_SEED_BASE + int(n_obs)


def sensor_density(x, T, uniform_frac=DEFAULT_UNIFORM_FRAC):
    grad = temperature_gradient(x, T)
    return uniform_frac + (1.0 - uniform_frac) * grad / grad.max()


def sensor_mask(x, T, n_obs, seed=None, uniform_frac=DEFAULT_UNIFORM_FRAC, include_ends=True):
    """Sorted unique indices, shape (n_obs,), of the sensor locations on grid x."""
    n = len(x)
    if not 2 <= n_obs <= n:
        raise ValueError(f"n_obs must be in [2, {n}]")
    if not 0.0 <= uniform_frac <= 1.0:
        raise ValueError("uniform_frac must be in [0, 1]")
    rng = np.random.default_rng(mask_seed(n_obs) if seed is None else seed)

    density = sensor_density(x, T, uniform_frac)
    cdf = np.cumsum(density)
    cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0])

    fixed = [0, n - 1] if include_ends else []
    m = n_obs - len(fixed)
    targets = (np.arange(m) + rng.uniform(0.0, 1.0, m)) / m           # one point per band
    idx = np.clip(np.searchsorted(cdf, targets), 1 if include_ends else 0, n - 2 if include_ends else n - 1)
    chosen = set(fixed)
    for i in idx:                                                      # resolve rare collisions locally
        step = 0
        while i + step in chosen and i - step in chosen:
            step += 1
        i = i + step if i + step not in chosen and i + step < n else i - step
        chosen.add(int(i))
    return np.array(sorted(chosen), dtype=int)
