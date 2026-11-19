import numpy as np
import pytest

from data_generation.noise_models import temperature_gradient
from data_generation.sensor_grids import N_OBS_LEVELS, mask_seed, sensor_mask


@pytest.fixture
def flame():
    x = np.linspace(0.0, 1.5e-3, 10000)
    T = 300.0 + 2500.0 * (1.0 + np.tanh((x - 4e-4) / 5e-5))
    return x, T


@pytest.mark.parametrize("n_obs", N_OBS_LEVELS)
def test_shape_sorted_unique_in_range(flame, n_obs):
    x, T = flame
    m = sensor_mask(x, T, n_obs)
    assert m.shape == (n_obs,)
    assert np.all(np.diff(m) > 0)          # sorted and unique
    assert m[0] == 0 and m[-1] == len(x) - 1
    assert m.dtype.kind == "i"


@pytest.mark.parametrize("n_obs", N_OBS_LEVELS)
def test_reproducible_with_fixed_seed(flame, n_obs):
    x, T = flame
    assert np.array_equal(sensor_mask(x, T, n_obs), sensor_mask(x, T, n_obs, seed=mask_seed(n_obs)))
    assert not np.array_equal(sensor_mask(x, T, n_obs, seed=1), sensor_mask(x, T, n_obs, seed=2))


def test_seeds_differ_per_mask():
    assert len({mask_seed(n) for n in N_OBS_LEVELS}) == len(N_OBS_LEVELS)


@pytest.mark.parametrize("n_obs", N_OBS_LEVELS)
def test_more_sensors_where_gradient_is_steep(flame, n_obs):
    x, T = flame
    g = temperature_gradient(x, T)
    steep = g > 0.1 * g.max()
    m = sensor_mask(x, T, n_obs)
    share = steep[m].mean()
    assert share > 1.5 * steep.mean()       # well above what uniform spacing would give


def test_uniform_frac_one_is_near_uniform(flame):
    x, T = flame
    m = sensor_mask(x, T, 50, uniform_frac=1.0)
    gaps = np.diff(x[m])
    assert gaps.max() < 2.5 * (x[-1] / 49)


def test_without_ends(flame):
    x, T = flame
    m = sensor_mask(x, T, 10, include_ends=False)
    assert m.shape == (10,) and len(np.unique(m)) == 10


def test_bad_n_obs(flame):
    x, T = flame
    with pytest.raises(ValueError):
        sensor_mask(x, T, 1)
