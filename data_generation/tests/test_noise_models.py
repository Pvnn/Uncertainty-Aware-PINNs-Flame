import numpy as np
import pytest

from data_generation.noise_models import NOISE_LEVELS, NOISE_TYPES, add_noise, noise_std, temperature_gradient


@pytest.fixture
def flame():
    """Synthetic flame: tanh temperature front at x = 0.4 mm on a 1.5 mm domain."""
    x = np.linspace(0.0, 1.5e-3, 2001)
    T = 300.0 + 2500.0 * (1.0 + np.tanh((x - 4e-4) / 5e-5))
    return x, T


@pytest.mark.parametrize("level", NOISE_LEVELS)
def test_shapes(flame, level):
    x, T = flame
    sigma, floor, alpha = noise_std(x, T, T, level)
    assert sigma.shape == floor.shape == x.shape
    assert np.isscalar(alpha)
    assert add_noise(T, sigma, "gaussian", seed=0).shape == T.shape


@pytest.mark.parametrize("noise_type", NOISE_TYPES)
def test_reproducible_with_fixed_seed(flame, noise_type):
    x, T = flame
    sigma, _, _ = noise_std(x, T, T, 0.05)
    a = add_noise(T, sigma, noise_type, seed=123)
    b = add_noise(T, sigma, noise_type, seed=123)
    c = add_noise(T, sigma, noise_type, seed=124)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_noise_scale_grows_with_gradient(flame):
    x, T = flame
    field = np.full_like(x, 2.0)               # constant field: the floor is flat, so any change comes from dT/dx
    sigma, floor, alpha = noise_std(x, T, field, 0.05)
    grad = temperature_gradient(x, T)
    assert alpha > 0
    np.testing.assert_allclose(sigma, floor + alpha * grad)
    order = np.argsort(grad)
    assert np.all(np.diff(sigma[order]) >= -1e-12)          # monotone in |dT/dx|
    assert sigma[grad.argmax()] > 1.9 * sigma[grad.argmin()]  # front roughly doubles the noise (gamma = 1)


def test_floor_is_relative_noise_away_from_front(flame):
    x, T = flame
    sigma, _, _ = noise_std(x, T, T, 0.10)
    flat = temperature_gradient(x, T) < 1e-6 * temperature_gradient(x, T).max()
    np.testing.assert_allclose(sigma[flat] / T[flat], 0.10, rtol=1e-3)


def test_gamma_zero_is_plain_relative_noise(flame):
    x, T = flame
    sigma, _, alpha = noise_std(x, T, T, 0.02, gamma=0.0)
    assert alpha == 0.0
    np.testing.assert_allclose(sigma, 0.02 * T)


@pytest.mark.parametrize("noise_type", NOISE_TYPES)
def test_empirical_std_matches_sigma(noise_type):
    sigma = np.full(200_000, 3.0)
    noise = add_noise(np.zeros_like(sigma), sigma, noise_type, seed=7)
    assert abs(noise.mean()) < 0.03
    assert abs(noise.std() - 3.0) < 0.03


def test_bad_inputs(flame):
    x, T = flame
    with pytest.raises(ValueError):
        add_noise(T, T, "uniform", seed=0)
    with pytest.raises(ValueError):
        noise_std(x, T, T, -0.01)


def test_floor_frac_keeps_sigma_above_zero_where_field_is_zero(flame):
    x, T = flame
    species = np.where(x < 4e-4, 0.05, 0.0)                 # drops to exactly zero on the burnt side
    no_floor, _, _ = noise_std(x, T, species, 0.05, gamma=0.0)
    floored, base, _ = noise_std(x, T, species, 0.05, gamma=0.0, floor_frac=0.05)
    assert no_floor[x > 1e-3].max() == 0.0
    np.testing.assert_allclose(floored[x > 1e-3], 0.05 * 0.05 * 0.05)
    np.testing.assert_allclose(floored[x < 3e-4], 0.05 * 0.05)  # unchanged where |f| is above the floor


def test_floor_frac_zero_is_unchanged(flame):
    x, T = flame
    a, _, _ = noise_std(x, T, T, 0.05)
    b, _, _ = noise_std(x, T, T, 0.05, floor_frac=0.0)
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        noise_std(x, T, T, 0.05, floor_frac=1.5)
