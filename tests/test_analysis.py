import numpy as np
import pytest

from apff.analysis import (
    escape_fraction,
    mean_squared_displacement,
    vorticity_distribution_ratio,
)

L = 2 * np.pi


# ── escape_fraction ───────────────────────────────────────────────────────────

def test_escape_fraction_all_trapped():
    """Particles staying in same quadrant → fraction = 0."""
    x0 = np.array([0.5, 1.0, 1.5])   # all in cell (0,0): x < π
    y0 = np.array([0.5, 1.0, 1.5])
    xf = np.array([0.3, 0.8, 1.2])
    yf = np.array([0.3, 0.8, 1.2])
    assert escape_fraction(x0, y0, xf, yf, L) == 0.0


def test_escape_fraction_all_escaped():
    """All particles cross from cell (0,0) to cell (1,1) → fraction = 1."""
    x0 = np.full(5, 0.5)
    y0 = np.full(5, 0.5)
    xf = np.full(5, np.pi + 0.5)
    yf = np.full(5, np.pi + 0.5)
    assert escape_fraction(x0, y0, xf, yf, L) == 1.0


def test_escape_fraction_partial():
    x0 = np.full(4, 0.5)
    y0 = np.full(4, 0.5)
    xf = np.array([0.3,        0.3,        np.pi + 0.5, np.pi + 0.5])
    yf = np.array([0.3,        0.3,        np.pi + 0.5, np.pi + 0.5])
    assert escape_fraction(x0, y0, xf, yf, L) == pytest.approx(0.5)


def test_escape_fraction_in_unit_interval():
    rng = np.random.default_rng(0)
    x0 = rng.uniform(0, L, 200)
    y0 = rng.uniform(0, L, 200)
    xf = rng.uniform(0, L, 200)
    yf = rng.uniform(0, L, 200)
    frac = escape_fraction(x0, y0, xf, yf, L)
    assert 0.0 <= frac <= 1.0


def test_escape_fraction_self_is_zero():
    """A particle ending exactly where it started has not escaped."""
    x = rng = np.random.default_rng(0).uniform(0, L, 50)
    y = np.random.default_rng(1).uniform(0, L, 50)
    assert escape_fraction(x, y, x, y, L) == 0.0


# ── mean_squared_displacement ─────────────────────────────────────────────────

def test_msd_zero_at_t0():
    x_h = np.zeros((10, 20))
    y_h = np.zeros((10, 20))
    msd = mean_squared_displacement(x_h, y_h)
    assert msd[0] == pytest.approx(0.0)


def test_msd_nonnegative():
    rng = np.random.default_rng(5)
    x_h = rng.uniform(0, L, (50, 30))
    y_h = rng.uniform(0, L, (50, 30))
    msd = mean_squared_displacement(x_h, y_h)
    assert np.all(msd >= 0)


def test_msd_grows_for_free_swimmers():
    """Self-propelled particles with noise should show growing MSD."""
    from apff.integrator import simulate
    x_h, y_h, _ = simulate(100, 5.0, 0.01, alpha=0.0, vp=0.5, Dr=0.05, seed=0)
    msd = mean_squared_displacement(x_h, y_h)
    assert msd[-1] > msd[1]


def test_msd_stationary_particles_is_zero():
    """If all particles never move, MSD = 0 for all time."""
    N, T = 20, 0.5
    x_h = np.tile(np.linspace(0.5, L - 0.5, N), (int(T / 0.01) + 1, 1))
    y_h = np.tile(np.linspace(0.5, L - 0.5, N), (int(T / 0.01) + 1, 1))
    msd = mean_squared_displacement(x_h, y_h)
    np.testing.assert_allclose(msd, 0, atol=1e-12)


# ── vorticity_distribution_ratio ─────────────────────────────────────────────

def test_vorticity_ratio_output_shape():
    rng = np.random.default_rng(0)
    x_h = rng.uniform(0, L, (50, 30))
    y_h = rng.uniform(0, L, (50, 30))
    centers, ratio = vorticity_distribution_ratio(x_h, y_h, n_bins=20)
    assert centers.shape == ratio.shape == (20,)


def test_vorticity_ratio_nonnegative():
    rng = np.random.default_rng(0)
    x_h = rng.uniform(0, L, (50, 30))
    y_h = rng.uniform(0, L, (50, 30))
    _, ratio = vorticity_distribution_ratio(x_h, y_h, n_bins=20)
    assert np.all(ratio >= 0)


def test_vorticity_ratio_near_one_for_uniform_input():
    """Uniformly distributed particles should give ratio ≈ 1 in most bins."""
    rng = np.random.default_rng(42)
    x_h = rng.uniform(0, L, (1, 8000))
    y_h = rng.uniform(0, L, (1, 8000))
    _, ratio = vorticity_distribution_ratio(x_h, y_h, n_bins=20,
                                             N_uniform=8000, seed=42)
    assert np.median(ratio) == pytest.approx(1.0, abs=0.35)
