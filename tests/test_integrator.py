import numpy as np
import pytest

from apff.integrator import rk2_step, simulate

L = 2 * np.pi


def _rng():
    return np.random.default_rng(0)


# ── rk2_step ─────────────────────────────────────────────────────────────────

def test_output_shape_matches_input():
    N = 15
    x, y, theta = np.ones(N), np.ones(N), np.zeros(N)
    xn, yn, tn = rk2_step(x, y, theta, t=0, dt=0.01,
                           alpha=0.5, vp=0.1, C=0, Dr=0,
                           U0=1, L=L, B=0, nu=1, rng=_rng())
    assert xn.shape == yn.shape == tn.shape == (N,)


def test_positions_stay_in_domain():
    """After many steps all positions must remain in [0, L)."""
    N = 100
    rng = np.random.default_rng(1)
    x     = rng.uniform(0, L, N)
    y     = rng.uniform(0, L, N)
    theta = rng.uniform(0, 2 * np.pi, N)
    for _ in range(500):
        x, y, theta = rk2_step(x, y, theta, t=0, dt=0.01,
                                alpha=0.9, vp=0.2, C=0.1, Dr=0,
                                U0=1, L=L, B=0, nu=1, rng=rng)
    assert np.all(x >= 0) and np.all(x < L)
    assert np.all(y >= 0) and np.all(y < L)


def test_deterministic_without_noise():
    """Two identical calls with Dr=0 must return the same result."""
    x     = np.array([1.0, 2.0, 3.0])
    y     = np.array([1.0, 2.0, 3.0])
    theta = np.zeros(3)
    kwargs = dict(t=0, dt=0.01, alpha=0.5, vp=0.1, C=0, Dr=0,
                  U0=1, L=L, B=0, nu=1)
    xn1, *_ = rk2_step(x, y, theta, **kwargs, rng=np.random.default_rng(7))
    xn2, *_ = rk2_step(x, y, theta, **kwargs, rng=np.random.default_rng(7))
    np.testing.assert_array_equal(xn1, xn2)


def test_stagnation_point_passive_particle():
    """A passive particle (vp=0, alpha=0, C=0, Dr=0) at a stagnation point
    of the steady flow must not move.

    For L=2π: vx(π/2, π/2) = sin(π/2)*cos(π/2) = 0 and
              vy(π/2, π/2) = −cos(π/2)*sin(π/2) = 0.
    """
    x0    = np.array([np.pi / 2])
    y0    = np.array([np.pi / 2])
    theta = np.array([0.5])
    xn, yn, _ = rk2_step(x0, y0, theta, t=0, dt=0.01,
                          alpha=0.0, vp=0.0, C=0, Dr=0,
                          U0=1, L=L, B=0, nu=1, rng=_rng())
    np.testing.assert_allclose(xn, x0, atol=1e-12)
    np.testing.assert_allclose(yn, y0, atol=1e-12)


def test_noise_changes_orientation():
    """With Dr > 0 two calls with different seeds must yield different theta."""
    x     = np.ones(10)
    y     = np.ones(10)
    theta = np.zeros(10)
    _, _, th1 = rk2_step(x, y, theta, t=0, dt=0.01,
                          alpha=0, vp=0, C=0, Dr=0.1,
                          U0=1, L=L, B=0, nu=1, rng=np.random.default_rng(1))
    _, _, th2 = rk2_step(x, y, theta, t=0, dt=0.01,
                          alpha=0, vp=0, C=0, Dr=0.1,
                          U0=1, L=L, B=0, nu=1, rng=np.random.default_rng(2))
    assert not np.allclose(th1, th2)


# ── simulate ─────────────────────────────────────────────────────────────────

def test_simulate_output_shape():
    N, T, dt = 20, 0.5, 0.01
    xh, yh, th = simulate(N, T, dt, alpha=0.5, vp=0.1, seed=0)
    steps = int(T / dt) + 1
    assert xh.shape == yh.shape == th.shape == (steps, N)


def test_simulate_reproducible():
    xh1, yh1, _ = simulate(10, 0.3, 0.01, alpha=0.5, vp=0.1, seed=99)
    xh2, yh2, _ = simulate(10, 0.3, 0.01, alpha=0.5, vp=0.1, seed=99)
    np.testing.assert_array_equal(xh1, xh2)
    np.testing.assert_array_equal(yh1, yh2)


def test_simulate_different_seeds_differ():
    xh1, _, _ = simulate(10, 0.2, 0.01, alpha=0.5, vp=0.1, seed=1)
    xh2, _, _ = simulate(10, 0.2, 0.01, alpha=0.5, vp=0.1, seed=2)
    assert not np.array_equal(xh1, xh2)


def test_simulate_all_positions_in_domain():
    xh, yh, _ = simulate(50, 0.5, 0.01, alpha=0.9, vp=0.15, seed=0)
    assert np.all(xh >= 0) and np.all(xh < L)
    assert np.all(yh >= 0) and np.all(yh < L)


def test_simulate_initial_row_is_random_uniform():
    """First row of x_hist must be in [0, L) — uniformly initialised."""
    xh, yh, _ = simulate(200, 0.1, 0.01, alpha=0, vp=0, seed=0)
    assert np.all(xh[0] >= 0) and np.all(xh[0] < L)
    assert np.all(yh[0] >= 0) and np.all(yh[0] < L)
