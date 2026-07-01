import numpy as np
import pytest

from apff.flow import velocity_field, vorticity

L = 2 * np.pi


def test_steady_flow_divergence_free():
    """div(v) = 0 everywhere for incompressible cellular flow (B=0)."""
    x = np.linspace(0.1, L - 0.1, 30)
    y = np.linspace(0.1, L - 0.1, 30)
    X, Y = np.meshgrid(x, y)
    eps = 1e-6
    vx0, _  = velocity_field(X,       Y,       t=0, B=0)
    vxe, _  = velocity_field(X + eps, Y,       t=0, B=0)
    _,  vy0 = velocity_field(X,       Y,       t=0, B=0)
    _,  vye = velocity_field(X,       Y + eps, t=0, B=0)
    div = (vxe - vx0) / eps + (vye - vy0) / eps
    np.testing.assert_allclose(div, 0, atol=1e-4)


def test_velocity_periodic_in_x():
    x = np.linspace(0, L, 25)
    y = np.full(25, 1.2)
    vx1, vy1 = velocity_field(x, y, t=0)
    vx2, vy2 = velocity_field(x + L, y, t=0)
    np.testing.assert_allclose(vx1, vx2, atol=1e-12)
    np.testing.assert_allclose(vy1, vy2, atol=1e-12)


def test_velocity_periodic_in_y():
    x = np.full(25, 1.2)
    y = np.linspace(0, L, 25)
    vx1, vy1 = velocity_field(x, y, t=0)
    vx2, vy2 = velocity_field(x, y + L, t=0)
    np.testing.assert_allclose(vx1, vx2, atol=1e-12)
    np.testing.assert_allclose(vy1, vy2, atol=1e-12)


def test_b0_independent_of_time():
    """Steady flow (B=0) must not change with time."""
    x = np.array([0.5, 1.5, 2.5])
    y = np.array([0.5, 1.5, 2.5])
    vx1, vy1 = velocity_field(x, y, t=0.0,  B=0)
    vx2, vy2 = velocity_field(x, y, t=10.7, B=0)
    np.testing.assert_allclose(vx1, vx2)
    np.testing.assert_allclose(vy1, vy2)


def test_oscillating_flow_varies_with_time():
    """B>0 flow must change between t=0 and t=π/(2ν)."""
    x = np.array([1.0, 2.0])
    y = np.array([1.0, 2.0])
    vx1, _ = velocity_field(x, y, t=0,            B=0.5, nu=1.0)
    vx2, _ = velocity_field(x, y, t=np.pi / 2.0,  B=0.5, nu=1.0)
    assert not np.allclose(vx1, vx2)


def test_vorticity_checkerboard_sign():
    """ω(x, y) = −ω(x + L/2, y): neighbouring cells have opposite rotation."""
    x = np.array([0.5, 1.0, 1.5])
    y = np.array([0.5, 1.0, 1.5])
    w1 = vorticity(x,           y, t=0)
    w2 = vorticity(x + L / 2.0, y, t=0)
    np.testing.assert_allclose(w1, -w2, atol=1e-12)


def test_vorticity_zero_on_cell_boundaries():
    """ω = 0 along x = 0, π, 2π (separatrices for L=2π)."""
    y = np.array([0.3, 0.8, 1.5])
    for x_sep in [0.0, np.pi, 2 * np.pi]:
        w = vorticity(np.full_like(y, x_sep), y, t=0)
        np.testing.assert_allclose(w, 0, atol=1e-12)


def test_vorticity_sign_relation_to_velocity_curl():
    """Numerically verify ω = ∂vy/∂x − ∂vx/∂y against the formula."""
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([0.7, 1.4, 2.1])
    eps = 1e-6
    _, vy_xp = velocity_field(x + eps, y, t=0)
    _, vy_xm = velocity_field(x - eps, y, t=0)
    vx_yp, _ = velocity_field(x, y + eps, t=0)
    vx_ym, _ = velocity_field(x, y - eps, t=0)
    w_numerical = (vy_xp - vy_xm) / (2 * eps) - (vx_yp - vx_ym) / (2 * eps)
    w_formula   = vorticity(x, y, t=0)
    np.testing.assert_allclose(w_numerical, w_formula, atol=1e-5)
