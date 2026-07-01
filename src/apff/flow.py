"""Cellular fluid flow field: velocity and vorticity."""

from __future__ import annotations

import numpy as np


def velocity_field(
    x: np.ndarray,
    y: np.ndarray,
    t: float,
    U0: float = 1.0,
    L: float = 2 * np.pi,
    B: float = 0.0,
    nu: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Velocity of the cellular flow derived from streamfunction
    ψ = (U₀L/2π) · sin(2π(x − B·sin(νt))/L) · sin(2πy/L).

    Args:
        x, y: Particle positions (arrays).
        t:    Current time.
        U0:   Characteristic flow speed.
        L:    Domain size (periodic). Defaults to 2π.
        B:    Oscillation amplitude. B=0 gives steady flow.
        nu:   Oscillation frequency.

    Returns:
        (vx, vy) — same shape as x and y.
    """
    k = 2 * np.pi / L
    phase_x = k * (x - B * np.sin(nu * t))
    phase_y = k * y
    vx =  U0 * np.sin(phase_x) * np.cos(phase_y)
    vy = -U0 * np.cos(phase_x) * np.sin(phase_y)
    return vx, vy


def vorticity(
    x: np.ndarray,
    y: np.ndarray,
    t: float = 0.0,
    U0: float = 1.0,
    L: float = 2 * np.pi,
    B: float = 0.0,
    nu: float = 1.0,
) -> np.ndarray:
    """Local vorticity ω = ∂vy/∂x − ∂vx/∂y at particle positions.

    For the cellular flow:
        ω = 2·U₀·(2π/L)·sin(2π(x − B·sin(νt))/L)·sin(2πy/L)
    """
    k = 2 * np.pi / L
    phase_x = k * (x - B * np.sin(nu * t))
    phase_y = k * y
    return 2 * U0 * k * np.sin(phase_x) * np.sin(phase_y)
