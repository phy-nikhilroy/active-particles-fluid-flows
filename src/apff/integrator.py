"""RK2 integrator with stochastic rotational diffusion for N-particle simulation."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .flow import velocity_field


def _theta_dot(
    x: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    alpha: float,
    C: float,
    U0: float = 1.0,
    L: float = 2 * np.pi,
) -> np.ndarray:
    """Angular velocity: Jeffery alignment term + vorticity coupling + chirality.

    Derived from the Jeffery orbit equation for an ellipsoidal swimmer in
    a 2D flow. For the cellular flow with L=2π and U0=1 this reduces to:
        θ̇ = −α·cos(x)·cos(y)·sin(2θ) + sin(x)·sin(y) + C

    For general L and U0 the prefactor is U0·(2π/L).
    """
    k = 2 * np.pi / L
    return (
        -alpha * U0 * k * np.cos(k * x) * np.cos(k * y) * np.sin(2 * theta)
        + U0 * k * np.sin(k * x) * np.sin(k * y)
        + C
    )


def rk2_step(
    x: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    t: float,
    dt: float,
    alpha: float,
    vp: float,
    C: float,
    Dr: float,
    U0: float,
    L: float,
    B: float,
    nu: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One second-order Runge-Kutta step with optional stochastic rotational diffusion.

    Evolves the state (x, y, θ) of N particles forward by dt.

    Args:
        x, y, theta: Current particle states — arrays of length N.
        t:           Current time.
        dt:          Timestep.
        alpha:       Eccentricity parameter (0 = sphere, →1 = rod-like).
        vp:          Self-propulsion speed.
        C:           Chirality — constant angular drift rate.
        Dr:          Rotational diffusion coefficient (0 = no noise).
        U0, L, B, nu: Flow parameters.
        rng:         NumPy Generator for reproducible noise sampling.

    Returns:
        (x_new, y_new, theta_new) with positions wrapped to [0, L).
    """
    # ── Stage 1: derivatives at current state ────────────────────────────────
    vx1, vy1 = velocity_field(x, y, t, U0, L, B, nu)
    k1_x     = vx1 + vp * np.cos(theta)
    k1_y     = vy1 + vp * np.sin(theta)
    k1_theta = _theta_dot(x, y, theta, alpha, C, U0, L)

    # ── Intermediate state ────────────────────────────────────────────────────
    x_m  = x     + dt * k1_x
    y_m  = y     + dt * k1_y
    th_m = theta + dt * k1_theta

    # ── Stage 2: derivatives at intermediate state ────────────────────────────
    vx2, vy2 = velocity_field(x_m, y_m, t + dt, U0, L, B, nu)
    k2_x     = vx2 + vp * np.cos(th_m)
    k2_y     = vy2 + vp * np.sin(th_m)
    k2_theta = _theta_dot(x_m, y_m, th_m, alpha, C, U0, L)

    # ── RK2 update ────────────────────────────────────────────────────────────
    x_new     = x     + 0.5 * dt * (k1_x     + k2_x)
    y_new     = y     + 0.5 * dt * (k1_y     + k2_y)
    theta_new = theta + 0.5 * dt * (k1_theta + k2_theta)

    # ── Stochastic rotational diffusion ───────────────────────────────────────
    if Dr > 0.0:
        theta_new += np.sqrt(2.0 * Dr * dt) * rng.standard_normal(theta.shape)

    # ── Periodic boundary conditions ──────────────────────────────────────────
    return x_new % L, y_new % L, theta_new


def simulate(
    N: int,
    T: float,
    dt: float,
    alpha: float,
    vp: float,
    C: float = 0.0,
    Dr: float = 0.0,
    U0: float = 1.0,
    L: float = 2 * np.pi,
    B: float = 0.0,
    nu: float = 1.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run a full N-particle simulation and return complete trajectories.

    Particles are initialised with uniform random positions in [0, L)²
    and uniform random orientations in [0, 2π).

    Args:
        N:    Number of particles.
        T:    Total simulation time.
        dt:   Integration timestep (default 0.01 gives good accuracy).
        alpha: Eccentricity (0 = sphere, 0.99 ≈ rod-like).
        vp:   Self-propulsion speed.
        C:    Chirality.
        Dr:   Rotational diffusion coefficient.
        U0, L, B, nu: Flow parameters.
        seed: Random seed for reproducibility.

    Returns:
        x_hist, y_hist, theta_hist — shape (N_steps + 1, N).

    Note:
        Memory scales as 3 × N_steps × N × 8 bytes. For T=200, dt=0.01,
        N=1000 this is ~480 MB. Reduce N or T for memory-constrained runs.
    """
    rng = np.random.default_rng(seed)
    N_steps = int(T / dt)

    x     = rng.uniform(0, L, N)
    y     = rng.uniform(0, L, N)
    theta = rng.uniform(0, 2 * np.pi, N)

    x_hist     = np.empty((N_steps + 1, N))
    y_hist     = np.empty((N_steps + 1, N))
    theta_hist = np.empty((N_steps + 1, N))

    x_hist[0], y_hist[0], theta_hist[0] = x, y, theta

    for step in range(N_steps):
        x, y, theta = rk2_step(
            x, y, theta, step * dt, dt,
            alpha, vp, C, Dr, U0, L, B, nu, rng,
        )
        x_hist[step + 1]     = x
        y_hist[step + 1]     = y
        theta_hist[step + 1] = theta

    return x_hist, y_hist, theta_hist
