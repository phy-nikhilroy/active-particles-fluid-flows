"""Analysis routines: escape fraction, min escape velocity, vorticity ratio, MSD."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .flow import vorticity
from .integrator import rk2_step


def escape_fraction(
    x_start: np.ndarray,
    y_start: np.ndarray,
    x_end: np.ndarray,
    y_end: np.ndarray,
    L: float = 2 * np.pi,
) -> float:
    """Fraction of particles that moved to a different vortex cell.

    The domain [0, L)² is partitioned into 2×2 vortex cells of size L/2 each.
    A particle has escaped when its (cell_x, cell_y) index changes between
    start and end of the simulation.

    Args:
        x_start, y_start: Initial positions (length N).
        x_end,   y_end:   Final positions (length N).
        L:                Domain size.

    Returns:
        Escape fraction in [0, 1].
    """
    half = L / 2.0
    cx_s = (x_start // half).astype(int) % 2
    cy_s = (y_start // half).astype(int) % 2
    cx_e = (x_end   // half).astype(int) % 2
    cy_e = (y_end   // half).astype(int) % 2
    escaped = (cx_e != cx_s) | (cy_e != cy_s)
    return float(escaped.sum()) / len(x_start)


def min_escape_velocity(
    alpha_values: np.ndarray,
    N: int = 500,
    T: float = 200.0,
    dt: float = 0.01,
    threshold: float = 0.8,
    vp_range: np.ndarray | None = None,
    U0: float = 1.0,
    L: float = 2 * np.pi,
    seed: int = 42,
) -> np.ndarray:
    """Minimum self-propulsion speed for ≥ threshold fraction of particles to escape.

    For each α in alpha_values, sweeps vp from low to high and returns the
    smallest vp at which escape_fraction ≥ threshold (default 80%).
    Returns NaN where no vp in vp_range achieves the threshold.

    This reproduces Figure 4 of the project report (vp_min vs. α).

    Args:
        alpha_values: 1D array of eccentricity values to sweep.
        N:            Particles per run.
        T:            Simulation duration.
        dt:           Timestep.
        threshold:    Escape fraction required (default 0.8).
        vp_range:     vp values to try; defaults to 0.001–0.5 step 0.002.
        U0, L, seed:  Flow and RNG parameters.

    Returns:
        Array of minimum escape velocities, same length as alpha_values.

    Note:
        Runtime scales as O(len(alpha_values) × len(vp_range) × N × T/dt).
        For a full sweep this can take several minutes.
    """
    if vp_range is None:
        vp_range = np.arange(0.001, 0.5, 0.002)

    N_steps = int(T / dt)
    min_vp = np.full(len(alpha_values), np.nan)
    base_rng = np.random.default_rng(seed)

    for ai, alpha in enumerate(alpha_values):
        x0    = base_rng.uniform(0, L, N)
        y0    = base_rng.uniform(0, L, N)
        theta0 = base_rng.uniform(0, 2 * np.pi, N)

        for vp in vp_range:
            rng = np.random.default_rng(seed + ai * 100_000 + int(vp * 10_000))
            x, y, theta = x0.copy(), y0.copy(), theta0.copy()

            for step in range(N_steps):
                x, y, theta = rk2_step(
                    x, y, theta, step * dt, dt,
                    alpha, vp, 0.0, 0.0, U0, L, 0.0, 1.0, rng,
                )

            if escape_fraction(x0, y0, x, y, L) >= threshold:
                min_vp[ai] = vp
                break

    return min_vp


def vorticity_distribution_ratio(
    x_hist: np.ndarray,
    y_hist: np.ndarray,
    N_uniform: int = 10_000,
    L: float = 2 * np.pi,
    n_bins: int = 50,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalised vorticity distribution P(ω) / P₀(ω).

    P(ω)  is the vorticity histogram from all particle trajectory positions.
    P₀(ω) is the reference histogram from uniformly distributed particles.
    The ratio removes geometric sampling bias and isolates the chiral or
    shape-induced preference for specific vorticity regions.

    Args:
        x_hist, y_hist: Trajectory arrays of shape (N_steps+1, N).
        N_uniform:      Reference particle count.
        L:              Domain size.
        n_bins:         Number of histogram bins.
        seed:           Seed for the uniform reference sample.

    Returns:
        (bin_centers, ratio) — both shape (n_bins,).
    """
    omega_sampled = vorticity(x_hist.ravel(), y_hist.ravel(), t=0, L=L)

    rng = np.random.default_rng(seed)
    x_u = rng.uniform(0, L, N_uniform)
    y_u = rng.uniform(0, L, N_uniform)
    omega_uniform = vorticity(x_u, y_u, t=0, L=L)

    bins = np.linspace(omega_sampled.min(), omega_sampled.max(), n_bins + 1)
    P,  _ = np.histogram(omega_sampled, bins=bins, density=True)
    P0, _ = np.histogram(omega_uniform, bins=bins, density=True)

    ratio = np.where(P0 > 0, P / P0, 0.0)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    return bin_centers, ratio


def mean_squared_displacement(
    x_hist: np.ndarray,
    y_hist: np.ndarray,
    L: float = 2 * np.pi,
) -> np.ndarray:
    """MSD averaged over all particles at each timestep, with periodic unwrapping.

    Displacement is tracked cumulatively. At each step, jumps larger than L/2
    are corrected to account for particles crossing a periodic boundary.

    Args:
        x_hist, y_hist: Trajectory arrays of shape (N_steps+1, N).
        L:              Domain size.

    Returns:
        1D array of length N_steps + 1. MSD[0] = 0 by definition.
    """
    dx = np.diff(x_hist, axis=0)
    dy = np.diff(y_hist, axis=0)

    # Unwrap periodic jumps: if |jump| > L/2, the particle crossed a boundary
    dx -= L * np.round(dx / L)
    dy -= L * np.round(dy / L)

    cum_x = np.vstack([np.zeros((1, x_hist.shape[1])), np.cumsum(dx, axis=0)])
    cum_y = np.vstack([np.zeros((1, y_hist.shape[1])), np.cumsum(dy, axis=0)])

    return (cum_x ** 2 + cum_y ** 2).mean(axis=1)
