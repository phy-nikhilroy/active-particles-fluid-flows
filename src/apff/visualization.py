"""Plotting utilities for particle distributions, escape curves, vorticity, and MSD."""

from __future__ import annotations

from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np


def plot_distribution(
    x: np.ndarray,
    y: np.ndarray,
    x_start: Optional[np.ndarray] = None,
    y_start: Optional[np.ndarray] = None,
    L: float = 2 * np.pi,
    title: str = "Particle Distribution",
    save_path: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Scatter plot of final particle positions colored by escape status.

    Blue = escaped starting vortex cell.
    Red  = trapped in starting vortex cell.
    If x_start/y_start are not given, all points are plotted in a single color.
    """
    fig, ax = plt.subplots(figsize=(7, 7))

    if x_start is not None:
        half = L / 2.0
        cx_s = (x_start // half).astype(int) % 2
        cy_s = (y_start // half).astype(int) % 2
        cx_e = (x       // half).astype(int) % 2
        cy_e = (y       // half).astype(int) % 2
        esc = (cx_e != cx_s) | (cy_e != cy_s)
        ax.scatter(x[ esc], y[ esc], s=1, color="#3498db", alpha=0.5, label="Escaped")
        ax.scatter(x[~esc], y[~esc], s=1, color="#e74c3c", alpha=0.5, label="Trapped")
        ax.legend(markerscale=6, fontsize=9)
    else:
        ax.scatter(x, y, s=1, color="#2c3e50", alpha=0.5)

    ax.set_xlim(0, L)
    ax.set_ylim(0, L)
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("y", fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.set_aspect("equal")
    ax.tick_params(which="both", direction="in")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig, ax


def plot_escape_velocity(
    alpha_values: np.ndarray,
    vp_min: np.ndarray,
    save_path: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Minimum escape velocity vs. particle eccentricity (shape)."""
    fig, ax = plt.subplots(figsize=(7, 5))
    mask = ~np.isnan(vp_min)
    ax.plot(alpha_values[mask], vp_min[mask],
            "o-", color="#2ecc71", linewidth=1.8, markersize=5)
    ax.set_xlabel("Eccentricity α", fontsize=12)
    ax.set_ylabel("Minimum escape velocity $v_p$", fontsize=12)
    ax.set_title("Minimum Escape Velocity vs. Particle Shape", fontsize=13)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig, ax


def plot_vorticity_ratio(
    bin_centers: np.ndarray,
    ratio: np.ndarray,
    chirality: float = 0.0,
    save_path: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """P(ω) / P₀(ω) normalized vorticity distribution."""
    fig, ax = plt.subplots(figsize=(7, 5))
    width = (bin_centers[1] - bin_centers[0]) * 0.85
    ax.bar(bin_centers, ratio, width=width, color="#9b59b6", alpha=0.75)
    ax.axhline(1.0, color="k", linestyle="--", linewidth=0.8, label="Uniform baseline (P/P₀ = 1)")
    ax.set_xlabel("Vorticity ω", fontsize=12)
    ax.set_ylabel("P(ω) / P₀(ω)", fontsize=12)
    ax.set_title(f"Normalised Vorticity Distribution  (C = {chirality})", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig, ax


def plot_msd(
    msd: np.ndarray,
    dt: float,
    save_path: Optional[str] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """Mean squared displacement vs. time on log-log axes."""
    t = np.arange(len(msd)) * dt
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(t[1:], msd[1:], color="#e67e22", linewidth=1.5)
    ax.set_xlabel("Time  t", fontsize=12)
    ax.set_ylabel(r"MSD  $\langle|\Delta\mathbf{r}|^2\rangle$", fontsize=12)
    ax.set_title("Mean Squared Displacement", fontsize=13)
    ax.grid(True, which="both", alpha=0.2)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig, ax
