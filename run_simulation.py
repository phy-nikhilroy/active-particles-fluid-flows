#!/usr/bin/env python3
"""Demo simulation: particle distribution, vorticity bias, and MSD."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np

from apff.analysis import (
    escape_fraction,
    mean_squared_displacement,
    vorticity_distribution_ratio,
)
from apff.integrator import simulate
from apff.visualization import (
    plot_distribution,
    plot_msd,
    plot_vorticity_ratio,
)

os.makedirs("results", exist_ok=True)
L = 2 * np.pi

# ── Demo 1: Aggregation — rod-like particles at low swimming speed ────────────
print("=" * 60)
print("DEMO 1  α=0.99, vp=0.017  (strong aggregation near separatrices)")
print("=" * 60)
x_h, y_h, _ = simulate(N=500, T=100, dt=0.01,
                         alpha=0.99, vp=0.017, C=0.0, Dr=0.0, seed=42)
frac = escape_fraction(x_h[0], y_h[0], x_h[-1], y_h[-1], L)
print(f"Escape fraction: {frac:.1%}")
plot_distribution(
    x_h[-1], y_h[-1], x_h[0], y_h[0], L=L,
    title="α=0.99, vp=0.017 — aggregation",
    save_path="results/distribution_aggregation.png",
)
print("Saved: results/distribution_aggregation.png\n")

# ── Demo 2: Chiral vorticity bias ─────────────────────────────────────────────
print("=" * 60)
print("DEMO 2  α=0.99, vp=0.15, C=0.5  (chiral vorticity preference)")
print("=" * 60)
x_h2, y_h2, _ = simulate(N=500, T=100, dt=0.01,
                           alpha=0.99, vp=0.15, C=0.5, Dr=0.0, seed=42)
centers, ratio = vorticity_distribution_ratio(x_h2, y_h2, L=L, n_bins=40)
plot_vorticity_ratio(centers, ratio, chirality=0.5,
                     save_path="results/vorticity_ratio_C0.5.png")
print("Saved: results/vorticity_ratio_C0.5.png\n")

# ── Demo 3: MSD with rotational diffusion ─────────────────────────────────────
print("=" * 60)
print("DEMO 3  α=0.0, vp=0.5, Dr=0.05  (diffusive regime MSD)")
print("=" * 60)
x_h3, y_h3, _ = simulate(N=200, T=50, dt=0.01,
                           alpha=0.0, vp=0.5, C=0.0, Dr=0.05, seed=42)
msd = mean_squared_displacement(x_h3, y_h3, L=L)
plot_msd(msd, dt=0.01, save_path="results/msd.png")
print("Saved: results/msd.png\n")

print("All demos complete. Figures saved to results/")
