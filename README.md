# Active Particles in Fluid Flows

A 2D particle simulation engine studying how **shape**, **chirality**, and **rotational noise** determine the motion of self-propelled particles in a cellular fluid flow.

---

## What it does

- Evolves N particles simultaneously using a vectorized **RK2 integrator** with configurable timestep and periodic boundary conditions
- Models **ellipsoidal shape** via an eccentricity parameter α (0 = sphere, →1 = rod-like) derived from Jeffery's equation
- Adds **chirality** (constant angular drift) and **rotational diffusion** (Gaussian white noise) to the orientation equation
- Supports both **steady** and **time-dependent** cellular flow fields (oscillating separatrices via amplitude B)
- Computes **minimum escape velocity** — the smallest swimming speed at which ≥80% of particles breach their starting vortex cell — as a function of shape
- Analyzes **vorticity preference** via the normalized distribution ratio P(ω)/P₀(ω) across a chirality sweep

---

## Key results

| Parameter varied | Observation |
|---|---|
| α → 1 (rod-like) | Particles accumulate near flow separatrices; minimum escape velocity drops monotonically |
| C ≠ 0 (chiral) | Particles preferentially sample vortices matching their intrinsic rotation direction |
| Dr > 0 (rotational noise) | Aggregation suppressed; distribution approaches uniform above Dr ~ U₀/L |
| B > 0 (oscillating flow) | Separatrices destabilize; inter-vortex transport enhanced even at low swimming speed |

The aggregation of non-spherical particles is analytically grounded: phase space divergence ∇·V = −α cos(x)cos(y)cos(2θ) ≠ 0 for α ≠ 0, which guarantees clustering.

---

## Tech stack

| Tool | Role |
|---|---|
| Python 3 | Core simulation language |
| NumPy | Vectorized particle state arrays, RK2 integration, noise sampling |
| Matplotlib | Spatial distribution plots, escape velocity curves, vorticity histograms |
| Jupyter Notebook | Interactive parameter exploration and figure generation |

---

## Governing equations

Position and orientation of each particle evolve as:

```
ẋ = vx(x, y, t) + vp·cos(θ)
ẏ = vy(x, y, t) + vp·sin(θ)
θ̇ = −α·cos(x)·cos(y)·sin(2θ) + sin(x)·sin(y) + C + √(2Dr)·η(t)
```

The flow is a cellular field derived from the streamfunction:

```
ψ(x, y, t) = (U₀L/2π) · sin(2π(x − B·sin(νt))/L) · sin(2πy/L)
```

---

## Integrator — RK2 with stochastic noise

```python
# Stage 1: derivatives at current state
k1_x = vx(x, y, t) + vp * np.cos(theta)
k1_y = vy(x, y, t) + vp * np.sin(theta)
k1_theta = theta_dot(x, y, theta, alpha, C)

# Intermediate state
x_mid, y_mid, theta_mid = x + dt*k1_x, y + dt*k1_y, theta + dt*k1_theta

# Stage 2: derivatives at intermediate state
k2_x = vx(x_mid, y_mid, t+dt) + vp * np.cos(theta_mid)
k2_y = vy(x_mid, y_mid, t+dt) + vp * np.sin(theta_mid)
k2_theta = theta_dot(x_mid, y_mid, theta_mid, alpha, C)

# RK2 update + rotational noise + periodic BCs
x_new     = x     + (dt/2)*(k1_x     + k2_x)
y_new     = y     + (dt/2)*(k1_y     + k2_y)
theta_new = theta + (dt/2)*(k1_theta + k2_theta) + np.sqrt(2*Dr*dt)*np.random.randn(N)
x_new, y_new = x_new % L, y_new % L
```

---

## Parameters

| Symbol | Default | Description |
|---|---|---|
| α | 0 – 1 | Eccentricity (particle shape) |
| vp | varied | Self-propulsion speed |
| C | 0 | Chirality (constant angular drift) |
| Dr | 0 | Rotational diffusion coefficient |
| B | 0 | Flow oscillation amplitude |
| ν | varied | Flow oscillation frequency |
| dt | 0.01 | Integration timestep |
| T | 200 | Total simulation time |
| L | 2π | Domain size (periodic) |

---

## References

1. Torney & Neufeld (2007). *Transport and Aggregation of Self-Propelled Particles in Fluid Flows*. PRL 99, 078101.
2. Bechinger et al. (2016). *Active particles in complex and crowded environments*. Rev. Mod. Phys. 88.
3. Whitney & Mitchell (2024). *Ballistic to diffusive transition for swimmers in a periodic vortex array*. Phys. Rev. E 110, 034203.
