"""Synthetic circular orbit: reconstruct full trajectory from 5 observations."""
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.animation import PillowWriter

from models.pielm import PIELM

torch.set_default_dtype(torch.float64)

MU = 0.000975  # omega^2 * a^3 for the synthetic circular orbit


def _make_data(n_points: int, t_max: float):
    t = torch.linspace(0, t_max, n_points).view(-1, 1)
    x = 1.5 * torch.cos(0.017 * t)
    y = 1.5 * torch.sin(0.017 * t)
    z = torch.zeros_like(x)
    return t, torch.cat([x, y, z], dim=1)


def _solve_pielm(model: PIELM, t_norm, t_range, r_obs, n_obs=5, mu=MU, n_iter=5):
    """Closed-form PIELM solve with iterative gravity linearization.

    Returns a list of r_pred snapshots: [initial_solve, iter_1, ..., iter_n_iter].
    """
    c = 2.0 / t_range

    H_c = model.H(t_norm)
    H_T2 = model.H_tt(t_norm)
    H_obs = model.H(t_norm[:n_obs])
    R_obs = r_obs[:n_obs]

    # Initial solve: linearize f(r) ≈ -mu/R0^3 * r
    f = -mu * H_c / 20.0 ** 3
    A = c ** 4 * H_T2.T @ H_T2 + H_obs.T @ H_obs - c ** 2 * H_T2.T @ f
    B = H_obs.T @ R_obs
    beta = torch.linalg.lstsq(A, B).solution
    model.beta = nn.Parameter(beta)

    snapshots = [model(t_norm).detach().clone()]

    # Iterative refinement using current prediction for radius
    for _ in range(n_iter):
        H_c = model.H(t_norm)
        H_T2 = model.H_tt(t_norm)
        H_obs = model.H(t_norm[:n_obs])
        R_mag = torch.norm(H_c @ model.beta, dim=1, keepdim=True)
        f = -mu * H_c / (R_mag ** 3)
        A = c ** 4 * H_T2.T @ H_T2 + H_obs.T @ H_obs - c ** 2 * H_T2.T @ f
        B = H_obs.T @ R_obs
        beta = torch.linalg.lstsq(A, B).solution
        model.beta = nn.Parameter(beta)
        snapshots.append(model(t_norm).detach().clone())

    return snapshots


def _save_gif(snapshots, r_obs, r_full, path):
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(projection='3d')

    def update(i):
        ax.cla()
        r_pred = snapshots[i]
        label = 'Initial solve' if i == 0 else f'Iteration {i}'
        ax.plot(r_obs[:, 0], r_obs[:, 1], r_obs[:, 2],
                'r.', markersize=10, label='Observations (5 pts)')
        ax.plot(r_full[:, 0], r_full[:, 1], r_full[:, 2],
                'b--', linewidth=1.5, label='True Orbit')
        ax.plot(r_pred[:, 0], r_pred[:, 1], r_pred[:, 2],
                'g-', linewidth=2, label='PIELM')
        ax.set_zlim(-2, 2)
        ax.legend(loc='upper left', fontsize=8)
        ax.set_title(f'Synthetic Circular Orbit — {label}\n({i}/{len(snapshots) - 1} iterations)')

    ani = animation.FuncAnimation(fig, update, frames=len(snapshots), interval=800)
    ani.save(path, writer=PillowWriter(fps=1.25))
    plt.close(fig)
    print(f"GIF saved → {path}")


def run(save_gif=False):
    t_obs, r_true = _make_data(50, 100)
    _, r_full = _make_data(50, 2 * np.pi / 0.017)

    t_norm = (2 * (t_obs - t_obs.min()) / (t_obs.max() - t_obs.min())) - 1
    t_range = t_obs.max() - t_obs.min()

    model = PIELM(n_hidden=10, n_output=3)
    snapshots = _solve_pielm(model, t_norm, t_range, r_true)

    r_pred = snapshots[-1]

    if save_gif:
        _save_gif(snapshots, r_true, r_full, 'orbit_synthetic_iterations.gif')

    ax = plt.figure().add_subplot(projection='3d')
    ax.plot(r_true[:5, 0], r_true[:5, 1], r_true[:5, 2], 'r.', markersize=8, label='Observations (5 pts)')
    ax.plot(r_full[:, 0], r_full[:, 1], r_full[:, 2], 'b--', label='True Orbit')
    ax.plot(r_pred[:, 0], r_pred[:, 1], r_pred[:, 2], 'g.', label='PIELM')
    ax.set_zlim(-1, 1)
    ax.legend()
    ax.set_title('Synthetic Circular Orbit — PIELM')
    plt.show()


if __name__ == '__main__':
    run()
