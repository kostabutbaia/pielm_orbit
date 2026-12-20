"""Apophis asteroid orbit: fit PIELM to real JPL Horizons data.

Requires: pip install astroquery plotly
"""
import torch
import torch.nn as nn
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.animation import PillowWriter
from astroquery.jplhorizons import Horizons

from models.pielm import PIELM

torch.set_default_dtype(torch.float64)

MU_SUN = 0.0002959  # GM_sun in AU³/day²
N_OBS = 5           # number of initial positions used for data constraint
N_ITER = 5          # iterative refinement steps


def _save_gif(snapshots, r_true_np, path):
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection='3d')

    def update(i):
        ax.cla()
        r_pred = snapshots[i]
        label = 'Initial solve' if i == 0 else f'Iteration {i}'
        ax.plot(r_true_np[:, 0], r_true_np[:, 1], r_true_np[:, 2],
                color='orange', linewidth=2, label='Apophis (observed)')
        ax.scatter(r_true_np[:N_OBS, 0], r_true_np[:N_OBS, 1], r_true_np[:N_OBS, 2],
                   color='red', s=40, zorder=5, label='Observations (5 pts)')
        ax.scatter([0], [0], [0], color='gold', s=200, label='Sun')
        ax.plot(r_pred[:, 0], r_pred[:, 1], r_pred[:, 2],
                'g-', linewidth=2, label='PIELM')
        ax.set_xlabel('X (AU)')
        ax.set_ylabel('Y (AU)')
        ax.set_zlabel('Z (AU)')
        ax.legend(loc='upper left', fontsize=8)
        ax.set_title(f'Apophis Orbit — {label}\n({i}/{len(snapshots) - 1} iterations)')

    ani = animation.FuncAnimation(fig, update, frames=len(snapshots), interval=800)
    ani.save(path, writer=PillowWriter(fps=1.25))
    plt.close(fig)
    print(f"GIF saved → {path}")


def run(save_gif=False):
    print("Fetching Apophis trajectory from JPL Horizons...")
    ast = Horizons(id='99942', location='500@10',
                   epochs={'start': '2026-01-01', 'stop': '2026-05-10', 'step': '1d'})
    ast_df = ast.vectors().to_pandas()

    earth = Horizons(id='399', location='500@10',
                     epochs={'start': '2026-01-01', 'stop': '2027-01-01', 'step': '5d'})
    earth_df = earth.vectors().to_pandas()

    t_obs = torch.tensor(ast_df['datetime_jd'].to_numpy(dtype=float)).view(-1, 1)
    t_norm = (2 * (t_obs - t_obs.min()) / (t_obs.max() - t_obs.min())) - 1
    t_range = t_obs.max() - t_obs.min()
    c = 2.0 / t_range

    r_true = torch.column_stack([
        torch.tensor(ast_df['x'].to_numpy(), dtype=torch.float64),
        torch.tensor(ast_df['y'].to_numpy(), dtype=torch.float64),
        torch.tensor(ast_df['z'].to_numpy(), dtype=torch.float64),
    ])
    R_obs = r_true[:N_OBS]

    model = PIELM(n_hidden=10, n_output=3)

    # Initial solve: linearize f(r) ≈ -mu/1^3 * r (assume unit-AU radius)
    H_c = model.H(t_norm)
    H_T2 = model.H_tt(t_norm)
    H_obs = model.H(t_norm[:N_OBS])
    f = -MU_SUN * H_c / 1.0 ** 3
    A = c ** 4 * H_T2.T @ H_T2 + H_obs.T @ H_obs - c ** 2 * H_T2.T @ f
    B = H_obs.T @ R_obs
    beta = torch.linalg.lstsq(A, B).solution
    model.beta = nn.Parameter(beta)

    snapshots = [model(t_norm).detach().numpy().copy()]

    # Iterative refinement
    for i in range(N_ITER):
        H_c = model.H(t_norm)
        H_T2 = model.H_tt(t_norm)
        H_obs = model.H(t_norm[:N_OBS])
        R_mag = torch.norm(H_c @ model.beta, dim=1, keepdim=True)
        f = -MU_SUN * H_c / (R_mag ** 3)
        A = c ** 4 * H_T2.T @ H_T2 + H_obs.T @ H_obs - c ** 2 * H_T2.T @ f
        B = H_obs.T @ R_obs
        beta = torch.linalg.lstsq(A, B).solution
        model.beta = nn.Parameter(beta)
        snapshots.append(model(t_norm).detach().numpy().copy())
        print(f"  Iter {i+1}/{N_ITER} done")

    r_pred = snapshots[-1]
    r_true_np = r_true.numpy()

    if save_gif:
        _save_gif(snapshots, r_true_np, 'orbit_apophis_iterations.gif')

    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=r_pred[:, 0], y=r_pred[:, 1], z=r_pred[:, 2],
        mode='lines', name='PIELM', line=dict(color='green', width=2)
    ))
    fig.add_trace(go.Scatter3d(
        x=earth_df['x'], y=earth_df['y'], z=earth_df['z'],
        mode='lines', name='Earth Orbit', line=dict(color='blue', width=2)
    ))
    fig.add_trace(go.Scatter3d(
        x=ast_df['x'], y=ast_df['y'], z=ast_df['z'],
        mode='lines+markers', name='Apophis (observed)',
        line=dict(color='orange', width=5), marker=dict(size=4)
    ))
    fig.add_trace(go.Scatter3d(
        x=[0], y=[0], z=[0], mode='markers', name='Sun',
        marker=dict(size=10, color='yellow', symbol='circle')
    ))
    fig.update_layout(
        title='Apophis vs Earth Orbit (Heliocentric)',
        scene=dict(xaxis_title='X (AU)', yaxis_title='Y (AU)', zaxis_title='Z (AU)',
                   aspectmode='data'),
        margin=dict(l=0, r=0, b=0, t=40)
    )
    fig.show()


if __name__ == '__main__':
    run()
