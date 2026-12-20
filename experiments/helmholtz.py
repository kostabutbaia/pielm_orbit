"""1D Helmholtz BVP solved analytically with PIELM, then refined with Adam.

PDE:  u''(x) + omega^2 * sin(omega*x) = 0,  x in [0, 1]
BCs:  u(0) = 0,  u(1) = 0
Solution: u(x) = sin(omega*x)
"""
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from models.pielm import PIELM
from utils.trainers import train_nn

torch.set_default_dtype(torch.float64)

OMEGA = 6 * np.pi
N_HIDDEN = 50
N_COLLOC = 600


def _pinn_loss(model: PIELM, x_train: torch.Tensor):
    u_pred = model(x_train)
    u_x = torch.autograd.grad(u_pred, x_train, grad_outputs=torch.ones_like(u_pred), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x_train, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
    pde = torch.mean((u_xx + OMEGA ** 2 * torch.sin(OMEGA * x_train)) ** 2)
    bc0 = model(torch.tensor([[0.0]])) ** 2
    bc1 = model(torch.tensor([[1.0]])) ** 2
    return pde + bc0.squeeze() + bc1.squeeze()


def run():
    x_train = torch.linspace(0, 1, N_COLLOC).view(-1, 1)
    x_train.requires_grad_(True)

    model = PIELM(n_hidden=N_HIDDEN, n_output=1)

    # --- Closed-form ELM solve ---
    H_T2 = model.H_tt(x_train)                               # [N, L] second deriv of H
    x_bc = torch.tensor([[0.0], [1.0]])
    bc = torch.zeros(2, 1)
    H_bc = model.H(x_bc)                                      # [2, L] at boundaries
    f_t = (-OMEGA ** 2 * torch.sin(OMEGA * x_train)).detach().view(-1, 1)

    # Solve: [H_T2^T H_T2 + H_bc^T H_bc] beta = [H_T2^T f + H_bc^T bc]
    A = H_T2.T @ H_T2 + H_bc.T @ H_bc
    B = H_T2.T @ f_t + H_bc.T @ bc
    beta = torch.linalg.lstsq(A, B).solution
    model.beta = nn.Parameter(beta)

    loss_fn = lambda m: _pinn_loss(m, x_train)
    print(f'Loss after ELM solve:  {loss_fn(model).item():.4e}')

    # --- Optional Adam refinement ---
    train_nn('adam', model, loss_fn, 15000, 1e-4)
    print(f'Loss after Adam:       {loss_fn(model).item():.4e}')

    target = torch.sin(OMEGA * x_train)
    plt.figure()
    plt.plot(x_train.detach(), target.detach(), 'r--', label='Exact solution')
    plt.plot(x_train.detach(), model(x_train).detach(), color='orange', label='PIELM')
    plt.grid()
    plt.legend()
    plt.title(f'Helmholtz 1D — PIELM (omega = {OMEGA:.2f})')
    plt.xlabel('x')
    plt.ylabel('u(x)')
    plt.show()


if __name__ == '__main__':
    run()
