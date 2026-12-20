"""1D PINN with partial noisy observations and polynomial baseline.

PDE:  u''(x) + pi^2 * sin(pi*x) = 0,  x in [0, 1]
Data: 30 noisy observations of u(x) = sin(pi*x) + 3x + 1
"""
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from models.mlp import Model
from utils.trainers import train_nn

torch.set_default_dtype(torch.float64)

OMEGA = np.pi
A, B = 1, 4          # boundary values: u(0) = A, u(1) = B
N_DATA = 30
NOISE_STD = 0.1


def _poly_fit(data_x: torch.Tensor, data_y: torch.Tensor, degree: int = 1):
    x = data_x.reshape(-1, 1).detach()
    y = data_y.reshape(-1, 1).detach()
    X = torch.cat([x ** i for i in range(degree + 1)], dim=1)
    coeffs = torch.linalg.lstsq(X, y).solution.squeeze().detach()

    def poly(x_new):
        powers = torch.stack([x_new.squeeze() ** i for i in range(degree + 1)], dim=-1)
        return (powers * coeffs).sum(dim=-1, keepdim=True)

    return poly


def _get_grad_vecs(loss_fn, model: nn.Module):
    """Returns separate gradient vectors for PDE and data loss components."""
    p, b = loss_fn(model)
    grad_p = torch.autograd.grad(p, model.parameters(), retain_graph=True, create_graph=True, allow_unused=True)
    grad_b = torch.autograd.grad(b, model.parameters(), retain_graph=True, create_graph=True, allow_unused=True)
    grad_p = torch.cat([g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1)
                        for g, p in zip(grad_p, model.parameters())])
    grad_b = torch.cat([g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1)
                        for g, p in zip(grad_b, model.parameters())])
    return grad_p, grad_b


def run():
    x_train = torch.linspace(0, 1, 100).view(-1, 1)
    x_train.requires_grad_(True)

    target = torch.sin(np.pi * x_train) + (B - A) * x_train + A
    noise = torch.normal(mean=0.0, std=NOISE_STD, size=x_train.shape)
    data_x = x_train[:N_DATA]
    data_y = (target + noise)[:N_DATA]

    p_fit = _poly_fit(data_x, data_y, degree=1)

    def loss_components(model: nn.Module):
        u_pred = model(data_x)
        u_x = torch.autograd.grad(u_pred, x_train, grad_outputs=torch.ones_like(u_pred), create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, x_train, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
        pde_loss = torch.mean((u_xx + OMEGA ** 2 * torch.sin(OMEGA * x_train)) ** 2)
        data_loss = torch.mean((model(data_x) - data_y) ** 2)
        return pde_loss, data_loss

    def loss_fn(model: nn.Module):
        p, b = loss_components(model)
        return p + 0.55 * b

    model = Model([15], 'tanh')
    train_nn('adam', model, loss_fn, 10000, 1e-2)

    p, b = loss_components(model)
    grad_p, grad_b = _get_grad_vecs(loss_components, model)
    print(f'PDE loss: {p.item():.4e}, Data loss: {b.item():.4e}, '
          f'grad dot product: {torch.dot(grad_p, grad_b).item():.4e}')

    plt.figure()
    plt.plot(data_x.detach(), data_y.detach(), 'b.', label='Noisy data (30 pts)')
    plt.plot(x_train.detach(), target.detach(), 'r--', label='True solution')
    plt.plot(x_train.detach(), p_fit(x_train).detach(), 'g', label='Polynomial fit')
    plt.plot(x_train.detach(), model(x_train).detach(), color='orange', label='PINN')
    plt.grid()
    plt.legend()
    plt.title('1D PINN with Noisy Data')
    plt.xlabel('x')
    plt.ylabel('u(x)')
    plt.show()


if __name__ == '__main__':
    run()
