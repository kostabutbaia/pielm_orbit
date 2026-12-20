import torch
import torch.nn as nn
import copy


def _params_to_vec(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.view(-1) for p in model.parameters()])


def _vec_to_params(vec: torch.Tensor, model: nn.Module):
    pointer = 0
    for p in model.parameters():
        n = p.numel()
        p.data = vec[pointer:pointer + n].view_as(p).data
        pointer += n


def _hessian(loss_fn, model: nn.Module) -> torch.Tensor:
    params = [p for p in model.parameters() if p.requires_grad]
    num_params = sum(p.numel() for p in params)
    loss = loss_fn(model)
    grads = torch.autograd.grad(loss, params, create_graph=True)
    grad_vec = torch.cat([g.reshape(-1) for g in grads])
    H = torch.zeros(num_params, num_params)
    for i in range(num_params):
        g2 = torch.autograd.grad(grad_vec[i], params, retain_graph=True)
        H[i] = torch.cat([g.reshape(-1) for g in g2]).detach()
    return H


def train_nn_newton(model: nn.Module, loss_fn, num_epochs: int, lr: float):
    losses, grad_mags = [], []
    for epoch in range(num_epochs):
        loss = loss_fn(model)
        losses.append(loss.item())
        params = list(model.parameters())
        grads = torch.autograd.grad(loss, params, create_graph=True)
        grad_vec = torch.cat([g.reshape(-1) for g in grads])
        grad_mags.append(torch.norm(grad_vec).item())
        H = _hessian(loss_fn, model)
        H_damped = H + 1e-9 * torch.eye(H.shape[0])
        delta = torch.linalg.lstsq(H_damped, grad_vec.unsqueeze(1)).solution.squeeze()
        theta = _params_to_vec(model)
        _vec_to_params(theta - lr * delta, model)
        if (epoch + 1) % 100 == 0:
            print(f'Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.6f}, |grad|: {torch.norm(grad_vec):.4f}')
    return losses, grad_mags


def train_nn_newton_md(model: nn.Module, loss_fn, num_epochs: int, lr: float):
    losses, models = [], []
    for epoch in range(num_epochs):
        loss = loss_fn(model)
        losses.append(loss.item())
        params = list(model.parameters())
        grads = torch.autograd.grad(loss, params, create_graph=True)
        grad_vec = torch.cat([g.reshape(-1) for g in grads])
        H = _hessian(loss_fn, model)
        H_damped = H + 1e-9 * torch.eye(H.shape[0])
        delta = torch.linalg.lstsq(H_damped, grad_vec.unsqueeze(1)).solution.squeeze()
        theta = _params_to_vec(model)
        _vec_to_params(theta - lr * delta, model)
        models.append(copy.deepcopy(model))
        if (epoch + 1) % 10 == 0:
            print(f'Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.6f}, |grad|: {torch.norm(grad_vec):.4f}')
    return models, losses


def train_nn_saddle_free_newton(model: nn.Module, loss_fn, num_epochs: int, lr: float):
    losses, grad_mags = [], []
    for epoch in range(num_epochs):
        loss = loss_fn(model)
        losses.append(loss.item())
        params = list(model.parameters())
        grads = torch.autograd.grad(loss, params, create_graph=True)
        grad_vec = torch.cat([g.reshape(-1) for g in grads])
        grad_mags.append(torch.norm(grad_vec).item())
        H = _hessian(loss_fn, model)
        evals, evecs = torch.linalg.eigh(H)
        H_abs = evecs @ torch.diag(torch.abs(evals) + 1e-4) @ evecs.T
        delta = torch.linalg.lstsq(H_abs, grad_vec.unsqueeze(1)).solution.squeeze()
        theta = _params_to_vec(model)
        _vec_to_params(theta - lr * delta, model)
        if (epoch + 1) % 10 == 0:
            print(f'Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.6f}, |grad|: {torch.norm(grad_vec):.4f}')
    return losses, grad_mags


def train_nn_saddle_free_newton_md(model: nn.Module, loss_fn, num_epochs: int, lr: float):
    losses, grad_mags, models = [], [], []
    for epoch in range(num_epochs):
        loss = loss_fn(model)
        losses.append(loss.item())
        params = list(model.parameters())
        grads = torch.autograd.grad(loss, params, create_graph=True)
        grad_vec = torch.cat([g.reshape(-1) for g in grads])
        grad_mags.append(torch.norm(grad_vec).item())
        H = _hessian(loss_fn, model)
        evals, evecs = torch.linalg.eigh(H)
        H_abs = evecs @ torch.diag(torch.abs(evals) + 1e-4) @ evecs.T
        delta = torch.linalg.lstsq(H_abs, grad_vec.unsqueeze(1)).solution.squeeze()
        theta = _params_to_vec(model)
        _vec_to_params(theta - lr * delta, model)
        models.append(copy.deepcopy(model))
        if (epoch + 1) % 10 == 0:
            print(f'Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.6f}, |grad|: {torch.norm(grad_vec):.4f}')
    return models, losses
