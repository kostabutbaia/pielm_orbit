import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)


class PIELM(nn.Module):
    """Temporal PIELM: fixed hidden weights, closed-form output weights.

    r(t) = H(t) @ beta,  H_ij = tanh(W_j * tau_i + B_j)
    where tau is t normalized to [-1, 1].
    """

    def __init__(self, n_hidden: int = 10, n_output: int = 3):
        super().__init__()
        self.n_hidden = n_hidden
        self.W = nn.Parameter(torch.randn(1, n_hidden), requires_grad=False)
        self.B = nn.Parameter(torch.randn(1, n_hidden), requires_grad=False)
        self.beta = nn.Parameter(torch.randn(n_hidden, n_output), requires_grad=True)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return torch.matmul(self.H(t), self.beta)

    def H(self, t: torch.Tensor) -> torch.Tensor:
        """Hidden activations, shape [N, L]."""
        return torch.tanh(torch.matmul(t, self.W) + self.B)

    def H_tt(self, t: torch.Tensor) -> torch.Tensor:
        """d²H/dtau², shape [N, L]."""
        H = self.H(t)
        return -2.0 * (self.W ** 2) * H * (1.0 - H ** 2)

    def get_derivatives(self, t: torch.Tensor, t_range: torch.Tensor):
        """Velocity and acceleration in original time units.

        Returns (velocity [N, n_output], acceleration [N, n_output]).
        """
        c = 2.0 / t_range
        H = self.H(t)
        dH = self.W * (1.0 - H ** 2)
        d2H = -2.0 * (self.W ** 2) * H * (1.0 - H ** 2)
        velocity = torch.matmul(dH, self.beta) * c
        acceleration = torch.matmul(d2H, self.beta) * (c ** 2)
        return velocity, acceleration
