import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)


class PIELM_PDE(nn.Module):
    """Spatial PIELM for Poisson/Laplace PDEs with scalar output.

    U(r) = H(r) @ beta,  supports Laplacian and gradient operators.
    """

    def __init__(self, n_hidden: int = 10):
        super().__init__()
        self.n_hidden = n_hidden
        self.W = nn.Parameter(torch.randn(1, n_hidden), requires_grad=False)
        self.B = nn.Parameter(torch.randn(1, n_hidden), requires_grad=False)
        self.beta = nn.Parameter(torch.randn(n_hidden, 1), requires_grad=True)

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        H = torch.tanh(torch.matmul(r, self.W) + self.B)
        return torch.matmul(H, self.beta)

    def H(self, r: torch.Tensor) -> torch.Tensor:
        return torch.tanh(torch.matmul(r, self.W) + self.B)

    def H_r(self, r: torch.Tensor) -> torch.Tensor:
        """dH/dr, shape [N, L, 3]."""
        z = torch.matmul(r, self.W) + self.B
        H = torch.tanh(z)
        dH_dz = 1 - H ** 2
        return dH_dz.unsqueeze(2) * self.W.t().unsqueeze(0)

    def grad_U(self, r: torch.Tensor) -> torch.Tensor:
        dHdr = self.H_r(r)
        N, L, C = dHdr.shape
        grad_u = torch.matmul(dHdr.transpose(1, 2).reshape(-1, L), self.beta)
        return grad_u.view(N, C)

    def H_rr(self, r: torch.Tensor) -> torch.Tensor:
        """Laplacian of H, shape [N, L]."""
        z = torch.matmul(r, self.W) + self.B
        H = torch.tanh(z)
        d2H_dz2 = -2 * H * (1 - H ** 2)
        W_sq_sum = torch.sum(self.W ** 2, dim=0)
        return d2H_dz2 * W_sq_sum

    def grad2_U(self, r: torch.Tensor) -> torch.Tensor:
        """Laplacian of U, shape [N, 1]."""
        return torch.matmul(self.H_rr(r), self.beta)
