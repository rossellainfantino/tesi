import torch
from torch import nn
import numpy as np 
import math

from utils1 import mlp


class CNF(nn.Module):

    def __init__(self, n, p, K=24, width=128, depth=2):
        super().__init__()
        self.n, self.half = n, n // 2
        args = (self.half + p, self.half, width, depth)
        self.s = nn.ModuleList(mlp(*args) for _ in range(K))
        self.t = nn.ModuleList(mlp(*args) for _ in range(K))

    def _coeffs(self, k, a, mu):
        h = torch.cat([a, mu], 1)
        return torch.tanh(self.s[k](h)), self.t[k](h)

    def forward(self, mu, z):
        """Generazione: z -> c."""
        a, b = z[:, :self.half], z[:, self.half:]
        for k in range(len(self.s)):
            s, t = self._coeffs(k, a, mu)
            a, b = b * s.exp() + t, a  # scambio: gli strati si alternano
        return torch.cat([a, b], 1)

    def log_prob(self, mu, c):
        """Log-densità di c dato mu, Eq. (17)."""
        a, b = c[:, :self.half], c[:, self.half:]
        logdet = 0.0
        for k in reversed(range(len(self.s))):
            a, b = b, a
            s, t = self._coeffs(k, a, mu)
            b = (b - t) * (-s).exp()
            logdet = logdet - s.sum(1)
        z2 = (a**2).sum(1) + (b**2).sum(1)
        return logdet - 0.5 * z2 - 0.5 * self.n * math.log(2 * math.pi)
