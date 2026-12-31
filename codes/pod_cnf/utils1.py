import torch
from torch import nn 
import numpy as np




def mlp(n_in, n_out, width, depth):
    layers = []
    for _ in range(depth):
        layers += [nn.Linear(n_in, width), nn.ReLU()]
        n_in = width
    return nn.Sequential(*layers, nn.Linear(n_in, n_out))

def pod_basis(U, n):
    """Primi n vettori singolari sinistri della matrice degli snapshot."""
    U = U.astype(np.float64)
    _, vecs = np.linalg.eigh(U.T @ U)
    return torch.tensor(vecs[:, ::-1][:, :n].copy(), dtype=torch.float32)


