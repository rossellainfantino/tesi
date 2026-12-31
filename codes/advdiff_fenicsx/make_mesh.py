import argparse
import os
from multiprocessing import get_context

import basix.ufl
import numpy as np
import scipy.sparse as sp
import ufl
from dolfinx import fem, mesh
from dolfinx.fem import petsc as fem_petsc
from mpi4py import MPI
from petsc4py import PETSc
from scipy.spatial import Delaunay

LX, LY = 3.0, 2.0
CENTERS = np.array([[0.95, 0.70], [1.50, 1.35], [2.05, 0.70]])  # dalle figure
RADIUS = 0.25                                                   # dalle figure
C_RANGE = (-5.0, 5.0)
KAPPA_RANGE = (0.0025, 0.005)
ALPHA_RANGE = (-np.pi / 4, np.pi / 4)
H = 0.0485  # passo della griglia, scelto per avere Nh vicino a 2763


def make_mesh(h=H, n_smooth=40):
    """Griglia triangolare non strutturata: ritorna (nodi, celle)."""
    nx, ny = round(LX / h), round(LY / h)
    x, y = np.linspace(0, LX, nx + 1), np.linspace(0, LY, ny + 1)
    nc = round(2 * np.pi * RADIUS / h)
    t = 2 * np.pi * np.arange(nc) / nc
    circle = RADIUS * np.column_stack([np.cos(t), np.sin(t)])
    boundary = np.vstack([
        np.column_stack([x, 0 * x]), np.column_stack([x, 0 * x + LY]),
        np.column_stack([0 * y, y])[1:-1], np.column_stack([0 * y + LX, y])[1:-1],
        *(c + circle for c in CENTERS)])

    def dist(p):  # distanza dal bordo, positiva dentro Omega
        d = np.minimum.reduce([p[:, 0], LX - p[:, 0], p[:, 1], LY - p[:, 1]])
        for c in CENTERS:
            d = np.minimum(d, np.linalg.norm(p - c, axis=1) - RADIUS)
        return d

    # Reticolo esagonale all'interno, poi regolarizzato (smoothing laplaciano)
    gx, gy = np.meshgrid(np.arange(0, LX, h), np.arange(0, LY, h * 3**0.5 / 2))
    gx[1::2] += h / 2
    inner = np.column_stack([gx.ravel(), gy.ravel()])
    inner = inner[dist(inner) > 0.6 * h]
    nodes, nb = np.vstack([boundary, inner]), len(boundary)

    def triangulate():
        cells = Delaunay(nodes).simplices
        return cells[dist(nodes[cells].mean(axis=1)) > 1e-3 * h]

    for _ in range(n_smooth):
        cells = triangulate()
        e = np.vstack([cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]]])
        e = np.unique(np.sort(e, axis=1), axis=0)
        A = sp.coo_matrix((np.ones(len(e)), e.T), shape=(len(nodes),) * 2)
        A = (A + A.T).tocsr()
        nodes[nb:] = ((A @ nodes) / A.sum(axis=1).reshape(-1, 1))[nb:]
    return nodes, triangulate()

