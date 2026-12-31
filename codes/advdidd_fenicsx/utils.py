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

from advdiff import AdvDiffFOM




def sample_theta(size, rng=None):
    rng = np.random.default_rng(rng)
    return np.column_stack([rng.uniform(*KAPPA_RANGE, size),
                            rng.uniform(*ALPHA_RANGE, size)])


_fom = None

LX, LY = 3.0, 2.0
CENTERS = np.array([[0.95, 0.70], [1.50, 1.35], [2.05, 0.70]])  # dalle figure
RADIUS = 0.25                                                   # dalle figure
C_RANGE = (-5.0, 5.0)
KAPPA_RANGE = (0.0025, 0.005)
ALPHA_RANGE = (-np.pi / 4, np.pi / 4)
H = 0.0485  # passo della griglia, scelto per avere Nh vicino a 2763


def _init_worker(h):
    global _fom
    _fom = AdvDiffFOM(h)


def _solve_worker(args):
    return _fom.solve(*args)


def solve_many(mu, theta, h=H, processes=None):
    """Risolve in parallelo una lista di coppie (mu, theta)."""
    # "spawn" e non "fork": MPI e PETSc non sopravvivono a un fork
    ctx = get_context("spawn")
    with ctx.Pool(processes or os.cpu_count(), _init_worker, (h,)) as pool:
        out = np.array(pool.map(_solve_worker, list(zip(mu, theta)), 20))
        # Chiusura ordinata: l'uscita dal "with" ucciderebbe i processi e
        # PETSc stamperebbe un errore per ognuno
        pool.close()
        pool.join()
    return out
