"""FOM avvezione-diffusione, versione FEniCSx (DOLFINx).

Installazione (provato con DOLFINx 0.11):
    conda create -n fenicsx -c conda-forge "fenics-dolfinx=0.11" mpich petsc4py scipy matplotlib
Uso:
    python advdiff_fenics.py plot
    python advdiff_fenics.py dataset --n 6400
"""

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


class AdvDiffFOM:
    """Solutore a elementi finiti (DOLFINx) per la concentrazione u.

    I vettori in ingresso e in uscita seguono la numerazione di self.nodes;
    DOLFINx rinumera i gdl al suo interno e self._perm fa da traduttore.
    """

    def __init__(self, h=H):
        self.nodes, self.cells = make_mesh(h)
        self.Nh = len(self.nodes)
        # COMM_SELF: ogni processo risolve da solo i propri problemi
        self.mesh = mesh.create_mesh(
            MPI.COMM_SELF, cells=self.cells.astype(np.int64), x=self.nodes,
            e=basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
        self.V = fem.functionspace(self.mesh, ("Lagrange", 1))

        # gdl P1 -> indice del nodo in self.nodes
        geo = self.mesh.geometry
        self._perm = np.empty(self.Nh, dtype=np.int64)
        self._perm[self.V.dofmap.list] = geo.input_global_indices[geo.dofmaps[0]]

        u, v = ufl.TrialFunction(self.V), ufl.TestFunction(self.V)
        self._K = self._assemble(ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx)
        self._g = fem.Function(self.V)
        self._g.interpolate(self._inlet_profile)
        self._inlet = fem.locate_dofs_geometrical(
            self.V, lambda x: np.isclose(x[0], 0))

        self._solve_stokes()
        # b è lineare in [cos a, sin a, c1, c2, c3]: anche la matrice di
        # trasporto lo è, quindi basta assemblarne cinque una volta sola.
        self._C = [self._assemble(ufl.dot(b, ufl.grad(u)) * v * ufl.dx)
                   for b in self._b]

        self._ksp = self._lu_solver()
        self._rhs, self._x = self._K.createVecs()
        self._rhs.set(0)
        self._rhs.array[self._inlet] = self._g.x.array[self._inlet]

    @staticmethod
    def _inlet_profile(x):
        return np.exp(-25 * (x[1] - 1) ** 2)

    @staticmethod
    def _assemble(a, bcs=()):
        A = fem_petsc.assemble_matrix(fem.form(a), bcs=list(bcs))
        A.assemble()
        return A

    @staticmethod
    def _lu_solver(package=None):
        ksp = PETSc.KSP().create(MPI.COMM_SELF)
        ksp.setType("preonly")
        ksp.getPC().setType("lu")
        if package:
            ksp.getPC().setFactorSolverType(package)
        ksp.setErrorIfNotConverged(True)
        return ksp

    def _solve_stokes(self):
        """Cinque problemi di Stokes (elemento MINI), uno per ogni dato di base."""
        cell = self.mesh.basix_cell()
        P1 = basix.ufl.element("Lagrange", cell, 1)
        bubble = basix.ufl.element("Bubble", cell, 3)
        mini = basix.ufl.blocked_element(
            basix.ufl.enriched_element([P1, bubble]), shape=(2,))
        W = fem.functionspace(self.mesh, basix.ufl.mixed_element([mini, P1]))
        Vb, _ = W.sub(0).collapse()

        (w, p), (v, q) = ufl.TrialFunctions(W), ufl.TestFunctions(W)
        a = (ufl.inner(ufl.grad(w), ufl.grad(v))
             - p * ufl.div(v) - q * ufl.div(w)) * ufl.dx
        # Dirichlet su tutto il bordo tranne l'uscita x = LX
        fdim = self.mesh.topology.dim - 1
        self.mesh.topology.create_connectivity(fdim, fdim + 1)
        outlet = mesh.locate_entities_boundary(
            self.mesh, fdim, lambda x: np.isclose(x[0], LX))
        facets = np.setdiff1d(
            mesh.exterior_facet_indices(self.mesh.topology), outlet)
        dofs = fem.locate_dofs_topological((W.sub(0), Vb), fdim, facets)

        def boundary_data(k):
            """k = 0, 1: ingresso lungo x, y; k = 2, 3, 4: rotazione dei cilindri."""
            def f(x):
                val = np.zeros((2, x.shape[1]))
                if k < 2:
                    val[k] = np.where(np.isclose(x[0], 0),
                                      self._inlet_profile(x), 0)
                else:
                    dx, dy = x[0] - CENTERS[k - 2, 0], x[1] - CENTERS[k - 2, 1]
                    on = np.hypot(dx, dy) < RADIUS + 1e-9
                    val[:] = np.where(on, [-dy, dx], 0)
                return val
            return f

        bd = fem.Function(Vb)
        bc = fem.dirichletbc(bd, dofs, W.sub(0))
        a = fem.form(a)
        zero = fem.Constant(self.mesh, PETSc.ScalarType(0))
        L = fem.form(zero * q * ufl.dx)
        ksp = self._lu_solver("mumps")
        A = self._assemble(a, [bc])
        ksp.setOperators(A)

        self._b, self._b_nodes = [], []
        V1 = fem.functionspace(self.mesh, ("Lagrange", 1, (2,)))
        for k in range(5):
            bd.interpolate(boundary_data(k))
            rhs = fem_petsc.assemble_vector(L)
            fem_petsc.apply_lifting(rhs, [a], bcs=[[bc]])
            bc.set(rhs.array_w)
            sol = fem.Function(W)
            ksp.solve(rhs, sol.x.petsc_vec)
            self._b.append(sol.sub(0).collapse())
            b1 = fem.Function(V1)  # valori nei nodi
            b1.interpolate(self._b[-1])
            self._b_nodes.append(self._to_nodes(b1.x.array.reshape(-1, 2)).T)
            rhs.destroy()
        self._b_nodes = np.array(self._b_nodes)  # (5, 2, Nh)
        ksp.destroy()
        A.destroy()

    def _to_nodes(self, values):
        """Dalla numerazione dei gdl di DOLFINx a quella di self.nodes."""
        out = np.empty_like(values)
        out[self._perm] = values
        return out

    @staticmethod
    def _weights(mu, alpha):
        return np.r_[np.cos(alpha), np.sin(alpha), mu]

    def velocity(self, mu, alpha):
        """Velocità b nei nodi, di forma (2, Nh)."""
        return np.tensordot(self._weights(mu, alpha), self._b_nodes, 1)

    def solve(self, mu, theta):
        """Concentrazione u in R^Nh per mu = [c1,c2,c3], theta = [kappa,alpha]."""
        kappa, alpha = theta
        A = self._K.copy()
        A.scale(kappa)
        for w, C in zip(self._weights(mu, alpha), self._C):
            A.axpy(w, C, structure=PETSc.Mat.Structure.SAME_NONZERO_PATTERN)
        A.zeroRowsLocal(self._inlet.astype(np.int32), diag=1.0)
        self._ksp.setOperators(A)
        self._ksp.solve(self._rhs, self._x)
        u = self._to_nodes(self._x.array_r)
        A.destroy()
        return u

    def to_function(self, u):
        """Vettore nodale -> fem.Function, per usarlo in altre forme di FEniCS."""
        f = fem.Function(self.V, name="u")
        f.x.array[:] = u[self._perm]
        return f

    def plot(self, u, ax, **kwargs):
        return ax.tripcolor(*self.nodes.T, self.cells, u, cmap="jet",
                            shading="gouraud", **{"vmin": 0, "vmax": 1, **kwargs})


def sample_theta(size, rng=None):
    rng = np.random.default_rng(rng)
    return np.column_stack([rng.uniform(*KAPPA_RANGE, size),
                            rng.uniform(*ALPHA_RANGE, size)])


_fom = None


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


def main():
    p = argparse.ArgumentParser(description="FOM avvezione-diffusione")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plot", help="soluzioni con lo stesso mu e theta casuale")
    a.add_argument("--mu", type=float, nargs=3, default=[-1, 4, -5])
    a.add_argument("--n", type=int, default=4)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", default="advdiff.png")
    b = sub.add_parser("dataset", help="genera il dataset")
    b.add_argument("--n", type=int, default=6400)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", default="advdiff.npz")
    args = p.parse_args()
    fom = AdvDiffFOM()

    if args.cmd == "plot":
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, args.n, squeeze=False, layout="constrained",
                                 figsize=(3.4 * args.n, 2.8))
        for ax, th in zip(axes[0], sample_theta(args.n, args.seed)):
            im = fom.plot(fom.solve(args.mu, th), ax)
            ax.set_title(rf"$\kappa={th[0]:.4f},\ \alpha={th[1]:.2f}$")
            ax.set_aspect("equal")
            ax.axis("off")
        fig.colorbar(im, ax=axes, shrink=0.7)
        fig.suptitle(rf"$\mu=[{args.mu[0]:g},\,{args.mu[1]:g},\,{args.mu[2]:g}]$")
        fig.savefig(args.out, dpi=150)
    else:
        rng = np.random.default_rng(args.seed)
        mu = rng.uniform(*C_RANGE, (args.n, 3))
        theta = sample_theta(args.n, rng)
        np.savez_compressed(args.out, mu=mu, u=solve_many(mu, theta), theta=theta,
                            nodes=fom.nodes, cells=fom.cells)
    print("Salvato", args.out)


if __name__ == "__main__":
    main()
