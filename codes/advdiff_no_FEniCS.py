# Questo è il programma per creare il dataset. Crea soluzioni con FOM. 
# Ci sono due opzioni da passare in input: plot o dataset. 
# Con il comando plot, puoi dare in input \mu, il numero di simulazioni, il seme del generatore di numeri casuali e
# il nome del file png in cui vengono salvati. Altrimenti lo fa con dei valori default. 
# Con il comando dataset, viene generato un grande numero di simulazioni per costruire il dataset. Prende in input il numero 
# di dati nel dataset, il seme del generatore (che è lo stesso per mu e per teta) e il nome del file contenente il dataset. 

import argparse
import os
from multiprocessing import Pool

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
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
    """Solutore a elementi finiti per la concentrazione u."""

    def __init__(self, h=H):
        self.nodes, self.cells = make_mesh(h)
        self.Nh = len(self.nodes)
        P = self.nodes[self.cells]
        x, y = P[..., 0], P[..., 1]
        det = ((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0])
               - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0]))
        self.area = det / 2
        # Gradienti (costanti) delle funzioni di base P1
        self.gx = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0],
                            y[:, 0] - y[:, 1]], 1) / det[:, None]
        self.gy = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2],
                            x[:, 1] - x[:, 0]], 1) / det[:, None]
        self._rows = np.repeat(self.cells, 3, axis=1).ravel()
        self._cols = np.tile(self.cells, (1, 3)).ravel()
        self._K = self._to_sparse(np.einsum(
            "e,eij->eij", self.area,
            self.gx[:, :, None] * self.gx[:, None, :]
            + self.gy[:, :, None] * self.gy[:, None, :]))

        X, Y = self.nodes.T
        self.inlet = np.flatnonzero(X < 1e-9)
        self.free = np.flatnonzero(X >= 1e-9)
        self.g = np.exp(-25 * (Y - 1) ** 2)
        self._solve_stokes()
        # b è lineare in [cos a, sin a, c1, c2, c3]: anche la matrice di
        # trasporto lo è, quindi basta assemblarne cinque una volta sola.
        self._C = [self._advection(*b) for b in zip(self._b_nodes, self._b_bubble)]

    def _to_sparse(self, ke):
        return sp.csc_matrix((ke.ravel(), (self._rows, self._cols)),
                             shape=(self.Nh, self.Nh))

    def _solve_stokes(self):
        """Cinque problemi di Stokes, uno per ogni dato al bordo di base."""
        N, M, a = self.Nh, len(self.cells), self.area
        # Bolla B = 27 l1 l2 l3: int |grad B|^2 = 81/20 |T| sum_i |grad l_i|^2
        kb = sp.diags(81 / 20 * a * (self.gx**2 + self.gy**2).sum(axis=1))
        A = sp.block_diag([self._K, kb])  # gdl di una componente: nodi, bolle

        def divergence(grad):  # -int q d(v)/dx_k
            nod = self._to_sparse(np.repeat(
                -(a[:, None] * grad / 3)[:, None, :], 3, axis=1))
            bub = sp.csc_matrix(((9 / 20 * a[:, None] * grad).ravel(),
                                 (self.cells.ravel(), np.repeat(np.arange(M), 3))),
                                shape=(N, M))
            return sp.hstack([nod, bub])

        Bx, By = divergence(self.gx), divergence(self.gy)
        S = sp.bmat([[A, None, Bx.T], [None, A, By.T], [Bx, By, None]], "csc")

        X, Y = self.nodes.T
        nv = N + M
        data = np.zeros((S.shape[0], 5))
        data[self.inlet, 0] = self.g[self.inlet]
        data[nv + self.inlet, 1] = self.g[self.inlet]
        walls = np.flatnonzero((Y < 1e-9) | (Y > LY - 1e-9))
        fixed = [self.inlet, walls]
        for i, c in enumerate(CENTERS):
            k = np.flatnonzero(np.hypot(*(self.nodes - c).T) < RADIUS + 1e-9)
            data[k, 2 + i] = -(Y[k] - c[1])
            data[nv + k, 2 + i] = X[k] - c[0]
            fixed.append(k)
        fixed = np.unique(np.concatenate(fixed))
        free = np.setdiff1d(np.arange(S.shape[0]), np.r_[fixed, nv + fixed])
        sol = data.copy()
        sol[free] = splu(S[free][:, free]).solve(-(S[free] @ data))
        v = sol[:2 * nv].reshape(2, nv, 5)
        self._b_nodes = np.moveaxis(v[:, :N], 2, 0)   # (5, 2, Nh)
        self._b_bubble = np.moveaxis(v[:, N:], 2, 0)  # (5, 2, n. celle)

    def _advection(self, b_nodes, b_bubble):
        """int (b . grad u) v, integrato esattamente (bolla compresa)."""
        mass = (np.ones((3, 3)) + np.eye(3)) / 12
        bv = np.einsum("kej,ij->kei", b_nodes[:, self.cells], mass)
        bv = (bv + 3 / 20 * b_bubble[:, :, None]) * self.area[:, None]
        return self._to_sparse(bv[0][:, :, None] * self.gx[:, None, :]
                               + bv[1][:, :, None] * self.gy[:, None, :])

    @staticmethod
    def _weights(mu, alpha):
        return np.r_[np.cos(alpha), np.sin(alpha), mu]

    def velocity(self, mu, alpha):
        """Velocità b nei nodi, di forma (2, Nh)."""
        return np.tensordot(self._weights(mu, alpha), self._b_nodes, 1)

    def solve(self, mu, theta):
        """Concentrazione u in R^Nh per mu = [c1,c2,c3], theta = [kappa,alpha]."""
        kappa, alpha = theta
        A = kappa * self._K
        for w, C in zip(self._weights(mu, alpha), self._C):
            A = A + w * C
        A = A.tocsr()[self.free].tocsc()
        u = np.zeros(self.Nh)
        u[self.inlet] = self.g[self.inlet]
        u[self.free] = splu(A[:, self.free]).solve(-(A @ u))
        return u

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
    """Risolve in parallelo le PDE per una lista di coppie (mu, theta). I (mu, theta) che prende in input sono """
    with Pool(processes or os.cpu_count(), _init_worker, (h,)) as pool:
        return np.array(pool.map(_solve_worker, list(zip(mu, theta)), 20))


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
