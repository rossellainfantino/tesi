"""FOM per il problema di elasticità lineare bifasica (Sezione 4.3 di POD-CNF,
Violante, Franco, Manzoni, arXiv:2611.02787).

    -div( lam_theta (div u) I + nu (grad u + grad u^T) ) = -g    in (0,1)^2
    u = 0                                                        su Gamma_bottom
    sigma n = [0, -m] 1_{[1/2-delta, 1/2+delta]}(x1)             su Gamma_top
    sigma n = 0                                                  sui lati

Parametri osservati  mu = [m, delta] ~ U([1,2] x [0.15,0.25])
Parametro nascosto   theta ~ U(0, 2 pi), orientazione dell'interfaccia
Discretizzazione     P1 per u, P0 per lam, griglia 30x30 -> Nh = 1922

L'articolo NON riporta nu e g: i default NU e G sono stime dalla Fig. 9.

Uso:
    python elasticity.py plot --m 1 --delta 0.25 --theta 3.5 35
    python elasticity.py dataset --n 6400 --out elasticity.npz
"""
import argparse

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

M_RANGE = (1.0, 2.0)
DELTA_RANGE = (0.15, 0.25)
LAM_1, LAM_2 = 0.1, 7.1  # Eq. (33): fase B1_theta (morbida), resto del dominio

# Non riportati nell'articolo: stimati (precisione indicativa di qualche %)
# sovrapponendo le soluzioni alla Fig. 9. Se si hanno i valori originali,
# sostituirli qui o passarli al costruttore.
NU = 0.75  # modulo di taglio
G = 0.58   # intensità della gravità, diretta verso il basso


class ElasticityFOM:
    """Solutore a elementi finiti. I gdl sono ordinati come [ux, uy]."""

    def __init__(self, n=30, nu=NU, g=G, lam1=LAM_1, lam2=LAM_2):
        self.n, self.nu, self.g = n, nu, g
        self.lam1, self.lam2 = lam1, lam2

        # Griglia strutturata: ogni quadrato è diviso dalla diagonale "/"
        s = np.linspace(0.0, 1.0, n + 1)
        X, Y = np.meshgrid(s, s)
        self.nodes = np.column_stack([X.ravel(), Y.ravel()])
        self.n_nodes = len(self.nodes)
        self.Nh = 2 * self.n_nodes
        i, j = np.meshgrid(np.arange(n), np.arange(n))
        a = (j * (n + 1) + i).ravel()
        b, c, d = a + 1, a + n + 1, a + n + 2
        self.cells = np.vstack([np.column_stack([a, b, d]),
                                np.column_stack([a, d, c])])
        self.centroids = self.nodes[self.cells].mean(axis=1)
        self.top = np.arange(n * (n + 1), (n + 1) ** 2)
        bottom = np.arange(n + 1)
        self.free = np.setdiff1d(np.arange(self.Nh),
                                 np.r_[bottom, bottom + self.n_nodes])
        self._assemble()

    def _assemble(self):
        P = self.nodes[self.cells]
        x, y = P[..., 0], P[..., 1]
        area = 0.5 * ((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0])
                      - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0]))
        # Gradienti (costanti) delle funzioni di base P1
        gx = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0],
                       y[:, 0] - y[:, 1]], 1) / (2 * area[:, None])
        gy = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2],
                       x[:, 1] - x[:, 0]], 1) / (2 * area[:, None])
        zero = np.zeros_like(gx)
        div = np.hstack([gx, gy])
        exx, eyy = np.hstack([gx, zero]), np.hstack([zero, gy])
        gxy = np.hstack([gy, gx])  # d(ux)/dy + d(uy)/dx

        def outer(v):
            return np.einsum("e,ei,ej->eij", area, v, v)

        # nu (grad u + grad u^T) : grad v
        k_shear = 2 * outer(exx) + 2 * outer(eyy) + outer(gxy)
        self._k_div = outer(div)

        dofs = np.hstack([self.cells, self.cells + self.n_nodes])
        self._rows = np.repeat(dofs, 6, axis=1).ravel()
        self._cols = np.tile(dofs, (1, 6)).ravel()
        self._K_shear = self._to_sparse(k_shear)

        # Forza di volume -g, con g = (0, G)
        self._f_body = np.zeros(self.Nh)
        np.add.at(self._f_body, self.cells + self.n_nodes,
                  -self.g * area[:, None] / 3)

    def _to_sparse(self, ke):
        return sp.csc_matrix((ke.ravel(), (self._rows, self._cols)),
                             shape=(self.Nh, self.Nh))

    def lame(self, theta):
        """lam_theta (P0, valutata nei baricentri).

        L'interfaccia passa per il centro del quadrato con angolo theta;
        B1_theta è il semipiano alla sua sinistra (sopra, se theta = 0).
        """
        d = self.centroids - 0.5
        in_b1 = -np.sin(theta) * d[:, 0] + np.cos(theta) * d[:, 1] > 0
        return np.where(in_b1, self.lam1, self.lam2)

    def load(self, m, delta):
        """Termine noto. La trazione è integrata esattamente su ogni lato,
        anche quando il bordo del carico cade all'interno di un elemento."""
        f = self._f_body.copy()
        h = 1.0 / self.n
        x0 = self.nodes[self.top[:-1], 0]
        lo = np.clip((0.5 - delta - x0) / h, 0, 1)
        hi = np.clip((0.5 + delta - x0) / h, 0, 1)
        right = h * (hi**2 - lo**2) / 2
        left = h * (hi - lo) - right
        np.add.at(f, self.top[:-1] + self.n_nodes, -m * left)
        np.add.at(f, self.top[1:] + self.n_nodes, -m * right)
        return f

    def stiffness(self, theta):
        return self.nu * self._K_shear + self._to_sparse(
            self.lame(theta)[:, None, None] * self._k_div)

    def solve(self, mu, theta):
        """Soluzione u in R^Nh per mu = [m, delta] e theta (radianti)."""
        m, delta = mu
        K = self.stiffness(theta)[self.free][:, self.free]
        u = np.zeros(self.Nh)
        # K è simmetrica definita positiva
        lu = splu(K, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                  options={"SymmetricMode": True})
        u[self.free] = lu.solve(self.load(m, delta)[self.free])
        return u

    def sample_conditional(self, mu, size, rng=None):
        """Campioni i.i.d. dalla legge p(u | mu): ritorna (U, theta)."""
        rng = np.random.default_rng(rng)
        theta = rng.uniform(0, 2 * np.pi, size)
        return np.array([self.solve(mu, t) for t in theta]), theta

    def sample_joint(self, size, rng=None):
        """Coppie con mu ~ U(P), theta ~ U(0, 2 pi): ritorna (mu, U, theta)."""
        rng = np.random.default_rng(rng)
        mu = np.column_stack([rng.uniform(*M_RANGE, size),
                              rng.uniform(*DELTA_RANGE, size)])
        theta = rng.uniform(0, 2 * np.pi, size)
        return mu, np.array([self.solve(p, t) for p, t in zip(mu, theta)]), theta

    def plot(self, u, ax, **kwargs):
        """Configurazione deformata, colorata con |u|."""
        U = u.reshape(2, -1).T
        x = self.nodes + U
        return ax.tripcolor(x[:, 0], x[:, 1], self.cells,
                            np.linalg.norm(U, axis=1), cmap="jet", **kwargs)


def main():
    p = argparse.ArgumentParser(description="FOM elasticità bifasica")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plot", help="disegna una o più soluzioni")
    a.add_argument("--m", type=float, default=1.0)
    a.add_argument("--delta", type=float, default=0.25)
    a.add_argument("--theta", type=float, nargs="+", default=[3.5, 35.0],
                   help="angoli in gradi")
    a.add_argument("--out", default="elasticity.png")
    b = sub.add_parser("dataset", help="genera il dataset")
    b.add_argument("--n", type=int, default=6400)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", default="elasticity.npz")
    for q in (a, b):
        q.add_argument("--nu", type=float, default=NU)
        q.add_argument("--g", type=float, default=G)
    args = p.parse_args()
    fom = ElasticityFOM(nu=args.nu, g=args.g)

    if args.cmd == "plot":
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        U = [fom.solve((args.m, args.delta), np.deg2rad(t)) for t in args.theta]
        vmax = max(np.linalg.norm(u.reshape(2, -1), axis=0).max() for u in U)
        fig, axes = plt.subplots(1, len(U), squeeze=False, sharex=True,
                                 sharey=True, figsize=(5 * len(U), 4),
                                 layout="constrained")
        for ax, u, t in zip(axes[0], U, args.theta):
            im = fom.plot(u, ax, vmin=0, vmax=vmax)
            ax.set(title=rf"$\theta={t:g}\degree$", aspect="equal",
                   xticks=[], yticks=[])
        fig.colorbar(im, ax=axes, label=r"$|u|$")
        fig.suptitle(rf"$\mu=[{args.m:g},\,{args.delta:g}]$")
        fig.savefig(args.out, dpi=150)
    else:
        mu, U, theta = fom.sample_joint(args.n, args.seed)
        np.savez_compressed(args.out, mu=mu, u=U, theta=theta,
                            nodes=fom.nodes, cells=fom.cells,
                            nu=args.nu, g=args.g)
    print("Salvato", args.out)


if __name__ == "__main__":
    main()
