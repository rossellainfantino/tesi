"""POD-CNF (Sezione 3 di Violante, Franco, Manzoni, arXiv:2611.02787) e Fig. 4.

    Phi(mu, z) = V phi(mu, z),   z ~ N(0, I_n)

V è la base POD, phi un RealNVP condizionato a mu (strati affini alternati),
addestrato minimizzando la log-verosimiglianza negativa dei coefficienti POD.
I default sono quelli selezionati nell'articolo per la Sezione 4.2.

Figura prodotta da "fig1", una riga per ogni mu:
    colonna 1    soluzione FOM (elementi finiti), con theta casuale
    colonne 2-4  campioni generati da POD-CNF, senza risolvere la PDE

Uso (dopo python advdiff.py dataset):
    python pod_cnf.py train --data advdiff.npz --out pod_cnf.pt
    python pod_cnf.py fig1 --model pod_cnf.pt --out fig1.png
"""
import argparse
import math
import time

import numpy as np
import torch
from torch import nn

fig1_MU = [(-1, 4, -5), (5, 5, 5), (-5, 0, -5)]


def mlp(n_in, n_out, width, depth):
    layers = []
    for _ in range(depth):
        layers += [nn.Linear(n_in, width), nn.ReLU()]
        n_in = width
    return nn.Sequential(*layers, nn.Linear(n_in, n_out))


class CNF(nn.Module):
    """RealNVP condizionale, Eq. (18)-(19), con tanh finale sulle scale."""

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


class PODCNF:
    """Surrogato completo: base POD, normalizzazioni e CNF."""

    def __init__(self, V, stats, cnf_args, state=None):
        self.V, self.stats, self.cnf_args = V, stats, cnf_args
        self.cnf = CNF(**cnf_args)
        if state is not None:
            self.cnf.load_state_dict(state)

    def inputs(self, mu):
        s = self.stats
        return (torch.as_tensor(mu, dtype=torch.float32) - s["mu_m"]) / s["mu_s"]

    def coeffs(self, u):
        s = self.stats
        return (torch.as_tensor(u, dtype=torch.float32) @ self.V - s["c_m"]) / s["c_s"]

    @torch.no_grad()
    def nll(self, mu, u):
        """NLL media dei coefficienti POD (non normalizzati), Eq. (23)."""
        lp = self.cnf.log_prob(self.inputs(mu), self.coeffs(u))
        return float(-lp.mean() + self.stats["c_s"].log().sum())

    @torch.no_grad()
    def sample(self, mu, size, generator=None):
        """Campioni i.i.d. da p(u | mu), di forma (size, Nh)."""
        z = torch.randn(size, self.cnf.n, generator=generator)
        c = self.cnf(self.inputs([mu]).expand(size, -1), z)
        return ((c * self.stats["c_s"] + self.stats["c_m"]) @ self.V.T).numpy()

    def save(self, path):
        torch.save(dict(V=self.V, stats=self.stats, cnf_args=self.cnf_args,
                        state=self.cnf.state_dict()), path)

    @classmethod
    def load(cls, path):
        return cls(**torch.load(path, weights_only=True))


def pod_basis(U, n):
    """Primi n vettori singolari sinistri della matrice degli snapshot."""
    U = U.astype(np.float64)
    _, vecs = np.linalg.eigh(U.T @ U)
    return torch.tensor(vecs[:, ::-1][:, :n].copy(), dtype=torch.float32)


def train(args):
    torch.manual_seed(args.seed)
    with np.load(args.data) as d:
        mu, U = d["mu"], d["u"].astype(np.float32)
    # Suddivisione 75:20:5 (i dati sono già i.i.d.)
    i, j = int(0.75 * len(U)), int(0.95 * len(U))
    V = pod_basis(U[:i], args.n)
    R = U[i:j] - (U[i:j] @ V.numpy()) @ V.numpy().T
    mrpe = np.mean(np.linalg.norm(R, axis=1) / np.linalg.norm(U[i:j], axis=1))
    print(f"POD: n={args.n}, errore di proiezione in validazione {mrpe:.2%}")

    c = torch.as_tensor(U[:i]) @ V
    m = torch.as_tensor(mu[:i], dtype=torch.float32)
    stats = dict(mu_m=m.mean(0), mu_s=m.std(0), c_m=c.mean(0), c_s=c.std(0))
    model = PODCNF(V, stats, dict(n=args.n, p=mu.shape[1], K=args.layers,
                                  width=args.width, depth=args.depth))
    x, y = model.inputs(mu[:i]), model.coeffs(U[:i])
    opt = torch.optim.Adam(model.cnf.parameters(), lr=args.lr, weight_decay=1e-5)
    best, state, t0 = math.inf, None, time.time()
    for epoch in range(1, args.epochs + 1):
        for idx in torch.randperm(i).split(args.batch):
            loss = -model.cnf.log_prob(x[idx], y[idx]).mean()
            opt.zero_grad()
            loss.backward()
            # Non citato nell'articolo: evita rari salti della loss
            nn.utils.clip_grad_norm_(model.cnf.parameters(), 5.0)
            opt.step()
        val = model.nll(mu[i:j], U[i:j])
        if val < best:
            best = val
            state = {k: v.clone() for k, v in model.cnf.state_dict().items()}
        if epoch % 5 == 0 or epoch == 1:
            print(f"epoca {epoch:3d}  NLL validazione {val:8.3f}  "
                  f"(migliore {best:.3f})  {time.time() - t0:.0f}s", flush=True)
    model.cnf.load_state_dict(state)
    print(f"NLL test {model.nll(mu[j:], U[j:]):.3f}")
    model.save(args.out)
    print("Salvato", args.out)


def fig1(args):
    """Colonna 1: soluzione FOM con theta casuale. Colonne 2-4: POD-CNF."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from advdiff import AdvDiffFOM, sample_theta

    fom, model = AdvDiffFOM(), PODCNF.load(args.model)
    if model.V.shape[0] != fom.Nh:
        raise SystemExit("Griglia diversa da quella del modello: rigenerare "
                         "il dataset e riaddestrare.")
    gen = torch.Generator().manual_seed(args.seed)
    thetas = sample_theta(len(fig1_MU), args.seed)
    fig, axes = plt.subplots(len(fig1_MU), 4, figsize=(13, 7.5),
                             layout="constrained")
    for r, (mu, th) in enumerate(zip(fig1_MU, thetas)):
        fields = [fom.solve(mu, th), *model.sample(mu, 3, gen)]
        for k, (ax, u) in enumerate(zip(axes[r], fields)):
            im = fom.plot(u, ax)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title("FOM" if k == 0 else f"POD-CNF, campione {k}", fontsize=9)
        axes[r, 0].text(-0.05, 0.5, rf"({'abc'[r]}) $\mu=[{mu[0]},{mu[1]},{mu[2]}]$",
                        transform=axes[r, 0].transAxes, rotation=90,
                        ha="right", va="center")
        fig.colorbar(im, ax=axes[r], shrink=0.9)
    fig.savefig(args.out, dpi=150)
    print("Salvato", args.out)


def main():
    p = argparse.ArgumentParser(description="POD-CNF")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("train", help="costruisce la base POD e addestra la CNF")
    a.add_argument("--data", default="advdiff.npz")
    a.add_argument("--out", default="pod_cnf.pt")
    a.add_argument("--n", type=int, default=20, help="modi POD (pari)")
    a.add_argument("--layers", type=int, default=24)
    a.add_argument("--width", type=int, default=128)
    a.add_argument("--depth", type=int, default=2)
    a.add_argument("--epochs", type=int, default=100)
    a.add_argument("--batch", type=int, default=64)
    a.add_argument("--lr", type=float, default=1e-3)
    a.add_argument("--seed", type=int, default=0)
    b = sub.add_parser("fig1", help="riproduce la Fig. 4")
    b.add_argument("--model", default="pod_cnf.pt")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", default="fig1.png")
    args = p.parse_args()
    if args.cmd == "train" and args.n % 2:
        p.error("--n deve essere pari")
    {"train": train, "fig1": fig1}[args.cmd](args)


if __name__ == "__main__":
    main()
