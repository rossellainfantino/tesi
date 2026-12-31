# Questo è il programma per creare il dataset. Crea soluzioni con FOM usando fenicsx. 
# Ci sono due opzioni da passare in input: plot o dataset. 
# Con il comando plot, puoi dare in input \mu, il numero di simulazioni, il seme del generatore di numeri casuali e
# il nome del file png in cui vengono salvati. Altrimenti lo fa con dei valori default. 
# Con il comando dataset, viene generato un grande numero di simulazioni per costruire il dataset. Prende in input il numero 
# di dati nel dataset, il seme del generatore (che è lo stesso per mu e per teta) e il nome del file contenente il dataset. 

import argparse
from advdiff import AdvDiffFOM
from utils import sample_theta, solve_many
import numpy as np
C_RANGE = (-5.0, 5.0)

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
