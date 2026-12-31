import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from podcnf import PODCNF

fig1_MU = [(-1, 4, -5), (5, 5, 5), (-5, 0, -5)]


def fig1(args):
    """Colonna 1: soluzione FOM con theta casuale. Colonne 2-4: POD-CNF."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # advdiff.py e utils.py stanno nella cartella accanto
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent
                           / "prove_advdiff_fenics"))
    from advdiff import AdvDiffFOM
    from utils import sample_theta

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