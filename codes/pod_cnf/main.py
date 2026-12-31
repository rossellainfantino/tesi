"""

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
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from train import train
from fig1 import fig1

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
