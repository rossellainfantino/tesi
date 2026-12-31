import torch
from podcnf import PODCNF
import numpy as np 
from utils1 import pod_basis
import time
import math
from torch import nn 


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
