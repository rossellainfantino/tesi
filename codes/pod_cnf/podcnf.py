from cnf import CNF
import torch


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