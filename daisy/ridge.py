"""The scorer of DAiSY: a running ridge regression from the frozen embedding phi(x) to the Gaussianized ranks of the
utility labels, S(x) = w^T [phi(x); 1], refitted in closed form every U steps with exponential forgetting.
Ported unchanged from the DAiSY release (daisy/scorers/ridge.py, daisy/scorers/online.py)."""

import collections

import torch


def rank_transform(y):
    """Per-step label transform: Gaussianized ranks (robust to the drifting scale and heavy tails of the labels)."""
    n = len(y)
    r = torch.empty(n, device=y.device)
    r[torch.argsort(y)] = torch.arange(n, device=y.device, dtype=torch.float32)
    return torch.special.ndtri((r + 0.5) / n)


def spearman(a, b):
    a, b = a.float(), b.float()
    if len(a) < 3:
        return float("nan")
    ra = torch.empty_like(a); ra[torch.argsort(a)] = torch.arange(len(a), device=a.device, dtype=torch.float32)
    rb = torch.empty_like(b); rb[torch.argsort(b)] = torch.arange(len(b), device=b.device, dtype=torch.float32)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()).clamp_min(1e-12))


class RunningRidge:
    """Ridge regression phi -> t over all labelled steps so far, with exponential forgetting (one factor `decay` per
    labelled step), in closed form. Regularization: lam x the mean eigenvalue of the (uncentered) Gram matrix of phi;
    the bias is not regularized."""

    def __init__(self, d, device, lam=0.01, decay=0.999):
        self.lam, self.decay, self.dev = lam, decay, device
        self.A = torch.zeros(d + 1, d + 1, dtype=torch.float64, device=device)
        self.b = torch.zeros(d + 1, dtype=torch.float64, device=device)
        self.w = None
        self.n = 0

    def add(self, phi, t):
        X = torch.cat([phi.double(), torch.ones(len(phi), 1, dtype=torch.float64, device=phi.device)], 1)
        self.A.mul_(self.decay).add_(X.T @ X)
        self.b.mul_(self.decay).add_(X.T @ t.double())
        self.n += 1

    def solve(self):
        if self.n == 0:
            return
        d = self.A.shape[0] - 1
        reg = torch.zeros_like(self.A)
        reg[:d, :d] = torch.eye(d, dtype=torch.float64, device=self.A.device) * (self.lam * float(self.A[:d, :d].trace()) / d)
        self.w = torch.linalg.solve(self.A + reg, self.b).float()

    def score(self, phi):
        return phi @ self.w[:-1] + self.w[-1]

    def state_dict(self):
        return {"A": self.A.cpu(), "b": self.b.cpu(), "w": None if self.w is None else self.w.cpu(), "n": self.n}

    def load_state_dict(self, st):
        self.A, self.b, self.n = st["A"].to(self.dev), st["b"].to(self.dev), int(st["n"])
        self.w = None if st["w"] is None else st["w"].to(self.dev)


class OnlineScorer:
    """The ridge plus its schedule: active from step t0 on; every labelled step is first scored (metrics), then added;
    refit every U steps. Every rank holds an identical copy (the labelled documents are all-gathered), so the weights
    need no broadcast."""

    def __init__(self, d, start, update_every, ridge_reg, ridge_decay, device):
        self.t0, self.U = int(start), int(update_every)
        self.ridge = RunningRidge(d, device, lam=ridge_reg, decay=ridge_decay)
        self.active = False
        self.updates = 0
        self.acc = collections.defaultdict(float)
        self.acc_n = collections.defaultdict(int)

    def before_step(self, step):
        if step >= self.t0:
            self.active = True

    @torch.no_grad()
    def on_labels(self, phi, y):
        t = rank_transform(y)
        if self.active and len(y) > 3:
            if self.ridge.w is not None:
                S = self.ridge.score(phi)
                self._add("spearman", spearman(S, y))
                k = max(1, len(y) // 4)               # top-quartile precision of the scorer on the labelled docs
                top_s = set(torch.topk(S, k).indices.tolist())
                top_y = set(torch.topk(y, k).indices.tolist())
                self._add("top25_overlap", len(top_s & top_y) / k)
            self.ridge.add(phi, t)
        self._add("label_pos_share", float((y > 0).float().mean()))
        self._add("n_docs", float(len(y)))

    def maybe_update(self, step):
        if self.active and step % self.U == 0 and self.ridge.n > 0:
            self.ridge.solve()
            self.updates += 1
            return True
        return False

    def weights(self):
        return self.ridge.w

    def _add(self, k, v):
        if v == v:
            self.acc[k] += v
            self.acc_n[k] += 1

    def pop_metrics(self):
        out = {k: v / self.acc_n[k] for k, v in self.acc.items() if self.acc_n[k]}
        out["updates"] = self.updates
        out["active"] = int(self.active)
        self.acc, self.acc_n = collections.defaultdict(float), collections.defaultdict(int)
        return out

    def state_dict(self):
        return {"ridge": self.ridge.state_dict(), "active": self.active, "updates": self.updates}

    def load_state_dict(self, st):
        self.ridge.load_state_dict(st["ridge"])
        self.active, self.updates = bool(st["active"]), int(st["updates"])
