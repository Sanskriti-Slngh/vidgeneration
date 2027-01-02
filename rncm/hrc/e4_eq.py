"""E4 v2 amendment B1 worlds (hrc/E4_V2_AMENDMENTS.md): equalized worlds with no designated structural role. CPU only.

Variables x_0..x_{n-1}, every one with the same V values, the same vocabulary and an exactly uniform marginal. A CONFIG
names which position(s) act as the switch: one position, or two with the distributed switch. The config is a hidden
latent per context, with p(config | c) = softmax(kappa_L * W c / sqrt(8)), W fixed per world (loc="hidden"). With
loc="fixed" there is one config. The regime is r = (sum of switch values) mod R, and it selects the partition of the
other positions into groups of 3. A group draws a UNIFORM latent, and each member shows a per-position transform of it,
kept with probability tau and otherwise replaced by a uniform value.
  transform copy | shift | bijection | sum (groups (a, b, c): perm_a[g], perm_b[h], perm_c[(g + h) mod V])
  mode      pos    | static (ONE config and ONE partition for every regime: no generated value changes the structure)
Consequences, checked in e4_amend_tests T13:
  * every variable's marginal is uniform on V values (uniform latents, bijective transforms, uniform switch values);
  * a switch is pairwise independent of every other variable, so no first- or second-order statistic marks it;
    it is identifiable only by what conditioning on it does to the others' dependence (higher order).
Exact log p(x | c) is a mixture over configs of a product over groups (any size; torch, batched)."""
import itertools
import math

import numpy as np
import torch

CD = 8


class EqWorld:
    def __init__(self, n=13, V=8, R=4, gsize=3, transform="bijection", mode="pos", loc="hidden", fixed_config=0,
                 kappa_L=2.0, p_tie=0.85, seed=88_200, distributed=False, configs=None):
        assert transform in ("copy", "shift", "bijection", "sum") and mode in ("pos", "static") and loc in ("hidden", "fixed")
        assert V % R == 0, "uniform regimes need R | V"
        rng = np.random.default_rng(seed)
        self.n, self.V, self.R, self.gsize, self.transform, self.mode, self.loc = n, V, R, gsize, transform, mode, loc
        self.p_tie, self.kappa_L, self.dist, self.seed = p_tie, kappa_L, distributed, seed
        n_sw = 2 if distributed else 1
        assert (n - n_sw) % gsize == 0 and (transform != "sum" or gsize == 3)
        self.n_sw, self.NG = n_sw, (n - n_sw) // gsize
        if configs is None:
            configs = [(i,) for i in range(n)] if not distributed else list(itertools.combinations(range(n), 2))
        configs = [tuple(int(v) for v in c_) for c_ in configs]
        if loc == "fixed" or mode == "static":
            configs = [configs[fixed_config]]
        self.configs = configs
        C = self.C = len(configs)
        parts = np.zeros((C, R, self.NG, gsize), np.int64)
        for ci, sw in enumerate(configs):
            content = np.array([p for p in range(n) if p not in sw])
            for r in range(R):
                parts[ci, r] = rng.permutation(content).reshape(self.NG, gsize)
        if mode == "static":
            parts[:] = parts[:, :1]
        self.parts = parts
        self.perm = np.stack([rng.permutation(V) for _ in range(n)])
        self.delta = rng.integers(0, V, n)
        self.W = rng.standard_normal((C, CD))
        # latent tuples and the value table F_group[ci, r, group, member, latent]
        self.nlat = 2 if transform == "sum" else 1
        lats = np.array(list(itertools.product(range(V), repeat=self.nlat)), np.int64)
        self.lats = lats
        Fg = np.zeros((C, R, self.NG, gsize, len(lats)), np.int64)
        for ci in range(C):
            for r in range(R):
                for gi in range(self.NG):
                    for m, pos in enumerate(parts[ci, r, gi]):
                        Fg[ci, r, gi, m] = self._f(pos, m, lats)
        self.Fg = Fg
        self.sw_idx = np.array(configs, np.int64)                                   # (C, n_sw)
        self.is_sw = np.zeros((C, n), bool)
        for ci, sw in enumerate(configs):
            self.is_sw[ci, list(sw)] = True
        self.cards = (V,) * n

    def _f(self, pos, member, lats):
        g = lats[:, 0]
        if self.transform == "copy":
            return g
        if self.transform == "shift":
            return (g + self.delta[pos]) % self.V
        if self.transform == "bijection":
            return self.perm[pos][g]
        h = lats[:, 1]
        return self.perm[pos][[g, h, (g + h) % self.V][member]]

    # ---- location prior
    def log_prior(self, c, allowed=None):
        """c (N, CD) -> log p(config | c) (N, C); allowed restricts the support (renormalized)."""
        c = np.asarray(c, np.float64)
        a = self.kappa_L * (c @ self.W.T) / math.sqrt(CD) if self.C > 1 else np.zeros((len(c), 1))
        if allowed is not None:
            m = np.full(self.C, -np.inf); m[list(allowed)] = 0.0
            a = a + m
        a = a - a.max(1, keepdims=True)
        return a - np.log(np.exp(a).sum(1, keepdims=True))

    # ---- sampling
    def sample(self, rng, N, allowed=None, c=None):
        """-> c (N, CD) float32, config index (N,), x (N, n) int64 (numpy)."""
        c = rng.standard_normal((N, CD)).astype(np.float32) if c is None else np.asarray(c, np.float32)
        pr = np.exp(self.log_prior(c, allowed))
        ci = (rng.random((N, 1)) > pr.cumsum(1)).sum(1).clip(0, self.C - 1)
        x = rng.integers(0, self.V, (N, self.n))                                    # switch values (and noise source)
        swv = np.take_along_axis(x, self.sw_idx[ci], 1)
        r = swv.sum(1) % self.R
        lat = rng.integers(0, len(self.lats), (N, self.NG))
        pos = self.parts[ci, r]                                                     # (N, NG, gsize)
        vals = np.take_along_axis(self.Fg[ci, r], lat[:, :, None, None].repeat(self.gsize, 2), 3)[..., 0]
        keep = rng.random((N, self.NG, self.gsize)) < self.p_tie
        noise = rng.integers(0, self.V, (N, self.NG, self.gsize))
        rows = np.arange(N)[:, None, None]
        x[rows, pos] = np.where(keep, vals, noise)
        return c, ci, x

    # ---- exact likelihood
    def log_p_given_config(self, x):
        """x (N, n) long tensor -> log p(x | config) (N, C) (torch float64)."""
        x = torch.as_tensor(x, dtype=torch.long)
        N = len(x)
        sw = torch.from_numpy(self.sw_idx)
        swv = x[:, sw]                                                               # (N, C, n_sw)
        r = swv.sum(-1) % self.R                                                     # (N, C)
        ci = torch.arange(self.C)[None].expand(N, -1)
        pos = torch.from_numpy(self.parts)[ci, r]                                    # (N, C, NG, gs)
        xv = torch.gather(x[:, None, None, :].expand(-1, self.C, self.NG, -1), 3, pos)
        ft = torch.from_numpy(self.Fg)[ci, r]                                        # (N, C, NG, gs, L)
        lik = self.p_tie * (xv[..., None] == ft).double() + (1 - self.p_tie) / self.V
        grp = lik.prod(3).mean(-1)                                                   # uniform latents
        return grp.log().sum(-1) - self.n_sw * math.log(self.V)

    def log_p(self, x, c, allowed=None, chunk=256):
        out = []
        lp = torch.from_numpy(self.log_prior(c, allowed))
        x = torch.as_tensor(np.asarray(x), dtype=torch.long)
        for a in range(0, len(x), chunk):
            out.append(torch.logsumexp(lp[a:a + chunk] + self.log_p_given_config(x[a:a + chunk]), -1))
        return torch.cat(out)

    def log_p_partial_given_config(self, x, vis):
        """log p(x_V | config) for a visible mask vis (N, n) -> (N, C): hidden content slots integrate to 1; hidden
        switch values are summed over (uniform), visible ones must match."""
        x = torch.as_tensor(np.asarray(x), dtype=torch.long)
        vis = torch.as_tensor(np.asarray(vis), dtype=torch.bool)
        N = len(x)
        sw = torch.from_numpy(self.sw_idx)
        swv, swvis = x[:, sw], vis[:, sw]                                           # (N, C, n_sw)
        ci = torch.arange(self.C)[None].expand(N, -1)
        acc = torch.zeros(N, self.C, dtype=torch.float64)
        for combo in itertools.product(range(self.V), repeat=self.n_sw):
            cv = torch.tensor(combo)[None, None].expand(N, self.C, -1)
            ok = (~swvis | (swv == cv)).all(-1)                                     # (N, C)
            r = cv.sum(-1) % self.R
            pos = torch.from_numpy(self.parts)[ci, r]
            xv = torch.gather(x[:, None, None, :].expand(-1, self.C, self.NG, -1), 3, pos)
            vv = torch.gather(vis[:, None, None, :].expand(-1, self.C, self.NG, -1), 3, pos)
            ft = torch.from_numpy(self.Fg)[ci, r]
            lik = self.p_tie * (xv[..., None] == ft).double() + (1 - self.p_tie) / self.V
            lik = torch.where(vv[..., None], lik, torch.ones_like(lik))
            grp = lik.prod(3).mean(-1).prod(-1)                                     # (N, C)
            acc += ok.double() * grp * self.V ** (-self.n_sw)
        return acc.log()

    def posterior_config_partial(self, x, vis, c, allowed=None):
        lp = torch.from_numpy(self.log_prior(c, allowed)) + self.log_p_partial_given_config(x, vis)
        return torch.softmax(lp, -1)

    def posterior_config(self, x, c, allowed=None):
        lp = torch.from_numpy(self.log_prior(c, allowed)) + self.log_p_given_config(x)
        return torch.softmax(lp, -1)

    # ---- true structure (for evaluation only; never an input to a method)
    def group_of(self, ci, r):
        """(n,) group id per position under (config, regime); -1 for switch positions."""
        g = np.full(self.n, -1)
        for gi, mem in enumerate(self.parts[ci, r]):
            g[mem] = gi
        return g

    def regime(self, ci, x):
        return int(x[self.sw_idx[ci]].sum() % self.R)

    # ---- pooled exact pair marginals (the cross-group safeguard's reference)
    def group_tuple(self, ci, r, gi):
        T = np.zeros((self.V,) * self.gsize)
        for li in range(len(self.lats)):
            per = [self.p_tie * np.eye(self.V)[self.Fg[ci, r, gi, m, li]] + (1 - self.p_tie) / self.V for m in range(self.gsize)]
            t = per[0]
            for q in per[1:]:
                t = np.multiply.outer(t, q)
            T += t / len(self.lats)
        return T

    def pooled_pairs(self, w):
        """w (C,) config weights (e.g. the mean posterior or prior over evaluation contexts) -> exact pooled pair
        marginals P2 (n, n, V, V) = sum_ci w_ci (1/R) sum_r p(x_i, x_j | ci, r). Regimes are uniform (switch values
        uniform, R | V); across groups, and with a switch, pairs are exactly independent and uniform."""
        n, V = self.n, self.V
        P2 = np.zeros((n, n, V, V))
        uni = np.full((V, V), 1.0 / V ** 2)
        for ci in range(self.C):
            if w[ci] == 0:
                continue
            for r in range(self.R):
                g = self.group_of(ci, r)
                acc = np.broadcast_to(uni, (n, n, V, V)).copy()
                for gi in range(self.NG):
                    mem = self.parts[ci, r, gi]
                    T = self.group_tuple(ci, r, gi)
                    for a, b in itertools.permutations(range(self.gsize), 2):
                        ax = tuple(k for k in range(self.gsize) if k not in (a, b))
                        M = T.sum(axis=ax)
                        acc[mem[a], mem[b]] = M if a < b else M.T
                P2 += w[ci] / self.R * acc
        return P2

    # ---- enumerable worlds
    def joint_table(self, c, allowed=None):
        """exact table p(x | c) over V^n states (c: (CD,) or (K, CD) averaged with equal weight)."""
        assert self.V ** self.n <= 6_600
        grid = np.array(list(itertools.product(range(self.V), repeat=self.n)), np.int64)
        c = np.atleast_2d(np.asarray(c, np.float64))
        P = np.zeros(len(grid))
        for ck in c:
            P += np.exp(self.log_p(grid, np.repeat(ck[None], len(grid), 0), allowed).numpy()) / len(c)
        return P.reshape(self.cards)
