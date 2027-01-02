"""E4 v2 world and exact computations (E4_DESIGN_V2.md). CPU, numpy only. Design and correctness tests; no E4 run.

World. Variables x = (z_0, z_1..z_n): z_0 is the generated SWITCH (R values) and selects the regime r = z_0. Content slots
are partitioned by regime r into groups. Each group draws latent(s) from pi_r, and each slot shows a TRANSFORM of its
group's latent, kept with probability p_tie and otherwise replaced by a uniform value (the simulator's intentional noise):
  p(z_s | latent) = p_tie * 1[z_s = f_s(latent)] + (1 - p_tie) / V.
Transforms (the E4 requirement to go beyond copies):
  copy       f_s(g) = g                            (repeated values)
  shift      f_s(g) = (g + delta_s) mod V          (CD1's toy)
  bijection  f_s(g) = perm_s[g]                    (a random bijection per slot: equal values carry no information)
  sum        groups of 3 with UNIFORM latents (g, h): f_a = perm_a[g], f_b = perm_b[h], f_c = perm_c[(g + h) mod V]
             (synergy: z_c is pairwise independent of z_a and of z_b, but determined by the pair)
Nulls:
  none       regime-specific partitions and pi_r (the positive world)
  structure  one shared partition, regime-specific pi_r: z_0 still moves content marginals (CD1's null construction)
  full       one shared partition and one shared pi: z_0 is independent of the content (the intended no-effect control)
Switch: p(z_0 | c) = softmax(kappa * c[:R]) (kappa = 0: uniform; inf: argmax). switch_pos places z_0 among the variables
(the 'discover' tests put it at a non-first index).
Exact: log p(x | c) factorizes over groups given r, so it is exact for any size; small worlds are also enumerated."""
import itertools
import numpy as np


class World:
    def __init__(self, n_slots=12, V=8, R=4, gsize=3, transform="shift", null="none", p_tie=0.85, kappa=0.0,
                 seed=88_000, switch_pos=0, distributed_switch=False):
        assert n_slots % gsize == 0 and transform in ("copy", "shift", "bijection", "sum") and null in ("none", "structure", "full")
        if transform == "sum":
            assert gsize == 3
        rng = np.random.default_rng(seed)
        self.n, self.V, self.R, self.gsize, self.transform, self.null = n_slots, V, R, gsize, transform, null
        self.p_tie, self.kappa, self.switch_pos, self.dist = p_tie, kappa, switch_pos, distributed_switch
        NG = n_slots // gsize
        parts = np.stack([rng.permutation(n_slots).reshape(NG, gsize) for _ in range(R)])
        if null in ("structure", "full"):
            parts = np.repeat(parts[:1], R, 0)
        self.parts = parts                                             # (R, NG, gsize) slot indices
        nlat = 2 if transform == "sum" else 1
        pi = rng.dirichlet(np.ones(V), size=(R, nlat))
        if transform == "sum":
            pi = np.full((R, nlat, V), 1.0 / V)      # uniform latents: z_c is then pairwise independent of z_a and of z_b
        if null == "full":
            pi = np.repeat(pi[:1], R, 0)
        self.pi, self.nlat = pi, nlat                                  # (R, nlat, V)
        self.delta = rng.integers(0, V, n_slots)
        self.perm = np.stack([rng.permutation(V) for _ in range(n_slots)])
        # distributed switch: two binary-ish half-switches a, b with r = (a + b) mod R (a, b uniform), no single one decides
        self.n_vars = n_slots + (2 if distributed_switch else 1)
        self.cards = self._cards()

    # ---- layout: variable index -> role
    def _cards(self):
        roles = self.roles()
        return tuple(self.R if r[0] == "switch" else self.V for r in roles)

    def roles(self):
        """list over variables: ('switch', k) or ('slot', s). The switch (or the 2 half-switches) sit at switch_pos."""
        sw = [("switch", 0)] + ([("switch", 1)] if self.dist else [])
        slots = [("slot", s) for s in range(self.n)]
        return slots[:self.switch_pos] + sw + slots[self.switch_pos:]

    def split(self, x):
        """x (N, n_vars) -> r (N,), content (N, n_slots)."""
        roles = self.roles()
        sw = [k for k, r in enumerate(roles) if r[0] == "switch"]
        sl = [k for k, r in enumerate(roles) if r[0] == "slot"]
        r = x[:, sw[0]] if not self.dist else (x[:, sw[0]] + x[:, sw[1]]) % self.R
        return r, x[:, sl]

    # ---- slot transform
    def f(self, s, lat):
        """noise-free value of slot s given the group latent(s) lat (g) or (g, h) and its role k in the group."""
        if self.transform == "copy":
            return lat[0]
        if self.transform == "shift":
            return (lat[0] + self.delta[s]) % self.V
        if self.transform == "bijection":
            return self.perm[s][lat[0]]
        raise RuntimeError

    def group_slot_values(self, grp, lat):
        """values of the slots of a group (in group order) given the latent tuple."""
        if self.transform != "sum":
            return [self.f(s, lat) for s in grp]
        g, h = lat
        a, b, c = grp
        return [self.perm[a][g], self.perm[b][h], self.perm[c][(g + h) % self.V]]

    # ---- switch prior
    def p_switch(self, c):
        """c (N, >= R) -> (N, R); for the distributed switch the two half-switches are uniform."""
        N = len(c)
        if self.kappa == 0 or self.dist:
            return np.full((N, self.R), 1.0 / self.R)
        if np.isinf(self.kappa):
            out = np.zeros((N, self.R)); out[np.arange(N), c[:, :self.R].argmax(1)] = 1.0
            return out
        a = self.kappa * c[:, :self.R]
        a = np.exp(a - a.max(1, keepdims=True))
        return a / a.sum(1, keepdims=True)

    # ---- sampling
    def sample(self, rng, N, c=None):
        c = rng.standard_normal((N, 8)) if c is None else c
        ps = self.p_switch(c)
        if self.dist:
            a = rng.integers(0, self.R, N); b = rng.integers(0, self.R, N); r = (a + b) % self.R
            sw = [a, b]
        else:
            r = (rng.random((N, 1)) > ps.cumsum(1)).sum(1).clip(0, self.R - 1); sw = [r]
        z = np.zeros((N, self.n), np.int64)
        for i in range(N):
            for grp in self.parts[r[i]]:
                lat = tuple(int((rng.random() > self.pi[r[i], k].cumsum()).sum().clip(0, self.V - 1)) for k in range(self.nlat))
                for s, v in zip(grp, self.group_slot_values(grp, lat)):
                    z[i, s] = v
        noise = rng.random((N, self.n)) > self.p_tie
        z = np.where(noise, rng.integers(0, self.V, (N, self.n)), z)
        roles = self.roles()
        x = np.zeros((N, self.n_vars), np.int64)
        k_sw = 0
        for k, ro in enumerate(roles):
            if ro[0] == "switch":
                x[:, k] = sw[ro[1]]
            else:
                x[:, k] = z[:, ro[1]]
        return c, x

    # ---- exact likelihood (any size)
    def log_p(self, x, c):
        """exact log p(x | c) (N,)."""
        r, z = self.split(x)
        N = len(x)
        if self.dist:
            lp = np.full(N, -2 * np.log(self.R))
        else:
            lp = np.log(self.p_switch(c)[np.arange(N), r] + 1e-300)
        lats = list(itertools.product(range(self.V), repeat=self.nlat))
        for i in range(N):
            tot = 0.0
            for grp in self.parts[r[i]]:
                acc = 0.0
                for lat in lats:
                    w = np.prod([self.pi[r[i], k, lat[k]] for k in range(self.nlat)])
                    vals = self.group_slot_values(grp, lat)
                    pr = np.prod([self.p_tie * (z[i, s] == v) + (1 - self.p_tie) / self.V for s, v in zip(grp, vals)])
                    acc += w * pr
                tot += np.log(acc)
            lp[i] += tot
        return lp

    def group_tuple_dist(self, r, gi):
        """exact distribution over the V^gsize value tuples of group gi under regime r (for per-group diagnostics)."""
        grp = self.parts[r][gi]
        out = np.zeros((self.V,) * self.gsize)
        for lat in itertools.product(range(self.V), repeat=self.nlat):
            w = np.prod([self.pi[r, k, lat[k]] for k in range(self.nlat)])
            vals = self.group_slot_values(grp, lat)
            per = [self.p_tie * np.eye(self.V)[v] + (1 - self.p_tie) / self.V for v in vals]
            t = per[0]
            for q in per[1:]:
                t = np.multiply.outer(t, q)
            out += w * t
        return out

    # ---- small worlds: the full joint table (kappa = 0 or a fixed c)
    def joint_table(self, c=None):
        assert np.prod(self.cards) <= 3_000_000
        c = np.zeros((1, 8)) if c is None else c
        grid = np.array(list(itertools.product(*[range(k) for k in self.cards])), np.int64)
        lp = self.log_p(grid, np.repeat(c, len(grid), 0))
        P = np.exp(lp).reshape(self.cards)
        return P / P.sum(), float(np.exp(lp).sum())


# ------------------------------------------------------------------------------------------------ table machinery
def marg(P, keep):
    """marginal table over the axes in keep (others summed), axes kept in place (size 1 where summed)."""
    ax = tuple(k for k in range(P.ndim) if k not in keep)
    return P.sum(axis=ax, keepdims=True)


def cond_block(P, A):
    """p(x_A | x_{-A}) broadcast to the full table shape."""
    rest = marg(P, [k for k in range(P.ndim) if k not in A])
    return P / np.where(rest > 0, rest, 1.0)


class TableF:
    """single-hop conditional family from a joint table: F(x_i | x_V) for hidden i, the hidden slots independent given V.
    eps > 0 multiplies each conditional by exp(eps * h), h a fixed pseudo-random table per (i, V, x_V, x_i), and
    renormalizes: an INCOHERENT family (no joint has these conditionals), as a trained F may be."""
    def __init__(self, P, eps=0.0, seed=88_500):
        self.P, self.eps, self.seed, self.cache = P, eps, seed, {}

    def single(self, i, A):
        """F(x_i | x_{-A}) for i in A, as a full-shape table (constant along A's axes except i)."""
        key = (i, tuple(sorted(A)))
        if key in self.cache:
            return self.cache[key]
        blk = cond_block(self.P, A)
        others = [k for k in A if k != i]
        Fi = blk.sum(axis=tuple(others), keepdims=True) if others else blk
        if self.eps > 0:
            rng = np.random.default_rng(hash((self.seed, key)) % (2 ** 32))
            shape = [1 if k in others else s for k, s in enumerate(self.P.shape)]
            h = rng.uniform(-1, 1, shape)
            Fi = Fi * np.exp(self.eps * h)
            Fi = Fi / Fi.sum(axis=i, keepdims=True)
        Fi = np.broadcast_to(Fi, self.P.shape) if not others else np.broadcast_to(Fi, self.P.shape)
        self.cache[key] = np.ascontiguousarray(Fi)
        return self.cache[key]

    def block(self, A):
        """parallel proposal q(x_A | x_{-A}) = prod_{i in A} F(x_i | x_{-A}) (full-shape table)."""
        out = np.ones(self.P.shape)
        for i in A:
            out = out * self.single(i, A)
        return out


def chain_q(F, passes_fn, shape):
    """exact distribution of a sampler that commits, pass by pass, the variables passes_fn(committed dict) returns, each
    pass in parallel from F given the committed ones. passes_fn may depend on the committed values (state-dependent
    schedules); it must return a set disjoint from the committed ones. -> table q."""
    n = len(shape)
    q = np.zeros(shape)

    def rec(committed, prob):
        if len(committed) == n:
            q[tuple(committed[k] for k in range(n))] += prob
            return
        A = sorted(passes_fn(dict(committed)))
        hidden = [k for k in range(n) if k not in committed]
        assert A and set(A) <= set(hidden)
        # F(x_i | x_committed) for i in A: marginal over the hidden set's other variables
        H = hidden
        for vals in itertools.product(*[range(shape[k]) for k in A]):
            pr = prob
            for i, v in zip(A, vals):
                Fi = F.single(i, H)
                idx = tuple(committed[k] if k in committed else (v if k == i else 0) for k in range(n))
                pr *= Fi[idx]
            if pr > 0:
                c2 = dict(committed); c2.update(dict(zip(A, vals)))
                rec(c2, pr)
    rec({}, 1.0)
    return q


def kl(p, q):
    m = p > 0
    return float((p[m] * (np.log(p[m]) - np.log(np.maximum(q[m], 1e-300)))).sum())


def mi_exact(P, i, j, given=()):
    """I(x_i; x_j | x_given) = sum p(i, j, g) log[p(i, j, g) p(g) / (p(i, g) p(j, g))] from the table P."""
    g = list(given)
    Q = marg(P, sorted(set([i, j, *g])))
    Qi, Qj = marg(Q, sorted(set([i, *g]))), marg(Q, sorted(set([j, *g])))
    Qg = marg(Q, g) if g else np.ones_like(Q[..., :1]) * 0 + 1.0
    Qi, Qj, Qg = (np.broadcast_to(t, Q.shape) for t in (Qi, Qj, Qg))
    m = Q > 0
    return float((Q[m] * (np.log(Q[m]) + np.log(Qg[m]) - np.log(Qi[m]) - np.log(Qj[m]))).sum())


def total_correlation(P, A, given=()):
    """TC(x_A | x_given) = sum_i H(x_i | g) - H(x_A | g) = KL(p(x_A | g) || prod_i p(x_i | g)), averaged over g."""
    keep = sorted(set([*A, *given]))
    Q = marg(P, keep)
    Qg = marg(Q, list(given)) if given else Q.sum()
    cond = Q / np.where(Qg > 0, Qg, 1.0)
    prod = np.ones_like(Q)
    for i in A:
        prod = prod * (marg(Q, sorted(set([i, *given]))) / np.where(Qg > 0, Qg, 1.0))
    m = Q > 0
    return float((Q[m] * (np.log(cond[m]) - np.log(np.broadcast_to(prod, Q.shape)[m]))).sum())


def hidden_pair_info_via_commit(F, s_vis, i, j, shape):
    """I_F(x_i; x_j | s) by the commit-and-repredict formula sum_{x_i} F(x_i | s) KL(F(x_j | s, x_i) || F(x_j | s)), at
    every state of the visible set (returned as a table over the visible axes, averaged under P later)."""
    n = len(shape)
    H = [k for k in range(n) if k not in s_vis]
    Fi, Fj = F.single(i, H), F.single(j, H)
    H2 = [k for k in H if k != i]
    Fj_i = F.single(j, H2)                                           # F(x_j | s, x_i)
    # KL term: over x_j for each (s, x_i)
    lj_i = np.log(np.maximum(Fj_i, 1e-300)); lj = np.log(np.maximum(Fj, 1e-300))
    # sum over x_j of Fj_i * (lj_i - lj): keep x_j axis, then sum it
    klt = (Fj_i * (lj_i - lj)).sum(axis=j, keepdims=True)
    val = (Fi * klt).sum(axis=i, keepdims=True)                      # sum over x_i
    return val


# ------------------------------------------------------------------------------------------------ kernels (small worlds)
def states(shape):
    return np.array(list(itertools.product(*[range(k) for k in shape])), np.int64)


def ravel(x, shape):
    return np.ravel_multi_index(x.T, shape)


def mh_kernel(F, pi, rho_fn, shape):
    """MH with a STOCHASTIC state-dependent block selection: A ~ prod_i Bernoulli(rho_i(x)); proposal x'_A ~
    prod_{i in A} F(x'_i | x_{-A}); accept min(1, [pi(x') Pr(A|x') q_A(x_A|x_{-A})] / [pi(x) Pr(A|x) q_A(x'_A|x_{-A})]).
    rho_fn(F, x_table_index) -> (n_states, n_vars) in (0, 1). Returns the dense transition matrix."""
    X = states(shape); N, n = X.shape
    rho = rho_fn(F, X)                                               # (N, n)
    K = np.zeros((N, N))
    pif = pi.reshape(-1)
    for mask in range(1, 2 ** n):
        A = [k for k in range(n) if mask >> k & 1]
        selp = np.prod(np.where(np.array([(mask >> k) & 1 for k in range(n)], bool)[None], rho, 1 - rho), 1)   # (N,)
        qb = F.block(A).reshape(-1)                                  # q_A(x_A | x_{-A}) at the full state
        for a in range(N):                                           # proposals from state a: every x' equal off A
            x = X[a]
            vals = list(itertools.product(*[range(shape[k]) for k in A]))
            xp = np.repeat(x[None], len(vals), 0); xp[:, A] = np.array(vals)
            b = ravel(xp, shape)
            fwd = selp[a] * qb[b]                                    # Pr(A|x) q(x'_A | x_{-A})
            rev = selp[b] * qb[a]                                    # Pr(A|x') q(x_A | x_{-A})
            num, den = pif[b] * rev, pif[a] * fwd
            acc = np.where(den > 0, np.minimum(1.0, num / np.where(den > 0, den, 1.0)), 0.0)
            K[a, b] += fwd * acc
    K[np.arange(N), np.arange(N)] += 1.0 - K.sum(1)
    return K


def det_trigger_kernel(F, pi, trigger, shape, mh=True):
    """the ORIGINAL E4 DEP design: A(x) = trigger(x) deterministic; proposal from F; with mh the acceptance uses the
    reverse selection probability 1[A(x') = A] (zero whenever the move removes the trigger). -> K, and the probability
    mass of proposed moves x' != x whose reverse selection probability is 0."""
    X = states(shape); N, n = X.shape
    K = np.zeros((N, N))
    A_of = [tuple(trigger(F, X[a])) for a in range(N)]
    zero_rev = np.zeros(N)
    pif = pi.reshape(-1)
    for a in range(N):
        A = list(A_of[a])
        if not A:
            K[a, a] = 1.0
            continue
        qb = F.block(A).reshape(-1)
        vals = list(itertools.product(*[range(shape[k]) for k in A]))
        xp = np.repeat(X[a][None], len(vals), 0); xp[:, A] = np.array(vals)
        b = ravel(xp, shape)
        fwd = qb[b]
        same = np.array([A_of[bb] == tuple(A) for bb in b])
        zero_rev[a] = float((fwd * (~same) * (b != a)).sum())
        if mh:
            rev = same * qb[a]
            acc = np.where(fwd > 0, np.minimum(1.0, pif[b] * rev / np.maximum(pif[a] * fwd, 1e-300)), 0.0)
            np.add.at(K[a], b, fwd * acc)
        else:
            np.add.at(K[a], b, fwd)
    K[np.arange(N), np.arange(N)] += 1.0 - K.sum(1)
    return K, zero_rev


def gibbs_kernel(F, shape):
    """random-scan single-site pseudo-Gibbs with F's conditionals F(x_i | x_{-i})."""
    X = states(shape); N, n = X.shape
    K = np.zeros((N, N))
    for i in range(n):
        Fi = F.single(i, [i]).reshape(-1)
        for v in range(shape[i]):
            xp = X.copy(); xp[:, i] = v
            b = ravel(xp, shape)
            K[np.arange(N), b] += Fi[b] / n
    return K


def stationary(K):
    w, v = np.linalg.eig(K.T)
    k = np.argmin(np.abs(w - 1))
    s = np.real(v[:, k]); s = s / s.sum()
    return s


def brook_inconsistency(F, shape, n_pairs=200, seed=0):
    """max |log p(x)/p(y) via the single-site path in order 0..n-1  minus  the same via order n-1..0| over random pairs
    (0 for a coherent family, Brook's lemma)."""
    rng = np.random.default_rng(seed)
    n = len(shape)
    def path_ratio(x, y, order):
        cur = y.copy(); tot = 0.0
        for i in order:
            Fi = F.single(i, [i])
            a = cur.copy(); a[i] = x[i]
            tot += np.log(Fi[tuple(a)]) - np.log(Fi[tuple(cur)])
            cur = a
        return tot
    worst = 0.0
    for _ in range(n_pairs):
        x = np.array([rng.integers(0, k) for k in shape]); y = np.array([rng.integers(0, k) for k in shape])
        worst = max(worst, abs(path_ratio(x, y, range(n)) - path_ratio(x, y, range(n - 1, -1, -1))))
    return worst
