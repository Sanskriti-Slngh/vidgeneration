"""E4 v2 amended core (E4_V2_AMENDMENTS.md): batched measurement from a frozen F, gate training, schedule policies with
exact teacher-forced log q (eq. 2), source-selection evaluation (4A/4B), discovery states (4E), and neural tables for
enumerable worlds (exact 4C/4D). CPU, torch. Costs are counted in F passes and gate calls (one row-batch each)."""
import math

import numpy as np
import torch
import torch.nn.functional as F_

import e4_models as M

torch.set_num_threads(int(__import__("os").environ.get("RNCM_THREADS", "4")))


class Cost:
    def __init__(self):
        self.F, self.G = 0, 0


@torch.no_grad()
def logp(Fm, c, x, vis, chunk=8192, cost=None):
    if cost is not None:
        cost.F += 1
    out = [F_.log_softmax(Fm(c[a:a + chunk], x[a:a + chunk], vis[a:a + chunk]), -1) for a in range(0, len(c), chunk)]
    return torch.cat(out) if out else torch.zeros(0, Fm.n, Fm.V)


def tt(a, dtype=None):
    t = torch.as_tensor(np.asarray(a))
    return t.to(dtype) if dtype is not None else t


def freeze(m):
    m.eval()
    for p in m.parameters():
        p.grad = None
        p.requires_grad_(False)
    return m


# ------------------------------------------------------------------------------------------------ F
def rand_hidden(rng, B, n, lo=1):
    k = rng.integers(lo, n + 1, B)
    rk = rng.random((B, n)).argsort(1).argsort(1)
    return torch.from_numpy(rk < k[:, None])


def train_F(world, seed, steps, batch=256, lr=2e-3, trace=None):
    torch.manual_seed(seed)
    Fm = M.FullNet(world.n, world.V)
    opt = torch.optim.AdamW(Fm.parameters(), lr=lr)
    rng = np.random.default_rng(1000 * seed + 11)
    n, V = world.n, world.V
    for s in range(steps):
        c, _, x = world.sample(rng, batch)
        c, x = tt(c), tt(x)
        hid = rand_hidden(rng, batch, n)
        ce = F_.cross_entropy(Fm(c, x, ~hid).reshape(-1, V), x.reshape(-1), reduction="none").view(batch, n)
        loss = (n * (ce * hid).sum(1) / hid.sum(1)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if trace is not None:
            trace.append(loss.item())
    return freeze(Fm)


# ------------------------------------------------------------------------------------------------ measurement
@torch.no_grad()
def removal_utility(Fm, c, x, vis):
    """u[b, i, j] = CE_j(visible minus i) - CE_j(visible), visible i, hidden j (nan elsewhere). |V| + 1 passes."""
    B, n = x.shape
    lp = logp(Fm, c, x, vis)
    base = -lp.gather(-1, x[..., None])[..., 0]
    u = torch.full((B, n, n), float("nan"))
    for i in range(n):
        sel = vis[:, i]
        if not sel.any():
            continue
        v2 = vis[sel].clone(); v2[:, i] = False
        ce = -logp(Fm, c[sel], x[sel], v2).gather(-1, x[sel][..., None])[..., 0]
        u[sel, i, :] = ce - base[sel]
    valid = vis[:, :, None] & ~vis[:, None, :]
    return torch.where(valid, u, torch.full_like(u, float("nan"))), valid


@torch.no_grad()
def pair_info(Fm, c, x, vis):
    """I_F(i; j | s) = sum_v F(v | s) KL(F(x_j | s, x_i = v) || F(x_j | s)) for hidden i != j (eq. 5). 1 + V * n passes."""
    B, n = x.shape
    V = Fm.V
    lp0 = logp(Fm, c, x, vis)
    p0 = lp0.exp()
    I = torch.zeros(B, n, n)
    for i in range(n):
        sel = ~vis[:, i]
        if not sel.any():
            continue
        for v in range(V):
            x2 = x[sel].clone(); x2[:, i] = v
            v2 = vis[sel].clone(); v2[:, i] = True
            lpi = logp(Fm, c[sel], x2, v2)
            kl = (lpi.exp() * (lpi - lp0[sel])).sum(-1)
            I[sel, i, :] += p0[sel, i, v][:, None] * kl
    valid = (~vis)[:, :, None] & (~vis)[:, None, :] & ~torch.eye(n, dtype=torch.bool)[None]
    return torch.where(valid, I, torch.zeros_like(I)), valid


# state-keyed noise: the MC draws of the measured criterion must be a function of the committed state (c, x_vis), never
# of a row's batch index or of a shared generator's position, or a schedule built on them is not a deterministic map
# of the committed values and its teacher-forced q (eq. 2) does not normalize (pipeline test P1).
_C1, _C2, _GOLD = (torch.tensor(v - (1 << 64), dtype=torch.long) for v in (0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0x9E3779B97F4A7C15))


def _srl(z, k):
    """logical right shift of int64 (torch's >> is arithmetic: it would copy the sign bit)."""
    return (z >> k) & ((1 << (64 - k)) - 1)


def _mix(z):                                                     # splitmix64 finalizer, wrapping int64 arithmetic
    z = (z ^ _srl(z, 30)) * _C1
    z = (z ^ _srl(z, 27)) * _C2
    return z ^ _srl(z, 31)


def state_key(c, x, vis, V):
    feats = torch.cat([c.contiguous().float().view(torch.int32).long(), torch.where(vis, x, torch.full_like(x, V)).long()], 1)
    h = torch.full((len(c),), 0x51ED27, dtype=torch.long)
    for j in range(feats.shape[1]):
        h = _mix(h ^ (feats[:, j] + _GOLD * (j + 1)))
    return h


def keyed_uniform(key, salt):
    """(B,) uniforms in [0, 1) from int64 keys and an int64 salt tensor or int."""
    z = _mix(key ^ (torch.as_tensor(salt, dtype=torch.long) * _GOLD + 0x2545F491))
    return _srl(z, 11).double() / float(1 << 53)


def keyed_categorical(probs, u):
    cdf = probs.double().cumsum(-1)
    cdf = cdf / cdf[..., -1:]
    return (cdf < u[..., None]).sum(-1).clamp(max=probs.shape[-1] - 1)


@torch.no_grad()
def greedy_set_F(Fm, c, x, vis, cand, order, eta, m, g):
    """set-level greedy at state s with m MC chains: visit candidates in `order` (B, n); accept k if the chains'
    estimate of I(x_k; x_A | s) = E KL(F(x_k | s, x_A) || F(x_k | s)) <= eta (the first candidate always); an accepted
    x_k is drawn per chain from F(x_k | s, x_A) and the chains' conditionals are recomputed."""
    B, n = x.shape
    lp_s = logp(Fm, c, x, vis)
    cc, xx, vv = c.repeat_interleave(m, 0), x.repeat_interleave(m, 0).clone(), vis.repeat_interleave(m, 0).clone()
    lpA = lp_s.repeat_interleave(m, 0).clone()
    chosen = torch.zeros(B, n, dtype=torch.bool)
    started = torch.zeros(B, dtype=torch.bool)
    ar = torch.arange(B)
    for t in range(n):
        k = order[:, t]
        act = cand[ar, k]
        if not act.any():
            continue
        km = k.repeat_interleave(m)
        lA = lpA[torch.arange(B * m), km]
        l0 = lp_s[ar, k].repeat_interleave(m, 0)
        inc = (lA.exp() * (lA - l0)).sum(-1).view(B, m).mean(1)
        acc = act & ((inc <= eta) | ~started)
        if not acc.any():
            continue
        chosen[ar[acc], k[acc]] = True
        started |= acc
        am = acc.repeat_interleave(m)
        rows = torch.nonzero(am)[:, 0]
        u = keyed_uniform(state_key(cc[rows], xx[rows], vv[rows], Fm.V), (rows % m) * 1009 + km[rows] + 17)
        samp = keyed_categorical(lA[rows].exp(), u)
        xx[rows, km[rows]] = samp
        vv[rows, km[rows]] = True
        lpA[rows] = logp(Fm, cc[rows], xx[rows], vv[rows])
    return chosen


@torch.no_grad()
def static_passes_F(Fm, c, x, vis, gen, eta, m, g):
    """passes to generate the variables gen (B, n) at the fixed state (repeated set-level greedy extraction)."""
    B, n = x.shape
    rem = gen.clone()
    cnt = torch.zeros(B)
    order = torch.arange(n)[None].expand(B, n)
    while rem.any():
        live = rem.any(1)
        A = greedy_set_F(Fm, c[live], x[live], vis[live], rem[live], order[live], eta, m, g)
        r2 = rem[live] & ~A
        rem[live] = r2
        cnt[live] += 1
    return cnt


@torch.no_grad()
def dC1_F(Fm, c, x, vis, eta, m=8, mi=2, g=None, chunk=512):
    """measured one-step structural score for every hidden i: static passes of H minus i at s, minus their expectation
    after x_i ~ F(x_i | s) (mi draws). (B, n), nan for visible."""
    B, n = x.shape          # g is accepted for API compatibility; the draws are state-keyed (see state_key)
    hid = ~vis
    lp = logp(Fm, c, x, vis)
    out = torch.full((B, n), float("nan"))
    for i in range(n):
        sel = torch.nonzero(hid[:, i])[:, 0]
        if len(sel) == 0:
            continue
        gen = hid[sel].clone(); gen[:, i] = False
        base = torch.cat([static_passes_F(Fm, c[sel[a:a + chunk]], x[sel[a:a + chunk]], vis[sel[a:a + chunk]],
                                          gen[a:a + chunk], eta, m, g) for a in range(0, len(sel), chunk)])
        reps = sel.repeat_interleave(mi)
        kk = state_key(c[sel], x[sel], vis[sel], Fm.V)
        xi = torch.stack([keyed_categorical(lp[sel, i].exp(), keyed_uniform(kk, 7919 * (r + 1) + i)) for r in range(mi)], 1).reshape(-1)
        x2 = x[reps].clone(); x2[:, i] = xi
        v2 = vis[reps].clone(); v2[:, i] = True
        g2 = gen.repeat_interleave(mi, 0)
        aft = torch.cat([static_passes_F(Fm, c[reps[a:a + chunk]], x2[a:a + chunk], v2[a:a + chunk], g2[a:a + chunk], eta, m, g)
                         for a in range(0, len(reps), chunk)]).view(-1, mi).mean(1)
        out[sel, i] = base - aft
    return out


# ------------------------------------------------------------------------------------------------ gates
def train_gate(gate, data_fn, steps, batch=128, lr=2e-3, seed=0, trace=None, sup=False):
    """regression (or BCE when sup) of the gate's heads on measured targets. data_fn(rng, batch) -> (c, x, vis,
    t_var, m_var, t_pair, m_pair); m_* are validity masks (None: head unused)."""
    torch.manual_seed(seed)
    if isinstance(gate, M.GatePos) or sum(p.numel() for p in gate.parameters()) > 0:
        opt = torch.optim.AdamW(gate.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    for s in range(steps):
        c, x, vis, tv, mv, tp, mp = data_fn(rng, batch)
        sv, sp = gate(c, x, vis)
        loss = torch.zeros(())
        for pred, tgt, msk in ((sv, tv, mv), (sp, tp, mp)):
            if msk is None or not msk.any():
                continue
            if sup:
                loss = loss + F_.binary_cross_entropy_with_logits(pred[msk], tgt[msk])
            else:
                loss = loss + ((pred[msk] - tgt[msk]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if trace is not None:
            trace.append(loss.item())
    return freeze(gate)


class Dataset:
    """a fixed set of measured states, sampled in batches (for targets too expensive to measure per step)."""

    def __init__(self, c, x, vis, tv, mv, tp, mp):
        self.t = (c, x, vis, tv, mv, tp, mp)

    def __call__(self, rng, batch):
        idx = torch.from_numpy(rng.integers(0, len(self.t[0]), batch))
        return tuple(None if a is None else a[idx] for a in self.t)


# ------------------------------------------------------------------------------------------------ policies
def sym(s):
    return torch.maximum(s, s.transpose(1, 2))


def greedy_pairs(order, hidden, S, eta):
    """per row: visit hidden variables in order; accept if max predicted pair score with the accepted ones <= eta."""
    B, n = hidden.shape
    ar = torch.arange(B)
    chosen = torch.zeros(B, n, dtype=torch.bool)
    for t in range(n):
        k = order[:, t]
        act = hidden[ar, k]
        worst = torch.where(chosen, S[ar, k], torch.full((B, n), -float("inf"))).amax(1)
        acc = act & ((worst <= eta) | ~chosen.any(1))
        chosen[ar[acc], k[acc]] = True
    return chosen


def take_balanced(A, hidden, S, need, order):
    """exactly `need` variables per row: the greedy-accepted ones first (in the policy's order), then the hidden
    variables least dependent on them (max predicted pair score with the accepted set), so every adaptive policy
    commits balanced pass sizes and chooses only WHICH variables go together."""
    B, n = hidden.shape
    ar = torch.arange(B)
    pos = torch.empty_like(order); pos[ar[:, None], order] = torch.arange(n)[None].expand(B, n)
    dep = torch.where(A[:, None, :], S, torch.full_like(S, -float("inf"))).amax(2)
    dep = torch.nan_to_num(dep, neginf=0.0)
    key = torch.where(A, pos.float() - 1e6, dep * 1e3 + pos.float())
    key = torch.where(hidden, key, torch.full_like(key, float("inf")))
    rank = key.argsort(1).argsort(1)
    return (rank < need[:, None]) & hidden


class Policy:
    P = None
    gate_calls_per_pass = 0

    def need(self, hidden, t):
        left = max(self.P - t, 1)
        return torch.ceil(hidden.sum(1).float() / left).long()


class Seq(Policy):
    def __init__(self, n):
        self.P = n

    def choose(self, c, x, vis, t, cost):
        hid = ~vis
        first = hid.float().argmax(1)
        A = torch.zeros_like(vis); A[torch.arange(len(x)), first] = True
        return A & hid


class Fixed(Policy):
    def __init__(self, assign, P):
        self.assign, self.P = torch.as_tensor(assign), P

    def choose(self, c, x, vis, t, cost):
        hid = ~vis
        a = self.assign if self.assign.dim() == 2 else self.assign[None].expand_as(vis)
        return hid if t >= self.P - 1 else (a == t) & hid


def random_assign(B, n, P, key):
    g = torch.Generator().manual_seed(key)
    base = torch.arange(n) % P
    return torch.stack([base[torch.randperm(n, generator=g)] for _ in range(B)])


class Scored(Policy):
    """order by the structural score (descending), greedy by predicted pair score <= eta, pad to the budget.
    static=True: the gate is called once on the empty state (context-only ordering); else at every pass."""

    def __init__(self, gate, P, eta, static=False):
        self.gate, self.P, self.eta, self.static, self.cache = gate, P, eta, static, None
        self.gate_calls_per_pass = 0 if static else 1

    @torch.no_grad()
    def choose(self, c, x, vis, t, cost):
        hid = ~vis
        if t >= self.P - 1:
            return hid
        if self.static:
            if t == 0 or self.cache is None:
                self.cache = self.gate(c, x, torch.zeros_like(vis)); cost.G += 1
            sv, sp = self.cache
        else:
            sv, sp = self.gate(c, x, vis); cost.G += 1
        S = sym(sp)
        order = torch.where(hid, sv, torch.full_like(sv, -float("inf"))).argsort(1, descending=True)
        A = greedy_pairs(order, hid, S, self.eta)
        return take_balanced(A, hid, S, self.need(hid, t), order)


class Measured(Policy):
    """the measured reference: order by dC1_F, set-level greedy by MC chains, pad to the budget (not cost-matched)."""

    def __init__(self, Fm, P, eta, m=8, mi=2, seed=88_710):
        self.Fm, self.P, self.eta, self.m, self.mi, self.g = Fm, P, eta, m, mi, torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def choose(self, c, x, vis, t, cost):
        hid = ~vis
        if t >= self.P - 1:
            return hid
        d = dC1_F(self.Fm, c, x, vis, self.eta, self.m, self.mi, self.g)
        order = torch.where(hid, torch.nan_to_num(d, nan=-1e9), torch.full_like(d, -float("inf"))).argsort(1, descending=True)
        A = greedy_set_F(self.Fm, c, x, vis, hid, order, self.eta, self.m, self.g)
        I, _ = pair_info(self.Fm, c, x, vis)
        return take_balanced(A, hid, sym(I), self.need(hid, t), order)


class Oracle(Policy):
    """knows the realized switch position(s) (not the model): switch first, then one member of each true group per
    pass (regime read from the committed switch values)."""

    def __init__(self, world, ci):
        self.w, self.ci = world, np.asarray(ci)
        self.P = 1 + world.gsize

    def choose(self, c, x, vis, t, cost):
        B, n = x.shape
        A = torch.zeros(B, n, dtype=torch.bool)
        for b in range(B):
            ci = int(self.ci[b])
            sw = list(self.w.configs[ci])
            if not all(vis[b, s] for s in sw):
                for s in sw:
                    A[b, s] = not bool(vis[b, s])
                continue
            r = int(sum(int(x[b, s]) for s in sw) % self.w.R)
            for grp in self.w.parts[ci, r]:
                for mem in grp:
                    if not vis[b, mem]:
                        A[b, mem] = True
                        break
            if not A[b].any():
                A[b] = ~vis[b]
        return A


@torch.no_grad()
def teacher_forced_logq(Fm, policy, c, x, max_passes=None):
    """exact log q(x | c) of a deterministic policy (eq. 2), teacher-forced on x. -> logq (B,), passes (B,), cost."""
    B, n = x.shape
    vis = torch.zeros(B, n, dtype=torch.bool)
    logq = torch.zeros(B, dtype=torch.float64)
    passes = torch.zeros(B)
    cost = Cost()
    for t in range(max_passes or n):
        if vis.all():
            break
        A = policy.choose(c, x, vis, t, cost) & ~vis
        live = A.any(1)
        lp = logp(Fm, c, x, vis, cost=cost)
        logq += (lp.gather(-1, x[..., None])[..., 0].double() * A).sum(1)
        vis = vis | A
        passes += live.float()
    assert vis.all(), "policy left variables uncommitted"
    return logq, passes, cost


@torch.no_grad()
def sample_policy(Fm, policy, c, g, n):
    B = len(c)
    x = torch.zeros(B, n, dtype=torch.long)
    vis = torch.zeros(B, n, dtype=torch.bool)
    cost = Cost()
    for t in range(n):
        if vis.all():
            break
        A = policy.choose(c, x, vis, t, cost) & ~vis
        lp = logp(Fm, c, x, vis, cost=cost)
        s = torch.multinomial(lp.exp().reshape(-1, Fm.V), 1, generator=g).view(B, n)
        x = torch.where(A, s, x)
        vis = vis | A
    return x


def search_fixed_F(Fm, c, x, n, P, seed, restarts=2, sweeps=3):
    """the strong fixed-order baseline: local search over assignments of the n variables to P labelled passes
    minimizing the teacher-forced NLL on held-in samples (c, x) (= forward KL + const)."""
    rng = np.random.default_rng(seed)

    def score(a):
        lq, _, _ = teacher_forced_logq(Fm, Fixed(torch.tensor(a), P), c, x)
        return float(-lq.mean())
    best, best_s, evals = None, np.inf, 0
    for _ in range(restarts):
        a = list(np.arange(n) % P); rng.shuffle(a)
        cur = score(a); evals += 1
        for _ in range(sweeps):
            improved = False
            for i in rng.permutation(n):
                for t in range(P):
                    if t == a[i]:
                        continue
                    b = list(a); b[i] = t
                    if len(set(b)) < P:
                        continue
                    s_ = score(b); evals += 1
                    if s_ < cur - 1e-9:
                        a, cur, improved = b, s_, True
            if not improved:
                break
        if cur < best_s:
            best, best_s = list(a), cur
    return best, best_s, evals


# ------------------------------------------------------------------------------------------------ 4A / 4B states
def src_states(world, rng, N, allowed=None, switch_visible=None):
    """p-samples with a random visible set (|V| ~ U{3..n-3}); switch_visible: True / False / None (half)."""
    c, ci, x = world.sample(rng, N) if allowed is None else sample_allowed(world, rng, N, allowed)
    n = world.n
    k = rng.integers(3, n - 2, N)
    rk = rng.random((N, n)).argsort(1).argsort(1)
    vis = rk < k[:, None]
    want = rng.random(N) < 0.5 if switch_visible is None else np.full(N, switch_visible)
    for b in range(N):
        for s in world.configs[ci[b]]:
            if want[b] and not vis[b, s]:
                j = rng.choice(np.flatnonzero(vis[b])); vis[b, j] = False; vis[b, s] = True
            elif not want[b] and vis[b, s]:
                j = rng.choice(np.flatnonzero(~vis[b])); vis[b, j] = True; vis[b, s] = False
    T = true_graph(world, ci, x, vis)
    return tt(c), torch.from_numpy(ci), tt(x), torch.from_numpy(vis), T


def sample_allowed(world, rng, N, allowed):
    """p-samples conditioned on the realized config lying in `allowed` (rejection; the gates' training split)."""
    out_c, out_ci, out_x, got = [], [], [], 0
    while got < N:
        c, ci, x = world.sample(rng, 2 * N)
        keep = np.isin(ci, list(allowed))
        out_c.append(c[keep]); out_ci.append(ci[keep]); out_x.append(x[keep]); got += keep.sum()
    return np.concatenate(out_c)[:N], np.concatenate(out_ci)[:N], np.concatenate(out_x)[:N]


def true_graph(world, ci, x, vis):
    """T[b, i, j] = 1 iff visible i and hidden j share a group under the realized (config, regime)."""
    N, n = x.shape
    T = torch.zeros(N, n, n)
    for b in range(N):
        r = world.regime(int(ci[b]), x[b])
        g = world.group_of(int(ci[b]), r)
        same = (g[:, None] == g[None, :]) & (g[:, None] >= 0)
        T[b] = torch.from_numpy(same & vis[b][:, None] & ~vis[b][None, :] & ~np.eye(n, dtype=bool)).float()
    return T


def topd(scores, vis, d):
    """sources (B, n_src, n_tgt) -> bool graph with the top-d visible sources per hidden target."""
    B, n, _ = scores.shape
    s = torch.where(vis[:, :, None], torch.nan_to_num(scores, nan=-1e9), torch.full_like(scores, -float("inf")))
    rank = s.argsort(1, descending=True).argsort(1)
    return (rank < d) & vis[:, :, None] & (~vis)[:, None, :]


@torch.no_grad()
def src_loss(Fm, c, x, vis, G):
    """n / |H| sum_j CE(x_j | x_{sources(j)}): one pass per target position, conditioning only on its sources."""
    B, n = x.shape
    hid = ~vis
    tot = torch.zeros(B, dtype=torch.float64)
    for j in range(n):
        sel = hid[:, j]
        if not sel.any():
            continue
        vj = G[sel, :, j].clone()
        lp = logp(Fm, c[sel], x[sel], vj)
        tot[sel] += -lp[:, j].gather(-1, x[sel][:, j:j + 1])[:, 0].double()
    return n * tot / hid.sum(1)


def auroc_rows(scores, T, valid):
    """mean over rows of the AUROC of scores against T over the valid (visible source, hidden target) entries."""
    out = []
    for s, t, v in zip(scores, T, valid):
        s, t = s[v].numpy(), t[v].numpy() > 0.5
        if t.sum() == 0 or (~t).sum() == 0:
            continue
        rk = s.argsort().argsort() + 1.0
        out.append((rk[t].sum() - t.sum() * (t.sum() + 1) / 2) / (t.sum() * (~t).sum()))
    return np.array(out)


# ------------------------------------------------------------------------------------------------ neural tables (enumerable worlds)
class NeuralTable:
    """F(x_i | x_{-A}) as a full-shape table over the V^n grid for one context (the e4_world.TableF interface)."""

    def __init__(self, Fm, world, c):
        import itertools
        self.Fm, self.w = Fm, world
        self.grid = torch.tensor(list(itertools.product(range(world.V), repeat=world.n)))
        self.c = tt(np.asarray(c, np.float32))[None].expand(len(self.grid), -1)
        self.shape, self.cache = world.cards, {}

    def single(self, i, A):
        key = tuple(sorted(A))
        if key not in self.cache:
            vis = torch.ones(len(self.grid), self.w.n, dtype=torch.bool)
            vis[:, list(key)] = False
            self.cache[key] = logp(self.Fm, self.c, self.grid, vis).exp()
        lp = self.cache[key]
        return lp[torch.arange(len(self.grid)), i, self.grid[:, i]].double().numpy().reshape(self.shape)


def boot(x, seed=0, nboot=2000):
    x = np.asarray(x, np.float64)
    rng = np.random.default_rng(seed)
    b = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(nboot)])
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(est=float(x.mean()), ci95=[float(lo), float(hi)], n=int(len(x)))


def boot_ratio(num, den, seed=0, nboot=2000):
    """ratio of means with a paired bootstrap over contexts; reports the denominator's own bootstrap."""
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)
    rng = np.random.default_rng(seed)
    rs, ds = [], []
    for _ in range(nboot):
        i = rng.integers(0, len(num), len(num))
        ds.append(den[i].mean()); rs.append(num[i].mean() / den[i].mean() if den[i].mean() != 0 else np.nan)
    rs = np.array(rs)
    lo, hi = np.nanpercentile(rs, [2.5, 97.5]) if np.isfinite(rs).any() else (np.nan, np.nan)
    dlo, dhi = np.percentile(ds, [2.5, 97.5])
    return dict(est=float(num.mean() / den.mean()) if den.mean() != 0 else None, ci95=[float(lo), float(hi)],
                den=dict(est=float(den.mean()), ci95=[float(dlo), float(dhi)]), n=int(len(num)))
