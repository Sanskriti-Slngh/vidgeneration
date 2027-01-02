"""Exact (enumerable-world) machinery for the E4 v2 amendments (E4_V2_AMENDMENTS.md): discovery criteria, static and
state-dependent schedules, and single-site MH revisers with state-dependent site selection. numpy, tables only.
A conditional family F is anything with .single(i, A) -> F(x_i | x_{-A}) as a full-shape table (e4_world.TableF)."""
import itertools

import numpy as np

import e4_world as W


# ------------------------------------------------------------------------------------------------ pointwise quantities
def cond_table(P, committed):
    idx = tuple(committed.get(k, slice(None)) for k in range(P.ndim))
    Q = P[idx]
    s = Q.sum()
    return Q / s if s > 0 else Q


def pointwise_cmi_all(P, committed):
    """{(i, j): I(x_i; x_j | x_C = c)} for hidden i < j (exact)."""
    Q = cond_table(P, committed)
    free = [k for k in range(P.ndim) if k not in committed]
    out = {}
    for a, b in itertools.combinations(range(len(free)), 2):
        pij = Q.sum(axis=tuple(k for k in range(Q.ndim) if k not in (a, b)))
        pi_, pj = pij.sum(1, keepdims=True), pij.sum(0, keepdims=True)
        m = pij > 0
        out[(free[a], free[b])] = float((pij[m] * (np.log(pij[m]) - np.log((pi_ * pj)[m]))).sum())
    return out


def coloring_passes(hidden, cmi, eta):
    """greedy colouring (index order) of the graph {i - j : I > eta} -> number of passes."""
    color = {}
    for i in hidden:
        used = {color[j] for j in color if cmi.get((min(i, j), max(i, j)), 0.0) > eta}
        k = 0
        while k in used:
            k += 1
        color[i] = k
    return (max(color.values()) + 1) if color else 0


def greedy_set(hidden, cmi, eta):
    chosen = []
    for k in hidden:
        if all(cmi.get((min(k, c), max(k, c)), 0.0) <= eta for c in chosen):
            chosen.append(k)
    return chosen


# ------------------------------------------------------------------------------------------------ discovery criteria
def marg_free(Q, free, keep):
    """marginal of the conditional table Q (axes = free variables) onto the variables keep (in that order)."""
    ax = [free.index(k) for k in keep]
    M = Q.sum(axis=tuple(a for a in range(Q.ndim) if a not in ax))        # remaining axes in sorted(ax) order
    return M.transpose(tuple(np.argsort(np.argsort(ax)))) if len(ax) > 1 else M


def mi_set(Q, free, k, A):
    """I(x_k; x_A) under the conditional table Q (exact)."""
    if not A:
        return 0.0
    keep = [k] + list(A)
    M = marg_free(Q, free, keep)
    Mk = M.sum(axis=tuple(range(1, M.ndim)), keepdims=True)
    MA = M.sum(axis=0, keepdims=True)
    m = M > 0
    return float((M[m] * (np.log(M[m]) - np.log(np.broadcast_to(Mk * MA, M.shape)[m]))).sum())


def greedy_tc(Q, free, cand, eta):
    """set-level greedy: add candidates (in order) while the increment I(x_k; x_chosen) <= eta, so the pass's total
    correlation (its exact parallel-commit penalty) is at most (|A| - 1) * eta."""
    chosen = []
    for k in cand:
        if mi_set(Q, free, k, chosen) <= eta:
            chosen.append(k)
    return chosen


class Crit:
    """structural criteria on an exact table P, eta on the set-level increment."""

    def __init__(self, P, eta):
        self.P, self.eta, self.cache = P, eta, {}

    def C_gen(self, gen, committed):
        """expected passes of set-level greedy recompute generating the variables gen from the state committed;
        variables outside gen and committed are never generated (marginalized)."""
        key = (tuple(sorted(gen)), tuple(sorted(committed.items())))
        if key in self.cache:
            return self.cache[key]
        gen = sorted(gen)
        if not gen:
            return 0.0
        Q = cond_table(self.P, committed)
        free = [q for q in range(self.P.ndim) if q not in committed]
        A = greedy_tc(Q, free, gen, self.eta) or gen[:1]
        margs = [marg_free(Q, free, [i]) for i in A]
        tot = 0.0
        for vals in itertools.product(*[range(self.P.shape[q]) for q in A]):
            pr = float(np.prod([m[v] for m, v in zip(margs, vals)]))
            if pr > 1e-14:
                c2 = dict(committed); c2.update(dict(zip(A, vals)))
                tot += pr * self.C_gen([g for g in gen if g not in A], c2)
        self.cache[key] = 1.0 + tot
        return self.cache[key]

    def delta_C(self, S, committed=None):
        """value of knowing S for organizing the rest: C(H \ S | s) - E_{x_S | s} C(H \ S | s, x_S)."""
        committed = dict(committed or {})
        hidden = [k for k in range(self.P.ndim) if k not in committed]
        rest = [k for k in hidden if k not in S]
        Q = cond_table(self.P, committed)
        free = [q for q in range(self.P.ndim) if q not in committed]
        pS = marg_free(Q, free, list(S))
        after = 0.0
        for vals in itertools.product(*[range(self.P.shape[q]) for q in S]):
            pr = float(pS[vals])
            if pr > 1e-14:
                c2 = dict(committed); c2.update(dict(zip(S, vals)))
                after += pr * self.C_gen(rest, c2)
        return self.C_gen(rest, committed) - after

    def first_then(self, S, committed=None):
        """expected passes of 'commit S first (one pass), then set-level greedy recompute' (1 + E C(rest | x_S))."""
        committed = dict(committed or {})
        rest = [k for k in range(self.P.ndim) if k not in committed and k not in S]
        return 1.0 + self.delta_after(S, rest, committed)

    def delta_after(self, S, rest, committed):
        Q = cond_table(self.P, committed)
        free = [q for q in range(self.P.ndim) if q not in committed]
        pS = marg_free(Q, free, list(S))
        tot = 0.0
        for vals in itertools.product(*[range(self.P.shape[q]) for q in S]):
            pr = float(pS[vals])
            if pr > 1e-14:
                c2 = dict(committed); c2.update(dict(zip(S, vals)))
                tot += pr * self.C_gen(rest, c2)
        return tot


def discover(crit, margin=0.5, committed=None, with_pairs=True):
    """the B2 search (no structural role supplied): every single's dC; if none exceeds margin, every pair's dC (mixed
    switch/content pairs included); -> (chosen tuple or None, {'singles', 'pairs'})."""
    n = crit.P.ndim
    hidden = [k for k in range(n) if k not in (committed or {})]
    singles = {(i,): crit.delta_C((i,), committed) for i in hidden}
    pairs = {(i, j): crit.delta_C((i, j), committed) for i, j in itertools.combinations(hidden, 2)} if with_pairs else {}
    best1 = max(singles, key=singles.get)
    if singles[best1] > margin:
        chosen = best1
    elif pairs and max(pairs.values()) > margin:
        chosen = max(pairs, key=pairs.get)
    else:
        chosen = None
    return chosen, dict(singles=singles, pairs=pairs)


# ------------------------------------------------------------------------------------------------ schedules
def q_of_schedule(F, fn, shape):
    return W.chain_q(F, fn, shape)


def fixed_fn(assign):
    """assign: tuple pass index per variable -> passes_fn committing pass 0, 1, ... in order."""
    P_ = max(assign) + 1
    sets = [[k for k, a in enumerate(assign) if a == t] for t in range(P_)]

    def fn(c):
        for s in sets:
            if not set(s) <= set(c):
                return [k for k in s if k not in c]
        raise RuntimeError
    return fn


def search_fixed(Ps, Fs, n, P_, seed=0, restarts=3, sweeps=3):
    """local search over assignments of n variables to P_ labelled passes minimizing the mean exact KL(p_k || q_k)
    over the tables Ps (one schedule for every table) -> (best assignment, its mean KL)."""
    rng = np.random.default_rng(seed)

    def score(a):
        return float(np.mean([W.kl(P, q_of_schedule(F, fixed_fn(a), P.shape)) for P, F in zip(Ps, Fs)]))

    best, best_s = None, np.inf
    for _ in range(restarts):
        a = list(np.arange(n) % P_); rng.shuffle(a)
        cur = score(tuple(a))
        for _ in range(sweeps):
            improved = False
            for i in range(n):
                for t in range(P_):
                    if t == a[i]:
                        continue
                    b = list(a); b[i] = t
                    if len(set(b)) < P_:
                        continue
                    s = score(tuple(b))
                    if s < cur - 1e-12:
                        a, cur, improved = b, s, True
            if not improved:
                break
        if cur < best_s:
            best, best_s = tuple(a), cur
    return best, best_s


def static_passes(Q, free, gen, eta):
    """passes to generate gen at a FIXED state (no recomputation): repeated set-level greedy extraction."""
    rem, k = list(gen), 0
    while rem:
        A = greedy_tc(Q, free, rem, eta) or rem[:1]
        rem = [g for g in rem if g not in A]
        k += 1
    return k


def delta_C1(P, S, committed, eta):
    """one-step (no recursion) value of knowing S for organizing the rest: static passes of the rest at s minus their
    expectation after x_S. The cheap criterion the learned structural gate regresses (measured with F at full size)."""
    Q = cond_table(P, committed)
    free = [q for q in range(P.ndim) if q not in committed]
    rest = [k for k in free if k not in S]
    base = static_passes(Q, free, rest, eta)
    pS = marg_free(Q, free, list(S))
    after = 0.0
    for vals in itertools.product(*[range(P.shape[q]) for q in S]):
        pr = float(pS[vals])
        if pr > 1e-14:
            c2 = dict(committed); c2.update(dict(zip(S, vals)))
            Q2 = cond_table(P, c2)
            after += pr * static_passes(Q2, [q for q in range(P.ndim) if q not in c2], rest, eta)
    return base - after


class DynamicPolicy:
    """the proposed state-dependent schedule with exact measurement and a budget of P_ passes: order the hidden
    variables by the one-step structural score dC1 (descending; ties by index), take the set-level greedy set in that
    order, pad it to ceil(|H| / passes left) with the least-dependent others, and commit everything in the last pass."""

    def __init__(self, P, P_, eta, structural=True):
        self.P, self.P_, self.eta, self.structural, self.cache = P, P_, eta, structural, {}

    def choose(self, committed, t):
        n = self.P.ndim
        hidden = [k for k in range(n) if k not in committed]
        if t >= self.P_ - 1:
            return hidden
        key = (tuple(sorted(committed.items())), t)
        if key in self.cache:
            return self.cache[key]
        Q = cond_table(self.P, committed)
        free = hidden
        order = hidden
        if self.structural and len(hidden) > 2:
            sc = {i: delta_C1(self.P, (i,), committed, self.eta) for i in hidden}
            order = sorted(hidden, key=lambda i: (-sc[i], i))
        A = greedy_tc(Q, free, order, self.eta) or order[:1]
        need = int(np.ceil(len(hidden) / (self.P_ - t)))
        while len(A) < need:
            rest = [k for k in hidden if k not in A]
            A.append(min(rest, key=lambda k: (mi_set(Q, free, k, A), k)))
        self.cache[key] = A
        return A


class FixedPolicy:
    def __init__(self, assign):
        self.fn = fixed_fn(assign)

    def choose(self, committed, t):
        return self.fn(committed)


class OracleRolePolicy:
    """knows the realized switch position(s) L (not the model): commits L first, then, with the regime known from the
    committed switch values, one member of each true group per pass. Used per L and mixed with p(L | c)."""

    def __init__(self, world, ci):
        self.w, self.ci = world, ci

    def choose(self, committed, t):
        sw = list(self.w.configs[self.ci])
        hidden = [k for k in range(self.w.n) if k not in committed]
        if not set(sw) <= set(committed):
            return [k for k in sw if k not in committed]
        r = int(sum(committed[k] for k in sw) % self.w.R)
        groups = self.w.parts[self.ci, r]
        A = [int(next(m for m in g if m not in committed)) for g in groups if any(m not in committed for m in g)]
        return A or hidden


def q_of_policy(F, policy, shape):
    """exact distribution of a pass-indexed state-dependent policy (chain_q with the pass index threaded)."""
    n = len(shape)
    q = np.zeros(shape)

    def rec(committed, prob, t):
        if len(committed) == n:
            q[tuple(committed[k] for k in range(n))] += prob
            return
        A = sorted(policy.choose(dict(committed), t))
        H = [k for k in range(n) if k not in committed]
        for vals in itertools.product(*[range(shape[k]) for k in A]):
            pr = prob
            for i, v in zip(A, vals):
                idx = tuple(committed[k] if k in committed else (v if k == i else 0) for k in range(n))
                pr *= F.single(i, H)[idx]
            if pr > 1e-15:
                c2 = dict(committed); c2.update(dict(zip(A, vals)))
                rec(c2, pr, t + 1)
    rec({}, 1.0, 0)
    return q


# ------------------------------------------------------------------------------------------------ revision kernels
def loo_tables(F, n):
    return [F.single(i, [i]) for i in range(n)]


def site_weights(kind, F, X, shape, before, eps=0.05, theta=None, d0=0.05):
    """selection weights w[state, site] (Pr(i | x) = w_i / sum w), functions of the full state only; every weight is
    strictly positive, so the MH kernel (which includes the reverse selection probability) is reversible for any of
    them, including weights that depend on the committed value x_i (pipeline test P3 checks each kind).
    UNIFORM: 1.
    CONF (confidence only; value-independent): eps + 1 - max_v F(v | x_-i).
    SURPRISE (committed value): eps + (-log F(x_i | x_-i)).
    IMPROB (committed value; the T11 'CONF', renamed): eps + 1 - F(x_i | x_-i).
    DEP: eps + 1 - exp(-d_i / d0), d_i(x) = KL(F(. | x_-i) || F(. | x_before(i))), which does not depend on x_i.
    DEPCONF: eps + dep * (1 - F(x_i | x_-i)) (the T11 definition, unchanged)."""
    N, n = X.shape
    fl = W.ravel(X, shape)
    if kind == "UNIFORM":
        return np.ones((N, n))
    conf = np.stack([F.single(i, [i]).reshape(-1)[fl] for i in range(n)], 1)
    if kind == "IMPROB":
        return eps + (1 - conf)
    if kind == "SURPRISE":
        return eps - np.log(np.maximum(conf, 1e-300))
    if kind == "CONF":
        mx = np.zeros((N, n))
        for i in range(n):
            L = F.single(i, [i])
            mx[:, i] = np.max(np.stack([L.reshape(-1)[W.ravel(np.where(np.arange(n) == i, v, X), shape)]
                                        for v in range(shape[i])], 1), 1)
        return eps + (1 - mx)
    d = np.zeros((N, n))
    for i in range(n):
        A = [k for k in range(n) if k not in before[i]]                 # x_before(i) visible, everything else hidden
        L1 = F.single(i, [i]); L0 = F.single(i, A)
        # KL over x_i at each state: sum_v L1(v) log(L1(v) / L0(v)); both tables are constant along axis i except value
        kl = np.zeros(N)
        for v in range(shape[i]):
            Xv = X.copy(); Xv[:, i] = v
            f = W.ravel(Xv, shape)
            a, b = L1.reshape(-1)[f], L0.reshape(-1)[f]
            kl += a * (np.log(np.maximum(a, 1e-300)) - np.log(np.maximum(b, 1e-300)))
        d[:, i] = kl
    dep = 1 - np.exp(-d / d0)
    if kind == "DEP":
        return eps + dep
    return eps + dep * (1 - conf)


def single_site_mh_kernel(F, pi, w, shape):
    """K[a, b]: pick site i with Pr(i | x) = w_i(x) / sum w(x); propose x'_i ~ F(. | x_-i); accept with
    min{1, pi(x') Pr(i | x') F(x_i | x_-i) / (pi(x) Pr(i | x) F(x'_i | x_-i))}."""
    X = W.states(shape); N, n = X.shape
    pif = pi.reshape(-1)
    sel = w / w.sum(1, keepdims=True)
    K = np.zeros((N, N))
    for i in range(n):
        L = F.single(i, [i]).reshape(-1)
        for v in range(shape[i]):
            Xp = X.copy(); Xp[:, i] = v
            b = W.ravel(Xp, shape)
            fwd = sel[:, i] * L[b]
            rev = sel[b, i] * L[np.arange(N)]
            num, den = pif[b] * rev, pif * fwd
            acc = np.where(den > 0, np.minimum(1.0, num / np.where(den > 0, den, 1.0)), 0.0)
            np.add.at(K, (np.arange(N), b), fwd * acc)
    K[np.arange(N), np.arange(N)] += 1.0 - K.sum(1)
    return K


def revision_cost(kind, n):
    """F passes per MH step: proposal (the LOO conditional at the chosen site) 1, target q_sigma at x' n, and the
    selection weights at x': CONF n LOO passes, DEP n LOO + n 'before' passes."""
    return 1 + n + {"UNIFORM": 0, "CONF": n, "SURPRISE": n, "IMPROB": n, "DEP": 2 * n, "DEPCONF": 2 * n}[kind]
