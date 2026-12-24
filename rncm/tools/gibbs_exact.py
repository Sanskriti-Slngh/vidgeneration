"""Exact transition-matrix analysis of re-masking samplers on a small discrete joint (CPU, numpy only).

Purpose (review criticism 3): show, with exact arithmetic on a distribution small enough to enumerate, which revision
kernels leave the target distribution pi invariant and which do not.

State: n tokens, each in {0..K-1}; pi is an array of shape (K,)*n. A kernel is a (S, S) row-stochastic matrix, S = K**n.

Kernels
  single_site      random-scan Gibbs: pick site i uniformly, draw x_i ~ pi(x_i | x_-i).            invariant (exact)
  block_exact      pick block B uniformly, draw x_B ~ pi(x_B | x_-B) jointly.                        invariant (exact)
  block_parallel   pick block B uniformly, draw each i in B independently from pi(x_i | x_-B)
                   (the masked model's per-token marginal: what "mask 25% and sample" does).        NOT invariant unless
                                                                                                    x_B is conditionally
                                                                                                    independent given x_-B
  lowp             state-dependent site choice: site i with probability w_i(x) ~ exp(-p_i(x)/tau),
                   p_i(x) = pi(x_i | x_-i) at the CURRENT value, then an exact single-site draw.    NOT invariant in general
  lowp_mh          the same proposal with a Metropolis-Hastings correction. Because pi(x') pi(x_i|x_-i) =
                   pi(x) pi(x'_i|x_-i), the acceptance reduces to min(1, w_i(x') / w_i(x)).          invariant (exact)

Facts checked numerically by rncm/tests/test_gibbs_exact.py:
  (F1) TV(pi P_B, pi) = E_{x_-B ~ pi} TV( pi(.|x_-B), prod_i pi(x_i|x_-B) )  exactly, for block_parallel on block B.
  (F2) That one-step error is 0 iff the block is conditionally independent given the rest; Pinsker bounds it by
       sqrt(TC_B / 2), TC_B = E KL(joint conditional || product) (conditional total correlation, nats).
  (F3) R steps from mu_0: ||mu_0 P^R - pi|| <= ||mu_0 - pi|| + R * eps, eps = ||pi P - pi||  (P is a TV contraction).
"""
import itertools
import numpy as np


def states(K, n):
    return np.array(list(itertools.product(range(K), repeat=n)))


def _index(K, n):
    return {tuple(s): j for j, s in enumerate(states(K, n))}


def tv(p, q):
    return 0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum()


def stationary(P):
    """Unique stationary distribution; refuses reducible kernels (eigenvalue 1 with multiplicity > 1)."""
    w, v = np.linalg.eig(P.T)
    ones = np.flatnonzero(np.abs(w - 1) < 1e-9)
    if len(ones) != 1:
        raise ValueError(f"kernel has {len(ones)} stationary directions (reducible): no unique stationary distribution")
    s = np.real(v[:, ones[0]])
    s = s / s.sum()
    assert (s > -1e-10).all()
    return np.clip(s, 0, None)


def _cond(pi, x, B):
    """pi(x_B | x_-B) over all assignments of B (array of shape (K,)*|B|), the rest fixed at x."""
    idx = [slice(None) if i in B else x[i] for i in range(pi.ndim)]
    c = pi[tuple(idx)]
    return c / c.sum()


def block_kernel(pi, blocks, parallel):
    K, n = pi.shape[0], pi.ndim
    S, ix, P = states(K, n), _index(K, n), np.zeros((K ** n, K ** n))
    for B in blocks:
        B = tuple(sorted(B))
        for j, x in enumerate(S):
            c = _cond(pi, x, B)
            if parallel:  # product of the per-token marginals of the block conditional
                marg = [c.sum(axis=tuple(a for a in range(len(B)) if a != b)) for b in range(len(B))]
            for vals in itertools.product(range(K), repeat=len(B)):
                y = x.copy(); y[list(B)] = vals
                p = np.prod([marg[b][v] for b, v in enumerate(vals)]) if parallel else c[vals]
                P[j, ix[tuple(y)]] += p / len(blocks)
    return P


def single_site(pi):
    return block_kernel(pi, [(i,) for i in range(pi.ndim)], parallel=False)


def site_conf(pi, x):
    """p_i(x) = pi(x_i | x_-i) at the current value of every site."""
    return np.array([_cond(pi, x, (i,))[x[i]] for i in range(pi.ndim)])


def lowp_kernel(pi, tau=0.1, mh=False):
    K, n = pi.shape[0], pi.ndim
    S, ix, P = states(K, n), _index(K, n), np.zeros((K ** n, K ** n))
    pflat = pi.reshape(-1)

    def weights(x):
        w = np.exp(-site_conf(pi, x) / tau)
        return w / w.sum()

    W = np.array([weights(x) for x in S])
    for j, x in enumerate(S):
        for i in range(n):
            c = _cond(pi, x, (i,))
            for v in range(K):
                y = x.copy(); y[i] = v
                k = ix[tuple(y)]
                q = W[j, i] * c[v]
                if mh and k != j:
                    a = min(1.0, W[k, i] / W[j, i])
                    P[j, k] += q * a
                    P[j, j] += q * (1 - a)
                else:
                    P[j, k] += q
    assert np.allclose(P.sum(1), 1)
    _ = pflat
    return P


def one_step_error_terms(pi, B):
    """E_{x_-B} TV(joint conditional, product of marginals) and the conditional total correlation TC_B (nats)."""
    K, n = pi.shape[0], pi.ndim
    B = tuple(sorted(B))
    rest = [i for i in range(n) if i not in B]
    e_tv, tc = 0.0, 0.0
    for r in itertools.product(range(K), repeat=len(rest)):
        x = np.zeros(n, int); x[rest] = r
        idx = [slice(None) if i in B else x[i] for i in range(n)]
        w = pi[tuple(idx)].sum()
        if w == 0:
            continue
        c = _cond(pi, x, B)
        marg = [c.sum(axis=tuple(a for a in range(len(B)) if a != b)) for b in range(len(B))]
        prod = marg[0]
        for m in marg[1:]:
            prod = np.multiply.outer(prod, m)
        e_tv += w * tv(c, prod)
        nz = c > 0
        tc += w * float((c[nz] * np.log(c[nz] / prod[nz])).sum())
    return e_tv, tc


# ---------------------------------------------------------------------------------------------- example distributions
def two_objects(K=3, agree=0.9, couple=0.6):
    """4 tokens: (0,1) describe object A and (2,3) object B. Tokens of one object agree with probability `agree`;
    the objects are weakly coupled (x2 = x0 with probability `couple`). Within-object tokens are strongly dependent."""
    pi = np.zeros((K,) * 4)
    for a0, a1, b0, b1 in itertools.product(range(K), repeat=4):
        pa = (agree if a1 == a0 else (1 - agree) / (K - 1))
        pb = (couple if b0 == a0 else (1 - couple) / (K - 1)) * (agree if b1 == b0 else (1 - agree) / (K - 1))
        pi[a0, a1, b0, b1] = pa * pb / K
    return pi


def cond_independent_block(K=3, agree=0.9):
    """x0 and x1 are noisy copies of x2 (and x3 a copy of x2): {0,1} is conditionally independent given {2,3}."""
    pi = np.zeros((K,) * 4)
    f = lambda a, b: agree if a == b else (1 - agree) / (K - 1)
    for x0, x1, x2, x3 in itertools.product(range(K), repeat=4):
        pi[x0, x1, x2, x3] = f(x0, x2) * f(x1, x2) * f(x3, x2) / K
    return pi


def report():
    """All numbers quoted in ARCHITECTURE.md section B5."""
    out = {}
    for name, pi in (("two_objects", two_objects()), ("cond_independent_block", cond_independent_block())):
        p = pi.reshape(-1)
        r = {}
        r["single_site_tv"] = tv(stationary(single_site(pi)), p)
        for B in ((0, 1), (0, 1, 2, 3)):
            P = block_kernel(pi, [B], parallel=True)
            e, tc = one_step_error_terms(pi, B)
            r[f"block{B}_one_step_tv"] = tv(p @ P, p)
            r[f"block{B}_E_tv_cond"] = e
            r[f"block{B}_TC_nats"] = tc
            r[f"block{B}_pinsker_bound"] = float(np.sqrt(max(tc, 0) / 2))
        pairs = [(0, 1), (2, 3)]
        r["pairs_parallel_stationary_tv"] = tv(stationary(block_kernel(pi, pairs, parallel=True)), p)
        r["pairs_exact_stationary_tv"] = tv(stationary(block_kernel(pi, pairs, parallel=False)), p)
        r["all4_parallel_stationary_tv"] = tv(stationary(block_kernel(pi, [(0, 1, 2, 3)], parallel=True)), p)
        r["lowp_tau0.1_stationary_tv"] = tv(stationary(lowp_kernel(pi, 0.1)), p)
        r["lowp_mh_tau0.1_stationary_tv"] = tv(stationary(lowp_kernel(pi, 0.1, mh=True)), p)
        # revision as a repair of parallel decoding: start from the fully parallel draft prod_i pi(x_i)
        marg = [pi.sum(axis=tuple(a for a in range(4) if a != i)) for i in range(4)]
        draft = marg[0]
        for m in marg[1:]:
            draft = np.multiply.outer(draft, m)
        draft = draft.reshape(-1)
        r["draft_parallel_tv"] = tv(draft, p)
        for kname, P in (("single_site", single_site(pi)),
                         ("pairs_parallel", block_kernel(pi, [(0, 1), (2, 3)], parallel=True)),
                         ("lowp", lowp_kernel(pi, 0.1))):
            mu, curve = draft.copy(), []
            for _ in range(16):
                mu = mu @ P
                curve.append(round(tv(mu, p), 4))
            r[f"repair_{kname}_tv_after_1_4_16"] = [curve[0], curve[3], curve[15]]
        out[name] = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}
    # inconsistent conditionals (Goyal et al. 2022, Appendix B): no joint matches both; the pseudo-Gibbs chain still has
    # a stationary distribution, which is neither "the model" nor unique across scan orders.
    c1 = np.array([[0.99, 0.01], [0.01, 0.99]])  # p(X1 | X2): row = X2
    c2 = np.array([[0.5, 0.5], [0.5, 0.5]])      # p(X2 | X1): row = X1
    S = states(2, 2)
    P1, P2 = np.zeros((4, 4)), np.zeros((4, 4))
    for j, (a, b) in enumerate(S):
        for v in range(2):
            P1[j, v * 2 + b] += c1[b, v]
            P2[j, a * 2 + v] += c2[a, v]
    s_rand, s_12 = stationary(0.5 * (P1 + P2)), stationary(P1 @ P2)
    out["inconsistent_conditionals"] = dict(random_scan=np.round(s_rand, 4).tolist(), systematic_1then2=np.round(s_12, 4).tolist(),
                                            tv_between_scan_orders=round(tv(s_rand, s_12), 4))
    return out


if __name__ == "__main__":
    import json, os
    r = report()
    print(json.dumps(r, indent=1))
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "gibbs_exact.json"), "w") as f:
        json.dump(r, f, indent=1)
