"""Information terms for a grouped (coarse-to-fine) token joint, exact on small distributions, plus a demonstration of
how probe-based (cross-entropy difference) estimates of them are biased. CPU, numpy only. Review criticism 4.

Tokens are partitioned into ordered groups g = 0..G-1 (coarse to fine). For token i in group g, with context fixed:
  H_a = H(c_i | c_<g)                 H_b = H(c_i | c_<g, c_g,-i)            H_c = H(c_i | c_-i)
  I_within(i) = H_a - H_b = I(c_i ; c_g,-i | c_<g)
  I_up(i)     = H_b - H_c = I(c_i ; c_>g | c_<g, c_g,-i)
  old D_g(i)  = H_a - H_c = I_within + I_up        (chain rule: the old definition mixed both)
  TC_g        = sum_{i in g} H(c_i | c_<g) - H(c_g | c_<g)   (conditional total correlation: what parallel decoding of the
                whole group from per-token marginals costs, in KL, per draw; Ben-Hamu et al. 2025 eq. 7, Li & Shen 2026)
  sum_i I_within(i) >= TC_g, so per-token I_within over-states the parallel-decoding cost; both are reported.

Probe estimates. A probe q gives held-out cross-entropy CE_x = H_x + gap_x, gap_x >= 0 (KL of probe from truth).
  I_hat = CE_a - CE_b = I + (gap_a - gap_b): the bias has either sign, and is NOT a bound. Conditioning on more variables
  usually means a larger estimation gap, so I_hat tends to be biased low (it can be negative) with little data and
  biased high when the richer conditional is easier for the probe. probe_estimate() shows both with count-table probes.
"""
import itertools
import numpy as np


def _H_cond(pi, target, given):
    """H(X_target | X_given) in nats for a joint array pi; target, given: tuples of axes."""
    n = pi.ndim
    keep = tuple(sorted(set(target) | set(given)))
    drop = tuple(a for a in range(n) if a not in keep)
    pj = pi.sum(axis=drop) if drop else pi
    ax_j = {a: k for k, a in enumerate(keep)}
    drop_t = tuple(ax_j[a] for a in target)
    pg = pj.sum(axis=drop_t, keepdims=True) if drop_t else pj
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(pj > 0, pj * np.log(pg / pj), 0.0)
    return float(t.sum())


def terms(pi, groups):
    """groups: list of lists of axes, coarse to fine. Returns per-token dicts and per-group TC."""
    out, tcs = [], []
    for g, members in enumerate(groups):
        coarser = tuple(a for gg in groups[:g] for a in gg)
        for i in members:
            same = tuple(a for a in members if a != i)
            others = tuple(a for a in range(pi.ndim) if a != i)
            Ha = _H_cond(pi, (i,), coarser)
            Hb = _H_cond(pi, (i,), coarser + same)
            Hc = _H_cond(pi, (i,), others)
            out.append(dict(token=i, group=g, I_within=Ha - Hb, I_up=Hb - Hc, D_old=Ha - Hc))
        tc = sum(_H_cond(pi, (i,), coarser) for i in members) - _H_cond(pi, tuple(members), coarser)
        tcs.append(tc)
    return out, tcs


def hierarchical_example(K=3, flip=0.15, couple=0.8):
    """5 tokens, groups [[0], [1, 2], [3, 4]]. Token 1 and 2 are noisy children of token 0 that also agree with each
    other (within-group dependence); 3 and 4 are noisy children of 1 and 2 respectively (upward information)."""
    f = lambda a, b, p: (1 - p) if a == b else p / (K - 1)
    pi = np.zeros((K,) * 5)
    for x in itertools.product(range(K), repeat=5):
        x0, x1, x2, x3, x4 = x
        pi[x] = (1 / K) * f(x1, x0, flip) * (couple * (x2 == x1) + (1 - couple) * f(x2, x0, flip)) * f(x3, x1, flip) * f(x4, x2, flip)
    return pi / pi.sum()


def sample(pi, n, rng):
    flat = pi.reshape(-1)
    idx = rng.choice(len(flat), size=n, p=flat)
    return np.stack(np.unravel_index(idx, pi.shape), 1)


def _ce_counts(train, test, target, given, K, alpha):
    """Held-out cross-entropy of a Laplace-smoothed count-table probe for X_target | X_given (a stand-in for a probe of
    limited capacity / finite data)."""
    def key(rows):
        if not given:
            return np.zeros(len(rows), int)
        return np.ravel_multi_index(rows[:, list(given)].T, (K,) * len(given))
    G = K ** len(given)
    tab = np.full((G, K), alpha)
    np.add.at(tab, (key(train), train[:, target]), 1)
    tab /= tab.sum(1, keepdims=True)
    return float(-np.log(tab[key(test), test[:, target]]).mean())


def probe_estimate(pi, groups, n_train, n_test=200_000, alpha=1.0, seed=0):
    rng = np.random.default_rng(seed)
    tr, te = sample(pi, n_train, rng), sample(pi, n_test, rng)
    K, out = pi.shape[0], []
    for g, members in enumerate(groups):
        coarser = tuple(a for gg in groups[:g] for a in gg)
        for i in members:
            same = tuple(a for a in members if a != i)
            others = tuple(a for a in range(pi.ndim) if a != i)
            a = _ce_counts(tr, te, i, coarser, K, alpha)
            b = _ce_counts(tr, te, i, coarser + same, K, alpha)
            c = _ce_counts(tr, te, i, others, K, alpha)
            out.append(dict(token=i, group=g, I_within_hat=a - b, I_up_hat=b - c))
    return out


def report():
    pi, groups = hierarchical_example(), [[0], [1, 2], [3, 4]]
    exact, tcs = terms(pi, groups)
    est = {n: probe_estimate(pi, groups, n) for n in (200, 2_000, 200_000)}
    indep = np.ones((3,) * 5) / 3 ** 5
    est_indep = probe_estimate(indep, groups, 200)
    return dict(exact=[{k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()} for d in exact],
                tc_per_group=[round(t, 4) for t in tcs],
                probe_by_n_train={str(n): [{k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()} for d in e] for n, e in est.items()},
                probe_on_independent_tokens_n200=[{k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()} for d in est_indep])


if __name__ == "__main__":
    import json, os
    r = report()
    print(json.dumps(r, indent=1))
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    with open(os.path.join(d, "info_terms.json"), "w") as f:
        json.dump(r, f, indent=1)
