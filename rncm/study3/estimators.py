"""Study 3 event estimators for nested samples (review 2, criticisms 1 and 2). Pure numpy; unit-tested and calibrated
in tests/test_estimators.py. Input convention for one context: E (P, F) integer outcomes, P independent draws of the shared
early variable S, F independent completions per S; class -1 = invalid / unreadable (never a valid outcome).

1. Coordination (between-S structure), estimated from the nested design:
   agreement_components(E)  U-statistics, exactly unbiased under the nested design:
       A_w = P(E_f = E_f' | same S, both valid)         from the P F (F - 1) / 2 within-prefix pairs
       A_b = P(E = E'     | different S, both valid)    from the cross-prefix pairs, which are independent draws
   The coordination statistic (pooled over contexts, PREREG H3-1):
       kappa = (mean_c A_w - mean_c A_b) / (1 - mean_c A_b)    = 1 - E_c[GS_within] / E_c[GS_total]
   with GS the Gini-Simpson index 1 - sum q^2. It is exactly the one-way random-effects ANOVA between-prefix share of
   the one-hot event vector (the categorical analogue of variance_decomposition), i.e. the share of the probability
   that two samples DISAGREE which is removed by sharing S. Its estimand is quadratic (Renyi-2), not Shannon: for the
   mixture "follow the prefix's class with probability rho, else uniform over K" kappa = rho^2 while the normalized
   mutual information is larger (rho = 0.75: kappa 0.5625, I/H 0.604). Both are 0 when S is ignored and 1 when S fixes
   the event; neither can be converted into the other without knowing the shape of q(. | S).
   mutual-information estimators (mi_share) are reported as secondary descriptions with their measured calibration.

2. Marginal calibration, coverage, diversity (independent draws only):
   In the nested array, column f (one completion of each of the P prefixes) is P independent draws from the model's
   marginal q(. | ctx), whatever the prefix does. column_scores scores every column against a reference of the SAME
   number of independent draws from the simulator law and averages over columns, so a model that selects the event
   early and one that selects it late receive the same expected score when their marginals are equal (tests).
   l2_calibration: the unbiased U-statistic of ||q - p||^2 over valid outcomes from cross-prefix pairs only.
"""
import math
import numpy as np


def _shifted(x, n=8):
    """x + n with the recurrence terms, for the asymptotic series (x > 0)."""
    x = np.asarray(x, float)
    if (x <= 0).any() or not np.isfinite(x).all():
        raise ValueError("digamma / gammaln need finite x > 0")
    return x


def digamma(x):
    """psi(x) for x > 0 (recurrence to x >= 8, then the asymptotic series; abs error < 1e-12). No scipy here."""
    x = _shifted(x).copy()
    acc = np.zeros_like(x)
    for _ in range(8):
        small = x < 8
        acc -= np.where(small, 1.0 / x, 0.0)
        x = np.where(small, x + 1, x)
    i2 = 1.0 / (x * x)
    return acc + np.log(x) - 0.5 / x - i2 * (1 / 12 - i2 * (1 / 120 - i2 * (1 / 252 - i2 * (1 / 240 - i2 / 132))))


def gammaln(x):
    """log Gamma(x) for x > 0 (recurrence + Stirling series; abs error < 1e-12)."""
    x = _shifted(x).copy()
    acc = np.zeros_like(x)
    for _ in range(8):
        small = x < 8
        acc -= np.where(small, np.log(x), 0.0)
        x = np.where(small, x + 1, x)
    i1 = 1.0 / x
    i2 = i1 * i1
    return acc + (x - 0.5) * np.log(x) - x + 0.5 * math.log(2 * math.pi) + i1 * (1 / 12 - i2 * (1 / 360 - i2 * (1 / 1260 - i2 / 1680)))

INVALID = -1


# ------------------------------------------------------------------------------------------- input validation
def check_nested(E):
    E = np.asarray(E)
    if E.ndim != 2 or E.shape[0] < 2 or E.shape[1] < 2:
        raise ValueError(f"nested outcomes must be (P >= 2, F >= 2), got {E.shape}")
    if not np.issubdtype(E.dtype, np.integer):
        raise ValueError("outcomes must be integers (class index, -1 = invalid)")
    if (E < INVALID).any():
        raise ValueError("outcome below -1")
    return E


def counts_per_prefix(E, n_classes):
    """(P, n_classes) counts of valid outcomes; (P,) number valid."""
    E = check_nested(E)
    if E.max(initial=-1) >= n_classes:
        raise ValueError("outcome index >= n_classes")
    P = E.shape[0]
    c = np.zeros((P, n_classes))
    for p in range(P):
        v = E[p][E[p] >= 0]
        if len(v):
            c[p] = np.bincount(v, minlength=n_classes)
    return c, c.sum(1)


# ------------------------------------------------------------------------------------------- 1. coordination
def agreement_components(E, n_classes):
    """-> dict(aw_num, aw_den, ab_num, ab_den, n_valid, n): numerators / denominators of the U-statistics, so contexts
    pool by summing (ratio of sums) or by averaging per-context ratios. Pairs with an invalid member are excluded."""
    c, n = counts_per_prefix(E, n_classes)
    aw_num = float((c * (c - 1)).sum())
    aw_den = float((n * (n - 1)).sum())
    tot = c.sum(0)
    ab_num = float((tot ** 2).sum() - (c ** 2).sum())
    ab_den = float(n.sum() ** 2 - (n ** 2).sum())
    return dict(aw_num=aw_num, aw_den=aw_den, ab_num=ab_num, ab_den=ab_den, n_valid=float(n.sum()), n=float(E.size))


def kappa_pooled(comps):
    """comps: list of agreement_components (one per context). Context-level A_w, A_b are averaged over contexts with
    defined components (both denominators > 0), then kappa = (A_w - A_b) / (1 - A_b). Returns dict with the parts and
    kappa = nan if undefined (no context with defined pairs, or A_b == 1: every valid sample identical, e.g. a
    constant-event generator: coordination is then undefined, not perfect)."""
    aw = [c["aw_num"] / c["aw_den"] for c in comps if c["aw_den"] > 0 and c["ab_den"] > 0]
    ab = [c["ab_num"] / c["ab_den"] for c in comps if c["aw_den"] > 0 and c["ab_den"] > 0]
    nv = sum(c["n_valid"] for c in comps)
    nt = sum(c["n"] for c in comps)
    out = dict(n_ctx=len(aw), valid_rate=nv / nt if nt else float("nan"))
    if not aw:
        return dict(out, A_w=float("nan"), A_b=float("nan"), kappa=float("nan"), reason="no context with valid pairs")
    Aw, Ab = float(np.mean(aw)), float(np.mean(ab))
    if 1 - Ab <= 1e-12:
        return dict(out, A_w=Aw, A_b=Ab, kappa=float("nan"), reason="no between-sample diversity: undefined")
    return dict(out, A_w=Aw, A_b=Ab, kappa=(Aw - Ab) / (1 - Ab), reason="ok")


# ------------------------------------------------------------------------------------------- mutual information
def _h_plugin(c):
    n = c.sum(-1, keepdims=True)
    q = np.where(n > 0, c / np.maximum(n, 1), 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.nansum(np.where(q > 0, q * np.log(q), 0), -1)


def _h_mm(c):
    n = c.sum(-1)
    return _h_plugin(c) + np.where(n > 0, ((c > 0).sum(-1) - 1) / (2 * np.maximum(n, 1)), 0)


def _h_chaoshen(c):
    """Chao-Shen coverage-adjusted entropy (one row or (P, K))."""
    c = np.atleast_2d(c)
    out = np.zeros(len(c))
    for i, r in enumerate(c):
        n = r.sum()
        if n == 0:
            continue
        f1 = (r == 1).sum()
        if f1 == n:
            f1 = n - 1
        C = 1 - f1 / n
        pa = C * r[r > 0] / n
        la = 1 - (1 - pa) ** n
        out[i] = -(pa * np.log(pa) / la).sum()
    return out


def _h_shrink(c, target):
    """James-Stein shrinkage entropy (Hausser & Strimmer 2009) toward `target` (rows of c)."""
    c = np.atleast_2d(c)
    out = np.zeros(len(c))
    for i, r in enumerate(c):
        n = r.sum()
        if n == 0:
            continue
        th = r / n
        den = ((target - th) ** 2).sum()
        lam = 1.0 if n <= 1 or den == 0 else min(1.0, max(0.0, (1 - (th ** 2).sum()) / ((n - 1) * den)))
        q = lam * target + (1 - lam) * th
        q = q[q > 0]
        out[i] = -(q * np.log(q)).sum()
    return out


def _dm_loglik(alpha, m, c):
    """Dirichlet-multinomial log-likelihood of prefix count rows c under Dir(alpha m) (constant terms dropped)."""
    a = alpha * m
    n = c.sum(1)
    return float((gammaln(alpha) - gammaln(alpha + n) + (gammaln(a[None] + c) - gammaln(a[None])).sum(1)).sum())


def _h_eb(c, m):
    """Empirical-Bayes hierarchical estimator: q(. | s) ~ Dir(alpha m) with m the context's pooled marginal (add-half
    smoothed over observed classes), alpha by maximum DM marginal likelihood on a log grid; per-prefix posterior mean
    entropy E[H | counts] = psi(A + 1) - sum (a_i / A) psi(a_i + 1)."""
    grid = np.exp(np.linspace(np.log(0.05), np.log(1e4), 60))
    ll = [_dm_loglik(al, m, c) for al in grid]
    alpha = grid[int(np.argmax(ll))]
    a = alpha * m[None] + c
    A = a.sum(1, keepdims=True)
    return (digamma(A + 1)[:, 0] - (a / A * digamma(a + 1)).sum(1)), alpha


def mi_share(E, n_classes, method):
    """normalized mutual information I(E; S) / H(E) over valid outcomes for ONE context, by `method`:
    plugin_mm, chaoshen, shrink, eb (above), perm (the 10b1c0a estimator: plug-in MM minus its permutation null).
    Returns nan when H(E) is 0 or there are too few valid samples."""
    c, n = counts_per_prefix(E, n_classes)
    keep = n >= 2
    if keep.sum() < 2:
        return float("nan")
    c = c[keep]
    tot = c.sum(0)
    if (tot > 0).sum() < 2:
        return float("nan")
    w = c.sum(1) / c.sum()
    if method == "plugin_mm":
        H, Hc = _h_mm(tot), _h_mm(c)
    elif method == "chaoshen":
        H, Hc = _h_chaoshen(tot)[0], _h_chaoshen(c)
    elif method == "shrink":
        target = tot / tot.sum()
        H, Hc = _h_shrink(tot, np.full(n_classes, 1 / n_classes))[0], _h_shrink(c, target)
    elif method == "eb":
        obs = tot > 0                       # unobserved classes have zero prior mass: drop them
        m = tot[obs] + 0.5
        m = m / m.sum()
        Hc, _ = _h_eb(c[:, obs], m)
        a = tot[obs] + 0.5
        A = a.sum()
        H = float(digamma(A + 1) - (a[a > 0] / A * digamma(a[a > 0] + 1)).sum())
    else:
        raise ValueError(method)
    H = float(H)
    if H <= 0:
        return float("nan")
    return float((H - float((w * Hc).sum())) / H)


def mi_share_perm(E, n_classes, n_perm=50, seed=0):
    """the 10b1c0a estimator (gates.entropy_decomposition before review 2), valid outcomes only."""
    E = check_nested(E)
    P = E.shape[0]
    rng = np.random.default_rng(seed)

    def H(x):
        x = x[x >= 0]
        if len(x) == 0:
            return 0.0
        cc = np.bincount(x, minlength=n_classes).astype(float)
        nz = cc[cc > 0]
        nn = cc.sum()
        return float(-(nz / nn * np.log(nz / nn)).sum() + (len(nz) - 1) / (2 * nn))

    def I_of(x):
        return H(x.ravel()) - float(np.mean([H(x[p]) for p in range(P)]))
    Ht = H(E.ravel())
    if Ht <= 0:
        return float("nan")
    null = np.mean([I_of(rng.permutation(E.ravel()).reshape(E.shape)) for _ in range(n_perm)])
    return max(I_of(E) - null, 0.0) / Ht


# ------------------------------------------------------------------------------------------- 2. marginal scores
def null_column_stats(law, n, n_mc=4000, seed=0):
    """Expected TV(empirical, law), distinct valid outcomes, plug-in entropy for n iid draws from `law` (MC), n >= 0."""
    law = np.asarray(law, float)
    if not np.isfinite(law).all() or (law < 0).any() or abs(law.sum() - 1) > 1e-9:
        raise ValueError("law must be a probability vector")
    if n == 0:
        return dict(tv=float("nan"), distinct=0.0, entropy=float("nan"))
    rng = np.random.default_rng(seed)
    c = rng.multinomial(n, law, size=n_mc).astype(float)
    q = c / n
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(q > 0, q * np.log(q), 0).sum(1)
    return dict(tv=float(0.5 * np.abs(q - law).sum(1).mean()), distinct=float((c > 0).sum(1).mean()), entropy=float(ent.mean()))


class NullCache:
    """null_column_stats memoized per (context, n)."""

    def __init__(self, n_mc=4000, seed=0):
        self.d, self.n_mc, self.seed = {}, n_mc, seed

    def get(self, key, law, n):
        k = (key, int(n))
        if k not in self.d:
            self.d[k] = null_column_stats(law, int(n), self.n_mc, self.seed + 7919 * int(n))
        return self.d[k]


def column_scores(E, law, null=None, key=None):
    """Marginal scores of one context from the columns of the nested array E (P, F): column f holds P independent model
    draws. Per column, against `law` (the simulator's outcome law over valid classes; vector of length n_classes):
      excess_tv   TV(empirical valid outcomes, law) - E[TV] for the same number n_valid of independent law draws
      coverage    distinct valid outcomes / E[distinct] for P independent law draws (invalid samples cost coverage)
      cond_cov    distinct valid outcomes / E[distinct] for n_valid law draws (coverage given validity)
      excess_ent  plug-in entropy of valid outcomes - E[plug-in entropy] for n_valid law draws
      valid       share of the P samples with a valid outcome (precision of the event readout)
    -> dict of the column means (nan where undefined, e.g. no valid sample in any column)."""
    E = check_nested(E)
    law = np.asarray(law, float)
    K = len(law)
    if E.max(initial=-1) >= K:
        raise ValueError("outcome index >= len(law)")
    null = null or NullCache()
    P, F = E.shape
    rows = []
    full = null.get(key, law, P)
    for f in range(F):
        v = E[:, f][E[:, f] >= 0]
        nv = len(v)
        r = dict(valid=nv / P, coverage=(len(np.unique(v)) / full["distinct"]) if full["distinct"] > 0 else float("nan"))
        if nv:
            ref = null.get(key, law, nv)
            q = np.bincount(v, minlength=K) / nv
            with np.errstate(divide="ignore", invalid="ignore"):
                ent = float(-np.where(q > 0, q * np.log(q), 0).sum())
            r.update(excess_tv=float(0.5 * np.abs(q - law).sum()) - ref["tv"], cond_cov=len(np.unique(v)) / ref["distinct"],
                     excess_ent=ent - ref["entropy"])
        else:
            r.update(excess_tv=float("nan"), cond_cov=float("nan"), excess_ent=float("nan"))
        rows.append(r)
    return {k: float(np.nanmean([r[k] for r in rows])) if not all(np.isnan(r[k]) for r in rows) else float("nan") for k in rows[0]}


def l2_calibration(E, law):
    """Unbiased estimate of ||q_v - law||^2, with q_v the model's outcome distribution restricted to valid outcomes and
    normalized: sum q_v^2 from cross-prefix valid pairs (independent draws), <q_v, law> from all valid samples."""
    law = np.asarray(law, float)
    c, n = counts_per_prefix(E, len(law))
    comp = agreement_components(E, len(law))
    if comp["ab_den"] <= 0:
        return float("nan")
    q2 = comp["ab_num"] / comp["ab_den"]
    tot = c.sum(0)
    qp = float((tot * law).sum() / tot.sum())
    return q2 - 2 * qp + float((law ** 2).sum())
