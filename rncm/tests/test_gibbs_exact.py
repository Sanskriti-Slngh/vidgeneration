"""Exact checks of which re-masking kernels preserve the target (rncm/tools/gibbs_exact.py). CPU, < 2 s."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import gibbs_exact as G

PI = G.two_objects()
PC = G.cond_independent_block()


def test_exact_kernels_preserve_pi():
    for pi in (PI, PC):
        p = pi.reshape(-1)
        assert G.tv(p @ G.single_site(pi), p) < 1e-12
        assert G.tv(G.stationary(G.single_site(pi)), p) < 1e-9
        assert G.tv(p @ G.block_kernel(pi, [(0, 1), (2, 3)], parallel=False), p) < 1e-12


def test_parallel_block_breaks_invariance_with_dependence():
    p = PI.reshape(-1)
    P = G.block_kernel(PI, [(0, 1)], parallel=True)
    assert G.tv(p @ P, p) > 0.1
    assert G.tv(G.stationary(G.block_kernel(PI, [(0, 1), (2, 3)], parallel=True)), p) > 0.1


def test_parallel_block_exact_iff_conditionally_independent():
    p = PC.reshape(-1)
    e, tc = G.one_step_error_terms(PC, (0, 1))
    assert abs(tc) < 1e-12 and e < 1e-12
    assert G.tv(p @ G.block_kernel(PC, [(0, 1)], parallel=True), p) < 1e-12


def test_F1_one_step_error_identity_and_pinsker():
    for pi in (PI, PC):
        p = pi.reshape(-1)
        for B in ((0, 1), (1, 2), (0, 1, 2), (0, 1, 2, 3)):
            e, tc = G.one_step_error_terms(pi, B)
            assert abs(G.tv(p @ G.block_kernel(pi, [B], parallel=True), p) - e) < 1e-12
            assert e <= np.sqrt(max(tc, 0) / 2) + 1e-12


def test_F3_error_accumulation_bound():
    p = PI.reshape(-1)
    P = G.block_kernel(PI, [(0, 1), (2, 3)], parallel=True)
    eps = G.tv(p @ P, p)
    rng = np.random.default_rng(0)
    mu0 = rng.dirichlet(np.ones(len(p)))
    mu = mu0.copy()
    for R in range(1, 20):
        mu = mu @ P
        assert G.tv(mu, p) <= G.tv(mu0, p) + R * eps + 1e-12


def test_state_dependent_selection_biases_and_mh_fixes():
    for pi in (PI, PC):
        p = pi.reshape(-1)
        assert G.tv(G.stationary(G.lowp_kernel(pi, 0.1)), p) > 0.05
        assert G.tv(G.stationary(G.lowp_kernel(pi, 0.1, mh=True)), p) < 1e-9


def _weighted_site_kernel(pi, weight):
    """Site i is chosen with probability a_i(x) = weight(i, x) (sum <= 1; the rest of the mass stays put), then resampled
    exactly from pi(x_i | x_-i)."""
    K, n = pi.shape[0], pi.ndim
    S, ix = G.states(K, n), G._index(K, n)
    P = np.zeros((K ** n, K ** n))
    for j, x in enumerate(S):
        a = np.array([weight(i, x) for i in range(n)])
        assert a.sum() <= 1 + 1e-12
        P[j, j] += 1 - a.sum()
        for i in range(n):
            c = G._cond(pi, x, (i,))
            for v in range(K):
                y = x.copy(); y[i] = v
                P[j, ix[tuple(y)]] += a[i] * c[v]
    return P


def test_selection_depending_only_on_the_rest_is_invariant():
    """A state-dependent rule is harmless when P(choose B | x) depends only on x_-B: then a_B(x) = a_B(y) for every move."""
    p = PI.reshape(-1)
    P = _weighted_site_kernel(PI, lambda i, x: (0.05 + 0.15 * (x[(i + 1) % 4] == 0)))
    assert G.tv(p @ P, p) < 1e-12


def test_selection_depending_on_the_resampled_site_is_biased():
    """The same rule made to look at x_i itself (as lowest-probability selection does) is not invariant."""
    p = PI.reshape(-1)
    P = _weighted_site_kernel(PI, lambda i, x: 0.25 * G.site_conf(PI, x)[i] ** 2)
    assert G.tv(p @ P, p) > 1e-3


def test_inconsistent_conditionals_order_dependence():
    r = G.report()["inconsistent_conditionals"]
    assert r["tv_between_scan_orders"] > 0.1


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
