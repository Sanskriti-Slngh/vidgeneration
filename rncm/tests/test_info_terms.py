"""Checks of the separated information terms (rncm/tools/info_terms.py). CPU, a few seconds."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import info_terms as T

PI, GROUPS = T.hierarchical_example(), [[0], [1, 2], [3, 4]]


def test_chain_rule_old_dg_is_sum():
    ex, _ = T.terms(PI, GROUPS)
    for d in ex:
        assert abs(d["D_old"] - (d["I_within"] + d["I_up"])) < 1e-10
        assert d["I_within"] >= -1e-12 and d["I_up"] >= -1e-12


def test_example_has_both_terms():
    ex, _ = T.terms(PI, GROUPS)
    g1 = [d for d in ex if d["group"] == 1]
    assert all(d["I_within"] > 0.05 for d in g1) and all(d["I_up"] > 0.01 for d in g1)


def test_sum_within_bounds_tc():
    ex, tcs = T.terms(PI, GROUPS)
    for g, members in enumerate(GROUPS):
        s = sum(d["I_within"] for d in ex if d["group"] == g)
        assert s >= tcs[g] - 1e-10
    assert abs(tcs[0]) < 1e-12  # a single-token group has no within-group dependence


def test_independent_tokens_zero():
    ex, tcs = T.terms(np.ones((3,) * 5) / 3 ** 5, GROUPS)
    assert all(abs(d["I_within"]) < 1e-12 and abs(d["I_up"]) < 1e-12 for d in ex) and max(map(abs, tcs)) < 1e-12


def test_probe_difference_is_not_a_bound():
    """With little data the CE-difference estimate is biased low (negative on independent tokens); with a lot it converges."""
    neg = T.probe_estimate(np.ones((3,) * 5) / 3 ** 5, GROUPS, 200)
    assert min(d["I_up_hat"] for d in neg) < 0
    ex, _ = T.terms(PI, GROUPS)
    big = T.probe_estimate(PI, GROUPS, 200_000)
    for e, b in zip(ex, big):
        assert abs(e["I_within"] - b["I_within_hat"]) < 0.02 and abs(e["I_up"] - b["I_up_hat"]) < 0.02


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
