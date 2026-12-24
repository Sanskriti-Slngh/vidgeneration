"""Checks of the swap selection rule and its degeneracy diagnostics (rncm/tools/swap_select.py)."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import swap_select as W

N = 340


def test_midpoint_never_selects_all():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        d = rng.exponential(size=N) * rng.uniform(0.01, 100)
        assert W.midpoint_select(d).sum() <= N - 1


def test_midpoint_all_equal_selects_none():
    assert W.midpoint_select(np.ones(N)).sum() == 0


def test_midpoint_can_select_n_minus_1_and_old_guard_misses_it():
    d = np.ones(N); d[0] = 0.0
    S = W.midpoint_select(d)
    assert S.sum() == N - 1
    old_guard = S.sum() in (0, N)
    assert not old_guard
    r = W.diagnostics(d[None], S[None])
    assert r["share_degenerate"] == 1.0  # the new guard (|S| > N // 4) catches it


def test_single_outlier_selects_one():
    d = np.full(N, 0.1); d[7] = 10.0
    assert W.midpoint_select(d).sum() == 1


def test_n_eff_and_leak():
    d = np.zeros(N); d[:4] = 1.0
    assert abs(W.n_eff(d) - 4) < 1e-9
    d2 = np.full(N, 0.01); d2[:4] = 1.0
    S = W.midpoint_select(d2)
    assert S.sum() == 4 and 0.4 < W.leak(d2, S) < 0.5  # 336 x 0.01 of 7.36 total mass is outside S


def test_collapse_flag_when_all_kinds_share_tokens():
    rng = np.random.default_rng(1)
    d = rng.uniform(0, 0.1, size=(200, N)); d[:, :3] += 5  # every intervention, of either kind, moves tokens 0-2
    kinds = np.array([0, 1] * 100)
    r = W.diagnostics(d, W.midpoint_select(d), kinds)
    assert r["collapse_flag"] and r["typical_set_jaccard"] == 1.0
    d2 = rng.uniform(0, 0.1, size=(200, N)); d2[kinds == 0, :3] += 5; d2[kinds == 1, 3:6] += 5
    r2 = W.diagnostics(d2, W.midpoint_select(d2), kinds)
    assert not r2["collapse_flag"] and r2["typical_set_jaccard"] == 0.0


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
