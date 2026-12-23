import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from factorial_report import shapley


def test_shapley_splits_effects():
    w = [3.0, -1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 2.0]
    f = {s: 10 + sum(w[k] for k in range(8) if s >> k & 1) + (4.0 if s & 1 and s >> 7 & 1 else 0.0) for s in range(256)}
    v = [shapley(f, k) for k in range(8)]
    assert all(abs(a - b) < 1e-9 for a, b in zip(v, [5.0, -1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 4.0]))  # the joint effect is shared equally
    assert abs(sum(v) - (f[255] - f[0])) < 1e-9
