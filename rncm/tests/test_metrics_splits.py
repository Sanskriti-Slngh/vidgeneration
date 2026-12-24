"""Unit tests for the validity metrics and the sealed pools (CPU; numpy-heavy, small torch use)."""
import os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "ncm_bidir")); import paths  # noqa: F401,E402
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
import probe  # noqa: E402
import metrics as M  # noqa: E402
import splits  # noqa: E402


def _traj(state, T=10):
    """Exact simulator trajectory without wall hits (state far from walls, small velocity)."""
    x, y, dx, dy = state
    return np.array([[x + t * dx, y + t * dy] for t in range(T)], float)


def test_bottleneck_zero_on_legal_and_large_on_teleport():
    st = (10, 12, 1, 1)
    g = probe._graph(st, 10)
    p = _traj(st)[None]
    det = np.stack([p, p + 30], 2)  # second detection far away (other digit)
    for w in (1, 2):
        assert M.legal_bottleneck_window(det, g, w)[0] < 1e-9
    q = p.copy(); q[0, 5:, 0] += 8
    det2 = np.stack([q, q + 30], 2)
    assert M.legal_bottleneck_window(det2, g, 1)[0] > 4 and M.legal_bottleneck_window(det2, g, 2)[0] > 4
    assert M.legal_bottleneck(q, g)[0] > 4


def test_window_halves_single_frame_glitch():
    st = (10, 12, 1, 1)
    g = probe._graph(st, 10)
    p = _traj(st)[None]; p[0, 5, 0] += 8
    det = np.stack([p, p + 30], 2)
    b1, b2 = M.legal_bottleneck_window(det, g, 1)[0], M.legal_bottleneck_window(det, g, 2)[0]
    assert abs(b1 - 8) < 1e-6 and abs(b2 - 4) < 1e-6  # the documented price of w = 2


def test_track_cv_resolves_crossing():
    T = 10
    a = np.stack([np.arange(T) * 3.0 + 1, np.full(T, 10.0)], -1)       # moves right
    b = np.stack([28 - np.arange(T) * 3.0, np.full(T, 11.0)], -1)       # moves left, crosses a
    true = torch.tensor(np.stack([a, b], 1))[None].float()              # 1, T, 2, 2
    rng = np.random.default_rng(0)
    raw = true.clone()
    flip = torch.tensor(rng.integers(0, 2, T)).bool()
    raw[0, flip] = raw[0, flip].flip(1)
    out = M.track_cv(raw, true[:, 0])
    assert torch.allclose(out, true)
    old = probe.track(raw, true[:, 0])
    assert not torch.allclose(old, true)  # the distance-moved tracker swaps at the crossing


def test_final_pool_sealed():
    try:
        splits.seed("final"); raise AssertionError("final seed readable")
    except splits.SealedPool:
        pass
    os.environ.pop("RNCM_OPEN_FINAL", None)
    try:
        splits.open_final("S"); raise AssertionError("opened without token")
    except splits.SealedPool:
        pass
    assert splits.seed("dev") not in splits.OLD_POOLS.values() and splits.seed("metric_cal") not in splits.OLD_POOLS.values()


def test_no_code_opens_final():
    """Only splits.py may mention open_final outside tests."""
    root = os.path.dirname(HERE)
    for d, _, fs in os.walk(root):
        if "tests" in d or "runs" in d:
            continue
        for f in fs:
            if f.endswith(".py") and f != "splits.py":
                assert "open_final" not in open(os.path.join(d, f), encoding="utf-8").read(), f


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
