import copy, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from data import eval_set
from probe import Truth, fit_positions, score, legal_distance, pair_index, PAIRS

N = 48


def truth():
    if not hasattr(truth, "t"):
        truth.t = Truth("test", N, m=12)
    return truth.t


def replay(tr, pos):
    """Render the true glyphs along given trajectories (n, T, 2, 2)."""
    from probe import render
    n, T = pos.shape[:2]
    g = tr.glyphs[:n, None].expand(-1, T, -1, -1, -1).reshape(-1, 2, 32, 32)
    return render(g, pos.reshape(-1, 1, 2, 2).long()).view(n, T, 64, 64)


def test_truth_matches_dataset_and_determined_frames():
    tr = truth()
    assert torch.equal(tr.video, eval_set("test", 2048, 15)[:N, 5:])
    same = (tr.pos == tr.pos[:, :1]).all(-1).all(1)  # n, T, 2: do all futures agree here?
    assert same[tr.det].all()                        # determined frames never differ
    assert (~same[~tr.det]).float().mean() > 0.95    # and the others almost always do


def test_fit_recovers_true_positions():
    tr = truth()
    f = tr.video.reshape(-1, 64, 64)
    p, fit = fit_positions(f, tr.glyphs[:, None].expand(-1, 10, -1, -1, -1).reshape(-1, 2, 32, 32))
    err = (p.float() - tr.pos[:, 0].reshape(-1, 2, 2)).norm(dim=-1)
    assert (err == 0).float().mean() > 0.97 and fit.mean() > 0.999


def test_true_futures_are_legal_and_others_are_not():
    tr = truth()
    for i in range(N):
        for d in range(2):
            free = ~tr.det[i, :, d].numpy()
            if free.any():
                assert legal_distance(tr.pos[i, :, :, d].numpy(), tr.graphs[i][d], free).max() < 1e-5
                off = tr.pos[i, :, :, d].numpy().copy(); off[:, free] += np.array([60, 60])
                assert legal_distance(off, tr.graphs[i][d], free).min() > 40


def test_scores_separate_shape_from_motion():
    """True futures score ~0 everywhere; right shapes on wrong paths fail only the motion scores; one repeated future has no variety."""
    big = Truth("test", N, m=56)
    tr = copy.copy(big)
    tr.pos = big.pos[:, :40]  # score against 40 futures; the "model" gets 16 others (sharing any would bias the energy distance)
    good = torch.stack([replay(tr, big.pos[:, j]) for j in range(40, 56)], 1)
    s = score(good, tr)
    assert s["det_err"] < 0.1 and s["det_spread"] < 0.1 and s["illegal"] < 0.1 and s["fit"] > 0.999
    assert abs(s["energy"]) < 0.25, s
    assert abs(s["free_spread"] - s["true_free_spread"]) < 0.2 * s["true_free_spread"]
    wrong = replay(tr, tr.pos[:, 0].roll(1, 0))[:, None].expand(-1, 3, -1, -1, -1)  # another video's path, right glyphs
    w = score(wrong, tr)
    assert w["fit"] > 0.999 and w["det_err"] > 5 and w["energy"] > 5 and w["det_spread"] == 0
    one = score(good[:, :1].expand(-1, 4, -1, -1, -1), tr)
    assert one["free_spread"] == 0 and one["energy_free"] > s["energy_free"] + 1 and one["energy_det"] < 0.1


def test_pair_index():
    lab = torch.tensor([[3, 1], [1, 3], [9, 9], [0, 0]])
    assert [PAIRS[i] for i in pair_index(lab).tolist()] == [(1, 3), (1, 3), (9, 9), (0, 0)]


def test_identity_counts_matching_digits():
    from probe import identity
    labels = torch.tensor([[3, 1], [1, 3], [5, 5], [2, 7]])
    answers = torch.tensor([PAIRS.index(p) for p in [(1, 3), (3, 4), (5, 6), (0, 9)]])
    net = lambda f: torch.nn.functional.one_hot(answers, len(PAIRS)).float()
    assert identity(net, torch.zeros(4, 64, 64), labels).tolist() == [1.0, 0.5, 0.5, 0.0]


def test_track_restores_order():
    from probe import track
    tr = truth()
    true = tr.pos[:, 0]  # n, T, 2, 2
    flip = torch.rand(true.shape[:2], generator=torch.Generator().manual_seed(0)) < 0.5
    mixed = torch.where(flip[..., None, None], true.flip(2), true)
    got = track(mixed, true[:, 0])
    assert ((got == true).all(-1).all(-1)).float().mean() > 0.9  # crossing paths are truly ambiguous
