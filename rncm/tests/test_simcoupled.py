"""E0 item 1: the coupled simulator (rncm/simcoupled.py).

  (a) marginal equivalence with ncm_mac make_batch: chi-square tests (Holm, need p > 0.01) on post-bounce (dx, dy),
      bounce counts per digit in 15 frames, and first-bounce times; 200k videos each. make_batch's draws are read by an
      instrumented copy that is first checked to reproduce make_batch's frames bit for bit.
  (b) coupling exactness on 10,000 pairs of each kind.
  (c) held-out class pairs absent from 10^6 training draws.
  (d) EvalSet: the recorded future and every reference future are legal under the 11-layer graphs (bottleneck 0).
Writes rncm/results/e0_simcoupled.json. Run: venv python rncm/tests/test_simcoupled.py
"""
import json, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RNCM = os.path.dirname(HERE)
sys.path.insert(0, RNCM); sys.path.insert(0, os.path.join(RNCM, "tools"))
import simcoupled as S  # noqa: E402
import metrics as M  # noqa: E402
from data import make_batch  # noqa: E402

LIM = 32


def make_batch_instrumented(rng, glyph_bank, n, seq_len, render=True):
    """A copy of make_batch (deterministic=False, 2 digits) that also records each draw. Checked bit for bit below."""
    sx = rng.integers(0, LIM, size=(n, 2)); sy = rng.integers(0, LIM, size=(n, 2))
    dx = rng.integers(-4, 5, size=(n, 2)); dy = rng.integers(-4, 5, size=(n, 2))
    ids = rng.integers(0, len(glyph_bank), size=(n, 2))
    glyphs = glyph_bank[ids].astype(np.float32) / 255.0
    out = np.zeros((n, seq_len, 64, 64), np.float32) if render else None
    ar, bi = np.arange(32), np.arange(n)[:, None, None]
    post, count, first = [], np.zeros((n, 2), int), np.full((n, 2), -1)

    def rec(mask, t):
        i, d = np.nonzero(mask)
        post.append(np.stack([dx[i, d], dy[i, d]], 1))
        count[i, d] += 1
        f = first[i, d]; first[i, d] = np.where(f < 0, t, f)

    for t in range(seq_len):
        lo, hi = sy < 0, sy >= LIM
        if lo.any():
            sy[lo] = 0; dy[lo] = rng.integers(1, 5, lo.sum()); dx[lo] = rng.integers(-4, 5, lo.sum()); rec(lo, t)
        if hi.any():
            sy[hi] = LIM - 1; dy[hi] = rng.integers(-4, 0, hi.sum()); dx[hi] = rng.integers(-4, 5, hi.sum()); rec(hi, t)
        lo, hi = sx < 0, sx >= LIM
        if lo.any():
            sx[lo] = 0; dx[lo] = rng.integers(1, 5, lo.sum()); dy[lo] = rng.integers(-4, 5, lo.sum()); rec(lo, t)
        if hi.any():
            sx[hi] = LIM - 1; dx[hi] = rng.integers(-4, 0, hi.sum()); dy[hi] = rng.integers(-4, 5, hi.sum()); rec(hi, t)
        if render:
            for d in range(2):
                out[bi, t, (sy[:, d, None] + ar)[:, :, None], (sx[:, d, None] + ar)[:, None, :]] += glyphs[:, d]
        sy += dy; sx += dx
    if render:
        np.clip(out, 0, 1, out=out)
    return out, np.concatenate(post), count, first




def chi2_p(a, b):
    """Two-sample chi-square homogeneity test on category counts (dict value -> count). Returns (stat, dof, p)."""
    keys = sorted(set(a) | set(b))
    A = np.array([a.get(k, 0) for k in keys], float); B = np.array([b.get(k, 0) for k in keys], float)
    keep = (A + B) >= 10  # pool sparse categories
    if (~keep).any():
        A = np.r_[A[keep], A[~keep].sum()]; B = np.r_[B[keep], B[~keep].sum()]
        if A[-1] + B[-1] == 0:
            A, B = A[:-1], B[:-1]
    tot = A + B
    ea, eb = tot * A.sum() / tot.sum(), tot * B.sum() / tot.sum()
    stat = float(((A - ea) ** 2 / ea).sum() + ((B - eb) ** 2 / eb).sum())
    dof = len(tot) - 1
    p = float(torch.special.gammaincc(torch.tensor(dof / 2, dtype=torch.float64), torch.tensor(stat / 2, dtype=torch.float64)))
    return stat, dof, p


def counts(x):
    v, c = np.unique(x, return_counts=True, axis=0) if np.ndim(x) > 1 else np.unique(x, return_counts=True)
    return {tuple(np.atleast_1d(k).tolist()): int(n) for k, n in zip(v, c)}


def post_velocities_sim(rng, n):
    """simcoupled: velocity right after each draw, by stepping simulate one frame at a time."""
    st = S.sample_state(rng, n)
    U = rng.random((n, 2, S.KMAX, 2))
    post, cnt = [], np.zeros((n, 2), int)
    evt_all = np.full((n, 2, S.KMAX), -1)
    for t in range(15):
        r = S.simulate(st, U, 1, t0=t, cnt0=cnt)
        new = r["cnt"] - cnt
        i, d = np.nonzero(new > 0)
        # velocity after the step's draws = velocity used for the move = state after minus... the state holds (sx, sy, dx, dy)
        post.append(np.stack([r["state"][i, d, 2], r["state"][i, d, 3]], 1))
        evt_all = np.maximum(evt_all, r["evt"])
        st, cnt = r["state"], r["cnt"]
    count = (evt_all >= 0).sum(-1)
    first = np.where((evt_all >= 0).any(-1), np.where(evt_all >= 0, evt_all, 99).min(-1), -1)
    return np.concatenate(post), count, first


def main(n_stat=200_000, n_pairs=10_000):
    out, t0 = {}, time.time()
    bank, lab = S.digits(True)
    # (a0) the instrumented copy reproduces make_batch exactly
    f_ref = make_batch(np.random.default_rng(5), bank, 256, 15)
    f_cpy = make_batch_instrumented(np.random.default_rng(5), bank, 256, 15)[0]
    out["instrumented_copy_bit_identical"] = bool(np.array_equal(f_ref, f_cpy))
    assert out["instrumented_copy_bit_identical"]
    # (a) marginals. Post-bounce velocities differ by wall; compare the pooled (dx, dy) of draws where both models
    # agree on the wall rule: the tests below are on the full joint distribution of (dx, dy) after a draw. Caveat:
    # make_batch records a corner hit (y then x in one step) as two draws, like simcoupled, so the units match.
    _, pv_a, c_a, f_a = make_batch_instrumented(np.random.default_rng(11), bank, n_stat, 15, render=False)
    pv_b, c_b, f_b = post_velocities_sim(np.random.default_rng(12), n_stat)
    # make_batch's per-draw record after a corner hit is overwritten by the x draw for the y record; record the
    # velocity after the whole step instead, on both sides: recompute make_batch's by stepping too.
    tests = {}
    tests["bounce_count"] = chi2_p(counts(c_a.ravel()), counts(c_b.ravel()))
    tests["first_bounce_time"] = chi2_p(counts(f_a.ravel()), counts(f_b.ravel()))
    out["n_videos_each"] = n_stat
    # post-bounce velocity: per-step velocity after draws, both sides measured the same way
    pv_a2 = post_velocity_makebatch_stepwise(np.random.default_rng(13), n_stat)
    tests["post_bounce_dxdy"] = chi2_p(counts(pv_a2), counts(pv_b))
    ps = sorted((v[2], k) for k, v in tests.items())
    holm = {k: min(1.0, p * (len(ps) - j)) for j, (p, k) in enumerate(ps)}
    out["chi2"] = {k: dict(stat=round(v[0], 2), dof=v[1], p=round(v[2], 4), p_holm=round(holm[k], 4)) for k, v in tests.items()}
    out["marginals_pass"] = all(v > 0.01 for v in holm.values())
    # (b) coupling exactness
    src = S.Source(99)
    for kind in ("single", "rand"):
        fa, fb, info = src.pairs(n_pairs, kind)
        r = dict(n=n_pairs, contexts_identical=bool(torch.equal(fa[:, :5], fb[:, :5])),
                 futures_differ=float((fa[:, 5:] != fb[:, 5:]).flatten(1).any(1).float().mean()))
        if kind == "single":
            # every video differs after the draw only: frames up to and including the draw's frame are identical
            same_upto = np.array([bool(torch.equal(fa[i, :info[i, 1] + 1], fb[i, :info[i, 1] + 1])) for i in range(n_pairs)])
            r["identical_up_to_draw_frame"] = float(same_upto.mean())
            r["draw_time_hist"] = {int(k): int(v) for k, v in zip(*np.unique(info[:, 1], return_counts=True))}
        out[f"pairs_{kind}"] = r
    out["coupling_pass"] = (out["pairs_single"]["contexts_identical"] and out["pairs_rand"]["contexts_identical"]
                            and out["pairs_single"]["identical_up_to_draw_frame"] == 1.0)
    # (c) held-out pairs
    ids = S.sample_ids(np.random.default_rng(3), 1_000_000, lab, "train")
    out["heldout_pairs_in_1e6_training_draws"] = int(S.HELD[lab[ids[:, 0]], lab[ids[:, 1]]].sum())
    hid = S.sample_ids(np.random.default_rng(4), 2000, S.digits(False)[1], "heldout")
    tl = S.digits(False)[1]
    out["heldout_mode_all_heldout"] = bool(S.HELD[tl[hid[:, 0]], tl[hid[:, 1]]].all())
    # (d) EvalSet legality of truth and references
    ev = S.EvalSet(777, 64, M=16)
    pos = torch.cat([ev.pos[:, None], ev.refs], 1).numpy()
    _, b_ord = M.illegal_videos(pos, ev.graphs, tol=1e-6, unordered=False)
    out["evalset_truth_and_refs_max_bottleneck_px"] = float(b_ord.max())
    out["evalset_frame4_matches_video"] = bool(torch.equal(ev.pos[:, 0], ev.refs[:, 0, 0]))
    out["pass"] = bool(out["marginals_pass"] and out["coupling_pass"] and out["heldout_pairs_in_1e6_training_draws"] == 0
                       and out["heldout_mode_all_heldout"] and out["evalset_truth_and_refs_max_bottleneck_px"] == 0.0)
    out["sec"] = round(time.time() - t0, 1)
    with open(os.path.join(RNCM, "results", "e0_simcoupled.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    assert out["pass"]


def post_velocity_makebatch_stepwise(rng, n):
    """make_batch's dynamics, recording the velocity after each step's draws (one record per digit-step with a draw)."""
    sx = rng.integers(0, LIM, size=(n, 2)); sy = rng.integers(0, LIM, size=(n, 2))
    dx = rng.integers(-4, 5, size=(n, 2)); dy = rng.integers(-4, 5, size=(n, 2))
    rng.integers(0, 10, size=(n, 2))  # glyph ids (same call order)
    post = []
    for t in range(15):
        drew = np.zeros((n, 2), bool)
        lo, hi = sy < 0, sy >= LIM
        if lo.any():
            sy[lo] = 0; dy[lo] = rng.integers(1, 5, lo.sum()); dx[lo] = rng.integers(-4, 5, lo.sum()); drew |= lo
        if hi.any():
            sy[hi] = LIM - 1; dy[hi] = rng.integers(-4, 0, hi.sum()); dx[hi] = rng.integers(-4, 5, hi.sum()); drew |= hi
        lo, hi = sx < 0, sx >= LIM
        if lo.any():
            sx[lo] = 0; dx[lo] = rng.integers(1, 5, lo.sum()); dy[lo] = rng.integers(-4, 5, lo.sum()); drew |= lo
        if hi.any():
            sx[hi] = LIM - 1; dx[hi] = rng.integers(-4, 0, hi.sum()); dy[hi] = rng.integers(-4, 5, hi.sum()); drew |= hi
        i, d = np.nonzero(drew)
        post.append(np.stack([dx[i, d], dy[i, d]], 1))
        sy += dy; sx += dx
    return np.concatenate(post)


if __name__ == "__main__":
    main(*[int(a) for a in sys.argv[1:]])
