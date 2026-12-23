"""SM-MNIST videos together with the simulator state needed to draw the other valid futures (DESIGN_v2 section 4).

make_batch_state: data.make_batch with the same random draws, plus the state just before the last context frame's wall check
                  (before4, as in concept_study/sim.py) and the glyphs.
candidates      : the recorded future + (m - 1) futures re-simulated from before4 (sim.futures; the hidden bounce at the last
                  context frame is redrawn too), rendered with the same glyphs.
"""
import numpy as np
import torch

import paths  # noqa: F401
from data import DIGIT, IMG
from sim import futures, determined  # noqa: F401  (re-exported)
from probe import render

LIM, CTX, FUT = IMG - DIGIT, 5, 10


def make_batch_state(rng, digits, n, seq_len=15):
    """Exactly data.make_batch(rng, digits, n, seq_len) (random bounces) -> (video (n,15,64,64) f32, before4 (n,2,4) int, glyphs (n,2,32,32) f32)."""
    nd = 2
    sx = rng.integers(0, LIM, size=(n, nd))
    sy = rng.integers(0, LIM, size=(n, nd))
    dx = rng.integers(-4, 5, size=(n, nd))
    dy = rng.integers(-4, 5, size=(n, nd))
    ids = rng.integers(0, len(digits), size=(n, nd))
    glyphs = digits[ids].astype(np.float32) / 255.0
    out = np.zeros((n, seq_len, IMG, IMG), np.float32)
    ar = np.arange(DIGIT)
    bi = np.arange(n)[:, None, None]
    before4 = None
    for t in range(seq_len):
        if t == CTX - 1:
            before4 = np.stack([sx.copy(), sy.copy(), dx.copy(), dy.copy()], -1)
        lo, hi = sy < 0, sy >= LIM
        if lo.any():
            sy[lo] = 0
            dy[lo] = rng.integers(1, 5, lo.sum())
            dx[lo] = rng.integers(-4, 5, lo.sum())
        if hi.any():
            sy[hi] = LIM - 1
            dy[hi] = rng.integers(-4, 0, hi.sum())
            dx[hi] = rng.integers(-4, 5, hi.sum())
        lo, hi = sx < 0, sx >= LIM
        if lo.any():
            sx[lo] = 0
            dx[lo] = rng.integers(1, 5, lo.sum())
            dy[lo] = rng.integers(-4, 5, lo.sum())
        if hi.any():
            sx[hi] = LIM - 1
            dx[hi] = rng.integers(-4, 0, hi.sum())
            dy[hi] = rng.integers(-4, 5, hi.sum())
        for d in range(nd):
            rows = (sy[:, d, None] + ar)[:, :, None]
            cols = (sx[:, d, None] + ar)[:, None, :]
            out[bi, t, rows, cols] += glyphs[:, d]
        sy += dy
        sx += dx
    np.clip(out, 0.0, 1.0, out=out)
    return out, before4, glyphs


class SimStream:
    """Training stream with state. fixed > 0: a fixed pool of that many videos (overfit check), sampled with replacement."""

    def __init__(self, digits, batch, seed, fixed=0):
        self.digits, self.batch = digits, batch
        self.rng = np.random.default_rng(seed)
        self.pool = make_batch_state(np.random.default_rng(777), digits, fixed) if fixed else None

    def next(self):
        if self.pool is not None:
            i = self.rng.integers(0, len(self.pool[0]), self.batch)
            v, b, g = (a[i] for a in self.pool)
        else:
            v, b, g = make_batch_state(self.rng, self.digits, self.batch)
        return torch.from_numpy(v), b, torch.from_numpy(g)


@torch.no_grad()
def choose_targets(tok, cands, draft_z, M, chunk=64):
    """Target codes of levels 0..M for each draft: those of the candidate future whose level-0..M reconstruction is nearest
    (mean squared error) to the draft's. cands (n, m, 10, 64, 64), draft_z (n, d, T, H, W). -> (targets list, chosen index (n,), dist (n, m))."""
    n, m = cands.shape[:2]
    flat = cands.reshape(n * m, *cands.shape[2:])
    parts = [tok.encode_codes(flat[i:i + chunk]) for i in range(0, n * m, chunk)]
    codes = [torch.cat(c) for c in zip(*parts)][:M + 1]
    zc = tok.vq.cumulative(codes)[-1].view(n, m, *draft_z.shape[1:])
    dist = (zc - draft_z.float()[:, None]).pow(2).flatten(2).mean(-1)
    j = dist.argmin(1)
    ar = torch.arange(n, device=j.device)
    return [c.view(n, m, -1)[ar, j] for c in codes], j, dist


def candidate_videos(video, before4, glyphs, m, seed, dev):
    """(n, m, 10, 64, 64) future frames: candidate 0 = the recorded future, 1..m-1 re-simulated from before4."""
    n = video.shape[0]
    pos, _ = futures(before4, m - 1, seed)                         # n, m-1, 10, 2 digits, (x, y)
    pos = torch.from_numpy(pos).long().to(dev)
    g = glyphs.to(dev)
    frames = torch.stack([render(g, pos[:, :, t]) for t in range(FUT)], 2)   # n, m-1, 10, 64, 64
    rec = video[:, CTX:].to(dev)[:, None]
    return torch.cat([rec, frames], 1)
