"""Do a model's samples vary as much as the true futures do?

SM-MNIST bounces are random, so each 5-frame context has many true futures. The simulator is restarted from the state
after the context to draw k of them; every model draws k samples for the same contexts. Two numbers per method:
  spread      : mean distance (pixels) between the centres of mass of two samples, averaged over the 10 predicted frames
                (and at the last frame). It measures different motion, not different texture.
  correlation : across videos, between the model's spread and the true spread: does it vary where the future is uncertain?

usage: python src/diversity.py --jobs '[{"run":"runs/gen_ncm_10k","name":"NCM","sampler":{"temperature":1.0}}]'
Appends to results/diversity.jsonl.
"""
import argparse, copy, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import IMG, DIGIT, load_digits, eval_set

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = {"val": 1234, "test": 4321}


def _step_walls(st, rng):
    """The wall rules of data.make_batch (random bounces), same order of random draws."""
    sx, sy, dx, dy = st
    lim = IMG - DIGIT
    lo, hi = sy < 0, sy >= lim
    if lo.any():
        sy[lo] = 0; dy[lo] = rng.integers(1, 5, lo.sum()); dx[lo] = rng.integers(-4, 5, lo.sum())
    if hi.any():
        sy[hi] = lim - 1; dy[hi] = rng.integers(-4, 0, hi.sum()); dx[hi] = rng.integers(-4, 5, hi.sum())
    lo, hi = sx < 0, sx >= lim
    if lo.any():
        sx[lo] = 0; dx[lo] = rng.integers(1, 5, lo.sum()); dy[lo] = rng.integers(-4, 5, lo.sum())
    if hi.any():
        sx[hi] = lim - 1; dx[hi] = rng.integers(-4, 0, hi.sum()); dy[hi] = rng.integers(-4, 5, hi.sum())


def _draw(st, glyphs):
    sx, sy = st[0], st[1]
    n, nd = sx.shape
    out = np.zeros((n, IMG, IMG), np.float32)
    ar, bi = np.arange(DIGIT), np.arange(n)[:, None, None]
    for d in range(nd):
        out[bi, (sy[:, d, None] + ar)[:, :, None], (sx[:, d, None] + ar)[:, None, :]] += glyphs[:, d]
    return np.clip(out, 0.0, 1.0)


def true_futures(split, n_total, n, k, n_ctx=5, n_pred=10):
    """(n, k, n_pred, 64, 64): k futures of the first n videos of eval_set(split, n_total). Future 0 is the video itself."""
    rng, digits = np.random.default_rng(SEEDS[split]), load_digits(train=False)
    lim, shape = IMG - DIGIT, (n_total, 2)
    sx, sy = rng.integers(0, lim, size=shape), rng.integers(0, lim, size=shape)
    dx, dy = rng.integers(-4, 5, size=shape), rng.integers(-4, 5, size=shape)
    glyphs = digits[rng.integers(0, len(digits), size=shape)].astype(np.float32) / 255.0
    st = [sx, sy, dx, dy]
    for _ in range(n_ctx):
        _step_walls(st, rng)
        st[1] += st[3]; st[0] += st[2]
    futures = []
    for j in range(k):
        s, r = [a.copy() for a in st], copy.deepcopy(rng) if j == 0 else np.random.default_rng(10_000 + j)
        frames = []
        for _ in range(n_pred):
            _step_walls(s, r)
            frames.append(_draw([s[0][:n], s[1][:n]], glyphs[:n]))
            s[1] += s[3]; s[0] += s[2]
        futures.append(np.stack(frames, 1))
    return torch.from_numpy(np.stack(futures, 1))


def spread(v):
    """v (n, k, T, 64, 64) -> (n, T) mean pairwise distance between the k centres of mass."""
    n, k, T = v.shape[:3]
    m = v.clamp(0, 1).double()
    ax = torch.arange(64, dtype=torch.double)
    tot = m.sum((-1, -2)).clamp_min(1e-6)
    c = torch.stack([(m.sum(-2) * ax).sum(-1) / tot, (m.sum(-1) * ax).sum(-1) / tot], -1)  # n, k, T, 2
    i, j = torch.triu_indices(k, k, 1)
    return (c[:, i] - c[:, j]).norm(dim=-1).mean(1)


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = (a.norm() * b.norm()).item()
    return None if d < 1e-9 else round((a @ b).item() / d, 3)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()
    from evaluate import Predictor
    x = eval_set(a.split, 2048, 15)
    fut = true_futures(a.split, 2048, a.n, a.k)
    assert torch.equal(fut[:, 0], x[:a.n, 5:])  # the simulator restart reproduces the real evaluation videos
    real = spread(fut)
    other = spread(true_futures(a.split, 2048, a.n, 2 * a.k)[:, a.k:])  # a second set of true futures: the ceiling for the correlation
    x = x[:a.n]
    out = open(os.path.join(ROOT, "results", "diversity.jsonl"), "a")

    def report(name, sampler, s, **kw):
        r = dict(name=name, sampler=sampler, split=a.split, n=a.n, k=a.k, spread=round(s.mean().item(), 2), spread_last=round(s[:, -1].mean().item(), 2),
                 corr_with_true=corr(s.mean(1), real.mean(1)), **kw)
        print(json.dumps(r), flush=True)
        out.write(json.dumps(r) + "\n"); out.flush()

    report("true futures", None, real)
    report("true futures, second set", None, other)
    for job in json.loads(a.jobs):
        torch.manual_seed(0)
        p = Predictor(job)
        v = torch.stack([torch.cat([p.predict(x[i:i + 32]).cpu() for i in range(0, a.n, 32)]) for _ in range(a.k)], 1)
        report(job["name"], job["sampler"], spread(v), run=job["run"])


if __name__ == "__main__":
    main()
