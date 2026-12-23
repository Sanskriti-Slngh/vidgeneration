"""SM-MNIST with its hidden state, and the true possible futures given only what the context frames show."""
import os, sys
import numpy as np
import torch
import torchvision

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
from data import DATA_ROOT, DIGIT, IMG, load_digits, make_batch
from diversity import _draw, _step_walls

LIM, CTX, FUT = IMG - DIGIT, 5, 10
LN36 = float(np.log(36))


def _hits(st):
    return (st[0] < 0) | (st[0] >= LIM) | (st[1] < 0) | (st[1] >= LIM)


def simulate(seed, n, train):
    """dict(video (n,15,64,64), pos (n,15,2,2) as (x,y), hit (n,15,2) wall hit at that frame, labels, glyphs, before4: state just before the
    last context frame's wall check). Same random draws as data.make_batch."""
    digits = load_digits(train=train)
    y = torchvision.datasets.MNIST(DATA_ROOT, train=train, download=False).targets.numpy()
    rng = np.random.default_rng(seed)
    sx, sy = rng.integers(0, LIM, size=(n, 2)), rng.integers(0, LIM, size=(n, 2))
    dx, dy = rng.integers(-4, 5, size=(n, 2)), rng.integers(-4, 5, size=(n, 2))
    ids = rng.integers(0, len(digits), size=(n, 2))
    g, st, pos, hit, fr, before = digits[ids].astype(np.float32) / 255.0, [sx, sy, dx, dy], [], [], [], None
    for t in range(CTX + FUT):
        if t == CTX - 1:
            before = [a.copy() for a in st]
        hit.append(_hits(st)); _step_walls(st, rng)
        pos.append(np.stack([st[0], st[1]], -1)); fr.append(_draw(st, g))
        st[1] += st[3]; st[0] += st[2]
    return dict(video=np.stack(fr, 1), pos=np.stack(pos, 1), hit=np.stack(hit, 1), labels=y[ids], glyphs=g, before4=np.stack(before, -1))


def futures(before4, m, seed):
    """m futures consistent with the visible context: the hidden draw of a bounce at the last context frame is redrawn too.
    -> pos (n, m, 10, 2, 2), hit (n, m, 11, 2) for the last context frame and the 10 future ones."""
    rng, n = np.random.default_rng(seed), len(before4)
    st = [np.repeat(before4[..., i], m, 0).copy() for i in range(4)]
    pos, hit = [], []
    for t in range(1 + FUT):
        hit.append(_hits(st)); _step_walls(st, rng)
        if t:
            pos.append(np.stack([st[0], st[1]], -1))
        st[1] += st[3]; st[0] += st[2]
    return np.stack(pos, 1).reshape(n, m, FUT, 2, 2), np.stack(hit, 1).reshape(n, m, FUT + 1, 2)


def determined(before4):
    """(n, 10, 2): is this digit's position in this future frame fixed by the context? (no random draw before it is placed)"""
    _, hit = futures(before4, 1, 0)  # the first hit of each digit happens at the same frame in every future
    drawn_before = np.cumsum(hit[:, 0, :-1], 1) > 0  # a draw at step t affects frames after t
    return ~drawn_before


def entropy_nats(before4, m=200, seed=1):
    """Entropy (upper bound) of the visible future: ln 36 per random draw that can still affect a visible frame."""
    _, hit = futures(before4, m, seed)
    return hit[:, :, :-1].sum((2, 3)).mean(1) * LN36


def blobs(pos, keep=None, sigma=3.0):
    """Unlabelled position maps (..., 10, 64, 64): a soft dot at each digit's centre. keep (..., 10, 2): which dots are drawn."""
    ax = np.arange(IMG, dtype=np.float32)
    gx = np.exp(-(ax - (pos[..., 0, None] + 15.5)) ** 2 / (2 * sigma ** 2)); gy = np.exp(-(ax - (pos[..., 1, None] + 15.5)) ** 2 / (2 * sigma ** 2))
    b = gy[..., :, None] * gx[..., None, :]
    if keep is not None:
        b = b * keep[..., None, None]
    return b.sum(-3).astype(np.float32)


if __name__ == "__main__":  # checks
    a = simulate(5, 400, True)
    assert np.array_equal(a["video"], make_batch(np.random.default_rng(5), load_digits(True), 400, 15))
    f, _ = futures(a["before4"], 40, 3)
    det, true = determined(a["before4"]), a["pos"][:, CTX:]
    same = (f == f[:, :1]).all(-1).all(1)
    assert same[det].all() and (f[:, 0][det] == true[det]).all()
    print("free frames that really vary:", round((~same[~det]).mean(), 3), "| share of digit-frames fixed by the context:", round(det.mean(), 3),
          "| videos with a fully fixed future:", round(det.all((1, 2)).mean(), 3), "| mean entropy, nats:", round(entropy_nats(a["before4"]).mean(), 2))
