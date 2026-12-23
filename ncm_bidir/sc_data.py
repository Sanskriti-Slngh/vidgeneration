"""Fully determined SM-MNIST pools for the self-correction pilot.
state_simulate reproduces sim.simulate's random draws and states exactly, without rendering (checked against sim.simulate in the CPU
tests), so large draws can be filtered for fully determined futures cheaply; only kept videos are rendered (probe.render, the
simulator's clipping), batch by batch on the device.

Pools (disjoint seeds; the final pool is not touched before the design is frozen):
  train  MNIST TRAINING digits, seed 20_261_224 + chunk, 12000 contexts      (training, tau statistics, P2 overfit subset)
  dev    MNIST test digits,     seed 86_420,             64 contexts         (P1 label validation; preliminary gates only)
  final  MNIST test digits,     seed 13_579,             256 contexts        (final evaluation only)
"""
import numpy as np
import torch
import torchvision

import paths  # noqa: F401
from data import DATA_ROOT, load_digits
from sim import LIM, CTX, FUT, determined
from diversity import _step_walls
from probe import render

POOLS = dict(train=dict(train=True, seed=20_261_224, n=12_000, chunk=200_000),
             dev=dict(train=False, seed=86_420, n=64, chunk=200_000),
             final=dict(train=False, seed=13_579, n=256, chunk=200_000))


def state_simulate(seed, n, train, digits_len=None, labels=None):
    """sim.simulate without frames: same rng sequence (frames are drawn deterministically from the state), returns
    pos (n,15,2,2) (x,y), ids (n,2), before4 (n,2,4)."""
    if digits_len is None:
        digits_len = len(load_digits(train=train))
    rng = np.random.default_rng(seed)
    sx, sy = rng.integers(0, LIM, size=(n, 2)), rng.integers(0, LIM, size=(n, 2))
    dx, dy = rng.integers(-4, 5, size=(n, 2)), rng.integers(-4, 5, size=(n, 2))
    ids = rng.integers(0, digits_len, size=(n, 2))
    st, pos, before = [sx, sy, dx, dy], [], None
    for t in range(CTX + FUT):
        if t == CTX - 1:
            before = [a.copy() for a in st]
        _step_walls(st, rng)
        pos.append(np.stack([st[0], st[1]], -1))
        st[1] += st[3]; st[0] += st[2]
    return dict(pos=np.stack(pos, 1), ids=ids, before4=np.stack(before, -1))


def det_pool(name):
    """Fully determined contexts of a pool: dict(pos (n,15,2,2) int64, ids (n,2), labels (n,2), n_drawn, share)."""
    cfg = POOLS[name]
    digits = load_digits(train=cfg["train"])
    targets = torchvision.datasets.MNIST(DATA_ROOT, train=cfg["train"], download=False).targets.numpy()
    pos, ids, drawn, c = [], [], 0, 0
    while sum(len(p) for p in pos) < cfg["n"]:
        s = state_simulate(cfg["seed"] + c, cfg["chunk"], cfg["train"], len(digits))
        keep = determined(s["before4"]).all((1, 2))
        pos.append(s["pos"][keep]); ids.append(s["ids"][keep])
        drawn += cfg["chunk"]; c += 1
    kept = sum(len(p) for p in pos)
    pos, ids = np.concatenate(pos)[:cfg["n"]], np.concatenate(ids)[:cfg["n"]]
    return dict(pos=pos.astype(np.int64), ids=ids, labels=targets[ids], digits=digits, n_drawn=drawn, share=round(kept / drawn, 5))


def render_batch(pool, idx, dev, shift=None):
    """Videos (b,15,64,64) float on dev for pool indices idx. shift: optional (dx, dy) added to the 10 FUTURE frames' positions
    (clipped to the frame) for the tau statistics."""
    g = torch.from_numpy(pool["digits"][pool["ids"][idx]].astype(np.float32) / 255.0).to(dev)
    p = torch.from_numpy(pool["pos"][idx]).to(dev)
    if shift is not None:
        p = p.clone()
        p[:, CTX:, :, 0] = (p[:, CTX:, :, 0] + shift[0]).clamp(0, LIM - 1)
        p[:, CTX:, :, 1] = (p[:, CTX:, :, 1] + shift[1]).clamp(0, LIM - 1)
    return render(g, p)


def truth(pool, idx):
    """Future positions (b,10,2,2) float and labels (b,2) for scoring."""
    return torch.from_numpy(pool["pos"][idx, CTX:]).float(), torch.from_numpy(pool["labels"][idx]).long()
