"""Separate what a generated video gets wrong: the trajectory or the shape. SM-MNIST only, since it needs the simulator's
hidden state (glyphs, positions, velocities) at the end of the context.

Positions: a network trained to find two digits of ANY shape (including blends of digits, see train_probe.py) gives two centres per
frame; track() links them over time, starting from the known position in the first predicted frame. Matching the true glyphs instead
would report a wrong position whenever the shape has changed, so it is used for shape only.
  det_err   : position error (pixels) on frames whose position is fully determined by the context (up to and including each
              digit's first wall hit). There is one right answer, so this is error, never legitimate uncertainty.
  det_spread: distance between samples on those frames. Should be 0; anything else is noise.
  free_spread / true_free_spread: the same on later frames, where futures really differ, and what the simulator gives.
  illegal   : distance (pixels per frame) from the later frames to the closest trajectory the simulator could produce
              from this context (exact dynamic programme over all bounces). 0 = a possible future.
  energy    : energy distance between the model's and the simulator's distribution of positions, per digit and frame,
              averaged: 2E|X-Y| - E|X-X'| - E|Y-Y'|. 0 = same distribution. Penalises both wrong and missing variety.
Shape: digits never change identity in the simulator, so any change is the model's mistake.
  identity  : share of the two digits' classes a frame classifier (train_probe.py) still finds, per frame.
  fit       : 1 - |frame - best fit of the true glyphs|^2 / |frame|^2. The exact handwritten shape, not only its class.
"""
import copy, functools, os, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DEV
from data import IMG, DIGIT, DATA_ROOT, load_digits
from diversity import SEEDS, _step_walls, _draw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIM = IMG - DIGIT
PAIRS = [(a, b) for a in range(10) for b in range(a, 10)]


# ---- the simulator's hidden state ------------------------------------------------------------------------------------
class Truth:
    """Hidden state of the first n videos of eval_set(split, 2048) and m true futures of each (future 0 = the video itself)."""

    def __init__(self, split, n, m=50, n_ctx=5, n_pred=10, n_total=2048):
        rng, digits = np.random.default_rng(SEEDS[split]), load_digits(train=False)
        targets = torchvision.datasets.MNIST(DATA_ROOT, train=False, download=False).targets.numpy()
        shape = (n_total, 2)
        sx, sy = rng.integers(0, LIM, size=shape), rng.integers(0, LIM, size=shape)
        dx, dy = rng.integers(-4, 5, size=shape), rng.integers(-4, 5, size=shape)
        ids = rng.integers(0, len(digits), size=shape)
        glyphs = digits[ids].astype(np.float32) / 255.0
        st = [sx, sy, dx, dy]
        for _ in range(n_ctx):
            _step_walls(st, rng)
            st[1] += st[3]; st[0] += st[2]
        self.n, self.T = n, n_pred
        self.state = np.stack(st, -1)[:n]  # n, 2 digits, (x, y, dx, dy) before the first predicted frame's wall check
        self.glyphs, self.labels = torch.from_numpy(glyphs[:n]), torch.from_numpy(targets[ids][:n])
        pos, self.video = [], None
        for j in range(m):
            s, r = [a.copy() for a in st], copy.deepcopy(rng) if j == 0 else np.random.default_rng(10_000 + j)
            ps, fr = [], []
            for _ in range(n_pred):
                _step_walls(s, r)
                ps.append(np.stack([s[0][:n], s[1][:n]], -1))
                if j == 0:
                    fr.append(_draw([s[0][:n], s[1][:n]], glyphs[:n]))
                s[1] += s[3]; s[0] += s[2]
            pos.append(np.stack(ps, 1))
            if j == 0:
                self.video = torch.from_numpy(np.stack(fr, 1))
        self.pos = torch.from_numpy(np.stack(pos, 1)).float()  # n, m, T, 2 digits, (x, y)
        self.graphs = [[_graph(tuple(int(v) for v in self.state[i, d]), n_pred) for d in range(2)] for i in range(n)]
        # frame t of digit d is determined if no random draw has happened before it was placed
        self.det = torch.tensor([[[t <= g["first_bounce"] for g in self.graphs[i]] for t in range(n_pred)] for i in range(n)])  # n, T, 2


@functools.lru_cache(maxsize=None)
def _wall(x, y, dx, dy):
    """One wall check for a single digit: (position drawn, possible next velocities). Mirrors data.make_batch."""
    opts, anyv = None, range(-4, 5)
    if y < 0:
        y, opts = 0, [(a, b) for b in range(1, 5) for a in anyv]
    if y >= LIM:
        y, opts = LIM - 1, [(a, b) for b in range(-4, 0) for a in anyv]
    if x < 0:
        x, opts = 0, [(a, b) for a in range(1, 5) for b in anyv]
    if x >= LIM:
        x, opts = LIM - 1, [(a, b) for a in range(-4, 0) for b in anyv]
    return x, y, opts


def _graph(state, T):
    """Every trajectory the simulator can produce from this state, as a layered graph: drawn positions per layer, and the
    edges from the previous layer sorted by destination (for a vectorised shortest path)."""
    layer, first, out = {state: 0}, T, []
    edges = None
    for t in range(T):
        pos, nxt, e = np.zeros((len(layer), 2), np.float32), {}, []
        for s, i in layer.items():
            x, y, opts = _wall(*s)
            pos[i] = x, y
            if opts is not None and t < first:
                first = t
            for dx, dy in (opts or [(s[2], s[3])]):
                j = nxt.setdefault((x + dx, y + dy, dx, dy), len(nxt))
                e.append((j, i))
        out.append((pos, edges))
        e = np.array(sorted(e))
        starts = np.flatnonzero(np.r_[True, e[1:, 0] != e[:-1, 0]])
        edges = (e[:, 1], starts)
        layer = nxt
    return dict(layers=out, first_bounce=first)


def legal_distance(p, graph, free):
    """p (S, T, 2) positions of one digit in S samples -> (S,) smallest mean distance over the `free` frames to a possible trajectory."""
    if not free.any():
        return np.full(len(p), np.nan)
    cost = None
    for t, (pos, edges) in enumerate(graph["layers"]):
        d = np.linalg.norm(p[:, t, None] - pos[None], axis=-1) * free[t]  # S, states
        cost = d if cost is None else d + np.minimum.reduceat(cost[:, edges[0]], edges[1], axis=1)
    return cost.min(1) / free.sum()


# ---- fitting the true glyphs to a frame ------------------------------------------------------------------------------
def render(glyphs, pos):
    """glyphs (N, 2, 32, 32), pos (N, C, 2, 2) integer (x, y) -> (N, C, 64, 64) frames with the simulator's clipping."""
    N, C = pos.shape[:2]
    out = torch.zeros(N, C, IMG * IMG, device=glyphs.device)
    ar = torch.arange(DIGIT, device=glyphs.device)
    for d in range(2):
        yy = pos[:, :, d, 1, None] + ar
        xx = pos[:, :, d, 0, None] + ar
        idx = (yy[..., :, None] * IMG + xx[..., None, :]).reshape(N, C, -1)
        out.scatter_add_(2, idx, glyphs[:, d].reshape(N, 1, -1).expand(-1, C, -1))
    return out.view(N, C, IMG, IMG).clamp(0, 1)


@torch.no_grad()
def fit_positions(frames, glyphs, top=24, bs=64 if DEV.type == "cuda" else 8):
    """frames (N, 64, 64), glyphs (N, 2, 32, 32) -> integer positions (N, 2, 2) as (x, y), and the fit score (N,).
    All 1024 x 1024 position pairs are scored with the exact squared error except for clipping where digits overlap; the
    best `top` pairs are rescored with clipping."""
    P, outs, fits = LIM, [], []
    dev = DEV
    g_idx = torch.arange(P, device=dev)
    yx = torch.stack(torch.meshgrid(g_idx, g_idx, indexing="ij"), -1).view(-1, 2)  # (y, x) of the 1024 positions
    rel = (yx[None] - yx[:, None]) + (DIGIT - 1)  # p2 - p1, shifted
    rel = (rel[..., 0] * (2 * DIGIT - 1) + rel[..., 1]).view(-1)
    for i in range(0, len(frames), bs):
        f, g = frames[i:i + bs].to(dev).float(), glyphs[i:i + bs].to(dev).float()
        n = len(f)
        c = F.conv2d(f[None], g.reshape(2 * n, 1, DIGIT, DIGIT), groups=n)[0].view(n, 2, P + 1, P + 1)[:, :, :P, :P].reshape(n, 2, -1)
        ab = F.conv2d(F.pad(g[:, 0], (DIGIT - 1,) * 4)[None], g[:, 1:2], groups=n)[0].reshape(n, -1)
        cost = ab[:, rel].view(n, P * P, P * P) - c[:, 0, :, None] - c[:, 1, None, :]
        best = cost.view(n, -1).topk(top, largest=False).indices
        p1, p2 = yx[best // (P * P)], yx[best % (P * P)]
        cand = torch.stack([p1, p2], 2).flip(-1)  # n, top, digit, (x, y)
        err = (render(g, cand) - f[:, None]).pow(2).sum((-1, -2))
        e, j = err.min(1)
        outs.append(cand[torch.arange(n, device=dev), j].cpu())
        fits.append((1 - e / f.pow(2).sum((-1, -2)).clamp_min(1e-3)).cpu())
    return torch.cat(outs), torch.cat(fits)


# ---- which digits are in a frame? ------------------------------------------------------------------------------------
class DigitPair(nn.Module):
    """64x64 frame -> which unordered pair of digit classes (55 options)."""

    def __init__(self, w=32):
        super().__init__()
        def b(i, o, s):
            return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
        self.net = nn.Sequential(b(1, w, 1), b(w, 2 * w, 2), b(2 * w, 4 * w, 2), b(4 * w, 4 * w, 2), nn.AdaptiveMaxPool2d(2), nn.Flatten(),
                                 nn.Dropout(0.3), nn.Linear(16 * w, 256), nn.ReLU(), nn.Linear(256, len(PAIRS)))

    def forward(self, f):
        return self.net(f[:, None] * 2 - 1)


class Locator(nn.Module):
    """64x64 frame -> positions (x, y) of two digits, in no particular order, whatever they look like."""

    def __init__(self, w=32):
        super().__init__()
        def b(i, o, s):
            return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
        self.net = nn.Sequential(b(1, w, 1), b(w, 2 * w, 2), b(2 * w, 4 * w, 2), b(4 * w, 4 * w, 2), nn.Conv2d(4 * w, 64, 1), nn.ReLU(), nn.Flatten(),
                                 nn.Linear(64 * 64, 512), nn.ReLU(), nn.Linear(512, 4))

    def forward(self, f):
        return self.net(f[:, None] * 2 - 1).view(-1, 2, 2) * 16 + 15.5

    @staticmethod
    def errors(pred, true):
        """Mean distance per digit under the better of the two assignments, (N,)."""
        d = (pred[:, :, None] - true[:, None]).pow(2).sum(-1).add(1e-6).sqrt()
        return torch.minimum(d[:, 0, 0] + d[:, 1, 1], d[:, 0, 1] + d[:, 1, 0]) / 2


@torch.no_grad()
def locate(loc, frames, bs=1024):
    return torch.cat([loc(frames[i:i + bs].to(DEV).float()).float().cpu() for i in range(0, len(frames), bs)])


def track(pos, start):
    """pos (S, T, 2, 2): two unordered positions per frame; start (S, 2, 2): true positions of digit 0 and 1 in frame 0, which are
    always determined. Picks the order in every frame that minimises the total distance moved (two-state shortest path)."""
    S, T = pos.shape[:2]
    both = torch.stack([pos, pos.flip(2)], 2)  # S, T, order, digit, (x, y)
    cost, back = (both[:, 0] - start[:, None]).norm(dim=-1).sum(-1), []
    for t in range(1, T):
        step = (both[:, t, :, None] - both[:, t - 1, None]).norm(dim=-1).sum(-1) + cost[:, None]  # S, order now, order before
        cost, b = step.min(-1)
        back.append(b)
    o = cost.argmin(-1)
    order = [o]
    for b in reversed(back):
        o = b.gather(1, o[:, None])[:, 0]
        order.append(o)
    order = torch.stack(order[::-1], 1)
    return both[torch.arange(S)[:, None], torch.arange(T)[None], order]


def pair_index(labels):
    lo, hi = labels.min(-1).values, labels.max(-1).values
    table = torch.full((10, 10), -1)
    for i, (a, b) in enumerate(PAIRS):
        table[a, b] = i
    return table[lo, hi]


def load_probe():
    """(digit-pair classifier, locator)"""
    ck = torch.load(os.path.join(ROOT, "assets", "probe_nets.pt"), map_location="cpu", weights_only=True)
    net, loc = DigitPair(), Locator()
    net.load_state_dict(ck["classifier"]); loc.load_state_dict(ck["locator"])
    return net.to(DEV).eval(), loc.to(DEV).eval()


@torch.no_grad()
def identity(net, frames, labels, bs=1024):
    """frames (N, 64, 64), labels (N, 2) -> (N,) share of the two classes found (0, 0.5 or 1)."""
    pairs, out = torch.tensor(PAIRS), []
    for i in range(0, len(frames), bs):
        out.append(net(frames[i:i + bs].to(DEV).float()).argmax(-1).cpu())
    p = pairs[torch.cat(out)]
    same = ((p == labels).sum(-1)).maximum((p == labels.flip(-1)).sum(-1))
    return same.float() / 2


# ---- everything together ---------------------------------------------------------------------------------------------
def _pair_dist(a, b=None):
    """(n, k, ...) samples: mean distance over distinct pairs of a, or over all pairs of a and b. Last axis = (x, y)."""
    if b is None:
        i, j = torch.triu_indices(a.shape[1], a.shape[1], 1)
        return (a[:, i] - a[:, j]).norm(dim=-1).mean(1)
    return torch.stack([(a[:, i:i + 1] - b).norm(dim=-1).mean(1) for i in range(a.shape[1])]).mean(0)


def score(videos, truth, nets=None, with_fit=True):
    """videos (n, k, T, 64, 64): k samples for the first n contexts. Returns a dict of numbers (see the module docstring).
    Without nets (tests only) positions come from matching the true glyphs, which is exact when the shapes are right."""
    n, k, T = videos.shape[:3]
    flat = videos.reshape(-1, IMG, IMG)
    g = truth.glyphs[:n, None, None].expand(-1, k, T, -1, -1, -1).reshape(-1, 2, DIGIT, DIGIT)
    if with_fit:  # slow: skipped when scanning many settings (then nets are needed for the positions)
        pos, fit = fit_positions(flat, g)
        pos, fit = pos.view(n, k, T, 2, 2).float(), fit.view(n, k, T)
    true, det = truth.pos[:n], truth.det[:n]  # (n, m, T, 2, 2), (n, T, 2)
    if nets is not None:
        net, loc = nets
        pos = track(locate(loc, flat).view(n * k, T, 2, 2), true[:, 0, 0, None].expand(-1, k, -1, -1).reshape(-1, 2, 2)).view(n, k, T, 2, 2)
    free = ~det
    err = (pos - true[:, :1]).norm(dim=-1).mean(1)  # against future 0; only used where all futures agree
    mine, real, cross = _pair_dist(pos) if k > 1 else torch.zeros(n, T, 2), _pair_dist(true), _pair_dist(pos, true)
    energy = 2 * cross - mine - real
    ill = np.concatenate([legal_distance(pos[i, :, :, d].numpy(), truth.graphs[i][d], free[i, :, d].numpy()) for i in range(n) for d in range(2)])
    r = dict(n=n, k=k, det_err=err[det].mean().item(), det_spread=mine[det].mean().item(), free_spread=mine[free].mean().item(),
             true_free_spread=real[free].mean().item(), illegal=float(np.nanmean(ill)), energy=energy.mean().item(),
             energy_det=energy[det].mean().item(), energy_free=energy[free].mean().item())
    if with_fit:
        r["fit"] = fit.mean().item()
    if nets is not None:
        ident = identity(net, flat, truth.labels[:n, None, None].expand(-1, k, T, -1).reshape(-1, 2)).view(n, k, T)
        r["identity"] = ident.mean().item()
        r["identity_per_frame"] = [round(v, 3) for v in ident.mean((0, 1)).tolist()]
    return {a: round(b, 4) if isinstance(b, float) else b for a, b in r.items()}
