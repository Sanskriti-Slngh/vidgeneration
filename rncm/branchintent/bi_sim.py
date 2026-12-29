"""Branching-intent environment (CPU, numpy only). DESIGN.md describes it; nothing here downloads or uses a GPU.

An agent (bright disk) moves through an 8 x 8-cell maze (8-px cells, 64 x 64 frames) containing obstacles and 3
distinguishable static landmarks. Frames 0..4 are context, frames 5..14 the future (the SM-MNIST layout, so the existing
tokenizer / generator code applies unchanged once retrained).

Dynamics:
  context  the agent walks towards a random non-landmark waypoint cell (no information about the coming intent);
  branch   at frame 4 it draws a landmark goal g with P(g) proportional to exp(-d_geo(cell, g) / TAU) (visible quantities only);
  future   it walks along a shortest path to g: at every cell centre the next cell is drawn uniformly among the
           neighbours that reduce the geodesic distance (many equivalent paths); per-frame speed noise; a non-accumulating
           jitter of the rendered position; a switch hazard H_SWITCH per future frame redraws the goal (excluding the
           current one); on reaching g the agent stays.
So p(future | context) is an explicit mixture over discrete intents, each with many pixel-different realizations, and
reference futures are drawn exactly from the true frame-4 physical state (position, segment target, speed) with fresh
intent, path and noise randomness: the same convention as the SM-MNIST references.
"""
import numpy as np

G, CELL, HW = 8, 8, 64
T_CTX, T = 5, 15
N_LM = 3
TAU = 3.0
H_SWITCH = 0.06
SPEED = (2.5, 4.0)
SPEED_NOISE = 0.10
JITTER = 0.6
R_AGENT = 2.5
I_OBS, I_LM, I_AGENT = 0.3, 0.6, 1.0
NB4 = ((1, 0), (-1, 0), (0, 1), (0, -1))


# ------------------------------------------------------------------ layout
def bfs(free, src):
    """geodesic (4-connected) cell distance from src over free cells; -1 unreachable."""
    d = -np.ones((G, G), int)
    d[src] = 0
    q = [src]
    for c in q:
        for dy, dx in NB4:
            n = (c[0] + dy, c[1] + dx)
            if 0 <= n[0] < G and 0 <= n[1] < G and free[n] and d[n] < 0:
                d[n] = d[c] + 1
                q.append(n)
    return d


def make_layout(rng):
    """free (G, G) bool, landmarks [(r, c)] * 3, distance fields (3, G, G)."""
    while True:
        free = np.ones((G, G), bool)
        for _ in range(rng.integers(3, 6)):                     # wall segments of length 2..4
            r, c = rng.integers(0, G, 2)
            L = rng.integers(2, 5)
            if rng.random() < 0.5:
                free[r, c:c + L] = False
            else:
                free[r:r + L, c] = False
        cells = np.argwhere(free)
        if len(cells) < 30:
            continue
        d0 = bfs(free, tuple(cells[0]))
        if (d0[free] < 0).any():                                 # free space must be connected
            continue
        lm_idx = rng.permutation(len(cells))[:N_LM]
        lms = [tuple(cells[i]) for i in lm_idx]
        D = np.stack([bfs(free, l) for l in lms])
        if min(D[i][lms[j]] for i in range(N_LM) for j in range(N_LM) if i != j) < 3:
            continue
        return free, lms, D


# ------------------------------------------------------------------ agent
def centre(cell):
    return np.array([cell[0] * CELL + CELL / 2 - 0.5, cell[1] * CELL + CELL / 2 - 0.5])


class Agent:
    """state: path point p (continuous), current cell, segment target cell, speed s, goal field."""

    def __init__(self, cell, s):
        self.cell, self.tgt, self.p, self.s = cell, cell, centre(cell), s

    def copy(self):
        a = Agent(self.cell, self.s); a.tgt, a.p = self.tgt, self.p.copy()
        return a

    def step(self, rng, dfield, free):
        rem = self.s * max(0.2, 1 + SPEED_NOISE * rng.standard_normal())
        while rem > 1e-9:
            if np.allclose(self.p, centre(self.tgt)):
                self.cell = self.tgt
                dc = dfield[self.cell]
                if dc <= 0:
                    break
                nxt = [(self.cell[0] + dy, self.cell[1] + dx) for dy, dx in NB4]
                nxt = [n for n in nxt if 0 <= n[0] < G and 0 <= n[1] < G and free[n] and dfield[n] == dc - 1]
                self.tgt = nxt[rng.integers(len(nxt))]
            v = centre(self.tgt) - self.p
            dist = np.linalg.norm(v)
            mv = min(rem, dist)
            self.p = self.p + v / max(dist, 1e-12) * mv
            if mv >= dist - 1e-9:
                self.p = centre(self.tgt)
            rem -= mv

    def observe(self, rng):
        return self.p + np.clip(JITTER / 2 * rng.standard_normal(2), -JITTER, JITTER)


def goal_probs(D, cell, exclude=None):
    d = np.array([D[g][cell] for g in range(N_LM)], float)
    lg = -d / TAU
    if exclude is not None:
        lg[exclude] = -np.inf
    w = np.exp(lg - lg.max())
    return w / w.sum()


def future(rng, ag, D, free, n=T - T_CTX, rule="tau", hazard=H_SWITCH):
    """from frame-4 state: draw intent, walk; returns positions (n, 2), goals per frame (n,), initial goal.
    rule 'tau' is the environment; 'uniform' and 'mode' (with hazard 0) exist only for the evaluator's validation."""
    ag = ag.copy()
    pr = goal_probs(D, ag.tgt)
    if rule == "uniform":
        pr = np.full(N_LM, 1 / N_LM)
    g = int(pr.argmax()) if rule == "mode" else rng.choice(N_LM, p=pr)
    g0 = g
    pos, gs = np.zeros((n, 2)), np.zeros(n, int)
    for t in range(n):
        if t > 0 and rng.random() < hazard:
            g = rng.choice(N_LM, p=goal_probs(D, ag.tgt, exclude=g))
        ag.step(rng, D[g], free)
        pos[t], gs[t] = ag.observe(rng), g
    return pos, gs, g0


def episode(rng):
    """-> dict(free, lms, D, pos (15, 2), goals (10,), g0, state4 (Agent at frame 4))."""
    free, lms, D = make_layout(rng)
    cells = [tuple(c) for c in np.argwhere(free) if tuple(c) not in lms]
    while True:
        start = cells[rng.integers(len(cells))]
        wp = cells[rng.integers(len(cells))]
        dw = bfs(free, wp)
        if dw[start] >= 4:
            break
    ag = Agent(start, rng.uniform(*SPEED))
    pos = np.zeros((T, 2))
    pos[0] = ag.observe(rng)
    for t in range(1, T_CTX):
        ag.step(rng, dw, free)
        pos[t] = ag.observe(rng)
    st4 = ag.copy()
    fp, gs, g0 = future(rng, ag, D, free)
    pos[T_CTX:] = fp
    return dict(free=free, lms=lms, D=D, pos=pos, goals=gs, g0=g0, state4=st4)


def refs(rng, ep, m):
    """m exact reference futures (m, 10, 2) and their initial intents from the true frame-4 state."""
    P, g = np.zeros((m, T - T_CTX, 2)), np.zeros(m, int)
    for i in range(m):
        P[i], _, g[i] = future(rng, ep["state4"], ep["D"], ep["free"])
    return P, g


# ------------------------------------------------------------------ rendering
_yy, _xx = np.mgrid[0:HW, 0:HW].astype(np.float64)


def background(free, lms):
    img = np.zeros((HW, HW))
    for r, c in np.argwhere(~free):
        img[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] = I_OBS
    for k, (r, c) in enumerate(lms):
        y0, x0 = r * CELL, c * CELL
        if k == 0:                                               # filled square
            img[y0 + 2:y0 + 6, x0 + 2:x0 + 6] = I_LM
        elif k == 1:                                             # plus
            img[y0 + 1:y0 + 7, x0 + 3:x0 + 5] = I_LM; img[y0 + 3:y0 + 5, x0 + 1:x0 + 7] = I_LM
        else:                                                    # ring
            img[y0 + 1:y0 + 7, x0 + 1:x0 + 7] = I_LM; img[y0 + 3:y0 + 5, x0 + 3:x0 + 5] = 0
    return img


def render(free, lms, pos):
    """pos (n, 2) -> frames (n, 64, 64) float in [0, 1]; anti-aliased disk (4x supersampled coverage)."""
    bg = background(free, lms)
    out = np.repeat(bg[None], len(pos), 0)
    o = (np.arange(4) + 0.5) / 4 - 0.5
    for t, (py, px) in enumerate(pos):
        y0, y1 = int(max(0, np.floor(py - 4))), int(min(HW, np.ceil(py + 5)))
        x0, x1 = int(max(0, np.floor(px - 4))), int(min(HW, np.ceil(px + 5)))
        yy = _yy[y0:y1, x0:x1][..., None, None] + o[:, None]
        xx = _xx[y0:y1, x0:x1][..., None, None] + o[None, :]
        cov = (((yy - py) ** 2 + (xx - px) ** 2) <= R_AGENT ** 2).mean((-1, -2))
        out[t, y0:y1, x0:x1] = np.maximum(out[t, y0:y1, x0:x1], cov * I_AGENT)
    return out


def make_set(seed, n, m_refs=0):
    """n episodes: frames (n, 15, 64, 64) uint8, pos (n, 15, 2), goals, g0, layouts; optional refs (n, m, 10, 2)."""
    rng = np.random.default_rng(seed)
    F = np.zeros((n, T, HW, HW), np.uint8)
    out = dict(pos=np.zeros((n, T, 2)), goals=np.zeros((n, T - T_CTX), int), g0=np.zeros(n, int),
               free=np.zeros((n, G, G), bool), lms=np.zeros((n, N_LM, 2), int), D=np.zeros((n, N_LM, G, G), int))
    eps = []
    for i in range(n):
        e = episode(rng)
        F[i] = np.round(render(e["free"], e["lms"], e["pos"]) * 255).astype(np.uint8)
        out["pos"][i], out["goals"][i], out["g0"][i] = e["pos"], e["goals"], e["g0"]
        out["free"][i], out["lms"][i], out["D"][i] = e["free"], e["lms"], e["D"]
        eps.append(e)
    out["frames"] = F
    if m_refs:
        rr = np.random.default_rng(seed + 1)
        R = [refs(rr, e, m_refs) for e in eps]
        out["refs"] = np.stack([r[0] for r in R]); out["refs_g0"] = np.stack([r[1] for r in R])
    out["_eps"] = eps
    return out
