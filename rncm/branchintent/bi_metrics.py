"""Branching-intent evaluator (CPU, numpy). Its only inputs are generated frames, the context index and the
environment's true layout (the same access the SM-MNIST evaluator has to its laws). It never sees a model's plan,
latent or goal variable, so an architecture with explicit plans earns credit only through the frames it produces.

  detect(frames)                 agent position per frame, blob mass and a second-blob score
  laws(...)                      per-video legality: exists-once, wall clearance, speed, no tunnelling, static scene
  prec_cov(traj, refs, eps)      per-sample precision and coverage of K samples against M exact references
  goal_readout(...)              which landmark a trajectory heads to (identical readout for references and models)
  evaluate(...)                  all of the above for (n, K, 10, 64, 64) future frames
"""
import numpy as np
import bi_sim as B

THR = 0.75
MASS_MIN, SECOND_MAX = 4.0, 8.0
WALL_CLEAR = 2.0
VMAX = 8.0          # SPEED[1] * (1 + 3 * SPEED_NOISE) + 2 * JITTER * sqrt(2) = 6.9, plus detection margin
STATIC_TOL = 0.10   # per 8 x 8 cell: |mean(frame - true background)| over pixels > 6 px from the agent
_yy, _xx = np.mgrid[0:B.HW, 0:B.HW].astype(np.float64)


def _box(m, r=2):
    """(N, 64, 64) -> sum over (2r+1)^2 windows (zero padded)."""
    c = np.pad(m, ((0, 0), (r + 1, r), (r + 1, r))).cumsum(1).cumsum(2)
    k = 2 * r + 1
    return c[:, k:, k:] - c[:, :-k, k:] - c[:, k:, :-k] + c[:, :-k, :-k]


def detect(frames):
    """frames (..., 64, 64) float [0, 1] -> pos (..., 2) [y, x], mass (...), second (...)."""
    sh = frames.shape[:-2]
    f = frames.reshape(-1, B.HW, B.HW).astype(np.float64)
    m = np.clip((f - THR) / (1 - THR), 0, 1)
    bx = _box(m)
    flat = bx.reshape(len(f), -1).argmax(1)
    py, px = np.divmod(flat, B.HW)
    near = ((_yy[None] - py[:, None, None]) ** 2 + (_xx[None] - px[:, None, None]) ** 2) <= 16
    w = m * near
    mass = w.sum((1, 2))
    cy = (w * _yy).sum((1, 2)) / np.maximum(mass, 1e-9)
    cx = (w * _xx).sum((1, 2)) / np.maximum(mass, 1e-9)
    far = ((_yy[None] - cy[:, None, None]) ** 2 + (_xx[None] - cx[:, None, None]) ** 2) > 36
    second = _box(m * far).reshape(len(f), -1).max(1)
    return np.stack([cy, cx], -1).reshape(*sh, 2), mass.reshape(sh), second.reshape(sh)


def wall_dist(p, free):
    """distance from points p (..., 2) to the nearest obstacle cell or the frame border."""
    obs = np.argwhere(~free)
    y, x = p[..., 0], p[..., 1]
    d = np.minimum.reduce([y + 0.5, x + 0.5, B.HW - 0.5 - y, B.HW - 0.5 - x])
    for r, c in obs:
        y0, y1, x0, x1 = r * B.CELL - 0.5, (r + 1) * B.CELL - 0.5, c * B.CELL - 0.5, (c + 1) * B.CELL - 0.5
        dy = np.maximum.reduce([y0 - y, np.zeros_like(y), y - y1])
        dx = np.maximum.reduce([x0 - x, np.zeros_like(x), x - x1])
        d = np.minimum(d, np.hypot(dy, dx))
    return d


def laws(frames, pos4, free, lms):
    """one video: frames (10, 64, 64), true frame-4 agent position, layout -> dict of bools (True = violated)."""
    p, mass, second = detect(frames)
    exist = bool(((mass < MASS_MIN) | (second > SECOND_MAX)).any())
    P = np.concatenate([pos4[None], p])
    s = np.linspace(0, 1, 9)[:, None, None]
    seg = P[:-1][None] * (1 - s) + P[1:][None] * s                 # (9, 10, 2) points along every step
    wall = bool((wall_dist(p, free) < WALL_CLEAR).any())
    tunnel = bool((wall_dist(seg, free) < WALL_CLEAR).any())
    speed = bool((np.linalg.norm(np.diff(P, axis=0), axis=-1) > VMAX).any())
    bg = B.background(free, lms)
    away = (((_yy[None] - p[:, 0, None, None]) ** 2 + (_xx[None] - p[:, 1, None, None]) ** 2) > 36).astype(np.float64)
    dev_ = (frames - bg[None]) * away                    # signed: blur moves intensity within a cell; erasure does not
    cs = lambda a: a.reshape(len(a), B.G, B.CELL, B.G, B.CELL).sum((2, 4))
    num, den = np.abs(cs(dev_)), cs(away)
    static = bool(((num / np.maximum(den, 1) > STATIC_TOL) & (den >= 16)).any())
    v = dict(exist=exist, wall=wall, tunnel=tunnel, speed=speed, static=static)
    v["illegal"] = any(v.values())
    return v, p


def rmse(A, Bm):
    return np.sqrt(((A - Bm) ** 2).sum(-1).mean(-1))


def prec_cov(traj, refs, eps):
    """traj (K, 10, 2), refs (M, 10, 2) -> per-sample precise (K,), coverage fraction of refs."""
    d = rmse(traj[:, None], refs[None])                            # (K, M)
    return d.min(1) <= eps, float((d.min(0) <= eps).mean())


def goal_readout(pos4, traj, D, free):
    """landmark with the largest geodesic progress from frame 4 to frame 14 (ties: closer at the end); -1 unreadable."""
    def cell(p):
        c = np.clip(np.floor((p + 0.5) / B.CELL).astype(int), 0, B.G - 1)
        return tuple(c)
    c0, c1 = cell(pos4), cell(traj[-1])
    if not (free[c0] and free[c1]):
        return -1
    prog = np.array([D[g][c0] - D[g][c1] for g in range(B.N_LM)], float)
    end = np.array([D[g][c1] for g in range(B.N_LM)], float)
    best = np.flatnonzero(prog == prog.max())
    return int(best[np.argmin(end[best])])


def tv(a, b, k=B.N_LM + 1):
    ha = np.bincount(np.asarray(a) + 1, minlength=k) / max(len(a), 1)
    hb = np.bincount(np.asarray(b) + 1, minlength=k) / max(len(b), 1)
    return 0.5 * np.abs(ha - hb).sum()


def evaluate(frames, ds, eps, ref_goals=None):
    """frames (n, K, 10, 64, 64) float; ds: a bi_sim.make_set dict with refs. Returns per-context arrays."""
    n, K = frames.shape[:2]
    out = {k: np.zeros(n) for k in ("ill", "exist", "wall", "tunnel", "speed", "static", "prec", "cov", "goal_tv", "unreadable")}
    for i in range(n):
        pos4 = ds["pos"][i, B.T_CTX - 1]
        free, lms, D = ds["free"][i], [tuple(l) for l in ds["lms"][i]], ds["D"][i]
        tr, viol = [], {k: 0 for k in ("illegal", "exist", "wall", "tunnel", "speed", "static")}
        for k in range(K):
            v, p = laws(frames[i, k], pos4, free, lms)
            tr.append(p)
            for kk in viol:
                viol[kk] += v[kk]
        tr = np.stack(tr)
        pr, cv = prec_cov(tr, ds["refs"][i], eps)
        g_model = [goal_readout(pos4, t, D, free) for t in tr]
        g_ref = ref_goals[i] if ref_goals is not None else [goal_readout(pos4, t, D, free) for t in ds["refs"][i]]
        out["ill"][i] = viol["illegal"] / K
        for kk in ("exist", "wall", "tunnel", "speed", "static"):
            out[kk][i] = viol[kk] / K
        out["prec"][i], out["cov"][i] = pr.mean(), cv
        out["goal_tv"][i] = tv(g_model, g_ref)
        out["unreadable"][i] = np.mean(np.array(g_model) < 0)
    return out
