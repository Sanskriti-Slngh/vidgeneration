"""The validity metrics the roadmap actually defines (review criticism 6). ncm_mac/src/probe.py is used only for its
simulator state graph (_graph), rendering and tracking; its own `illegal` (a mean distance) and `identity` (an unordered
class pair, blind to swaps) are NOT these metrics.

ILL  share of videos with at least one transition no legal trajectory explains:
     video illegal  <=>  for some digit, min over legal trajectories of max over frames of |p_t - legal_t| > tol_ill.
     (A minimax path over the simulator's layered state graph; sum-of-distances, as in probe.legal_distance, lets one
     large jump hide under many good frames.)
IDN  share of identity-determinable videos with an identity failure on some tracked digit:
     per frame, crop the 32x32 window at the digit's tracked position and compare it with BOTH true glyphs
     (cosine similarity). swap evidence s_t = cos(crop, other glyph) - cos(crop, own glyph); lost evidence = own cos.
     failure  <=>  s_t > m_swap on >= 2 consecutive clear frames (identity swap), or own cos < f_lost on >= 2
     consecutive clear frames (digit lost or morphed). A frame is clear if the two digits' windows are >= 24 px
     apart (centre distance, max norm). A video is determinable if cos(glyph 0, glyph 1) < 0.9 and it has >= 2 clear
     frames. Thresholds are calibrated on simulator videos only (calibrate()).
COV  recall over a set of M legal futures: share of futures within eps (RMS px over frames and digits) of some of the
     K model samples. PREC: share of model samples within eps of some future in a larger reference set.
"""
import numpy as np
import torch
import torch.nn.functional as F

DIGIT, IMG = 32, 64


# ---------------------------------------------------------------------------------------------------------- legality
def legal_bottleneck(p, graph):
    """p (S, T, 2) positions of one digit in S samples -> (S,) min over legal trajectories of the max per-frame distance."""
    cost = None
    for t, (pos, edges) in enumerate(graph["layers"]):
        d = np.linalg.norm(p[:, t, None] - pos[None], axis=-1)
        cost = d if cost is None else np.maximum(d, np.minimum.reduceat(cost[:, edges[0]], edges[1], axis=1))
    return cost.min(1)


def legal_bottleneck_unordered(det, graph):
    """det (S, T, 2 detections, 2): unordered detections per frame. A legal state is explained by the nearer detection,
    so the result does not depend on which detection is called digit 0 (track ordering errors cannot cause alarms)."""
    cost = None
    for t, (pos, edges) in enumerate(graph["layers"]):
        d = np.linalg.norm(det[:, t, :, None] - pos[None, None], axis=-1).min(1)  # S, states
        cost = d if cost is None else np.maximum(d, np.minimum.reduceat(cost[:, edges[0]], edges[1], axis=1))
    return cost.min(1)


def legal_bottleneck_window(det, graph, w=2):
    """As legal_bottleneck_unordered, but the per-frame distance is averaged over w consecutive frames ALONG the legal
    path (w in {1, 2}). Detection noise is averaged down; a persistent fault (teleport, wrong velocity, freeze) keeps
    its full size. A single-frame glitch is divided by w: that is the price, and it is reported."""
    assert w in (1, 2)
    if w == 1:
        return legal_bottleneck_unordered(det, graph)
    layers = graph["layers"]
    D = [np.linalg.norm(det[:, t, :, None] - pos[None, None], axis=-1).min(1) for t, (pos, _) in enumerate(layers)]
    S = det.shape[0]
    if w == 2:
        cost = np.zeros((S, D[0].shape[1]))  # the first window ends at frame 1
        for t in range(1, len(layers)):
            src, starts = layers[t][1]
            dst = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(src)]))
            val = np.maximum(cost[:, src], (D[t][:, dst] + D[t - 1][:, src]) / 2)
            cost = np.minimum.reduceat(val, starts, axis=1)
        return cost.min(1)
    raise ValueError("w must be 1 or 2")


def illegal_videos(pos, graphs, tol, unordered=True, w=1):
    """pos (n, k, T, 2, 2): per frame two positions (tracked or raw detections); graphs[i][d] from probe._graph.
    -> (n, k) bool, (n, k) worst bottleneck over the two digits."""
    n, k = pos.shape[:2]
    b = np.zeros((n, k, 2))
    for i in range(n):
        for d in range(2):
            x = np.asarray(pos[i], float)
            if not unordered:
                b[i, :, d] = legal_bottleneck(x[:, :, d], graphs[i][d])
            else:
                b[i, :, d] = legal_bottleneck_window(x, graphs[i][d], w)
    worst = b.max(-1)
    return worst > tol, worst


def track_legal(raw, start, graphs, lam=0.5):
    """Order detections using physics, not appearance: per frame, the cost of an order is the distance of each digit's
    assigned detection to that digit's set of legally reachable positions at that frame (from probe._graph), plus lam x
    the constant-velocity term of track_cv. graphs: list (S) of [graph digit 0, graph digit 1]."""
    raw = torch.as_tensor(raw).float()
    S, T = raw.shape[:2]
    both = torch.stack([raw, raw.flip(2)], 2)  # S, T, order, digit, 2
    U = torch.zeros(S, T, 2)
    for i in range(S):
        for d in range(2):
            for t, (pos, _) in enumerate(graphs[i][d]["layers"]):
                P = torch.as_tensor(pos)
                U[i, t] += torch.cdist(both[i, t, :, d], P).min(1).values
    c0 = (both[:, 0] - start[:, None]).norm(dim=-1).sum(-1) + U[:, 0]
    c1 = c0[:, :, None] + lam * (both[:, 1][:, None] - both[:, 0][:, :, None]).norm(dim=-1).sum(-1) + U[:, 1][:, None]
    cost, back = c1, []
    for t in range(2, T):
        pred = 2 * both[:, t - 1][:, None] - both[:, t - 2][:, :, None]
        step = lam * (both[:, t][:, None, None] - pred[:, :, :, None]).norm(dim=-1).sum(-1) + U[:, t][:, None, None]
        cost, b = (cost[..., None] + step).min(1)
        back.append(b)
    flat = cost.reshape(S, -1).argmin(-1)
    o_prev, o_cur = flat // 2, flat % 2
    order = [o_cur, o_prev]
    for b in reversed(back):
        o_pp = b[torch.arange(S), o_prev, o_cur]
        o_cur, o_prev = o_prev, o_pp
        order.append(o_pp)
    order = torch.stack(order[::-1], 1)[:, -T:]
    return both[torch.arange(S)[:, None], torch.arange(T)[None], order]


def track_cv(raw, start):
    """raw (S, T, 2, 2) unordered detections, start (S, 2, 2) true positions in frame 0 -> ordered (S, T, 2, 2).
    Viterbi over the order of each frame with a constant-velocity cost |p_t - (2 p_{t-1} - p_{t-2})| (velocities are
    constant between bounces, so two crossing digits stay apart in this cost; probe.track's distance-moved cost does not)."""
    raw = torch.as_tensor(raw).float()
    S, T = raw.shape[:2]
    both = torch.stack([raw, raw.flip(2)], 2)  # S, T, order, digit, 2
    c0 = (both[:, 0] - start[:, None]).norm(dim=-1).sum(-1)  # S, o0
    # state at t >= 1: (o_{t-1}, o_t)
    c1 = c0[:, :, None] + (both[:, 1][:, None] - both[:, 0][:, :, None]).norm(dim=-1).sum(-1)  # S, o0, o1
    cost, back = c1, []
    for t in range(2, T):
        pred = 2 * both[:, t - 1][:, None] - both[:, t - 2][:, :, None]  # S, o_{t-2}, o_{t-1}, digit, 2
        step = (both[:, t][:, None, None] - pred[:, :, :, None]).norm(dim=-1).sum(-1)  # S, o_{t-2}, o_{t-1}, o_t
        tot = cost[..., None] + step
        cost, b = tot.min(1)  # min over o_{t-2} -> S, o_{t-1}, o_t
        back.append(b)
    flat = cost.reshape(S, -1).argmin(-1)
    o_prev, o_cur = flat // 2, flat % 2
    order = [o_cur, o_prev]
    for b in reversed(back):
        o_pp = b[torch.arange(S), o_prev, o_cur]
        o_cur, o_prev = o_prev, o_pp
        order.append(o_pp)
    order = torch.stack(order[::-1], 1)[:, -T:]
    return both[torch.arange(S)[:, None], torch.arange(T)[None], order]


# ---------------------------------------------------------------------------------------------------------- identity
def crops(frames, pos):
    """frames (N, T, 64, 64), pos (N, T, 2, 2) top-left (x, y) -> (N, T, 2, 32, 32)."""
    N, T = frames.shape[:2]
    p = torch.as_tensor(pos).round().long().clamp(0, IMG - DIGIT)
    ar = torch.arange(DIGIT)
    yy = p[..., 1, None] + ar  # N, T, 2, 32
    xx = p[..., 0, None] + ar
    f = torch.as_tensor(frames).float()
    n_i = torch.arange(N)[:, None, None, None, None]
    t_i = torch.arange(T)[None, :, None, None, None]
    return f[n_i, t_i, yy[..., :, None], xx[..., None, :]]


def _cos(a, b):
    a, b = a.flatten(-2), b.flatten(-2)
    return F.cosine_similarity(a, b, dim=-1, eps=1e-6)


def identity_evidence(frames, pos, glyphs):
    """-> own cos (N,T,2), other cos (N,T,2), clear frames (N,T), determinable videos (N,)."""
    c = crops(frames, pos)
    g = torch.as_tensor(glyphs).float()  # N, 2, 32, 32
    own = _cos(c, g[:, None])
    other = _cos(c, g[:, None].flip(2))
    p = torch.as_tensor(pos).float()
    sep = (p[:, :, 0] - p[:, :, 1]).abs().max(-1).values
    clear = sep >= 24
    distinct = _cos(g[:, 0], g[:, 1]) < 0.9
    determinable = distinct & (clear.sum(1) >= 2)
    return own, other, clear, determinable


def _run2(mask):
    """mask (N, T, 2) -> (N,) True if some digit has the flag on two consecutive frames."""
    return (mask[:, 1:] & mask[:, :-1]).any(1).any(-1)


def identity_failures(frames, pos, glyphs, m_swap, f_lost):
    own, other, clear, det = identity_evidence(frames, pos, glyphs)
    c = clear[..., None]
    swap = _run2(((other - own) > m_swap) & c)
    lost = _run2((own < f_lost) & c)
    return dict(swap=swap & det, lost=lost & det, fail=(swap | lost) & det, determinable=det)


def _render(glyphs, pos):
    """glyphs (N, 2, 32, 32), pos (N, T, 2, 2) -> (N, T, 64, 64), additive and clipped like the simulator."""
    N, T = pos.shape[:2]
    p = torch.as_tensor(pos).round().long().clamp(0, IMG - DIGIT)
    out = torch.zeros(N, T, IMG * IMG)
    ar = torch.arange(DIGIT)
    for d in range(2):
        idx = ((p[:, :, d, 1, None] + ar)[..., :, None] * IMG + (p[:, :, d, 0, None] + ar)[..., None, :]).reshape(N, T, -1)
        out.scatter_add_(2, idx, torch.as_tensor(glyphs)[:, None, d].reshape(N, 1, -1).expand(-1, T, -1).float())
    return out.view(N, T, IMG, IMG).clamp(0, 1)


def _refined_residual(f, g, pos, e, r=2, chunk=8):
    """min over independent integer shifts in [-r, r]^2 of each digit (coordinate descent: digit 0 then digit 1, other
    fixed) of the relative squared residual. Absorbs tracker error (median 0.7 px) so the residual measures shape."""
    N, T = pos.shape[:2]
    sh = torch.stack(torch.meshgrid(torch.arange(-r, r + 1), torch.arange(-r, r + 1), indexing="ij"), -1).view(-1, 2).float()
    out = torch.empty(N, T)
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        p = torch.as_tensor(pos[a:b]).float().clone()
        for d in range(2):
            cand = p[:, :, None].repeat(1, 1, len(sh), 1, 1)  # n, T, C, 2, 2
            cand[:, :, :, d] += sh
            n, C = b - a, len(sh)
            rend = _render(g[a:b].repeat_interleave(T * C, 0).view(n * T * C, 2, DIGIT, DIGIT), cand.view(n * T * C, 1, 2, 2)).view(n, T, C, IMG, IMG)
            res = (f[a:b, :, None] - rend).pow(2).sum((-1, -2))
            best = res.argmin(-1)
            p[:, :, d] = cand[torch.arange(n)[:, None], torch.arange(T)[None], best, d]
        out[a:b] = (f[a:b] - _render(g[a:b], p)).pow(2).sum((-1, -2)) / e[a:b]
    return out


def identity_evidence_fit(frames, pos, glyphs, refine=2):
    """Whole-frame test of the two glyph assignments at the tracked positions.
    swap evidence s_t = (r_own - r_swapped) / |frame|^2, lost evidence l_t = r_own / |frame|^2, with r the squared
    residual of the rendered frame. Works where the digits overlap partly; frames with near-total overlap
    (centre distance < 8 px, max norm) are not clear. -> s (N, T), l (N, T), clear (N, T), determinable (N,)."""
    f = torch.as_tensor(frames).float()
    g = torch.as_tensor(glyphs).float()
    e = f.pow(2).sum((-1, -2)).clamp_min(1e-3)
    if refine:
        r_own, r_sw = _refined_residual(f, g, pos, e, refine), _refined_residual(f, g.flip(1), pos, e, refine)
    else:
        r_own = (f - _render(g, pos)).pow(2).sum((-1, -2)) / e
        r_sw = (f - _render(g.flip(1), pos)).pow(2).sum((-1, -2)) / e
    p = torch.as_tensor(pos).float()
    clear = (p[:, :, 0] - p[:, :, 1]).abs().max(-1).values >= 8
    distinct = _cos(g[:, 0], g[:, 1]) < 0.9
    return r_own - r_sw, r_own, clear, distinct & (clear.sum(1) >= 2)


def identity_failures_fit(frames, pos, glyphs, m_swap, f_lost):
    s, l, clear, det = identity_evidence_fit(frames, pos, glyphs)
    run = lambda m: (m[:, 1:] & m[:, :-1]).any(1)
    swap, lost = run((s > m_swap) & clear), run((l > f_lost) & clear)
    return dict(swap=swap & det, lost=lost & det, fail=(swap | lost) & det, determinable=det)


def calibrate_identity_fit(frames, pos, glyphs, q=0.995):
    s, l, clear, det = identity_evidence_fit(frames, pos, glyphs)
    c = clear & det[:, None]
    return float(torch.quantile(s[c], q)), float(torch.quantile(l[c], q))


def calibrate_identity(frames, pos, glyphs, q=0.995):
    """Thresholds from simulator videos (no failures by construction): the q-quantile of swap evidence and the
    (1-q)-quantile of own similarity over clear frames, so the per-frame false-alarm rate is about 1 - q."""
    own, other, clear, det = identity_evidence(frames, pos, glyphs)
    c = clear[..., None].expand_as(own) & det[:, None, None]
    return float(torch.quantile((other - own)[c], q)), float(torch.quantile(own[c], 1 - q))


# ---------------------------------------------------------------------------------------------------------- coverage
def traj_dist(a, b):
    """a (..., T, 2, 2), b (..., T, 2, 2) -> RMS distance over frames and digits."""
    return ((a - b) ** 2).sum(-1).mean((-1, -2)) ** 0.5


def coverage(model, refs, eps):
    """model (n, K, T, 2, 2), refs (n, M, T, 2, 2) -> (n,) share of refs within eps of some model sample."""
    d = torch.as_tensor(traj_dist(model[:, :, None], refs[:, None]))  # n, K, M
    return (d.amin(1) <= eps).float().mean(1)


def precision(model, refs, eps):
    d = torch.as_tensor(traj_dist(model[:, :, None], refs[:, None]))
    return (d.amin(2) <= eps).float().mean(1)
