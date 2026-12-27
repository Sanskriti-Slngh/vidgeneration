"""Readout v3 (PROPOSED amendment S3-A, not binding until approved; see study3/AMENDMENT_S3A.md): continuous trajectory
measurement of the target digit, with event EXTRACTION kept separate from trajectory VALIDITY.

For each sample (target digit d, context-known contact frame t*, decisive wall):
  extraction (always computed, never gated on validity):
    v_hat  : post-contact velocity, least-squares slope of the target over frames t*..t*+3 (fixed, context-determined
             window; no sample-dependent selection), in wall coordinates (along, away; away > 0 = leaving the wall)
    broad  : one of 6 broad classes from v_hat (along: < -1.5 / [-1.5, 1.5] / > 1.5 px/frame; away: < 2.5 / >= 2.5),
             thresholds at the midpoints of the simulator's integer velocity lattice
    tau_err: contact-timing error, the breakpoint (t*-2..t*+2) of a two-line fit (known incoming line, free outgoing)
  validity (separate, continuous, never used to choose v_hat):
    pre_dev  : max |p_t - known path| over frames 5..t* (the deterministic part)
    lin_res  : RMS residual of the straight post-contact fit (a bent / teleporting / frozen path is large)
    legal    : pre_dev <= T_PRE and |tau_err| <= 1 and lin_res <= T_LIN and v_away > 0 (T_* frozen by calibration rule)
Ground truth per context: the 36 cell paths from the real simulator (cell_paths), measured with the SAME estimator, so
estimator bias is shared by truth and generator.
"""
import numpy as np

import simevents as SE
import simcoupled as S

W_POST = 3                       # frames t*+1..t*+3 after contact (plus t* itself) enter the slope fit
ALONG_EDGES = (-1.5, 1.5)
AWAY_EDGE = 2.5


def wall_axes(wall):
    """-> (along axis, away axis, away sign). walls: 0 y-lo, 1 y-hi, 2 x-lo, 3 x-hi; positions (x, y)."""
    if wall in (0, 1):
        return 0, 1, (1.0 if wall == 0 else -1.0)
    return 1, 0, (1.0 if wall == 2 else -1.0)


def cell_paths(pool, i):
    """(36, 11, 2, 2) simulator positions frames 4..14 of every cell of context i's decisive draw (as signatures())."""
    ev = pool.ev[i]
    d, t_star = ev["d"], ev["t"]
    st4 = pool.state4[i]
    rng = np.random.default_rng(0)
    st = np.repeat(st4[None], SE.N_CELL, 0)
    U = rng.random((SE.N_CELL, 2, S.KMAX, 2))
    fd = SE.first_draws(st4[None])
    k_dec = 1 if fd["corner"][0, d] else 0
    ii, jj = np.meshgrid(np.arange(4), np.arange(9), indexing="ij")
    U[np.arange(SE.N_CELL), d, k_dec] = np.stack([(ii.ravel() + 0.5) / 4, (jj.ravel() + 0.5) / 9], 1)
    return S.simulate(st, U, 11, t0=4)["pos"].astype(float)


def _win(t_star):
    """indices into the frames-4..14 layout of the slope window t*..t*+3."""
    return np.arange(t_star - 4, t_star - 4 + W_POST + 1)


def post_velocity(p, ev):
    """p (..., 11, 2) target positions frames 4..14 -> (..., 2) (along, away) slope over t*..t*+3."""
    ix = _win(ev["t"])
    x = np.arange(len(ix), dtype=float); x -= x.mean()
    seg = p[..., ix, :]
    slope = (seg * x[:, None]).sum(-2) / (x ** 2).sum()
    a, w, sg = wall_axes(ev["wall"])
    return np.stack([slope[..., a], sg * slope[..., w]], -1)


def lin_residual(p, ev):
    ix = _win(ev["t"])
    x = np.arange(len(ix), dtype=float); x -= x.mean()
    seg = p[..., ix, :]
    mu = seg.mean(-2, keepdims=True)
    slope = (seg * x[:, None]).sum(-2, keepdims=True) / (x ** 2).sum()
    fit = mu + slope * x[:, None]
    return np.sqrt(((seg - fit) ** 2).sum(-1).mean(-1))


def pre_dev(p, ev):
    off = ev["t"] - 4
    return np.linalg.norm(p[..., 1:off + 1, :] - ev["pre"], axis=-1).max(-1)


def pre_dev_mean(p, ev):
    off = ev["t"] - 4
    return np.linalg.norm(p[..., 1:off + 1, :] - ev["pre"], axis=-1).mean(-1)


def timing_error(p, ev):
    """breakpoint tau in t*-2..t*+2 of: known incoming line up to tau, then a free straight line; -> tau - t*."""
    t = ev["t"]
    pre = ev["pre"]                                           # frames 5..t*
    v_in = pre[-1] - pre[-2] if len(pre) >= 2 else np.zeros(2)
    frames = np.arange(max(5, t - 2), min(14, t + 3) + 1)
    ix = frames - 4
    seg = p[..., ix, :]                                       # (..., F, 2)
    best = np.full(p.shape[:-2], np.inf); arg = np.zeros(p.shape[:-2], int)
    for tau in range(t - 2, t + 3):
        inc = pre[-1][None] + (frames - t)[:, None] * v_in[None]      # incoming line through the contact position
        m_in = frames <= tau
        sse = ((seg[..., m_in, :] - inc[m_in]) ** 2).sum((-1, -2)) if m_in.any() else 0.0
        m_out = frames >= tau
        if m_out.sum() >= 2:
            xo = frames[m_out].astype(float); xo -= xo.mean()
            so = seg[..., m_out, :]
            mu = so.mean(-2, keepdims=True)
            sl = (so * xo[:, None]).sum(-2, keepdims=True) / max((xo ** 2).sum(), 1e-9)
            sse = sse + ((so - (mu + sl * xo[:, None])) ** 2).sum((-1, -2))
        upd = sse < best - 1e-9
        best = np.where(upd, sse, best); arg = np.where(upd, tau - t, arg)
    return arg


def broad_class(v):
    a = np.digitize(v[..., 0], ALONG_EDGES)                   # 0, 1, 2
    w = (v[..., 1] >= AWAY_EDGE).astype(int)                  # 0 slow, 1 fast
    return 2 * a + w


def features(p, ev):
    """p (..., 11, 2) target positions frames 4..14 (generated or true) -> dict of continuous features."""
    v = post_velocity(p, ev)
    return dict(v=v, broad=broad_class(v), pre_dev=pre_dev(p, ev), pre_dev_mean=pre_dev_mean(p, ev),
                lin_res=lin_residual(p, ev), tau_err=timing_error(p, ev))


def legal(f, T_PRE, T_LIN):
    return (f["pre_dev"] <= T_PRE) & (np.abs(f["tau_err"]) <= 1) & (f["lin_res"] <= T_LIN) & (f["v"][..., 1] > 0)


def law(pool, i):
    """true-law features of context i: the 36 cell paths through the same estimator."""
    cp = cell_paths(pool, i)[:, :, pool.ev[i]["d"]]           # 36, 11, 2
    return features(cp, pool.ev[i])


# ------------------------------------------------------------------------------------------- coordination statistics
def nested_stats(x, n_s=16, n_r=8):
    """x (n_ctx, n_s * n_r, D) feature per sample, rows ordered (s slot major) -> per-context dict of absolute variances:
    between-S (bias-corrected: Var of S-means minus within / n_r), within-S, total (all summed over D)."""
    n = x.shape[0]
    y = x.reshape(n, n_s, n_r, -1)
    m = y.mean(2)
    within = y.var(2, ddof=1).mean(1).sum(-1)                 # n
    between_raw = m.var(1, ddof=1).sum(-1)
    between = between_raw - within / n_r
    total = y.reshape(n, n_s * n_r, -1).var(1, ddof=1).sum(-1)
    return dict(between=between, within=within, total=total)


def coupled_stats(x):
    """x (n_ctx, 4 * n_pair, D), slots per pair (sa, ra), (sa, rb), (sb, ra), (sb, rb) -> per-context mean squared change
    when only S changes and when only R changes (summed over D)."""
    n = x.shape[0]
    y = x.reshape(n, -1, 4, x.shape[-1])
    dS = 0.5 * (((y[:, :, 0] - y[:, :, 2]) ** 2).sum(-1) + ((y[:, :, 1] - y[:, :, 3]) ** 2).sum(-1))
    dR = 0.5 * (((y[:, :, 0] - y[:, :, 1]) ** 2).sum(-1) + ((y[:, :, 2] - y[:, :, 3]) ** 2).sum(-1))
    return dict(dS=dS.mean(1), dR=dR.mean(1))


def coupled_flags(b):
    """b (n_ctx, 4 * n_pair) boolean -> rate of b in S-changed pairs where the first member has b (validity preserved)."""
    y = b.reshape(b.shape[0], -1, 4)
    a = np.concatenate([y[:, :, 0], y[:, :, 1]], 1); c = np.concatenate([y[:, :, 2], y[:, :, 3]], 1)
    return a, c


def boot_ratio(num, den, n_boot=2000, seed=0):
    """ratio of sums over contexts with a context bootstrap -> (est, lo, hi)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    n = len(num)
    est = num.sum() / den.sum()
    b = []
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        b.append(num[ix].sum() / den[ix].sum())
    lo, hi = np.quantile(b, [0.025, 0.975])
    return float(est), float(lo), float(hi)


def boot_mean(x, n_boot=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)]
    lo, hi = np.quantile(b, [0.025, 0.975])
    return float(x.mean()), float(lo), float(hi)
