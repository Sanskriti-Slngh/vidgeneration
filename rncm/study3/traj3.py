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


# ------------------------------------------------------------------------------------------- separated contexts
SEP_PX = 16.0     # half a glyph (unchanged)
SEP_REASONS = ("separated", "other digit draws before t*", "centres closer than SEP_PX")


def separated_context_only(state4, target, t_star, sep_px=SEP_PX):
    """REVISION 2 (review finding 3). A function of the context (state4 = the state before frame 4's wall check,
    the target digit and its context-known contact frame t*) ONLY; it never reads a recorded future.
    A context is separated iff
      (a) the other digit has no stochastic wall draw before t* (its first future draw time t_o is none or >= t*), so
          both digits' positions in frames t*-2..t* are the same for every possible future, and
      (b) on that deterministic path the two centres are >= sep_px apart in each of frames t*-2..t*.
    (The superseded rule read pool.pos, the RECORDED positions of both digits, so a recorded early bounce of the other
    digit could change the decision for identical observed prefixes.) -> (ok (n,) bool, reason (n,) int: SEP_REASONS)."""
    state4 = np.asarray(state4); n = len(state4)
    fd = SE.first_draws(state4)
    U = np.full((n, 2, S.KMAX, 2), 0.5)                          # any U: frames <= t* do not depend on it under (a)
    pos = S.simulate(state4, U, 11, t0=4)["pos"].astype(float)   # (n, 11, 2, 2) frames 4..14
    ok = np.zeros(n, bool); reason = np.zeros(n, int)
    for i in range(n):
        d, t = int(target[i]), int(t_star[i])
        t_o = int(fd["t"][i, 1 - d])
        if 0 <= t_o < t:
            reason[i] = 1; continue
        fr = np.arange(t - 2, t + 1) - 4
        if np.linalg.norm(pos[i, fr, 0] - pos[i, fr, 1], axis=-1).min() >= sep_px:
            ok[i] = True
        else:
            reason[i] = 2
    return ok, reason


def separated_recorded_v1(pos, t_star, sep_px=SEP_PX):
    """SUPERSEDED rule (reads recorded positions pos (n, 11, 2, 2)); kept only for the counterfactual test."""
    ok = np.zeros(len(pos), bool)
    for i in range(len(pos)):
        fr = np.arange(int(t_star[i]) - 2, int(t_star[i]) + 1) - 4
        ok[i] = np.linalg.norm(pos[i, fr, 0] - pos[i, fr, 1], axis=-1).min() >= sep_px
    return ok


# ------------------------------------------------------------------------------------------- coordination statistics
def nested_stats(x, n_s=16, n_r=8):
    """x (n_ctx, n_s * n_r, D) feature per sample, rows ordered (s slot major) -> per-context dict of absolute variances
    (summed over D) under the one-way random-effects model y_sr = mu + a_s + e_sr:
      within  = mean over S of the ddof-1 variance of its n_r completions            (unbiased for sigma_w^2)
      between = ddof-1 variance of the S means  -  within / n_r                       (unbiased for sigma_b^2)
      total   = between + within                                                      (unbiased for sigma_b^2 + sigma_w^2)
    REVISION 2 (2026-12-26, review finding 2): total was the ddof-1 variance of the n_s * n_r flattened, dependent
    samples, whose expectation is sigma_w^2 + sigma_b^2 * n_r (n_s - 1) / (n_s n_r - 1) = sigma_w^2 + (120/127) sigma_b^2;
    with no within variation the between share was therefore 127/120 = 1.0583. That estimator is kept, for the record,
    as nested_total_flattened_v1."""
    n = x.shape[0]
    y = x.reshape(n, n_s, n_r, -1)
    m = y.mean(2)
    within = y.var(2, ddof=1).mean(1).sum(-1)                 # n
    between_raw = m.var(1, ddof=1).sum(-1)
    between = between_raw - within / n_r
    total = between + within
    return dict(between=between, within=within, total=total)


def nested_total_flattened_v1(x, n_s=16, n_r=8):
    """SUPERSEDED (biased; see nested_stats). Kept only to reproduce and test the original estimate."""
    n = x.shape[0]
    return x.reshape(n, n_s * n_r, -1).var(1, ddof=1).sum(-1)


def nested_stats_masked(x, keep, n_s=16, n_r=8, min_per_s=2, min_s=2):
    """unbalanced version for excluded samples. keep (n_ctx, n_s * n_r) bool. Per context, over the S groups with at
    least min_per_s kept completions (n_g each):
      within  = sum_g (n_g - 1) s_g^2 / sum_g (n_g - 1)                               (pooled, unbiased for sigma_w^2)
      between = ddof-1 variance of the group means  -  within * mean_g(1 / n_g)       (unbiased for sigma_b^2: the group
                means are independent with variances sigma_b^2 + sigma_w^2 / n_g)
      total   = between + within.
    Contexts with fewer than min_s such groups are undefined: NaN in the arrays and defined[i] = False (callers must
    drop them and report the count; NaN never reaches the output). With keep all True this equals nested_stats."""
    n = x.shape[0]
    y = x.reshape(n, n_s, n_r, -1).astype(float)
    k = keep.reshape(n, n_s, n_r)
    between = np.full(n, np.nan); within = np.full(n, np.nan)
    n_groups = np.zeros(n, int)
    for i in range(n):
        g = [y[i, s][k[i, s]] for s in range(n_s) if k[i, s].sum() >= min_per_s]
        n_groups[i] = len(g)
        if len(g) < min_s:
            continue
        ng = np.array([len(z) for z in g], float)
        ss = np.array([((z - z.mean(0)) ** 2).sum() for z in g])
        w = ss.sum() / (ng - 1).sum()
        means = np.stack([z.mean(0) for z in g])
        between[i] = means.var(0, ddof=1).sum() - w * np.mean(1 / ng)
        within[i] = w
    return dict(between=between, within=within, total=between + within, defined=np.isfinite(between), n_groups=n_groups)


def coupled_stats(x):
    """x (n_ctx, 4 * n_pair, D), slots per pair (sa, ra), (sa, rb), (sb, ra), (sb, rb) -> per-context mean squared change
    when only S changes and when only R changes (summed over D)."""
    n = x.shape[0]
    y = x.reshape(n, -1, 4, x.shape[-1])
    dS = 0.5 * (((y[:, :, 0] - y[:, :, 2]) ** 2).sum(-1) + ((y[:, :, 1] - y[:, :, 3]) ** 2).sum(-1))
    dR = 0.5 * (((y[:, :, 0] - y[:, :, 1]) ** 2).sum(-1) + ((y[:, :, 2] - y[:, :, 3]) ** 2).sum(-1))
    return dict(dS=dS.mean(1), dR=dR.mean(1))


def coupled_stats_masked(x, keep):
    """as coupled_stats over the changes whose two members are both kept; per context NaN (defined False) if none."""
    n = x.shape[0]
    y = x.reshape(n, -1, 4, x.shape[-1]); k = keep.reshape(n, -1, 4)

    def chg(a, b):
        d = ((y[:, :, a] - y[:, :, b]) ** 2).sum(-1); ok = k[:, :, a] & k[:, :, b]
        return (d * ok).sum(1), ok.sum(1)
    s1, n1 = chg(0, 2); s2, n2 = chg(1, 3); r1, m1 = chg(0, 1); r2, m2 = chg(2, 3)
    nS, nR = n1 + n2, m1 + m2
    with np.errstate(invalid="ignore", divide="ignore"):
        dS = np.where(nS > 0, (s1 + s2) / np.maximum(nS, 1), np.nan); dR = np.where(nR > 0, (r1 + r2) / np.maximum(nR, 1), np.nan)
    return dict(dS=dS, dR=dR, defined=(nS > 0) & (nR > 0))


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
