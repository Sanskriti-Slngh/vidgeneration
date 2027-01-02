"""Generated-state dependence (GENERATED_DEPENDENCE_REVIEW_AND_PROTOCOL.md): library for Experiments 0-2.
FP32 plan passes (cd_common), keyed noise drawn by CPU generators (device-independent).

Graph convention (protocol §3.0): g[b, i, j] = edge source i -> target j. Every edge is open except the USABLE ones
(visible source -> hidden target), which a policy sets. Only hidden targets are scored; in the single-hop plan
forward a hidden query reads only the context, its own token and the value tokens, so the usable edges into j decide
j's prediction and nothing else does."""
import numpy as np
import torch

import hrc_common as H  # noqa: F401
import hrc_model as HM
import hrc_sample as HS
import hrc_sd as SD
import s3sampler as SS
import cd_common as CC

S, K1, K2, CZ = SD.S, HM.K1, HM.K2, SD.CZ
TAG_W = 7301                                              # the S3 z2 pass (distinct from E2's tags)
TAG_M3 = 7401


# ------------------------------------------------------------------------------------------------ keyed noise (CPU)
def kd(ids, key):
    return SS.KeyDraw(torch.as_tensor(ids).cpu(), int(key), "cpu")


def gumbel(lp, ids, key, tag, j):
    return kd(ids, key).gumbel(lp.detach().cpu(), tag, j).to(lp.device)


def pass_masks(ids, key, level, B, dev):
    """f22 order and counts of one level -> list of (B, S) bool masks (slots committed per pass)."""
    K, off, counts, a = (K1, 0, HS.Z1_COUNTS, 11) if level == 0 else (K2, K1, HS.Z2_COUNTS, 12)
    o = kd(ids, key).perm(K, a=a).to(dev)
    out, done = [], 0
    for c in counts:
        pk = torch.zeros(B, S, dtype=torch.bool, device=dev)
        pk[:, off:off + K] = torch.zeros(B, K, dtype=torch.bool, device=dev).scatter_(1, o[:, done:done + c], True)
        out.append(pk); done += c
    return out


@torch.no_grad()
def fill(m, ctx, z, hid, passes, ids, key, tag):
    """commit the slots of each pass in turn from the DENSE plan prior (keyed Gumbel). Slots outside the passes and
    already visible values are never changed."""
    dev = ctx.device
    g = CC.dense_rows(ctx.shape[0], dev)
    for j, pk in enumerate(passes):
        pk = pk & hid
        lp = CC.plan_lp(m, ctx, z, hid, g)
        # noise over the pass's level slice, as E2's f22 sampler draws it (so the same key gives the same sample)
        if not pk[:, K1:].any():
            sl = slice(0, K1)
        elif not pk[:, :K1].any():
            sl = slice(K1, S)
        else:
            sl = slice(0, S)
        draw = torch.zeros_like(z)
        draw[:, sl] = gumbel(lp[:, sl], ids, key, tag, j + 1)
        z = torch.where(pk, draw, z)
        hid = hid & ~pk
    return z, hid


def s3_slots(ids, B, dev, key=87_300):
    """the 5 z2 slots of the first z2 pass at state S3: a per-context fixed order (the same for every plan)."""
    o = kd(ids, key).perm(K2, a=13).to(dev)[:, :HS.Z2_COUNTS[0]]
    w = torch.zeros(B, S, dtype=torch.bool, device=dev)
    w[:, K1:] = torch.zeros(B, K2, dtype=torch.bool, device=dev).scatter_(1, o, True)
    return w


@torch.no_grad()
def partial_plan(m, ctx, ids, key, state="S2", w=None):
    """-> z (B, S) with the visible part filled, V (B, S) bool. w (S3 only): the z2 slot mask to fill instead of the
    context's own (amendment A4: a donor context's plan drawn at the recipient's visibility pattern)."""
    B, dev = ctx.shape[0], ctx.device
    z = torch.zeros(B, S, dtype=torch.long, device=dev)
    hid = torch.ones(B, S, dtype=torch.bool, device=dev)
    z, hid = fill(m, ctx, z, hid, pass_masks(ids, key, 0, B, dev), ids, key, HS.TAG_Z1)
    if state == "S3":
        z, hid = fill(m, ctx, z, hid, [s3_slots(ids, B, dev) if w is None else w.to(dev)], ids, key, TAG_W)
    z = torch.where(hid, torch.zeros_like(z), z)
    return z, ~hid


@torch.no_grad()
def complete(m, ctx, z, V, ids, key):
    """sample every hidden slot given (c, z_V): S2 -> E2's two z2 passes (order from key); otherwise one pass."""
    B, dev = ctx.shape[0], ctx.device
    hid = ~V
    if bool((V[:, :K1].all(1) & ~V[:, K1:].any(1)).all()):
        passes = pass_masks(ids, key, 1, B, dev)
    else:
        passes = [hid.clone()]
    z, hid = fill(m, ctx, z, hid, passes, ids, key, HS.TAG_Z2)
    assert not hid.any()
    return z


# ------------------------------------------------------------------------------------------------ graphs
def usable(V):
    return V[:, :, None] & ~V[:, None, :]                              # (B, S, S): i visible, j hidden


def graph_with(V, G):
    """all edges open except usable ones, which are G (B, S, S) (only its usable entries count)."""
    E = usable(V)
    return torch.where(E, G.float() * E, torch.ones_like(G, dtype=torch.float32))


# ------------------------------------------------------------------------------------------------ state maps
@torch.no_grad()
def state_maps(m, ctx, z, V, cand=None, rows=400):
    """U (B, S, S): E_{p_Du}[log p_i - log p_0] for usable (i, j); M2 (B, S, S): KL(p_Du || p_{Du\\i}); nan elsewhere.
    Also lp_du (B, S, C). Exact: 2 + 2 n_src passes. Sources: cand (slot list, the same for every row) or, if None,
    each row's own visible slots (every row must have the same number). Hidden values are zeroed first (no leak)."""
    B, dev = ctx.shape[0], ctx.device
    z = torch.where(V, z, torch.zeros_like(z))
    hid = ~V
    E = usable(V).float()
    ar = torch.arange(B, device=dev)
    if cand is None:
        nv = V.sum(1)
        assert bool((nv == nv[0]).all()), "rows need the same number of visible slots"
        src = torch.sort(torch.where(V, torch.arange(S, device=dev)[None].expand(B, S), torch.full((B, S), S, device=dev)), 1).values[:, :int(nv[0])]
    else:
        src = torch.as_tensor(list(cand), device=dev)[None].expand(B, -1)
    graphs = [torch.ones(B, S, S, device=dev), graph_with(V, torch.zeros(B, S, S, device=dev))]
    for t in range(src.shape[1]):
        i = src[:, t]
        only = torch.zeros(B, S, S, device=dev); only[ar, i, :] = E[ar, i, :]
        graphs.append(graph_with(V, only))
        minus = E.clone(); minus[ar, i, :] = 0.0
        graphs.append(graph_with(V, minus))
    P = len(graphs)
    Gs = torch.stack(graphs, 1)                                        # (B, P, S, S)
    lp = torch.empty(B, P, S, CZ, device=dev)
    per = max(1, rows // P)
    for a in range(0, B, per):
        b = min(B, a + per); n = b - a
        lp[a:b] = CC.plan_lp(m, ctx[a:b].repeat_interleave(P, 0), z[a:b].repeat_interleave(P, 0),
                             hid[a:b].repeat_interleave(P, 0), Gs[a:b].flatten(0, 1)).view(n, P, S, CZ)
    du, l0 = lp[:, 0], lp[:, 1]
    pdu = du.exp()
    U = torch.full((B, S, S), float("nan"), device=dev)
    M2 = torch.full((B, S, S), float("nan"), device=dev)
    for t in range(src.shape[1]):
        i = src[:, t]
        li, lm = lp[:, 2 + 2 * t], lp[:, 3 + 2 * t]
        U[ar, i, :] = (pdu * (li - l0)).sum(-1)
        M2[ar, i, :] = (pdu * (du - lm)).sum(-1)
    ok = usable(V)
    U = torch.where(ok, U, torch.full_like(U, float("nan")))
    M2 = torch.where(ok, M2, torch.full_like(M2, float("nan")))
    return U, M2, du


@torch.no_grad()
def m3_map(m, ctx, z, V, ids, key, R=8, rows=400, exact=False):
    """M3[b, h, i, j] = KL(p(z_j | s, z_i = draw) || p(z_j | s)) averaged over draws of half h (R/2 each), for hidden
    i != j. exact=True: the expectation over all CZ values of z_i (tests only; returns (B, 1, S, S))."""
    B, dev = ctx.shape[0], ctx.device
    z = torch.where(V, z, torch.zeros_like(z))
    hid = ~V
    g = CC.dense_rows(B, dev)
    l0 = CC.plan_lp(m, ctx, z, hid, g)
    p0 = l0.exp()
    Hs = torch.nonzero(hid[0]).flatten().tolist()
    assert bool((hid == hid[0]).all()), "m3_map needs one hidden set per batch"
    nh = 1 if exact else 2
    out = torch.full((B, nh, S, S), float("nan"), device=dev)
    for i in Hs:
        if exact:
            vals = torch.arange(CZ, device=dev)[None].expand(B, CZ)            # (B, CZ)
            w = p0[:, i, :]
        else:
            vals = torch.stack([gumbel(l0, ids, key, TAG_M3 + i, r + 1)[:, i] for r in range(R)], 1)   # (B, R)
            w = None
        n = vals.shape[1]
        zz = z.repeat_interleave(n, 0).clone(); zz[:, i] = vals.flatten()
        hh = hid.repeat_interleave(n, 0).clone(); hh[:, i] = False
        cc = ctx.repeat_interleave(n, 0)
        lps = torch.cat([CC.plan_lp(m, cc[a:a + rows], zz[a:a + rows], hh[a:a + rows], CC.dense_rows(len(cc[a:a + rows]), dev))
                         for a in range(0, len(cc), rows)]).view(B, n, S, CZ)
        kl = (lps.exp() * (lps - l0[:, None])).sum(-1)                           # (B, n, S)
        if exact:
            out[:, 0, i, :] = (w[:, :, None] * kl).sum(1)
        else:
            out[:, 0, i, :] = kl[:, :n // 2].mean(1)
            out[:, 1, i, :] = kl[:, n // 2:].mean(1)
    mask = hid[:, :, None] & hid[:, None, :] & SD.OFFDIAG.to(dev)
    return torch.where(mask[:, None], out, torch.full_like(out, float("nan")))


# ------------------------------------------------------------------------------------------------ policies and scoring
def select_degree(score, V, d):
    """per hidden target j: the d visible sources with the highest score (ties -> lower index). -> (B, S, S) binary."""
    E = usable(V)
    sc = torch.where(E, torch.nan_to_num(score.float(), nan=-1e30), torch.full_like(score.float(), float("-inf")))
    order = torch.sort(-sc, dim=1, stable=True).indices                        # per column j: sources by score
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(S, device=score.device)[None, :, None].expand_as(order))
    nvis = V.sum(1, keepdim=True)[:, :, None]                                 # (B, 1, 1)
    G = (rank < torch.minimum(torch.as_tensor(d, device=score.device), nvis)) & E
    return G.float()


def eligible_nonfinite(score, V):
    """number of usable (visible -> hidden) entries of score that are not finite (must be 0 before selection)."""
    return int((~torch.isfinite(score.float()) & usable(V.to(score.device))).sum())


def fill_undefined(vis):
    """VIS (S, S) with nan where no ranking state had the edge usable (possible only at S3): fill with the mean of
    the defined sources of the same target; a target with none gets 0. -> filled, number filled."""
    nan = torch.isnan(vis)
    col = torch.nanmean(vis, 0, keepdim=True).expand_as(vis)
    out = torch.where(nan, torch.nan_to_num(col, nan=0.0), vis)
    return out, int(nan.sum())


def rand_scores(ids, key, B, dev):
    return torch.stack([torch.rand(S, S, generator=torch.Generator().manual_seed(int(key) * 1_000_003 + int(c)))
                        for c in torch.as_tensor(ids).tolist()]).to(dev)


@torch.no_grad()
def state_ce(m, ctx, z, V, G):
    """24/|H| * sum over hidden targets of CE under usable graph G. z: full plan (targets in the hidden slots)."""
    hid = ~V
    lp = CC.plan_lp(m, ctx, z, hid, graph_with(V, G))
    ce = -lp.gather(-1, z[..., None])[..., 0]
    return S * (ce * hid).sum(1) / hid.sum(1)


# ------------------------------------------------------------------------------------------------ statistics (numpy)
def vc2(X):
    """balanced nested (context, plan): X (C, P, E) -> per-edge sigma2_c, sigma2_p (method of moments)."""
    C, P, _ = X.shape
    mc = X.mean(1)
    msw = ((X - mc[:, None]) ** 2).sum((0, 1)) / (C * (P - 1))
    msb = P * ((mc - mc.mean(0)) ** 2).sum(0) / (C - 1)
    return (msb - msw) / P, msw


def vc3(X):
    """(context, plan, completion): X (C, P, R, E) -> sigma2_c, sigma2_p, sigma2_r."""
    C, P, R, _ = X.shape
    mcp = X.mean(2); mc = mcp.mean(1)
    msr = ((X - mcp[:, :, None]) ** 2).sum((0, 1, 2)) / (C * P * (R - 1))
    msp = R * ((mcp - mc[:, None]) ** 2).sum((0, 1)) / (C * (P - 1))
    msc = P * R * ((mc - mc.mean(0)) ** 2).sum(0) / (C - 1)
    return (msc - msp) / (P * R), (msp - msr) / R, msr


def vc3_crossed(X):
    """(context, plan, completion) with the completion draws SHARED across the plans of a context (coupled keys: draw r
    of every plan uses the same random numbers). Within a context, plan x draw is a crossed two-way random design
    without replication: E[MS_P] = s2_e + R s2_p, E[MS_R] = s2_e + P s2_r, E[MS_E] = s2_e (Hoeffding decomposition of
    f(c, p, u_r)). -> sigma2_c, sigma2_p, sigma2_r (draw main effect), sigma2_e (plan x draw residual)."""
    C, P, R, _ = X.shape
    mcp, mcr = X.mean(2), X.mean(1)
    mc = X.mean((1, 2))
    msp = R * ((mcp - mc[:, None]) ** 2).sum((0, 1)) / (C * (P - 1))
    msr = P * ((mcr - mc[:, None]) ** 2).sum((0, 1)) / (C * (R - 1))
    res = X - mcp[:, :, None] - mcr[:, None] + mc[:, None, None]
    mse = (res ** 2).sum((0, 1, 2)) / (C * (P - 1) * (R - 1))
    msc = P * R * ((mc - mc.mean(0)) ** 2).sum(0) / (C - 1)
    # E[MS_C] = s2_e + R s2_p + P s2_r + P R s2_c  ->  s2_c = (MS_C - MS_P - MS_R + MS_E) / (P R)
    return (msc - msp - msr + mse) / (P * R), (msp - mse) / R, (msr - mse) / P, mse


def render(pos, glyphs):
    """positions (n, T, 2, 2) int (x, y top-left) and glyphs (n, 2, 32, 32) -> frames (n, T, 64, 64), exactly as
    simcoupled.simulate draws them (sum, then clip to [0, 1])."""
    import simcoupled as SC
    pos = np.asarray(pos).astype(np.int64); gl = np.asarray(glyphs, np.float32)
    n, T = pos.shape[:2]
    f = np.zeros((n, T, SC.IMG, SC.IMG), np.float32)
    ar, bi = np.arange(SC.DIGIT), np.arange(n)[:, None, None]
    for s in range(T):
        for d in range(2):
            sx, sy = pos[:, s, d, 0], pos[:, s, d, 1]
            f[bi, s, (sy[:, None] + ar)[:, :, None], (sx[:, None] + ar)[:, None, :]] += gl[:, d]
    return np.clip(f, 0.0, 1.0)


def alt_future_frames(ev, idx, m_ref=0):
    """an independently sampled valid future of the same context: recorded frames 0..4 (the context; frame 4 shows the
    clamped position, identical in every reference future) + frames 5..14 rendered from reference future m_ref
    (EvalSet.refs: every draw from frame 4's wall check on redrawn)."""
    idx = list(idx)
    fr = ev.frames[idx].clone()
    assert bool((ev.refs[idx, m_ref, 0] == ev.pos[idx, 0]).all()), "reference future disagrees at frame 4"
    fr[:, 5:] = torch.from_numpy(render(ev.refs[idx, m_ref, 1:].numpy(), ev.glyphs[idx].numpy()))
    return fr


def pdi(sc, sp):
    tc, tp = max(float(np.sum(sc)), 0.0), float(np.sum(sp))
    return tp / (tc + tp) if tc + tp > 0 else float("nan")


def ridge_fit(X, Y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = (X - mu) / sd
    A = Z @ Z.T + lam * np.eye(len(Z))
    alpha = np.linalg.solve(A, Y)
    W = Z.T @ alpha
    return lambda Xn: ((Xn - mu) / sd) @ W


def r2_sys(F, D, groups, seed=87_600, lams=10.0 ** np.arange(0, 7), nboot=2000):
    """held-out R^2 of deviations D (N, E) (zero baseline) from features F (N, p); folds = context parity; lambda by
    inner CV on the training fold (by context). -> est, ci95 (bootstrap over test contexts), lam per fold."""
    rng = np.random.default_rng(seed)
    sse_ctx, sst_ctx, lam_used = {}, {}, []
    for f in (0, 1):
        tr, te = (groups % 2) != f, (groups % 2) == f
        gtr = groups[tr]
        ug = np.unique(gtr); fold = {g: i % 5 for i, g in enumerate(rng.permutation(ug))}
        ff = np.array([fold[g] for g in gtr])
        best = None
        for lam in lams:
            e = 0.0
            for k in range(5):
                a, b = ff != k, ff == k
                pr = ridge_fit(F[tr][a], D[tr][a], lam)(F[tr][b])
                e += ((pr - D[tr][b]) ** 2).sum()
            if best is None or e < best[0]:
                best = (e, lam)
        lam_used.append(float(best[1]))
        pr = ridge_fit(F[tr], D[tr], best[1])(F[te])
        for g in np.unique(groups[te]):
            k = groups[te] == g
            sse_ctx[g] = ((pr[k] - D[te][k]) ** 2).sum(); sst_ctx[g] = (D[te][k] ** 2).sum()
    gs = np.array(sorted(sse_ctx)); a, b = np.array([sse_ctx[g] for g in gs]), np.array([sst_ctx[g] for g in gs])
    est = 1 - a.sum() / b.sum()
    bs = []
    for _ in range(nboot):
        i = rng.integers(0, len(gs), len(gs))
        bs.append(1 - a[i].sum() / b[i].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(est=float(est), ci95=[float(lo), float(hi)], lam=lam_used, n_ctx=int(len(gs)))
