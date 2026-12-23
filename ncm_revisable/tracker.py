"""Non-learned tracker and judgements R (readability), C (adherence), P (physical validity), E (event completion)."""
import numpy as np
import torch
import torch.nn.functional as F
import config as C
import world


# ---------------------------------------------------------------- physics fit
def _grid(lo, hi, step):
    return torch.arange(lo, hi + 1e-6, step)


def fit_traj(hobs, dev, chunk=16, topk=16):
    """Exact-model fit of bottom-height sequences hobs (N,16): parameters t_r, g, e, with h0 tied to h(0)
    (h0_eff = h(0) + g/2 * max(0,-t_r)^2). Grid search + 2 refinements. Returns dict of (N,) arrays."""
    hobs = torch.as_tensor(hobs, dtype=torch.float32, device=dev)
    N = hobs.shape[0]
    t = world.TIMES.to(dev)
    TRg, Gg, Eg = torch.meshgrid(_grid(-1.0, 15.5, 0.125), _grid(0.6, 4.0, 0.1), _grid(0.0, 0.8, 0.05), indexing="ij")
    base = torch.stack([TRg.reshape(-1), Gg.reshape(-1), Eg.reshape(-1)], 1).to(dev)   # (M,3)
    steps = [torch.tensor([0.125, 0.1, 0.05], device=dev) / 3, torch.tensor([0.125, 0.1, 0.05], device=dev) / 12]
    off = torch.stack(torch.meshgrid(*[torch.arange(-3, 4, device=dev, dtype=torch.float32)] * 3, indexing="ij"), -1).reshape(-1, 3)

    def err_of(par, hb):   # par (n,M,3)
        tr, g, e = par[..., 0], par[..., 1].clamp(0.3, 6), par[..., 2].clamp(0, 0.9)
        h0 = hb[:, :1, 0] + 0.5 * g * (-tr).clamp(min=0) ** 2
        h, _, _ = world.simulate(h0, tr, e, g, t)
        return ((h - hb) ** 2).mean(-1)

    out = []
    for i in range(0, N, chunk):
        hb = hobs[i:i + chunk][:, None, :]
        n = hb.shape[0]
        par = base[None].expand(n, -1, -1)
        err = err_of(par, hb)
        cand = par.gather(1, err.topk(topk, largest=False).indices[..., None].expand(-1, -1, 3))   # (n,4,3)
        for st in steps:
            par = (cand[:, :, None, :] + off[None, None] * st).reshape(n, -1, 3)
            err = err_of(par, hb)
            cand = par.gather(1, err.topk(topk, largest=False).indices[..., None].expand(-1, -1, 3))
        best = cand[:, 0]
        e1 = err_of(best[:, None], hb)[:, 0]
        tr, g, e = best[:, 0], best[:, 1].clamp(0.3, 6), best[:, 2].clamp(0, 0.9)
        h0 = hobs[i:i + chunk, 0] + 0.5 * g * (-tr).clamp(min=0) ** 2
        _, timp, trest = world.simulate(h0, tr, e, g, t)
        out.append(torch.stack([tr, g, e, h0, timp, trest, e1.sqrt()], 1))
    o = torch.cat(out).cpu().numpy() if out else np.zeros((0, 7), np.float32)
    return dict(tr=o[:, 0], g=o[:, 1], e=o[:, 2], h0=o[:, 3], timp=o[:, 4], trest=o[:, 5], rms=o[:, 6])


# ---------------------------------------------------------------- pixel tracking
def classify(video):
    """video (n,T,32,32,3) in [0,1] -> coverage per palette colour A (n,T,4,32,32)."""
    dev = video.device
    B = world.background(dev).permute(1, 2, 0)                                  # (32,32,3)
    pal = torch.from_numpy(C.PALETTE).to(dev)
    PmB = pal[None, None] - B[:, :, None]                                       # (32,32,4,3)
    d = video - B                                                               # (n,T,32,32,3)
    alpha = (d[..., None, :] * PmB).sum(-1) / (PmB ** 2).sum(-1)                # (n,T,32,32,4)
    resid = (d[..., None, :] - alpha[..., None] * PmB).norm(dim=-1)
    valid = (alpha >= 0.1) & (resid <= 0.12)
    best = torch.where(valid, resid, torch.full_like(resid, 1e9)).argmin(-1, keepdim=True)
    anyv = valid.any(-1, keepdim=True)
    A = torch.zeros_like(alpha).scatter_(-1, best, alpha.clamp(0, 1).gather(-1, best)) * anyv
    return A.permute(0, 1, 4, 2, 3).contiguous()


def track_maps(A, frame_mask=None):
    """A (n,T,K,32,32) coverage maps (palette colours, or L2 slots). Returns per (n,T,K) measurements."""
    dev = A.device
    n, T, K = A.shape[:3]
    flat = A.reshape(-1, 1, C.H, C.W)
    sm = F.avg_pool2d(flat, 5, 1, 2, count_include_pad=False).reshape(n, T, K, -1)
    pk = sm.argmax(-1)
    pi = (pk // C.W).float(); pj = (pk % C.W).float()
    ii = torch.arange(C.H, device=dev).float().view(1, 1, 1, -1, 1)
    jj = torch.arange(C.W, device=dev).float().view(1, 1, 1, 1, -1)
    win = ((ii - pi[..., None, None]).abs() <= 5) & ((jj - pj[..., None, None]).abs() <= 5)
    Aw = A * win
    area = Aw.sum((-1, -2))
    area_out = (A * (~win)).sum((-1, -2))
    cy = (Aw * (ii + 0.5)).sum((-1, -2)) / area.clamp(min=1e-6)
    cx = (Aw * (jj + 0.5)).sum((-1, -2)) / area.clamp(min=1e-6)
    present = area >= C.PRESENT_AREA
    # category by template match at the measured centroid
    sse = []
    for ball in (True, False):
        tm = world.coverage(cx, cy, torch.full_like(cx, ball, dtype=torch.bool))
        sse.append(((tm - A) ** 2 * win).sum((-1, -2)))
    cat = (sse[0] < sse[1]).long()
    return dict(present=present, area=area, area_out=area_out, cx=cx, cy=cy, h=C.FLOOR - cy - C.HALF,
                cat=cat, win=win)


def track_video(video01):
    """video01 (n,3,T,32,32) in [0,1] (torch). Returns numpy dict of per-(n,T,4) tracks and per-(n,T) R measures."""
    v = video01.permute(0, 2, 3, 4, 1).contiguous()           # (n,T,32,32,3)
    A = classify(v)
    tr = track_maps(A)
    dev = v.device
    # re-render detected objects for the residual
    nom = torch.where(tr["cat"] == 1, torch.tensor(C.NOM_AREA[1], device=dev), torch.tensor(C.NOM_AREA[0], device=dev))
    tm = world.coverage(tr["cx"], tr["cy"], tr["cat"] == 1) * tr["present"][..., None, None]   # (n,T,4,32,32)
    pal = torch.from_numpy(C.PALETTE).to(dev)
    bg = world.background(dev)
    img = bg[None, None] * (1 - tm.sum(2, keepdim=True)).clamp(min=0).squeeze(2)[:, :, None] \
        + torch.einsum("ntkyx,kc->ntcyx", tm, pal)
    resid = ((img - video01.permute(0, 2, 1, 3, 4)) ** 2).mean((2, 3, 4))      # (n,T)
    det_win = (tr["win"] & tr["present"][..., None, None]).any(2)              # (n,T,32,32)
    unexpl = ((A >= 0.5) & ~det_win[:, :, None]).sum((2, 3, 4))                # (n,T)
    out = {k: tr[k].cpu().numpy() for k in ("present", "area", "area_out", "cx", "h", "cat")}
    out["nom"] = nom.cpu().numpy()
    out["resid"] = resid.cpu().numpy()
    out["unexpl"] = unexpl.cpu().numpy()
    return out


def track_L2(L2):
    """L2 (n,2,T,32,32) in [-1,1] -> per-slot tracks (n,T,2)."""
    A = ((L2 + 1) / 2).clamp(0, 1).permute(0, 2, 1, 3, 4).contiguous()
    tr = track_maps(A)
    return {k: tr[k].cpu().numpy() for k in ("present", "area", "area_out", "cx", "h", "cat")}


# ---------------------------------------------------------------- judgements
def _events(h, ball):
    """Observed-trajectory events for one object (h: 16 heights). Returns dict of booleans."""
    h0 = h[0]
    moving = np.nonzero(np.abs(h - h0) > 0.4)[0]
    fall = len(moving) > 0 and moving[0] <= C.MOVE_BY_FRAME and (h0 - h.min()) >= C.FALL_MIN
    # first frame (after motion starts) from which the object rises again, or that touches the floor
    t_low = None; rises = False
    if len(moving):
        for k in range(max(moving[0] - 1, 0), C.T - 1):
            if h[k] <= 3.0 and h[k + 1] > h[k] + 0.1:
                t_low, rises = k, True
                break
            if h[k] <= C.REST_H:
                t_low = k
                break
        if t_low is None and h[-1] <= C.REST_H:
            t_low = C.T - 1
    impact = t_low is not None
    bounce = False
    if rises:
        bounce = h[t_low + 1:].max() >= C.BOUNCE_MIN
    elif impact and t_low < C.T - 1:
        bounce = h[t_low + 1:].max() >= C.BOUNCE_MIN
    rest = h[-1] <= C.REST_H and h[-2] <= C.REST_H and abs(h[-1] - h[-2]) < C.REST_V
    ev = dict(fall=bool(fall), impact=bool(impact), rest=bool(rest))
    ev["bounce"] = bool(bounce) if ball else None
    ev["E"] = ev["fall"] and ev["impact"] and ev["rest"] and (bool(bounce) if ball else True)
    return ev


def judge(trk, cond, tau_R, dev):
    """trk from track_video (batch); cond (n,2,8). Returns list of per-clip dicts and per-slot video concepts."""
    n = cond.shape[0]
    ci = world.condition_info(cond)
    res = []
    fit_req = []   # (clip, slot, colour)
    for b in range(n):
        r = dict(fail=[])
        exp = {int(ci["col"][b, s]): s for s in range(2) if ci["pres"][b, s]}
        pres = trk["present"][b]                       # (T,4)
        # --- R
        R1 = (trk["resid"][b] <= tau_R).sum() >= C.T - 1
        ratio = trk["area"][b] / trk["nom"][b]
        R2 = bool(np.all((ratio[pres] >= C.AREA_RANGE[0]) & (ratio[pres] <= C.AREA_RANGE[1])))
        R3 = bool(np.all(trk["unexpl"][b] <= C.UNEXPLAINED_MAX))
        r["R"] = bool(R1 and R2 and R3)
        for nm, ok in (("R1_residual", R1), ("R2_area", R2), ("R3_unexplained", R3)):
            if not ok: r["fail"].append(nm)
        # --- C
        tracks = [k for k in range(4) if pres[:, k].sum() >= 8]
        Cok = set(tracks) == set(exp.keys())
        for k in tracks:
            if k in exp:
                s = exp[k]
                cat_maj = trk["cat"][b][pres[:, k], k].mean() >= 0.5
                side = 0 if trk["cx"][b][pres[:, k], k].mean() < 16 else 1
                Cok &= (cat_maj == bool(ci["ball"][b, s])) and side == s
        r["C"] = bool(Cok)
        if not Cok: r["fail"].append("C_adherence")
        # --- P parts not needing the fit
        P = {}
        unexp = [k for k in range(4) if k not in exp]
        P["appearance"] = not (any(pres[:, k].any() for k in unexp) or
                               any((trk["area_out"][b][:, k] >= C.DUP_AREA).any() and pres[:, k].any() for k in exp))
        dis = False; ident = False
        for k, s in exp.items():
            p = pres[:, k]
            if p.any() and not p.all():
                dis = True
                last = None
                for t in range(C.T):
                    if p[t]:
                        last = trk["cx"][b][t, k]
                    elif last is not None:
                        for j in unexp:
                            if pres[t, j] and abs(trk["cx"][b][t, j] - last) <= 4:
                                ident = True
            if p.sum() >= 6:
                cats = trk["cat"][b][:, k]
                early = cats[:6][p[:6]]; late = cats[10:][p[10:]]
                maj = cats[p].mean() >= 0.5
                if len(early) and len(late) and (early.mean() >= 0.5) != (late.mean() >= 0.5):
                    ident = True
                if (cats[p] != maj).sum() >= 3:
                    ident = True
        P["disappearance"] = not dis
        P["identity"] = not ident
        r["P_parts"] = P
        r["E_parts"] = {}
        r["objs"] = {}
        for k, s in exp.items():
            p = pres[:, k]
            if p.all():
                fit_req.append((b, s, k))
            if p.sum() >= 12:
                h = trk["h"][b][:, k].copy()
                if not p.all():
                    idx = np.arange(C.T); h = np.interp(idx, idx[p], h[p])
                r["E_parts"][s] = _events(h, bool(ci["ball"][b, s]))
            else:
                r["E_parts"][s] = dict(fall=False, impact=False, rest=False, bounce=False if ci["ball"][b, s] else None, E=False)
        res.append(r)
    # --- trajectory fit for objects present in every frame
    if fit_req:
        H = np.stack([trk["h"][b][:, k] for b, s, k in fit_req])
        fit = fit_traj(H, dev)
    for i, (b, s, k) in enumerate(fit_req):
        f = {key: float(fit[key][i]) for key in fit}
        h = trk["h"][b][:, k]
        x = trk["cx"][b][:, k]
        ball = bool(ci["ball"][b, s])
        moved = res[b]["E_parts"][s]["fall"] or (h[0] - h.min()) >= 1.0
        free = f["rms"] <= C.FIT_RMS and (not moved or abs(f["g"] - C.G) <= C.G_TOL * C.G)
        drift = (x.max() - x.min()) <= C.DRIFT_MAX
        pen = h.min() >= -C.PEN_MAX
        mv = np.nonzero(np.abs(h - h[0]) > 0.4)[0]
        hover = False
        if len(mv):
            for t in range(mv[0], C.T - 2):
                if (h[t:t + 3] > 2).all() and abs(h[t + 1] - h[t]) < 0.2 and abs(h[t + 2] - h[t + 1]) < 0.2:
                    hover = True
        if ball:
            reb = C.BALL_E_OK[0] <= f["e"] <= C.BALL_E_OK[1]
        else:
            reb = f["e"] ** 2 * f["h0"] < C.BLOCK_APEX_MAX
        P = res[b]["P_parts"]
        P.setdefault("free_fall", True); P.setdefault("drift", True); P.setdefault("penetration", True)
        P.setdefault("hover", True); P.setdefault("rebound", True)
        P["free_fall"] &= bool(free); P["drift"] &= bool(drift); P["penetration"] &= bool(pen)
        P["hover"] &= not hover; P["rebound"] &= bool(reb)
        f["x"] = float(x.mean()); f["cat"] = int(trk["cat"][b][:, k].mean() >= 0.5); f["col"] = k
        res[b]["objs"][s] = f
    for b, r in enumerate(res):
        P = r["P_parts"]
        for key in ("free_fall", "drift", "penetration", "hover", "rebound"):
            P.setdefault(key, None)
        exp_slots = [s for s in range(2) if ci["pres"][b, s]]
        missing = any(s not in r["objs"] for s in exp_slots)   # an expected object never seen in full
        vals = [v for v in P.values() if v is not None]
        if not r["R"]:
            r["P"] = None            # unreadable: undetermined
        elif not all(vals):
            r["P"] = False
        elif missing:
            r["P"] = None            # requested object absent: its physics is unobservable (C fails)
        else:
            r["P"] = True
        for key, v in P.items():
            if v is False: r["fail"].append("P_" + key)
        r["E"] = all(r["E_parts"][s]["E"] for s in exp_slots)
        for s in exp_slots:
            for key in ("fall", "impact", "bounce", "rest"):
                if r["E_parts"][s].get(key) is False: r["fail"].append(f"E_{key}")
        r["success"] = bool(r["R"] and r["C"] and r["P"] and r["E"])
    return res


def video_concepts(res, n):
    """Concept estimated from the video (per slot), for consistency comparisons."""
    out = []
    for b in range(n):
        out.append({s: res[b]["objs"][s] for s in res[b]["objs"]})
    return out


def l2_concepts(L2, dev):
    """Concept fitted from an L2 state (n,2,T,32,32) in [-1,1]. Returns list of {slot: fields} and presence (n,2)."""
    trk = track_L2(L2)
    n = L2.shape[0]
    pres_slot = trk["present"].sum(1) >= 8          # (n,2)
    req = [(b, s) for b in range(n) for s in range(2) if pres_slot[b, s]]
    out = [dict() for _ in range(n)]
    if req:
        H = np.stack([trk["h"][b][:, s] for b, s in req])
        fit = fit_traj(H, dev)
        for i, (b, s) in enumerate(req):
            f = {key: float(fit[key][i]) for key in fit}
            p = trk["present"][b][:, s]
            f["x"] = float(trk["cx"][b][p, s].mean()); f["cat"] = int(trk["cat"][b][p, s].mean() >= 0.5)
            out[b][s] = f
    return out, pres_slot


def concept_fields(z):
    """Decoded L3 as per-slot dicts (for comparisons)."""
    d = world.decode_concept(z)
    n = z.shape[0]
    return [{s: dict(pres=bool(d["pres"][b, s] > 0), cat=int(d["cat"][b, s] > 0), col=int(d["col"][b, s]),
                     x=float(d["x"][b, s]), h0=float(d["h0"][b, s]), tr=float(d["tr"][b, s]),
                     e=float(max(d["e"][b, s], 0)), timp=float(d["timp"][b, s]), trest=float(d["trest"][b, s]))
             for s in range(2)} for b in range(n)]


def e_agree(e1, h1, e2, h2):
    vis = lambda e, h: e * np.sqrt(2 * C.G * max(h, 0)) >= C.V_REST
    if not vis(e1, h1) and not vis(e2, h2):
        return True
    return abs(e1 - e2) <= C.TOL["e"]


FIELDS = ("pres", "cat", "x", "h0", "tr", "e", "timp", "trest")


def field_agreement(a, b):
    """a: concept-field dict (from L3); b: fit dict or None (absent). Returns dict field -> bool."""
    if not a["pres"] and b is None:
        return {f: True for f in FIELDS}
    if a["pres"] != (b is not None):
        return {f: False for f in FIELDS}
    return dict(pres=True, cat=a["cat"] == b["cat"], x=abs(a["x"] - b["x"]) <= C.TOL["x"],
                h0=abs(a["h0"] - b["h0"]) <= C.TOL["h0"], tr=abs(a["tr"] - b["tr"]) <= C.TOL["tr"],
                e=e_agree(a["e"], a["h0"], b["e"], b["h0"]),
                timp=abs(a["timp"] - b["timp"]) <= C.TOL["timp"], trest=abs(a["trest"] - b["trest"]) <= C.TOL["trest"])
