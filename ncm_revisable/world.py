"""Drop world 32: exact physics, concept encoding, renderer, concept checks K1-K5."""
import numpy as np
import torch
import config as C

TIMES = torch.arange(C.T, dtype=torch.float32)


def simulate(h0, tr, e, g, t=TIMES, kmax=30):
    """Bottom-edge height above the floor at times t. h0, tr, e, g broadcastable tensors (shape S).
    Returns h (S + (len(t),)), t_impact (S), t_rest (S)."""
    h0, tr, e, g = torch.broadcast_tensors(*[torch.as_tensor(a, dtype=torch.float32) for a in (h0, tr, e, g)])
    t = t.to(h0.device)
    ex = lambda a: a.unsqueeze(-1)
    tf = torch.sqrt(2 * h0.clamp(min=0) / g)
    timp = tr + tf
    tau = t - ex(tr)
    h = torch.where(tau <= 0, ex(h0), ex(h0) - 0.5 * ex(g) * tau ** 2)
    s = t - ex(timp)
    hb = torch.zeros_like(h)
    v = e * g * tf
    trest = timp.clone()
    active = torch.ones_like(v, dtype=torch.bool)
    for _ in range(kmax):
        bouncing = active & (v >= C.V_REST)
        if not bool(bouncing.any()):
            break
        dur = torch.where(bouncing, 2 * v / g, torch.zeros_like(v))
        inflight = ex(bouncing) & (s > 0) & (s <= ex(dur))
        hb = torch.where(inflight, ex(v) * s - 0.5 * ex(g) * s ** 2, hb)
        trest = trest + dur
        s = s - ex(dur)
        v = v * e
        active = bouncing
    h = torch.where(t - ex(timp) > 0, hb, h)
    return h, timp, trest


# ---------------------------------------------------------------- scenes
def _sample_objects(n, is_ball, rng):
    """Rejection-sample (h0, tr, e) for n objects."""
    h0 = np.zeros(n, np.float32); tr = np.zeros(n, np.float32); e = np.zeros(n, np.float32)
    todo = np.arange(n)
    while len(todo):
        m = len(todo)
        a = rng.uniform(*C.H0, m).astype(np.float32)
        b = rng.uniform(*C.TR, m).astype(np.float32)
        c = np.where(is_ball[todo], rng.uniform(*C.E_BALL, m), 0.0).astype(np.float32)
        _, _, trest = simulate(torch.from_numpy(a), torch.from_numpy(b), torch.from_numpy(c), C.G)
        ok = trest.numpy() <= C.REST_BY
        ok &= ~is_ball[todo] | (c ** 2 * a >= C.MIN_APEX)
        h0[todo[ok]] = a[ok]; tr[todo[ok]] = b[ok]; e[todo[ok]] = c[ok]
        todo = todo[~ok]
    return h0, tr, e


def sample_scenes(n, rng):
    """Dict of numpy arrays, slot-major (n, 2). Slot 0 = left lane, slot 1 = right lane."""
    two = rng.random(n) < C.P_TWO
    single_slot = rng.integers(0, 2, n)
    present = np.zeros((n, 2), bool)
    present[two] = True
    present[~two, single_slot[~two]] = True
    cols = np.stack([rng.permutation(4)[:2] for _ in range(n)])
    col = np.where(present, cols, -1)
    cat = np.where(present, (rng.random((n, 2)) < C.P_BALL).astype(int), -1)
    x = np.stack([rng.uniform(*C.LANES[k], n) for k in range(2)], 1).astype(np.float32)
    flat = present.reshape(-1)
    h0 = np.zeros(2 * n, np.float32); tr = np.zeros(2 * n, np.float32); e = np.zeros(2 * n, np.float32)
    idx = np.nonzero(flat)[0]
    a, b, c = _sample_objects(len(idx), cat.reshape(-1)[idx] == 1, rng)
    h0[idx], tr[idx], e[idx] = a, b, c
    sc = dict(present=present, cat=cat, col=col, x=x, h0=h0.reshape(n, 2), tr=tr.reshape(n, 2), e=e.reshape(n, 2))
    h, timp, trest = simulate(torch.from_numpy(sc["h0"]), torch.from_numpy(sc["tr"]), torch.from_numpy(sc["e"]), C.G)
    sc["h"] = h.numpy(); sc["timp"] = timp.numpy(); sc["trest"] = trest.numpy()
    return sc


# ---------------------------------------------------------------- encodings
def encode_concept(sc):
    n = sc["present"].shape[0]
    z = np.zeros((n, 2, C.D3), np.float32)
    p = sc["present"]
    z[..., 0] = np.where(p, 1, -1)
    z[..., 1] = np.where(p, np.where(sc["cat"] == 1, 1, -1), 0)
    for k in range(4):
        z[..., 2 + k] = np.where(p, np.where(sc["col"] == k, 1, -1), 0)
    z[..., 6] = np.where(p, (sc["x"] - 16) / 8, 0)
    z[..., 7] = np.where(p, (sc["h0"] - 12) / 4, 0)
    z[..., 8] = np.where(p, sc["tr"] - 1, 0)
    z[..., 9] = np.where(p, (sc["e"] - 0.3) / 0.3, 0)
    z[..., 10] = np.where(p, (sc["timp"] - 4) / 2, 0)
    z[..., 11] = np.where(p, (sc["trest"] - 7.5) / 5.5, 0)
    return z


def encode_cond(sc):
    n = sc["present"].shape[0]
    c = np.zeros((n, 2, C.DC), np.float32)
    p = sc["present"]
    c[..., 0] = np.where(p, 1, -1)
    c[..., 1] = np.where(p, np.where(sc["cat"] == 1, 1, -1), 0)
    for k in range(4):
        c[..., 2 + k] = np.where(p, np.where(sc["col"] == k, 1, -1), 0)
    c[:, 0, 6] = -1; c[:, 1, 6] = 1
    c[..., 7] = 1
    return c


def decode_concept(z):
    """z (n,2,12) numpy -> dict of raw fields and margins."""
    z = np.asarray(z, np.float32)
    col_sorted = np.sort(z[..., 2:6], -1)
    return dict(
        pres=z[..., 0], cat=z[..., 1], col=np.argmax(z[..., 2:6], -1),
        col_margin=col_sorted[..., -1] - col_sorted[..., -2],
        x=z[..., 6] * 8 + 16, h0=z[..., 7] * 4 + 12, tr=z[..., 8] + 1,
        e=z[..., 9] * 0.3 + 0.3, e_norm=z[..., 9],
        timp=z[..., 10] * 2 + 4, trest=z[..., 11] * 5.5 + 7.5)


def condition_info(cond):
    cond = np.asarray(cond)
    return dict(pres=cond[..., 0] > 0, ball=cond[..., 1] > 0, col=np.argmax(cond[..., 2:6], -1))


def k_checks(z, cond):
    """Per-slot K1-K5 (n,2) booleans and 'correct'. Uses only the condition and the concept itself."""
    d = decode_concept(z); ci = condition_info(cond)
    K1 = (np.sign(d["pres"]) == np.where(ci["pres"], 1, -1)) & (np.abs(d["pres"]) >= C.MARGIN_BIN)
    K2 = ((d["cat"] > 0) == ci["ball"]) & (np.abs(d["cat"]) >= C.MARGIN_BIN) & \
         (d["col"] == ci["col"]) & (d["col_margin"] >= C.MARGIN_COL)
    lo = np.array([C.LANES[0][0], C.LANES[1][0]])[None]; hi = np.array([C.LANES[0][1], C.LANES[1][1]])[None]
    K3 = (d["x"] >= lo - 0.5) & (d["x"] <= hi + 0.5)
    rng = lambda a, b: (a - 0.05 * (b - a), b + 0.05 * (b - a))
    h_lo, h_hi = rng(*C.H0); t_lo, t_hi = rng(*C.TR); e_lo, e_hi = rng(*C.E_BALL)
    K4 = (d["h0"] >= h_lo) & (d["h0"] <= h_hi) & (d["tr"] >= t_lo) & (d["tr"] <= t_hi) & \
         np.where(ci["ball"], (d["e"] >= e_lo) & (d["e"] <= e_hi), d["e_norm"] < -0.8)
    e_used = np.where(ci["ball"], np.clip(d["e"], 0, 0.95), 0.0)
    _, ti, trs = simulate(torch.from_numpy(d["h0"]), torch.from_numpy(d["tr"]),
                          torch.from_numpy(e_used.astype(np.float32)), C.G)
    K5 = (np.abs(d["timp"] - ti.numpy()) <= 0.5) & (np.abs(d["trest"] - trs.numpy()) <= 0.5)
    pres = ci["pres"]
    K2 = np.where(pres, K2, True); K3 = np.where(pres, K3, True)
    K4 = np.where(pres, K4, True); K5 = np.where(pres, K5, True)
    correct = K1 & K2 & K3 & K4 & K5
    return dict(K1=K1, K2=K2, K3=K3, K4=K4, K5=K5, correct=correct)


# ---------------------------------------------------------------- renderer
_SUB = None


def coverage(cx, cy, is_ball):
    """cx, cy, is_ball: tensors of shape S. Returns coverage maps S + (32, 32) via 4x4 supersampling."""
    dev = cx.device
    sub = (torch.arange(4 * C.W, device=dev, dtype=torch.float32) + 0.5) / 4
    shp = cx.shape
    cx = cx.reshape(-1, 1, 1); cy = cy.reshape(-1, 1, 1); b = is_ball.reshape(-1, 1, 1)
    out = []
    for i in range(0, cx.shape[0], 4096):
        dx = sub.view(1, 1, -1) - cx[i:i + 4096]
        dy = sub.view(1, -1, 1) - cy[i:i + 4096]
        ball = ((dx ** 2 + dy ** 2) <= C.HALF ** 2).float().view(-1, C.H, 4, C.W, 4).mean((2, 4))
        # block: exact area coverage (product of 1-D overlaps), no supersampling quantisation
        px = torch.arange(C.W, device=dev, dtype=torch.float32)
        ox = (torch.minimum(px + 1, cx[i:i + 4096] + C.HALF) - torch.maximum(px, cx[i:i + 4096] - C.HALF)).clamp(0, 1)
        oy = (torch.minimum(px.view(1, -1, 1) + 1, cy[i:i + 4096] + C.HALF) -
              torch.maximum(px.view(1, -1, 1), cy[i:i + 4096] - C.HALF)).clamp(0, 1)
        blk = oy * ox                                                       # (m,32,32)
        out.append(torch.where(b[i:i + 4096], ball, blk))
    return torch.cat(out).view(*shp, C.H, C.W)


def background(dev):
    bg = torch.full((3, C.H, C.W), C.BG, device=dev)
    bg[:, int(C.FLOOR):, :] = C.FLOORC
    return bg


def render(present, cat, col, x, h, dev):
    """Per-frame arrays (n, K, T): present bool, cat (1 ball), col int, x, h (bottom height).
    Returns video (n, 3, T, 32, 32) in [0,1] and coverage (n, K, T, 32, 32)."""
    present = torch.as_tensor(present, device=dev).bool()
    cat = torch.as_tensor(cat, device=dev)
    col = torch.as_tensor(col, device=dev).long()
    x = torch.as_tensor(x, device=dev, dtype=torch.float32)
    h = torch.as_tensor(h, device=dev, dtype=torch.float32)
    cy = C.FLOOR - h - C.HALF
    a = coverage(x, cy, cat == 1) * present[..., None, None].float()       # (n,K,T,32,32)
    pal = torch.from_numpy(C.PALETTE).to(dev)
    rgb = pal[col.clamp(min=0)]                                           # (n,K,T,3)
    bg = background(dev)                                                  # (3,32,32)
    img = bg[None, :, None] * (1 - a.sum(1))[:, None]                     # (n,3,T,32,32)
    img = img + torch.einsum("nktyx,nktc->nctyx", a, rgb)
    return img.clamp(0, 1), a


def render_scenes(sc, dev):
    """Clean render of scenes from sample_scenes. Returns L1 (n,3,T,32,32) in [-1,1], L2 (n,2,T,32,32) in [-1,1]."""
    n = sc["present"].shape[0]
    rep = lambda a: np.repeat(np.asarray(a)[..., None], C.T, -1)
    img, a = render(rep(sc["present"]), rep(sc["cat"]), rep(sc["col"]), rep(sc["x"]), sc["h"], dev)
    return img * 2 - 1, a * 2 - 1


def batch_tensors(sc, dev):
    L1, L2 = render_scenes(sc, dev)
    L3 = torch.from_numpy(encode_concept(sc)).to(dev)
    cond = torch.from_numpy(encode_cond(sc)).to(dev)
    return cond, L3, L2, L1
