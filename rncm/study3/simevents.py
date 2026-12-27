"""Study 3 event variables from the simulator (MECHANISM.md 3.4.1 as revised by review 2, criticism 5).

Event. For a context, the target digit d* is the digit whose FIRST future wall draw happens at a wall check t* in
[T_LO, T_HI] = [6, 11] (both: the earlier; tie: digit 0). Its outcome is the velocity after the bounce, one of 36 cells:
|away| in {1..4} x along in {-4..4}, class = 9 (|away| - 1) + (along + 4). simcoupled.simulate draws it uniformly (4 x 9
equiprobable cells of (u0, u1)). Everything before t* is deterministic given the context, so t*, the wall and the contact
position are functions of the context; selecting contexts on them leaves the outcome law untouched.

Observable classes. What a video shows is the target's positions in the window t*+1 .. t*+W (W = 3), truncated at a new
wall contact (inclusive: the clamped contact position is deterministic, what follows depends on a new draw). Two cells
whose truncated position signatures are identical are indistinguishable and form one class (rapid subsequent bounces
merge cells; at a corner the x-wall draw overrides the y-wall draw, simcoupled.simulate). The law of a class is
(number of cells) / 36. `signatures()` derives the classes by running the real simulator on every cell.

Primary pool (dev3ev): contexts additionally need a non-corner contact whose along-wall coordinate lies in BAND = [12, 19],
so that no cell reaches another wall within W frames: all 36 cells are distinct classes with full-length signatures and
the law is exactly uniform (verified: tests/test_simevents.py, and verify_law() on 10^5 simulated contexts).

Readout (generated video). Locator detections -> legal-graph tracking (evalmetrics) -> target positions p_4..p_14.
  invalid (reason 1) if the pre-bounce path (frames 5..t*, deterministic) deviates by > TOL_EV px in some frame;
  invalid (reason 2) if no class signature fits within TOL_EV px in every window frame;
  otherwise the class with the longest fitting signature, then the smallest mean squared error;
  invalid (reason 3) if the target glyph is absent: mean own-glyph cosine at frames t*..t*+W below TAU_PRESENT.
TOL_EV and TAU_PRESENT are calibrated on mcal3 simulator videos only (calibrate_readout), and the readout is validated on
degraded videos (degrade) and on tokenizer reconstructions (gate G7) before any comparison.
"""
import os, pickle, sys
import numpy as np
import torch

S3 = os.path.dirname(os.path.abspath(__file__))
RNCM = os.path.dirname(S3)
for p in (RNCM, os.path.join(RNCM, "tools"), S3):
    if p not in sys.path:
        sys.path.insert(0, p)
import simcoupled as S  # noqa: E402
import s3splits  # noqa: E402


def _pin_study3_gates():
    """models.py / simcoupled.py / evalmetrics.py put ncm_bidir/ first on sys.path, and ncm_bidir has its own gates.py:
    a later `import gates` would load THAT module. Pin study3/gates.py under the name 'gates' for every Study 3 script."""
    import importlib.util
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gates.py")
    m = sys.modules.get("gates")
    if m is not None and os.path.abspath(getattr(m, "__file__", "")) == os.path.abspath(here):
        return m
    spec = importlib.util.spec_from_file_location("gates", here)
    m = importlib.util.module_from_spec(spec)
    sys.modules["gates"] = m
    spec.loader.exec_module(m)
    return m


_pin_study3_gates()

T_LO, T_HI = 6, 11
W = 3
BAND = (12, 19)
N_CELL = 36
LIM = S.LIM
TOL_EV = None          # set by calibrate_readout (mcal3), frozen in results/s3/readout_calibration.json
TAU_PRESENT = None
CAL_PATH = os.path.join(RNCM, "results", "s3", "readout_calibration.json")
INVALID = -1


def load_calibration():
    global TOL_EV, TAU_PRESENT
    import json
    if os.path.exists(CAL_PATH):
        c = json.load(open(CAL_PATH, encoding="utf-8"))
        TOL_EV, TAU_PRESENT = c["tol_ev"], c["tau_present"]
    return TOL_EV, TAU_PRESENT


# ------------------------------------------------------------------------------------------------ context geometry
def first_draws(state4):
    """state4 (n, 2, 4) before frame 4's wall check -> dict of (n, 2) arrays: t (first future draw time, -1 none in 4..14),
    corner (two draws at t), wall (0 y-lo, 1 y-hi, 2 x-lo, 3 x-hi: the decisive wall), contact (x, y) at t, along
    (contact coordinate along the decisive wall)."""
    n = len(state4)
    U = np.full((n, 2, S.KMAX, 2), 0.5)
    r = S.simulate(state4, U, 11, t0=4)
    evt = r["evt"]
    t = evt[:, :, 0]
    corner = (evt[:, :, 1] == t) & (t >= 0)
    sx, sy, dx, dy = [state4[..., j] for j in range(4)]
    tt = np.where(t >= 0, t - 4, 0)
    px, py = sx + tt * dx, sy + tt * dy                       # pre-check position at frame t
    xwall = (px < 0) | (px >= LIM)
    wall = np.where(xwall, np.where(px < 0, 2, 3), np.where(py < 0, 0, 1))
    pos_t = r["pos"][np.arange(n)[:, None], np.clip(tt, 0, 10), np.arange(2)[None]]   # (n, 2, 2) clamped contact
    along = np.where(xwall, pos_t[..., 1], pos_t[..., 0])
    return dict(t=t, corner=corner, wall=wall, contact=pos_t, along=along)


def target_digit(fd):
    """(n,) target digit (-1 if none) and its t*."""
    ok = (fd["t"] >= T_LO) & (fd["t"] <= T_HI)
    t = np.where(ok, fd["t"], 99)
    d = np.where(t[:, 1] < t[:, 0], 1, 0)
    has = ok.any(1)
    return np.where(has, d, -1), np.where(has, t[np.arange(len(t)), d], -1)


def primary_ok(fd, d, ts):
    """context-only selection of the primary pool: target exists, contact not a corner, along-wall coordinate in BAND."""
    i = np.arange(len(d))
    dd = np.clip(d, 0, 1)
    return (d >= 0) & ~fd["corner"][i, dd] & (fd["along"][i, dd] >= BAND[0]) & (fd["along"][i, dd] <= BAND[1])


def cell_class(wall, i_u0, j_u1):
    """class index of cell (i = floor(4 u0), j = floor(9 u1)) drawn at `wall` (lo walls: away = 1 + i; hi: away = -4 + i)."""
    away = np.where(np.isin(wall, (0, 2)), i_u0 + 1, 4 - i_u0)
    return 9 * (away - 1) + j_u1


def signatures(state4_i, d, t_star, seed=0):
    """Enumerate the 36 cells of the decisive draw of digit d with the real simulator. -> dict(pre (t*-4, 2) positions at
    frames 5..t*, classes: list of dict(cells [class ids], sig (L, 2), L), cell_to_class (36,) index into classes,
    law (n_classes,))."""
    rng = np.random.default_rng(seed)
    st = np.repeat(state4_i[None], N_CELL, 0)
    U = rng.random((N_CELL, 2, S.KMAX, 2))                       # later draws: arbitrary (they never reach the window)
    fd = first_draws(state4_i[None])
    k_dec = 1 if fd["corner"][0, d] else 0
    wall = int(fd["wall"][0, d])
    ii, jj = np.meshgrid(np.arange(4), np.arange(9), indexing="ij")
    ii, jj = ii.ravel(), jj.ravel()
    U[np.arange(N_CELL), d, k_dec] = np.stack([(ii + 0.5) / 4, (jj + 0.5) / 9], 1)
    r = S.simulate(st, U, 11, t0=4)
    cls = cell_class(wall, ii, jj)
    off = t_star - 4
    pre = r["pos"][0, 1:off + 1, d].astype(float)
    assert all(np.array_equal(r["pos"][k, :off + 1, d], r["pos"][0, :off + 1, d]) for k in range(N_CELL)), "pre path differs"
    groups = {}
    for k in range(N_CELL):
        times = r["evt"][k, d]
        later = times[(times > t_star)]
        L = W if len(later) == 0 else int(min(W, later.min() - t_star))
        sig = tuple(map(tuple, r["pos"][k, off + 1:off + 1 + L, d].tolist()))
        # continuation (readout v2.1): the deterministic straight path after the window, frames t*+W+1 .. up to the
        # next contact (exclusive) or frame 14; checked for legality, not used for the class
        nxt = int(later.min()) if len(later) else 15
        cont = tuple(map(tuple, r["pos"][k, off + 1 + W:max(off + 1 + W, nxt - 4), d].tolist())) if L == W else ()
        g = groups.setdefault(sig, dict(cells=[], cont=cont))
        assert g["cont"] == cont, "identical signatures with different continuations"
        g["cells"].append(int(cls[k]))
    classes = [dict(cells=sorted(v["cells"]), sig=np.array(k, float), L=len(k), cont=np.array(v["cont"], float).reshape(-1, 2),
                    Lc=len(v["cont"])) for k, v in groups.items()]
    classes.sort(key=lambda c: c["cells"][0])
    c2c = np.zeros(N_CELL, int)
    for ci, c in enumerate(classes):
        c2c[c["cells"]] = ci
    law = np.array([len(c["cells"]) / N_CELL for c in classes])
    return dict(pre=pre, classes=classes, cell_to_class=c2c, law=law, wall=wall, corner=bool(k_dec), d=int(d), t=int(t_star))


# ------------------------------------------------------------------------------------------------ pools
class EventPool:
    """EvalSet-compatible pool (frames, pos (n, 11, 2, 2) frames 4..14, glyphs, labels, state4, cnt4, graphs, det) plus
    ev[i] = signatures() of context i and true_cell / true_class of the recorded video."""


def build_pool(name, seed, n, mode="primary", chunk=4096):
    """mode primary: dev3ev rules. 'corner': target contact is a corner. 'rapid': the recorded outcome makes a new wall
    contact within W frames (selected on the outcome: readout validation only, never a law test)."""
    p = os.path.join(RNCM, "runs", "evalsets", f"{name}_{seed}_{n}_{mode}.pkl")
    if os.path.exists(p):
        with open(p, "rb") as f:
            e = pickle.load(f)
        if "Lc" not in e.ev[0]["classes"][0]:                          # pool cached before readout v2.1: add continuations
            ev = [signatures(e.state4[i], int(e.target[i]), int(e.t_star[i]), seed=i) for i in range(e.n)]
            for i in range(e.n):
                assert ev[i]["cell_to_class"][e.true_cell[i]] == e.true_class[i] and len(ev[i]["classes"]) == len(e.ev[i]["classes"])
            e.ev = ev
            with open(p + ".tmp", "wb") as f:
                pickle.dump(e, f)
            os.replace(p + ".tmp", p)
        return e
    rng = np.random.default_rng(seed)
    bank, lab = S.digits(False)
    keep = dict(ids=[], st=[], U=[])
    while sum(len(a) for a in keep["ids"]) < n:
        ids = S.sample_ids(rng, chunk, lab, "train"); st = S.sample_state(rng, chunk); U = rng.random((chunk, 2, S.KMAX, 2))
        st4 = S.simulate(st, U, 4)["state"]
        fd = first_draws(st4)
        d, ts = target_digit(fd)
        i = np.arange(chunk); dd = np.clip(d, 0, 1)
        if mode == "primary":
            ok = primary_ok(fd, d, ts)
        elif mode == "corner":
            ok = (d >= 0) & fd["corner"][i, dd]
        elif mode == "rapid":
            r = S.simulate(st, U, S.T_ALL)
            ev = r["evt"][i, dd]                                       # (chunk, KMAX) draw times of the target
            nxt = np.where(ev > ts[:, None], ev, 99).min(1)
            ok = (d >= 0) & ~fd["corner"][i, dd] & (nxt - ts <= W)
        else:
            raise ValueError(mode)
        keep["ids"].append(ids[ok]); keep["st"].append(st[ok]); keep["U"].append(U[ok])
    ids, st, U = (np.concatenate(keep[k])[:n] for k in ("ids", "st", "U"))
    e = EventPool()
    g = bank[ids].astype(np.float32) / 255.0
    ctx = S.simulate(st, U, 4)
    full = S.simulate(st, U, S.T_ALL, g)
    e.state4, e.cnt4 = ctx["state"], ctx["cnt"]
    e.frames = torch.from_numpy(full["frames"])
    e.pos = torch.from_numpy(full["pos"][:, 4:]).float()
    e.glyphs, e.labels = torch.from_numpy(g), torch.from_numpy(lab[ids])
    e.n, e.seed, e.mode, e.name = n, seed, mode, name
    e.U = U
    fd = first_draws(e.state4)
    e.target, e.t_star = target_digit(fd)
    e.ev = [signatures(e.state4[i], int(e.target[i]), int(e.t_star[i]), seed=i) for i in range(n)]
    # the recorded video's outcome: decisive draw index = cnt4 (+1 at a corner)
    e.true_cell = np.zeros(n, int); e.true_class = np.zeros(n, int)
    for i in range(n):
        d = int(e.target[i]); k = int(e.cnt4[i, d]) + (1 if e.ev[i]["corner"] else 0)
        u = U[i, d, k]
        e.true_cell[i] = int(cell_class(e.ev[i]["wall"], int(u[0] * 4), int(u[1] * 9)))
        e.true_class[i] = int(e.ev[i]["cell_to_class"][e.true_cell[i]])
    e.refs = None; e.sim_samples = None
    e.graphs = S.EvalSet._graphs_chunked(e)
    e.det = torch.tensor([[[t <= gr["first_bounce"] for gr in e.graphs[i]] for t in range(11)] for i in range(n)])
    with open(p + ".tmp", "wb") as f:
        pickle.dump(e, f)
    os.replace(p + ".tmp", p)
    return e


def dev3ev(n=512):
    return build_pool("dev3ev", s3splits.seed("dev3ev"), n, "primary")


def dev3t(n=512):
    """fresh event contexts of amendment S3-A (same selection rules as dev3ev); built only after S3-A is approved."""
    return build_pool("dev3t", s3splits.seed("dev3t"), n, "primary")


def p3_pool(name="dev3ev"):
    return dict(dev3ev=dev3ev, dev3t=dev3t)[name](512)


def mcal3(n=2048, mode="primary"):
    return build_pool(f"mcal3{mode}", s3splits.seed("mcal3") + {"primary": 0, "corner": 1, "rapid": 2}[mode], n, mode)


# ------------------------------------------------------------------------------------------------ readout
def window_errors(track_t, ev):
    """track_t (S, 11, 2) target positions frames 4..14 -> pre max error (S,), per class (S, C) max error and mse."""
    off = ev["t"] - 4
    pre = np.linalg.norm(track_t[:, 1:off + 1] - ev["pre"][None], axis=-1).max(1) if off >= 1 else np.zeros(len(track_t))
    C = len(ev["classes"])
    mx, ms = np.full((len(track_t), C), np.inf), np.full((len(track_t), C), np.inf)
    for c, cl in enumerate(ev["classes"]):
        e = np.linalg.norm(track_t[:, off + 1:off + 1 + cl["L"]] - cl["sig"][None], axis=-1)
        mx[:, c], ms[:, c] = e.max(1), (e ** 2).mean(1)
    return pre, mx, ms


def read_events(track_t, ev, own_cos=None, tol=None, tau=None):
    """-> (S,) class index into ev['classes'] (or -1), (S,) reason (0 valid, 1 pre-bounce, 2 no class, 3 target absent).
    own_cos: (S,) mean own-glyph cosine of the target at frames t*..t*+W (None: presence not checked)."""
    tol = TOL_EV if tol is None else tol
    tau = TAU_PRESENT if tau is None else tau
    if tol is None:
        raise RuntimeError("readout tolerance not calibrated (calibrate_readout)")
    track_t = np.asarray(track_t, float)
    pre, mx, ms = window_errors(track_t, ev)
    Ls = np.array([c["L"] for c in ev["classes"]])
    fit = mx <= tol
    score = np.where(fit, -Ls[None] * 1e6 + ms, np.inf)           # longest fitting signature first, then smallest mse
    best = score.argmin(1)
    reason = np.zeros(len(track_t), int)
    reason[~fit.any(1)] = 2
    reason[pre > tol] = 1
    if own_cos is not None and tau is not None:
        reason[(reason == 0) & (np.asarray(own_cos) < tau)] = 3
    return np.where(reason == 0, best, INVALID), reason


def own_cos_window(frames10, tpos10, glyphs, d, t_star):
    """frames10 (S, 10, 64, 64) generated frames 5..14, tpos10 (S, 10, 2, 2) tracked positions frames 5..14, glyphs
    (S, 2, 32, 32) -> (S,) mean own cosine of digit d over frames t*..t*+W."""
    import metrics as M
    own, _, _, _ = M.identity_evidence(frames10, tpos10, glyphs)
    a = t_star - 5
    return own[:, a:a + W + 1, d].mean(1).numpy()


def class_to_cell_set(ev, c):
    return ev["classes"][c]["cells"] if c >= 0 else []


# ------------------------------------------------------------------------------------------------ degradations
def _blur(fr, sigma=1.0):
    k = np.exp(-0.5 * (np.arange(-3, 4) / sigma) ** 2); k = torch.tensor(k / k.sum(), dtype=torch.float32)
    x = fr.reshape(-1, 1, 64, 64)
    x = torch.nn.functional.conv2d(x, k.view(1, 1, 1, 7), padding=(0, 3))
    x = torch.nn.functional.conv2d(x, k.view(1, 1, 7, 1), padding=(3, 0))
    return x.view(fr.shape)


def degrade(pool, idx, kind, seed=0):
    """Degraded versions of the recorded videos of contexts idx (frames 5..14, (n, 10, 64, 64)) and whether the event is
    legal by construction. kinds:
      legal:   blur (Gaussian sigma 1 px), contrast_noise (0.7 x + N(0, 0.05^2), clipped)
      invalid: missing_target (target removed from frame t* on), teleport (target +6 px along the wall from t*+2),
               early_bounce (the bounce happens 2 frames early: pre-bounce path wrong), frozen (target stops at the
               contact point), rebounce (target's along-velocity reverses at t*+2 without a wall: a rapid second bounce
               the primary geometry rules out), blend (two different outcomes superimposed at half intensity: mean of
               futures)."""
    import metrics as M
    rng = np.random.default_rng(seed)
    idx = np.asarray(idx)
    fr = pool.frames[idx, 5:].float()
    if kind == "blur":
        return _blur(fr).clamp(0, 1), True
    if kind == "contrast_noise":
        g = torch.Generator().manual_seed(seed)
        return (0.7 * fr + 0.05 * torch.randn(fr.shape, generator=g)).clamp(0, 1), True
    pos = pool.pos[idx, 1:].clone().numpy()                      # (n, 10, 2, 2) frames 5..14
    gl = pool.glyphs[idx]
    out_pos, w = [], None
    for r, i in enumerate(idx):
        d, t = int(pool.target[i]), int(pool.t_star[i])
        ev = pool.ev[i]
        a = t - 5                                                  # index of frame t* in frames 5..14
        p = pos[r].copy()
        axis = 1 if ev["wall"] in (0, 1) else 0                    # coordinate across the wall
        along = 1 - axis
        if kind == "missing_target":
            pass                                                   # rendered without the target glyph (below)
        elif kind == "teleport":
            p[a + 2:, d, along] += 6 * (1 if p[a, d, along] < 16 else -1)
        elif kind == "early_bounce":
            # the across-wall coordinate turns at t*-2 instead of t* (reflected about frame t*-2); along-wall motion and
            # the post-bounce displacements are kept. Pre-bounce deviation: 2 |v_across| at t*-1, 4 |v_across| at t*.
            q = pool.pos[i, :, d].numpy().astype(float)            # frames 4..14
            v = q[t - 5] - q[t - 6]                                 # pre-bounce velocity (frames t*-2 -> t*-1; t* >= 6)
            lin = lambda f: q[t - 5] + (f - (t - 1)) * v            # noqa: E731  unclamped pre-bounce line
            for f in (t - 1, t):
                p[f - 5, d, axis] = lin(2 * (t - 2) - f)[axis]
            p[a + 1:, d] = p[a, d] + (pos[r, a + 1:, d] - pos[r, a, d])
        elif kind == "frozen":
            p[a + 1:, d] = p[a, d]
        elif kind == "rebounce":
            v = pos[r, a + 1, d] - pos[r, a, d]
            for j in range(a + 2, 10):
                p[j, d, along] = p[j - 1, d, along] - v[along]
                p[j, d, axis] = pos[r, j, d, axis]
            if abs(v[along]) == 0:
                p[a + 2:, d, along] += 5
        elif kind == "blend":
            ev_ = pool.ev[i]
            alt = [c for c in range(len(ev_["classes"])) if c != pool.true_class[i]]
            c2 = ev_["classes"][alt[rng.integers(len(alt))]]
            q = p.copy()
            q[a + 1:a + 1 + c2["L"], d] = c2["sig"]
            if c2["L"] == W and a + 1 + W < 10:
                v2 = c2["sig"][-1] - c2["sig"][-2]
                for j in range(a + 1 + W, 10):
                    q[j, d] = q[j - 1, d] + v2
            out_pos.append((p, q)); continue
        else:
            raise ValueError(kind)
        out_pos.append((p, None))
    P = torch.tensor(np.stack([o[0] for o in out_pos]), dtype=torch.float32)
    f = M._render(gl, P.round())
    if kind == "missing_target":
        f = torch.stack([_render_one(gl[r], P[r], keep=1 - int(pool.target[i])) for r, i in enumerate(idx)])
    if kind == "blend":
        Q = torch.tensor(np.stack([o[1] for o in out_pos]), dtype=torch.float32)
        f = torch.stack([_render_blend(gl[r], P[r], Q[r], int(pool.target[i])) for r, i in enumerate(idx)])
    return f.clamp(0, 1), False


def _render_one(glyph2, pos10, keep):
    import metrics as M
    g = glyph2.clone()
    g[1 - keep] = 0
    return M._render(g[None], pos10[None].round().clamp(0, 32))[0]


def _render_blend(glyph2, p, q, d):
    """other digit at full intensity; target at half intensity on both paths."""
    import metrics as M
    g = glyph2.clone()
    o = 1 - d
    base = _render_one(glyph2, p, o)
    gd = torch.zeros_like(g); gd[d] = g[d] * 0.5
    a = M._render(gd[None], p[None].round().clamp(0, 32))[0]
    b = M._render(gd[None], q[None].round().clamp(0, 32))[0]
    return (base + a + b).clamp(0, 1)


INVALID_KINDS = ("missing_target", "teleport", "early_bounce", "frozen", "rebounce", "blend")
LEGAL_KINDS = ("blur", "contrast_noise")


# ------------------------------------------------------------------------------------------------ pipeline helpers
_LOC = {}


@torch.no_grad()
def detect(frames, device=None, bs=1024):
    """frames (n, k, 10, 64, 64) in [0, 1] -> (n, k, 10, 2, 2) locator detections on CPU (any device)."""
    import evalmetrics as E
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device not in _LOC:
        _LOC[device] = E.locator().to(device).eval()
    loc = _LOC[device]
    n, k, T = frames.shape[:3]
    f = frames.reshape(-1, 64, 64)
    out = [loc(f[i:i + bs].to(device).float()).float().cpu() for i in range(0, len(f), bs)]
    return torch.cat(out).view(n, k, T, 2, 2)


def track(pool, idx, det):
    """det (n, k, 10, 2, 2) for contexts idx -> legal-graph tracked positions (n, k, 11, 2, 2), frames 4..14."""
    import metrics as M
    idx = np.asarray(idx)
    n, k = det.shape[:2]
    p4 = pool.pos[idx, 0][:, None, None].expand(-1, k, -1, -1, -1)
    raw = torch.cat([p4, det], 2).reshape(n * k, 11, 2, 2)
    start = pool.pos[idx, 0][:, None].expand(-1, k, -1, -1).reshape(-1, 2, 2)
    gk = [pool.graphs[i] for i in idx for _ in range(k)]
    return M.track_legal(raw, start, gk).view(n, k, 11, 2, 2)


def readout(pool, idx, frames, det=None, device=None, tol=None, tau=None):
    """frames (n, k, 10, 64, 64) generated frames 5..14 for contexts idx (k samples each). -> dict of (n, k) arrays:
    cls (index into pool.ev[i]['classes'], -1 invalid), cell (representative cell, the smallest in the class; -1),
    reason, own_cos, and tracked (n, k, 11, 2, 2)."""
    idx = np.asarray(idx)
    n, k = frames.shape[:2]
    det = detect(frames, device) if det is None else det
    tp = track(pool, idx, det)
    cls = np.full((n, k), INVALID); reason = np.zeros((n, k), int); oc = np.zeros((n, k)); cell = np.full((n, k), INVALID)
    for r, i in enumerate(idx):
        d, t = int(pool.target[i]), int(pool.t_star[i])
        ow = own_cos_window(frames[r].float(), tp[r, :, 1:], pool.glyphs[i][None].expand(k, -1, -1, -1), d, t)
        c, rs = read_events(tp[r, :, :, d].numpy(), pool.ev[i], ow, tol, tau)
        cls[r], reason[r], oc[r] = c, rs, ow
        cell[r] = [pool.ev[i]["classes"][x]["cells"][0] if x >= 0 else INVALID for x in c]
    return dict(cls=cls, cell=cell, reason=reason, own_cos=oc, tracked=tp)


def calibrate_readout(pool, idx, device=None, q_tol=0.995, q_tau=0.005, floor=1.5):
    """TOL_EV = max(floor, q_tol quantile of the per-video max target error over the pre-bounce and window frames, true
    class signature, locator + tracking on the TRUE frames); TAU_PRESENT = q_tau quantile of the mean own cosine.
    Simulator videos only (mcal3)."""
    idx = np.asarray(idx)
    fr = pool.frames[idx, 5:][:, None].float()
    det = detect(fr, device)
    tp = track(pool, idx, det)
    errs, ocs = [], []
    for r, i in enumerate(idx):
        d, t = int(pool.target[i]), int(pool.t_star[i])
        ev = pool.ev[i]
        pre, mx, _ = window_errors(tp[r, :, :, d].numpy(), ev)
        errs.append(max(float(pre[0]), float(mx[0, pool.true_class[i]])))
        ocs.append(float(own_cos_window(fr[r], tp[r, :, 1:], pool.glyphs[i][None], d, t)[0]))
    errs, ocs = np.array(errs), np.array(ocs)
    return dict(tol_ev=float(max(floor, np.quantile(errs, q_tol))), tau_present=float(np.quantile(ocs, q_tau)),
                err_quantiles={str(q): float(np.quantile(errs, q)) for q in (0.5, 0.9, 0.99, 0.995, 1.0)},
                own_cos_quantiles={str(q): float(np.quantile(ocs, q)) for q in (0.0, 0.005, 0.01, 0.5)}, n=len(idx))


# ------------------------------------------------------------------------------------------------ glyph-fit readout (v2)
# Review-2 validation showed the learned locator + legal tracking is too coarse for 1-px outcome classes (true frames:
# locator per-frame error q99 4.7 px, tracked q99 7.8 px with digit swaps; accuracy 0.88). Readout v2 estimates the target
# position by ANALYSIS BY SYNTHESIS with the known glyphs: in every frame 5 .. t*+W the target glyph is rendered at each
# candidate integer position (the deterministic pre-bounce position +-R_PRE; the bounding box of every class signature
# +-R_WIN), together with the other digit at its own best fit (+-R_OTHER around its locator-tracked position), with the
# simulator's additive clipped rendering, and the candidate with the smallest squared residual is kept (two alternating
# rounds). Positions are then read as before with TOL_FIT; presence = relative residual reduction from rendering the
# target, mean over frames t*..t*+W, >= RHO_PRESENT.
R_PRE, R_WIN, R_OTHER = 2, 2, 2   # a best fit on the +-2 boundary is already > TOL_FIT away: invalid either way
TOL_FIT = 1.5            # px, fixed a priori: one-pixel jitter in both coordinates (sqrt 2) passes, a 2-px error does not
RHO_PRESENT = None       # calibrated (rule: 0.5% quantile on reconstructions of mcal3 videos, frozen before sampling)


def _boxes(ev, t_star):
    """per frame 5..t*+W: (C_t, 2) candidate integer positions of the target."""
    out = []
    for f in range(5, t_star + 1):
        p = ev["pre"][f - 5]
        xs, ys = np.meshgrid(np.arange(-R_PRE, R_PRE + 1), np.arange(-R_PRE, R_PRE + 1), indexing="ij")
        out.append(np.stack([p[0] + xs.ravel(), p[1] + ys.ravel()], 1))
    for j in range(1, W + 1):
        pts = np.array([c["sig"][j - 1] for c in ev["classes"] if c["L"] >= j])
        lo, hi = pts.min(0) - R_WIN, pts.max(0) + R_WIN
        xs, ys = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
        out.append(np.stack([xs.ravel(), ys.ravel()], 1))
    for m in range(1, max([c.get("Lc", 0) for c in ev["classes"]] + [0]) + 1):          # continuation frames (v2.1)
        pts = np.array([c["cont"][m - 1] for c in ev["classes"] if c.get("Lc", 0) >= m])
        lo, hi = pts.min(0) - R_WIN, pts.max(0) + R_WIN
        xs, ys = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
        out.append(np.stack([xs.ravel(), ys.ravel()], 1))
    # positions outside the simulator's range [0, LIM - 1] would be clamped by the renderer and tie with the wall
    return [np.unique(np.clip(b, 0, LIM - 1), axis=0) for b in out]


def _render_dev(glyphs, pos):
    """metrics._render on any device (same arithmetic: additive scatter of the two glyphs at integer top-left
    positions clamped to [0, 32], clipped at 1). metrics._render builds its index on the CPU (GPU fix, S3-0 smoke)."""
    N, T = pos.shape[:2]
    dv = pos.device
    p = pos.round().long().clamp(0, 64 - 32)
    out = torch.zeros(N, T, 64 * 64, device=dv)
    ar = torch.arange(32, device=dv)
    g = glyphs.to(dv).float()
    for d in range(2):
        idx = ((p[:, :, d, 1, None] + ar)[..., :, None] * 64 + (p[:, :, d, 0, None] + ar)[..., None, :]).reshape(N, T, -1)
        out.scatter_add_(2, idx, g[:, None, d].reshape(N, 1, -1).expand(-1, T, -1))
    return out.view(N, T, 64, 64).clamp(0, 1)


def _render_pair(gl_t, gl_o, pt, po):
    """gl_t, gl_o (N, 32, 32); pt, po (N, C, 2) integer positions -> (N, C, 64, 64) clip(target + other)."""
    import metrics as M
    N, Cn = pt.shape[:2]
    g = torch.stack([gl_t, gl_o], 1)                                   # N, 2, 32, 32
    pos = torch.stack([pt, po], 2).float()                             # N, C, 2, 2
    return _render_dev(g, pos)                                         # treats C as T


def _residuals(frame, gl_t, gl_o, pt, po, with_target=True):
    """frame (N, 64, 64); pt (N, C, 2) target candidates, po (N, C, 2) other positions -> (N, C) squared residual."""
    gt = gl_t if with_target else torch.zeros_like(gl_t)
    r = _render_pair(gt, gl_o, pt, po)
    return (r - frame[:, None]).pow(2).sum((-1, -2))


@torch.no_grad()
def glyph_fit(frames10, glyph2, d, t_star, ev, other_anchor, device="cpu", rounds=2):
    """frames10 (k, 10, 64, 64) frames 5..14 of k samples of ONE context; glyph2 (2, 32, 32); other_anchor (k, 10, 2)
    tracked other-digit positions frames 5..14. -> target positions (k, n_fit, 2) for frames 5..t*+W, presence (k,)."""
    k = frames10.shape[0]
    boxes = _boxes(ev, t_star)
    nf = len(boxes)
    fr = frames10[:, :nf].to(device).float()
    gt = glyph2[d].to(device).float()[None].expand(k, -1, -1)
    go = glyph2[1 - d].to(device).float()[None].expand(k, -1, -1)
    sh = torch.stack(torch.meshgrid(torch.arange(-R_OTHER, R_OTHER + 1), torch.arange(-R_OTHER, R_OTHER + 1), indexing="ij"), -1).view(-1, 2).to(device)
    po = other_anchor[:, :nf].to(device).round().long()                 # k, nf, 2
    pt = torch.zeros(k, nf, 2, dtype=torch.long, device=device)
    for f in range(nf):                                                 # initial target: box centre
        b = torch.as_tensor(boxes[f], device=device)
        pt[:, f] = b[len(b) // 2]
    for _ in range(rounds):
        for f in range(nf):
            b = torch.as_tensor(boxes[f], device=device).long()
            cand = b[None].expand(k, -1, -1)
            res = _residuals(fr[:, f], gt, go, cand, po[:, f][:, None].expand(-1, len(b), -1))
            pt[:, f] = cand[torch.arange(k), res.argmin(1)]
            oc = po[:, f][:, None] + sh[None]
            res_o = _residuals(fr[:, f], gt, go, pt[:, f][:, None].expand(-1, len(sh), -1), oc)
            po[:, f] = oc[torch.arange(k), res_o.argmin(1)]
    a = t_star - 5
    # presence: residual reduction from rendering the target, on the target glyph's support only (noise elsewhere is
    # irrelevant), amplitude-fair (the target may be dimmer: blur, low contrast, mean-seeking output)
    pres = []
    for f in range(a, nf):
        tg = _place(gt, pt[:, f][:, None])[:, 0]                               # k, 64, 64
        og = _place(go, po[:, f][:, None])[:, 0]
        sup = (tg > 0.1).float()
        r_wo = ((og.clamp(0, 1) - fr[:, f]).pow(2) * sup).sum((-1, -2))
        r_w = torch.stack([(((amp * tg + og).clamp(0, 1) - fr[:, f]).pow(2) * sup).sum((-1, -2)) for amp in (0.5, 0.65, 0.8, 1.0)]).min(0).values
        pres.append(1 - r_w / r_wo.clamp_min(1e-6))
    presence = torch.stack(pres, 1).mean(1)
    blend = _blend_ratio(fr, gt, go, pt, po, ev, t_star, nf)
    return pt.cpu().numpy().astype(float), presence.cpu().numpy(), blend


def _place(gl, pos):
    """gl (N, 32, 32), pos (N, C, 2) integer -> (N, C, 64, 64) unclipped placement (simulator geometry)."""
    import metrics as M
    N, Cn = pos.shape[:2]
    g2 = torch.stack([gl, torch.zeros_like(gl)], 1)
    p2 = torch.stack([pos, pos], 2).float()
    # M._render clips at 1; glyphs are <= 1 and the second slot is empty, so one placement is never clipped
    return _render_dev(g2, p2)


def _blend_ratio(fr, gt, go, pt, po, ev, t_star, nf, weights=(0.5, 0.65, 0.8), amps=(0.5, 0.65, 0.8, 1.0), min_sep=3.0):
    """Two-outcome test over frames t*+W-1, t*+W. Single model: amplitude a * glyph at the fit, a in amps. Blend model:
    a * (w glyph at the fit + (1 - w) glyph at an alternative class >= min_sep px away at frame t*+W), same a, w in
    weights. Both models get the same amplitude freedom, so a blurred (dimmer, wider) digit is not mistaken for a blend.
    -> (k,) min blend residual / min single residual."""
    k = fr.shape[0]
    nw = t_star - 4 + W                                                  # frames 5..t*+W (continuation frames excluded)
    frames = (nw - 2, nw - 1)
    js = (W - 1, W)
    alts = [c for c in ev["classes"] if c["L"] == W]
    if not alts:
        return np.full(k, np.inf)
    sig = torch.tensor(np.stack([c["sig"] for c in alts]), device=fr.device).long()          # A, W, 2
    # v2.1: the blend's first component sits at the nearest full-length class (a mean of two outcomes pulls the single
    # fit towards the midpoint, so alternatives are measured from that class, not from the fit)
    win = pt[:, nw - W:nw].float()                                                              # k, W, 2
    near = (win[:, None] - sig[None].float()).norm(dim=-1).max(-1).values.argmin(1)            # k
    base_sig = sig[near]                                                                        # k, W, 2
    far = (sig[:, W - 1][None].float() - base_sig[:, W - 1][:, None].float()).norm(dim=-1) >= min_sep   # k, A
    base_t = [_place(gt, pt[:, f][:, None]) for f in frames]                                     # k, 1, 64, 64 (single model)
    base_c = [_place(gt, base_sig[:, j - 1][:, None]) for j in js]                                # k, 1 (blend component 1)
    base_o = [_place(go, po[:, f][:, None]) for f in frames]
    alt_t = [_place(gt, sig[:, j - 1][None].expand(k, -1, -1)) for j in js]                       # k, A, 64, 64
    r1 = torch.full((k,), float("inf"), device=fr.device)
    rb = torch.full((k,), float("inf"), device=fr.device)
    for amp in amps:
        r = sum(((amp * base_t[i] + base_o[i]).clamp(0, 1) - fr[:, f][:, None]).pow(2).sum((-1, -2))[:, 0] for i, f in enumerate(frames))
        r1 = torch.minimum(r1, r)
        for w in weights:
            tot = sum(((amp * (w * base_c[i] + (1 - w) * alt_t[i]) + base_o[i]).clamp(0, 1) - fr[:, f][:, None]).pow(2).sum((-1, -2))
                      for i, f in enumerate(frames))
            tot = torch.where(far, tot, torch.full_like(tot, float("inf")))
            rb = torch.minimum(rb, tot.min(1).values)
    return (rb / r1.clamp_min(1e-6)).cpu().numpy()


DELTA_BLEND = 0.25      # fixed a priori: a two-outcome explanation 25% better than one glyph marks a blend (reason 4)


def read_fit(pt, presence, ev, tol=TOL_FIT, rho=None, blend=None):
    """pt (k, n_fit, 2) fitted target positions for frames 5..t*+W -> class (k,), reason (k,): 0 valid, 1 pre-bounce
    path, 2 no class, 3 target absent, 4 two-outcome blend (mean of futures)."""
    k = len(pt)
    full = np.concatenate([np.full((k, 1, 2), np.nan), pt], 1)        # index 0 = frame 4 (not used), as track_t layout
    pad = np.full((k, 11 - full.shape[1], 2), np.nan)
    tr = np.concatenate([full, pad], 1)
    off = ev["t"] - 4
    pre = np.linalg.norm(tr[:, 1:off + 1] - ev["pre"][None], axis=-1).max(1)
    C = len(ev["classes"])
    mx, ms = np.full((k, C), np.inf), np.full((k, C), np.inf)
    for c, cl in enumerate(ev["classes"]):
        e = np.linalg.norm(tr[:, off + 1:off + 1 + cl["L"]] - cl["sig"][None], axis=-1)
        mx[:, c], ms[:, c] = e.max(1), (e ** 2).mean(1)
        if cl.get("Lc", 0):                                             # v2.1: the continuation must be legal too
            ec = np.linalg.norm(tr[:, off + 1 + W:off + 1 + W + cl["Lc"]] - cl["cont"][None], axis=-1)
            mx[:, c] = np.maximum(mx[:, c], ec.max(1))
    Ls = np.array([c["L"] for c in ev["classes"]])
    fit = mx <= tol
    score = np.where(fit, -Ls[None] * 1e6 + ms, np.inf)
    best = score.argmin(1)
    reason = np.zeros(k, int)
    reason[~fit.any(1)] = 2
    reason[pre > tol] = 1
    rho = RHO_PRESENT if rho is None else rho
    if rho is not None:
        reason[(reason == 0) & (presence < rho)] = 3
    if blend is not None:
        reason[(reason == 0) & (np.asarray(blend) < 1 - DELTA_BLEND)] = 4
    return np.where(reason == 0, best, INVALID), reason


def readout_fit(pool, idx, frames, det=None, device=None, rho=None):
    """glyph-fit readout of frames (n, k, 10, 64, 64) for contexts idx. -> dict of (n, k) arrays cls, cell, reason,
    presence, and tracked (n, k, 11, 2, 2) (locator + legal tracking: trajectories, anchors)."""
    idx = np.asarray(idx)
    n, k = frames.shape[:2]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    det = detect(frames, device) if det is None else det
    tp = track(pool, idx, det)
    cls = np.full((n, k), INVALID); reason = np.zeros((n, k), int); pres = np.zeros((n, k)); cell = np.full((n, k), INVALID)
    blr = np.zeros((n, k))
    for r, i in enumerate(idx):
        d, t = int(pool.target[i]), int(pool.t_star[i])
        pt, pr, bl = glyph_fit(frames[r], pool.glyphs[i], d, t, pool.ev[i], tp[r, :, 1:, 1 - d], device=device)
        c, rs = read_fit(pt, pr, pool.ev[i], rho=rho, blend=bl)
        cls[r], reason[r], pres[r], blr[r] = c, rs, pr, bl
        cell[r] = [pool.ev[i]["classes"][x]["cells"][0] if x >= 0 else INVALID for x in c]
    return dict(cls=cls, cell=cell, reason=reason, presence=pres, blend=blr, tracked=tp)


def load_calibration_fit():
    global RHO_PRESENT
    import json
    if os.path.exists(CAL_PATH):
        c = json.load(open(CAL_PATH, encoding="utf-8"))
        RHO_PRESENT = c.get("rho_present")
    return RHO_PRESENT


def anchor_other_from_det(det, ev, t_star):
    """det (k, 10, 2, 2) unordered detections of frames 5..14 -> (k, 10, 2) per frame the detection FARTHER from the
    target's candidate-box centre (the other digit's anchor for glyph_fit; no tracking needed on the GPU side)."""
    boxes = _boxes(ev, t_star)
    cen = torch.tensor(np.stack([b.mean(0) for b in boxes] + [boxes[-1].mean(0)] * (10 - len(boxes))), dtype=torch.float32)
    d = (det.float() - cen[None, :, None]).norm(dim=-1)                 # k, 10, 2
    j = d.argmax(-1)
    return det[torch.arange(len(det))[:, None], torch.arange(10)[None], j]


@torch.no_grad()
def events_gpu(frames10, pool, i, det, device="cuda", chunk=32):
    """glyph-fit event readout of k samples of context i (frames10 (k, 10, 64, 64) on any device, det (k, 10, 2, 2)).
    -> dict of (k,) arrays cls, cell, reason, presence, blend and fitted target positions (k, n_fit, 2)."""
    d, t, ev = int(pool.target[i]), int(pool.t_star[i]), pool.ev[i]
    # the other digit's anchor = legal-graph tracking, exactly as readout_fit (the validated readout). Fix 2026-12-26,
    # S3-0: the first GPU path used anchor_other_from_det (never validated) and read true frames at 0.875 vs 0.995.
    tp = track(pool, [i], det.cpu()[None])[0]                          # k, 11, 2, 2
    anc = tp[:, 1:, 1 - d]
    outs = [glyph_fit(frames10[a:a + chunk], pool.glyphs[i], d, t, ev, anc[a:a + chunk], device=device) for a in range(0, len(frames10), chunk)]
    pt = np.concatenate([o[0] for o in outs]); pr = np.concatenate([o[1] for o in outs]); bl = np.concatenate([o[2] for o in outs])
    c, rs = read_fit(pt, pr, ev, rho=-np.inf, blend=bl)               # raw: the presence rule is applied at analysis
    cell = np.array([ev["classes"][x]["cells"][0] if x >= 0 else INVALID for x in c])
    return dict(cls=c, cell=cell, reason=rs, presence=pr, blend=bl, fit=pt, tracked=tp)
