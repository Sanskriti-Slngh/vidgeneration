"""Per-frame object states (L2), rendering for visualisation only, and evaluation helpers for v3."""
import numpy as np
import torch
import config3 as K
from config3 import C
import world, tracker

T = C.T


# ------------------------------------------------------------------ encoding
def gt_states(sc):
    """Per-frame ground-truth arrays from scenes: pres, x, h, cat, col (n,2,T)."""
    rep = lambda a: np.repeat(np.asarray(a)[..., None], T, -1)
    return dict(pres=rep(sc["present"]), x=rep(sc["x"]).astype(np.float32), h=sc["h"].astype(np.float32),
                cat=rep(sc["cat"]), col=rep(sc["col"]))


def encode_states(st):
    p = st["pres"]
    n = p.shape[0]
    z = np.zeros((n, 2, T, K.D_STATE), np.float32)
    z[..., 0] = np.where(p, 1, -1)
    z[..., 1] = np.where(p, (st["x"] - 16) / 8, 0)
    z[..., 2] = np.where(p, (st["h"] - 8) / 8, 0)
    z[..., 3] = np.where(p, np.where(st["cat"] == 1, 1, -1), 0)
    for k in range(4):
        z[..., 4 + k] = np.where(p, np.where(st["col"] == k, 1, -1), 0)
    return z


def decode_states(z):
    """z (n,2,T,8) -> per-frame decoded arrays and state readability per clip."""
    z = np.asarray(z, np.float32)
    cs = np.sort(z[..., 4:8], -1)
    pres = z[..., 0] > 0
    d = dict(pres=pres, x=z[..., 1] * 8 + 16, h=z[..., 2] * 8 + 8, cat=(z[..., 3] > 0).astype(int),
             col=np.argmax(z[..., 4:8], -1))
    ok_p = np.abs(z[..., 0]) >= K.M_BIN
    ok_id = (np.abs(z[..., 3]) >= K.M_BIN) & ((cs[..., -1] - cs[..., -2]) >= K.M_COL)
    frame_ok = ok_p & (~pres | ok_id)
    d["state_readable"] = frame_ok.all((1, 2))
    return d


def render_states(d, dev):
    """Draw decoded states frame by frame. No physics, no smoothing, nothing from the concept."""
    v, _ = world.render(d["pres"], d["cat"], d["col"], d["x"], d["h"], dev)
    return v


# ------------------------------------------------------------------ judgements
def judge_render(z, cond_np, tau, dev, chunk=256):
    """Render-based verdict (validated tracker) + state readability. Returns list of per-clip dicts."""
    d = decode_states(z)
    res = []
    for i in range(0, len(z), chunk):
        sl = slice(i, i + chunk)
        dd = {k: v[sl] for k, v in d.items()}
        v = render_states(dd, dev)
        trk = tracker.track_video(v)
        r = tracker.judge(trk, cond_np[sl], tau, dev)
        for j, rr in enumerate(r):
            rr["R_render"] = rr["R"]
            rr["R_state"] = bool(dd["state_readable"][j])
            rr["R"] = rr["R_render"] and rr["R_state"]
            if not rr["R_state"]:
                rr["fail"].append("R_state_ambiguous")
                rr["P"] = None
            rr["success"] = bool(rr["R"] and rr["C"] and rr["P"] and rr["E"])
        res += r
    return res


def judge_direct(z, cond_np, tau, dev):
    """Same judgement computed directly from decoded states (no renderer, no pixel tracker): cross-check."""
    d = decode_states(z)
    n = len(z)
    trk = dict(present=np.zeros((n, T, 4), bool), area=np.zeros((n, T, 4)), area_out=np.zeros((n, T, 4)),
               cx=np.zeros((n, T, 4)), h=np.zeros((n, T, 4)), cat=np.zeros((n, T, 4), int),
               nom=np.ones((n, T, 4)), resid=np.zeros((n, T)), unexpl=np.zeros((n, T), int))
    for b in range(n):
        for s in range(2):
            for t in range(T):
                if not d["pres"][b, s, t]:
                    continue
                k = d["col"][b, s, t]
                nom = C.NOM_AREA[int(d["cat"][b, s, t])]
                if trk["present"][b, t, k]:
                    trk["area_out"][b, t, k] = nom          # two objects of one colour: duplicate
                    continue
                trk["present"][b, t, k] = True
                trk["area"][b, t, k] = nom; trk["nom"][b, t, k] = nom
                trk["cx"][b, t, k] = d["x"][b, s, t]; trk["h"][b, t, k] = d["h"][b, s, t]
                trk["cat"][b, t, k] = d["cat"][b, s, t]
    return tracker.judge(trk, cond_np, tau, dev)


# ------------------------------------------------------------------ concepts
def sim_h(h0, tr, e, ball):
    e_used = np.where(ball, np.clip(e, 0, 0.95), 0.0).astype(np.float32)
    h, _, _ = world.simulate(torch.as_tensor(np.asarray(h0, np.float32)), torch.as_tensor(np.asarray(tr, np.float32)),
                             torch.as_tensor(e_used), C.G)
    return h.numpy()


def concept_match(a, b):
    """a, b: concept dicts (pres, cat, col, x, h0, tr, e, timp, trest). Match = same discrete fields, x within
    tolerance, and either all continuous fields within tolerance or observationally equivalent trajectories
    (max |dh| <= EQ_MAX_DH over the clip)."""
    if a is None and b is None:
        return True
    if (a is None) != (b is None):
        return False
    if a["pres"] != b["pres"]:
        return False
    if not a["pres"]:
        return True
    if a["cat"] != b["cat"] or a.get("col", -1) != b.get("col", -1) or abs(a["x"] - b["x"]) > C.TOL["x"]:
        return False
    fields = (abs(a["h0"] - b["h0"]) <= C.TOL["h0"] and abs(a["tr"] - b["tr"]) <= C.TOL["tr"]
              and tracker.e_agree(a["e"], a["h0"], b["e"], b["h0"])
              and abs(a["timp"] - b["timp"]) <= C.TOL["timp"] and abs(a["trest"] - b["trest"]) <= C.TOL["trest"])
    if fields:
        return True
    ball = a["cat"] == 1
    ha = sim_h(a["h0"], a["tr"], a["e"], ball); hb = sim_h(b["h0"], b["tr"], b["e"], ball)
    return float(np.abs(ha - hb).max()) <= K.EQ_MAX_DH


def concepts_from_L3(z3):
    f = tracker.concept_fields(z3)
    return [{s: (f[b][s] if f[b][s]["pres"] else dict(pres=False)) for s in range(2)} for b in range(len(f))]


def concepts_from_traj(z2, dev):
    """Concept implied by a trajectory: exact physics fit on decoded h(t) for slots present in >= 8 frames."""
    d = decode_states(z2)
    n = len(z2)
    out = [{0: dict(pres=False), 1: dict(pres=False)} for _ in range(n)]
    req = [(b, s) for b in range(n) for s in range(2) if d["pres"][b, s].sum() >= 8]
    if req:
        fit = tracker.fit_traj(np.stack([d["h"][b, s] for b, s in req]), dev)
        for i, (b, s) in enumerate(req):
            p = d["pres"][b, s]
            out[b][s] = dict(pres=True, cat=int(d["cat"][b, s][p].mean() >= 0.5),
                             col=int(np.bincount(d["col"][b, s][p], minlength=4).argmax()),
                             x=float(d["x"][b, s][p].mean()), h0=float(fit["h0"][i]), tr=float(fit["tr"][i]),
                             e=float(fit["e"][i]), timp=float(fit["timp"][i]), trest=float(fit["trest"][i]),
                             g=float(fit["g"][i]), rms=float(fit["rms"][i]))
    return out


def gt_concepts(sc):
    n = sc["present"].shape[0]
    out = []
    for b in range(n):
        o = {}
        for s in range(2):
            if not sc["present"][b, s]:
                o[s] = dict(pres=False); continue
            o[s] = dict(pres=True, cat=int(sc["cat"][b, s]), col=int(sc["col"][b, s]), x=float(sc["x"][b, s]),
                        h0=float(sc["h0"][b, s]), tr=float(sc["tr"][b, s]), e=float(sc["e"][b, s]),
                        timp=float(sc["timp"][b, s]), trest=float(sc["trest"][b, s]))
        out.append(o)
    return out


def traj_unchanged(z_a, z_b):
    """Per clip: same decoded presence/identity in every frame and per-frame h,x RMS <= TRAJ_RMS over present frames."""
    a, b = decode_states(z_a), decode_states(z_b)
    same_id = (a["pres"] == b["pres"]).all((1, 2)) & ((~a["pres"]) | ((a["cat"] == b["cat"]) & (a["col"] == b["col"]))).all((1, 2))
    m = a["pres"] & b["pres"]
    sq = ((a["h"] - b["h"]) ** 2 + (a["x"] - b["x"]) ** 2) * m
    rms = np.sqrt(sq.sum((1, 2)) / np.maximum(m.sum((1, 2)), 1))
    return same_id & (rms <= K.TRAJ_RMS)
