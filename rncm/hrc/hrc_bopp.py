"""B-opp: is there a coarse-revision opportunity that compute-matched alternatives do not already capture?
(PROPOSAL_HRC_NEXT.md §5.6; preregistered in PROTOCOL_HRC.md §13 before any result; user approval 2026-12-31:
"Approved: B-opp + the REGEN matched control, inference only, within the existing 16-hour cap.")

EXPLORATORY. Inference only, on the existing E2 final checkpoints (HRCe2_s40, HRCe2_s41). No training. dev2 only;
confirm2 / confirm3 / the Study 1 pool stay sealed. Revision is NOT added to the model: every candidate below is an
ordinary forward use of M (prior plan, plan with fixed z1, realization) with keyed randomness.

Per context c (dev2 0..255), with base plan zb = (z1b, z2b) = the fwd2 PRIOR plan (keys 41_001; read from fwd2.pt):
  EDIT_j   (j = slot 0..7): z1 = z1b with slot j set to the most probable code of p_fac(z1_j | c) other than z1b_j;
           z2 ~ p(z2 | c, z1) (keys 48_100 + j)                                     -- coarse edit + dependent fine regen
  FINE_j   z1 = z1b; z2 ~ p(z2 | c, z1b) (keys 48_100 + j, the same keys as EDIT_j)  -- fine-only regeneration
  WHOLE_j  (z1, z2) ~ prior (keys 48_200 + j)                                        -- whole-plan resampling
  REAL_j   zb                                                                        -- realization noise only
Every candidate j of every category is realized once with selection keys 48_300 + j (common across categories), and,
independently of any selection, 4 times with fresh keys 48_400 + k (k = 0..3). REAL's fresh realizations are the
base plan's (BASE). Selection is made on the CPU afterwards; the outcome of a selected candidate is ALWAYS read from its
fresh realizations, never from the draw used to select it.

Selectors (CPU, after generation):
  ORACLE  the scorer s(v; c) = LEGAL + VREF - 1e-3 * min(VREF_dist, 100) of the selection realization; uses the
          context's 64 valid reference futures (privileged: a consequence oracle, not a posterior oracle)  -> readout 1
  PLAN    model-internal: the factorized plan log-score log p_fac(z1 | c) + log p(z2 | c, z1) (1 extra pass)   -> readout 2a
  CONS    model-internal: slots where argmax q(z1 | c, v_sel) equals the candidate's z1 (1 encoder pass; ties -> PLAN)
                                                                                                           -> readout 2b
  RAND    a keyed uniformly random candidate (numpy seed 48_500)                                            -> readout 2c
Readout 3 (oracle score alone) is the posterior-anchored edit analysis of hrc_audit12.py (PROPOSAL §1.7); not redone.

REGEN matched control (PROPOSAL §2.2), contexts 0..511, realization keys 41_501 (= cond's R_VAL):
  Z1_Z2PRIOR   z1* (cond.pt posterior) + z2 of the context's own fwd2 PRIOR plan (plausible, not informed by z1*)
  REGEN_RERUN  z1* + cond.pt's z2_regen, re-realized here to check reproducibility (contrasts use the rerun)
  (z1* + uniform-random z2 = cond.pt's RANDZ2, same realization keys; reused, not regenerated)

usage: venv python rncm/hrc/hrc_bopp.py gen --arm HRCe2_s40          (GPU; needs runs/hrc/BOPP_APPROVED)
       venv python rncm/hrc/hrc_bopp.py score --arm HRCe2_s40        (CPU)
       venv python rncm/hrc/hrc_bopp.py analyze                       (CPU; both seeds -> results/hrc/bopp/bopp.json)"""
import os, sys
import argparse, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
H.set_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402
C = H.C
import hrc_model as HM, hrc_sample as HS  # noqa: E402
import hrc_eval as HE  # noqa: E402

N, K, R = 256, 8, 4
N_RC = 512
SEED_Z2, SEED_W, R_SEL, R_FRESH, SEED_RANDSEL = 48_100, 48_200, 48_300, 48_400, 48_500
CATS = ("EDIT", "FINE", "WHOLE", "REAL")
SELECTORS = ("ORACLE", "PLAN", "CONS", "RAND")
MARK = os.path.join(H.RUNS, "BOPP_APPROVED")
ARMS = ("HRCe2_s40", "HRCe2_s41")
NBOOT = 2000
odir = lambda arm: os.makedirs(os.path.join(H.RUNS, "bopp", arm), exist_ok=True) or os.path.join(H.RUNS, "bopp", arm)
RES = os.path.join(H.RES, "bopp")


# ------------------------------------------------------------------------------------------------ generation (device-agnostic core)
@torch.no_grad()
def edit_codes(m, x, z1b, z2b):
    """most probable code of p_fac(z1_s | c) other than z1b_s, per slot -> (B, K1); and lp1_fac (B, K1, C1)."""
    T1 = torch.ones_like(z1b, dtype=torch.bool); T2 = torch.ones_like(z2b, dtype=torch.bool)
    lp1f, _ = HS.plan_logprobs(m, x, z1b, z2b, T1, T2)
    masked = lp1f.clone()
    masked.scatter_(2, z1b[..., None], float("-inf"))
    return masked.argmax(-1), lp1f


@torch.no_grad()
def candidates(m, x, ids, z1b, z2b, k=K):
    """-> {cat: (z1 (B, k, K1), z2 (B, k, K2))} and lp1_fac."""
    alt, lp1f = edit_codes(m, x, z1b, z2b)
    out = {c: ([], []) for c in CATS}
    for j in range(k):
        z1e = z1b.clone(); z1e[:, j] = alt[:, j]
        for cat, z1 in (("EDIT", z1e), ("FINE", z1b)):
            out[cat][0].append(z1); out[cat][1].append(HS.prior_plan(m, x, ids, SEED_Z2 + j, z1_fixed=z1)[1])
        w1, w2 = HS.prior_plan(m, x, ids, SEED_W + j)
        out["WHOLE"][0].append(w1); out["WHOLE"][1].append(w2)
        out["REAL"][0].append(z1b); out["REAL"][1].append(z2b)
    return {c: (torch.stack(a, 1), torch.stack(b, 1)) for c, (a, b) in out.items()}, lp1f


@torch.no_grad()
def plan_score(m, x, z1, z2, lp1f):
    """log p_fac(z1 | c) + log p(z2 | c, z1) (z1 visible, z2 hidden; factorized over slots)."""
    _, lp2 = HS.plan_logprobs(m, x, z1, z2, torch.zeros_like(z1, dtype=torch.bool), torch.ones_like(z2, dtype=torch.bool))
    return lp1f.gather(2, z1[..., None])[..., 0].sum(1) + lp2.gather(2, z2[..., None])[..., 0].sum(1)


@torch.no_grad()
def consistency(m, x, v, z1):
    """number of slots where argmax q(z1 | c, v) equals z1 (encoder, fp32 as hrc_sample.posterior_plan)."""
    HS.CALLS.e += 1
    with torch.autocast("cuda", enabled=False):
        lq1, _, _ = m.posterior_logits(x.float(), v, draw=lambda l: l.argmax(-1))
    return (lq1.argmax(-1) == z1).sum(-1)


@torch.no_grad()
def generate(m, tok, x, ids, z1b, z2b, k=K, r=R, keep_frames=True, tick=lambda: None):
    """the whole B-opp generation for one batch of contexts. Returns a dict of CPU tensors."""
    cand, lp1f = candidates(m, x, ids, z1b, z2b, k)
    rec = dict(alt=None, lp1f_base=lp1f.gather(2, z1b[..., None])[..., 0].cpu())
    for cat in CATS:
        z1s, z2s = cand[cat]
        sel_det, sel_codes, ps, cons, fr_det, fr_codes, fr_frames = [], [], [], [], [], [], []
        for j in range(k):
            z1, z2 = z1s[:, j], z2s[:, j]
            v = HS.realize(m, x, ids, R_SEL + j, z1, z2)
            det, _ = HE.decode_detect(tok, v)
            sel_det.append(det.cpu()); sel_codes.append(v.short().cpu())
            ps.append(plan_score(m, x, z1, z2, lp1f).cpu()); cons.append(consistency(m, x, v, z1).cpu())
            if cat != "REAL":
                dd, cc, ff = [], [], []
                for kk in range(r):
                    vf = HS.realize(m, x, ids, R_FRESH + kk, z1, z2)
                    det, fr = HE.decode_detect(tok, vf)
                    dd.append(det.cpu()); cc.append(vf.short().cpu()); ff.append(fr.cpu() if keep_frames else None)
                fr_det.append(torch.stack(dd, 1)); fr_codes.append(torch.stack(cc, 1))
                if keep_frames:
                    fr_frames.append(torch.stack(ff, 1))
            tick()
        rec[cat] = dict(z1=z1s.cpu(), z2=z2s.cpu(), sel_det=torch.stack(sel_det, 1), sel_codes=torch.stack(sel_codes, 1),
                        plan_score=torch.stack(ps, 1), cons=torch.stack(cons, 1))
        if cat != "REAL":
            rec[cat].update(fresh_det=torch.stack(fr_det, 1), fresh_codes=torch.stack(fr_codes, 1))  # (B, k, r, ...)
            if keep_frames:
                rec[cat]["fresh_frames"] = torch.stack(fr_frames, 1)
    dd, cc, ff = [], [], []
    for kk in range(r):                                                    # BASE = REAL's fresh realizations
        vf = HS.realize(m, x, ids, R_FRESH + kk, z1b, z2b)
        det, fr = HE.decode_detect(tok, vf)
        dd.append(det.cpu()); cc.append(vf.short().cpu()); ff.append(fr.cpu() if keep_frames else None)
    rec["BASE"] = dict(fresh_det=torch.stack(dd, 1), fresh_codes=torch.stack(cc, 1))
    if keep_frames:
        rec["BASE"]["fresh_frames"] = torch.stack(ff, 1)
    rec["alt"] = cand["EDIT"][0].diagonal(dim1=1, dim2=2).cpu() if k == HM.K1 else None
    return rec


def passes_per_context(k=K, r=R):
    """generator (M) and encoder (E) passes per context, per arm, as a deployed method (fresh evaluation realizations
    are measurement, not method cost; the base plan's 4 plan passes are shared and listed separately)."""
    real = 4
    return dict(base_plan=4, base_realization=real,
                ORACLE=dict(EDIT=1 + k * (2 + real), FINE=k * (2 + real), WHOLE=k * (4 + real), REAL=k * real,
                            note="+ the scorer on k videos (privileged); the kept output is the selected selection draw"),
                PLAN=dict(EDIT=1 + k * (2 + 1) + real, FINE=k * (2 + 1) + real, WHOLE=k * (4 + 1) + real,
                          note="1 + plan passes + 1 scoring pass per candidate + 1 final realization"),
                CONS=dict(EDIT=1 + k * (2 + real), FINE=k * (2 + real), WHOLE=k * (4 + real), E_passes=k,
                          note="encoder pass 0.19 GFLOPs vs 2.3 GFLOPs per M pass; output = the selected selection draw"),
                RAND=dict(EDIT=1 + 2 + real, FINE=2 + real, WHOLE=4 + real),
                fresh_eval_realizations=dict(per_candidate=r, passes_each=real))


# ------------------------------------------------------------------------------------------------ GPU stage
def stage_gen(a):
    H.require_gpu_approval(f"B-opp {a.arm}")
    if not os.path.exists(MARK):
        raise SystemExit(f"refused: {MARK} missing (B-opp approval)")
    if a.arm not in ARMS:
        raise SystemExit(f"refused: B-opp is preregistered for {ARMS} only")
    dev = torch.device("cuda")
    d = odir(a.arm)
    job = C.ledger.Job(f"HRC B-opp {a.arm}", mem_gib=C.MEM_EVAL)
    tick = lambda: job.tick(force=True)
    tok = C.load_tok("A_ovr")
    m = HE.load_model(os.path.join(H.RUNS, f"gen_{a.arm}", "gen.pt"), dev)
    ev = C.dev2()
    true, ctx = C.encode(tok, ev.frames[:N_RC])
    edir = os.path.join(H.RUNS, "eval", a.arm)
    f2 = torch.load(os.path.join(edir, "fwd2.pt"), weights_only=False)
    t0 = time.time()
    p = os.path.join(d, "gen.pt")
    if not os.path.exists(p):
        ids = torch.arange(N, device=dev)
        z1b, z2b = f2["z1"][:N].to(dev), f2["z2"][:N].to(dev)
        rz1, rz2 = HS.prior_plan(m, ctx[:N], ids, HE.SEED_VAL)                # reproducibility check of the base plan
        HS.CALLS.m = 0; HS.CALLS.e = 0
        rec = generate(m, tok, ctx[:N], ids, z1b, z2b, tick=tick)
        rec.update(base_z1=z1b.cpu(), base_z2=z2b.cpu(), n=N, k=K, r=R, calls_m=HS.CALLS.m, calls_e=HS.CALLS.e,
                   base_plan_regen_agreement=dict(z1=float((rz1 == z1b).float().mean()), z2=float((rz2 == z2b).float().mean())),
                   seeds=dict(SEED_Z2=SEED_Z2, SEED_W=SEED_W, R_SEL=R_SEL, R_FRESH=R_FRESH), at=time.strftime("%Y-%m-%d %H:%M:%S"),
                   seconds=round(time.time() - t0))
        torch.save(rec, p + ".tmp"); os.replace(p + ".tmp", p)
        print("saved gen", round(time.time() - t0), "s", "calls", rec["calls_m"], rec["calls_e"], flush=True)
    p = os.path.join(d, "regenctl.pt")
    if not os.path.exists(p):
        cond = torch.load(os.path.join(edir, "cond.pt"), weights_only=False)
        ids = torch.arange(N_RC, device=dev)
        z1s, zr, zp = cond["z1"][:N_RC].to(dev), cond["z2_regen"][:N_RC].to(dev), f2["z2"][:N_RC].to(dev)
        out = {}
        for name, z2 in (("Z1_Z2PRIOR", zp), ("REGEN_RERUN", zr)):
            v = HE.batched(lambda i, j: HS.realize(m, ctx[i:j], ids[i:j], HE.R_VAL, z1s[i:j], z2[i:j]), N_RC)
            det, fr = HE.decode_detect(tok, v)
            out[name] = dict(det=det.cpu(), frames_u8=fr.cpu(), codes=v.short().cpu())
            tick()
        out["REGEN_RERUN"]["det_equal_cond_share"] = float((out["REGEN_RERUN"]["det"] == cond["conds"]["REGEN"]["det"].cpu()).all(-1).all(-1).all(-1).float().mean())
        torch.save(dict(conds=out, n=N_RC, z2_prior_equals_regen_share=float((zp == zr).float().mean()),
                        at=time.strftime("%Y-%m-%d %H:%M:%S")), p + ".tmp")
        os.replace(p + ".tmp", p)
        print("saved regenctl", flush=True)
    job.close()


# ------------------------------------------------------------------------------------------------ CPU scoring
def sel_score(pv):
    return (1 - pv["ill"]) + pv["vref"] - 1e-3 * np.minimum(pv["vref_dist"], 100.0)


def choose(rec, cat, sel, s_sel=None):
    """chosen candidate index per context (n,) for a category and a selector (deterministic; ties -> lowest index,
    CONS ties -> PLAN)."""
    n, k = rec[cat]["plan_score"].shape
    if sel == "ORACLE":
        return np.argmax(s_sel, 1)
    ps = rec[cat]["plan_score"].numpy().astype(np.float64)
    if sel == "PLAN":
        return np.argmax(ps, 1)
    if sel == "CONS":
        cs = rec[cat]["cons"].numpy().astype(np.float64)
        return np.argmax(cs * 1e6 + (ps - ps.min(1, keepdims=True)) / (np.ptp(ps, 1, keepdims=True) + 1e-9), 1)
    if sel == "RAND":
        return np.random.default_rng(SEED_RANDSEL + CATS.index(cat)).integers(0, k, n)
    raise ValueError(sel)


def stage_score(a):
    torch.set_num_threads(4)
    d = odir(a.arm)
    ev = C.dev2()
    rec = torch.load(os.path.join(d, "gen.pt"), weights_only=False)
    n, k, r = rec["n"], rec["k"], rec["r"]
    p = os.path.join(d, "sel_scores.npz")
    if not os.path.exists(p):
        out = {}
        for cat in CATS:
            det = rec[cat]["sel_det"].reshape(n * k, 10, 2, 2)
            pv = HE.score_det(os.path.join(d, f"sel_{cat}_pv.npz"), det, ev, np.repeat(np.arange(n), k))
            for key in ("ill", "vref", "vref_dist", "det_px"):
                out[f"{cat}_{key}"] = pv[key].reshape(n, k)
            out[f"{cat}_s"] = sel_score(pv).reshape(n, k)
            out[f"{cat}_final"] = pv["tracked"].reshape(n, k, 11, 2, 2)[:, :, -1]
        np.savez(p, **out)
    S = dict(np.load(p))
    choices = {}
    for cat in ("EDIT", "FINE", "WHOLE", "REAL"):
        for sel in SELECTORS:
            choices[f"{cat}.{sel}"] = choose(rec, cat, sel, S[f"{cat}_s"])
    np.savez(os.path.join(d, "choices.npz"), **choices)
    need = {cat: sorted({(i, int(choices[f"{cat}.{sel}"][i])) for sel in SELECTORS for i in range(n)}) for cat in ("EDIT", "FINE", "WHOLE")}
    for cat, pairs in need.items():                                          # fresh realizations of every chosen candidate
        q = os.path.join(d, f"fresh_{cat}.npz")
        if os.path.exists(q):
            continue
        ii = np.array([i for i, _ in pairs]); jj = np.array([j for _, j in pairs])
        det = rec[cat]["fresh_det"][ii, jj].reshape(-1, 10, 2, 2)
        fr = rec[cat]["fresh_frames"][ii, jj].reshape(-1, 10, 64, 64)
        pv = HE.score_det(os.path.join(d, f"fresh_{cat}_pv.npz"), det, ev, np.repeat(ii, r), fr)
        np.savez(q, ctx=ii, cand=jj, **{key: v.reshape(len(ii), r, *v.shape[1:]) for key, v in pv.items()})
    q = os.path.join(d, "fresh_BASE.npz")
    if not os.path.exists(q):
        det = rec["BASE"]["fresh_det"].reshape(-1, 10, 2, 2)
        fr = rec["BASE"]["fresh_frames"].reshape(-1, 10, 64, 64)
        pv = HE.score_det(os.path.join(d, "fresh_BASE_pv.npz"), det, ev, np.repeat(np.arange(n), r), fr)
        np.savez(q, **{key: v.reshape(n, r, *v.shape[1:]) for key, v in pv.items()})
    p = os.path.join(d, "regenctl.pt")
    if os.path.exists(p):
        rc = torch.load(p, weights_only=False)
        for name, v in rc["conds"].items():
            HE.score_det(os.path.join(d, f"regenctl_{name}_pv.npz"), v["det"], ev, np.arange(rc["n"]), v["frames_u8"])
    open(os.path.join(d, "DONE_score"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    assert not torch.cuda.is_initialized()


# ------------------------------------------------------------------------------------------------ analysis
def boot(x, seed=0):
    """mean and 95% bootstrap CI over contexts of a per-context array (nan-aware)."""
    x = np.asarray(x, np.float64); x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    b = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(NBOOT)])
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(est=float(x.mean()), ci95=[float(lo), float(hi)], n=int(len(x)), excludes_0=bool(lo > 0 or hi < 0))


def boot_ratio(num, den, seed=0):
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)
    rng = np.random.default_rng(seed)
    b = []
    for _ in range(NBOOT):
        i = rng.integers(0, len(num), len(num))
        b.append(num[i].mean() / den[i].mean() if abs(den[i].mean()) > 1e-12 else np.nan)
    b = np.array(b)
    return dict(est=float(num.mean() / den.mean()) if abs(den.mean()) > 1e-12 else None,
                ci95=[float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))])


def coverage(tracked, refs, eps):
    """tracked (n, r, 11, 2, 2), refs (n, 64, 11, 2, 2) -> share of the 64 valid futures within eps of any of the r
    videos (VREF's distance)."""
    dist = np.sqrt(((tracked[:, :, None] - refs[:, None]) ** 2).sum(-1).mean((-1, -2)))   # n, r, 64
    return (dist.min(1) <= eps).mean(1)


def per_ctx(fr, r):
    """per-context metrics from fresh per-video arrays (n, r, ...)."""
    out = dict(LEGAL=(1 - fr["ill"]).mean(1), VREF=fr["vref"].mean(1), VREF_dist=fr["vref_dist"].mean(1),
               DET_px=np.nanmean(fr["det_px"], 1), S=((1 - fr["ill"]) + fr["vref"] - 1e-3 * np.minimum(fr["vref_dist"], 100)).mean(1))
    if "idn" in fr:
        with np.errstate(all="ignore"):
            out["IDN"] = np.nanmean(fr["idn"].astype(np.float64), 1)
    return out


def analyze_arm(arm, ev):
    import evalmetrics as EM
    d = os.path.join(H.RUNS, "bopp", arm)
    rec = torch.load(os.path.join(d, "gen.pt"), weights_only=False)
    n, k, r = rec["n"], rec["k"], rec["r"]
    S = dict(np.load(os.path.join(d, "sel_scores.npz")))
    ch = dict(np.load(os.path.join(d, "choices.npz")))
    refs = ev.refs[:n].numpy().astype(np.float64)
    fresh = {}
    for cat in ("EDIT", "FINE", "WHOLE"):
        f = dict(np.load(os.path.join(d, f"fresh_{cat}.npz")))
        lut = {(int(i), int(j)): t for t, (i, j) in enumerate(zip(f["ctx"], f["cand"]))}
        fresh[cat] = (f, lut)
    base = dict(np.load(os.path.join(d, "fresh_BASE.npz")))
    arms = {"BASE": base}
    for cat in ("EDIT", "FINE", "WHOLE"):
        f, lut = fresh[cat]
        for sel in SELECTORS:
            t = np.array([lut[(i, int(ch[f"{cat}.{sel}"][i]))] for i in range(n)])
            arms[f"{cat}.{sel}"] = {key: v[t] for key, v in f.items() if key not in ("ctx", "cand")}
    arms["REAL.ORACLE"] = base                                                # fresh realizations of zb
    M = {a: per_ctx(v, r) for a, v in arms.items()}
    for a, v in arms.items():
        M[a]["COV4"] = coverage(v["tracked"].astype(np.float64), refs, EM.EPS_COV)
    metrics = ("LEGAL", "VREF", "IDN", "DET_px", "VREF_dist", "COV4")
    levels = {a: {mm: float(np.nanmean(M[a][mm])) for mm in metrics if mm in M[a]} for a in M}
    def diff(a, b):
        return {mm: boot(M[a][mm] - M[b][mm]) for mm in metrics if mm in M[a] and mm in M[b]}
    readout1 = {f"{a} - {b}": diff(a, b) for a, b in (("EDIT.ORACLE", "FINE.ORACLE"), ("EDIT.ORACLE", "BASE"),
                                                      ("EDIT.ORACLE", "WHOLE.ORACLE"), ("FINE.ORACLE", "BASE"),
                                                      ("WHOLE.ORACLE", "BASE"))}
    inflation = {}
    for cat in CATS:
        j = ch[f"{cat}.ORACLE"]
        sel_leg = 1 - S[f"{cat}_ill"][np.arange(n), j]; sel_vref = S[f"{cat}_vref"][np.arange(n), j]
        a = "BASE" if cat == "REAL" else f"{cat}.ORACLE"
        inflation[cat] = dict(selected_draw_LEGAL=float(sel_leg.mean()), fresh_LEGAL=levels[a]["LEGAL"],
                              selected_draw_VREF=float(sel_vref.mean()), fresh_VREF=levels[a]["VREF"],
                              mean_candidate_LEGAL=float((1 - S[f"{cat}_ill"]).mean()), mean_candidate_VREF=float(S[f"{cat}_vref"].mean()))
    readout2 = {f"{a} - {b}": diff(a, b) for a, b in (("EDIT.PLAN", "BASE"), ("EDIT.CONS", "BASE"), ("EDIT.RAND", "BASE"),
                                                      ("EDIT.PLAN", "EDIT.RAND"), ("EDIT.CONS", "EDIT.RAND"),
                                                      ("EDIT.PLAN", "FINE.PLAN"), ("EDIT.CONS", "FINE.CONS"))}
    captured = {}
    for sel in ("PLAN", "CONS"):
        captured[sel] = {mm: boot_ratio(M[f"EDIT.{sel}"][mm] - M["EDIT.RAND"][mm], M["EDIT.ORACLE"][mm] - M["EDIT.RAND"][mm])
                         for mm in ("LEGAL", "VREF")}
    secondary = {f"{a} - BASE": diff(a, "BASE") for a in ("FINE.PLAN", "FINE.CONS", "FINE.RAND", "WHOLE.PLAN", "WHOLE.CONS", "WHOLE.RAND")}
    success = {}
    for a in ("EDIT.ORACLE", "EDIT.PLAN", "EDIT.CONS", "EDIT.RAND", "FINE.ORACLE", "WHOLE.ORACLE"):
        dlt = M[a]["S"] - M["BASE"]["S"]
        success[a] = dict(improved=float((dlt > 1e-9).mean()), harmed=float((dlt < -1e-9).mean()), unchanged=float((np.abs(dlt) <= 1e-9).mean()))
    pool = {}
    for cat in CATS:
        fin = S[f"{cat}_final"].astype(np.float64)                          # n, k, 2, 2
        pool[cat] = dict(var_final_across_candidates=float(fin.var(1).sum((-1, -2)).mean()),
                         LEGAL_any_candidate=float((1 - S[f"{cat}_ill"]).max(1).mean()),
                         VREF_any_candidate=float(S[f"{cat}_vref"].max(1).mean()))
    plan_space = dict(edit_z2_equal_fine_z2=float((rec["EDIT"]["z2"] == rec["FINE"]["z2"]).float().mean()),
                      whole_z1_equal_base_z1=float((rec["WHOLE"]["z1"] == rec["base_z1"][:, None]).float().mean()))
    agree_cons = {cat: float(rec[cat]["cons"].float().mean()) for cat in CATS}
    rc = {}
    p = os.path.join(d, "regenctl.pt")
    if os.path.exists(p):
        rcp = torch.load(p, weights_only=False)
        nn = rcp["n"]
        ed = os.path.join(H.RUNS, "eval", arm)
        pv = {nm: dict(np.load(os.path.join(d, f"regenctl_{nm}_pv.npz"))) for nm in ("Z1_Z2PRIOR", "REGEN_RERUN")}
        for nm in ("REGEN", "COARSE", "RANDZ2", "FULL", "PRIOR"):
            q = os.path.join(ed, f"cond_{nm}_pv.npz") if nm != "PRIOR" else os.path.join(ed, "fwd2_pv.npz")
            pv[nm] = {key: v[:nn] for key, v in dict(np.load(q)).items()}
        def pc(x):
            o = dict(LEGAL=1 - x["ill"], VREF=x["vref"], VREF_dist=x["vref_dist"], DET_px=x["det_px"])
            if "idn" in x:
                o["IDN"] = x["idn"].astype(np.float64)
            return o
        P = {nm: pc(v) for nm, v in pv.items()}
        rc = dict(levels={nm: {mm: float(np.nanmean(v[mm])) for mm in v} for nm, v in P.items()},
                  reproducibility=dict(regen_rerun_det_equal_cond=float(rcp["conds"]["REGEN_RERUN"]["det_equal_cond_share"]),
                                       z2_prior_equals_regen_share=rcp["z2_prior_equals_regen_share"]),
                  diffs={f"{a} - {b}": {mm: boot(P[a][mm] - P[b][mm]) for mm in P[a] if mm in P[b]}
                         for a, b in (("REGEN_RERUN", "Z1_Z2PRIOR"), ("Z1_Z2PRIOR", "COARSE"), ("REGEN_RERUN", "COARSE"),
                                      ("RANDZ2", "COARSE"), ("Z1_Z2PRIOR", "RANDZ2"), ("REGEN", "Z1_Z2PRIOR"),
                                      ("FULL", "Z1_Z2PRIOR"), ("Z1_Z2PRIOR", "PRIOR"))})
    return dict(levels=levels, readout1=readout1, selection_inflation=inflation, readout2=readout2,
                captured_share_of_oracle_gain=captured, secondary_model_selected_controls=secondary,
                revision_success_vs_base=success, candidate_pool=pool, plan_space=plan_space,
                mean_consistency_slots=agree_cons, regen_control=rc, calls=dict(m=rec["calls_m"], e=rec["calls_e"]),
                base_plan_regen_agreement=rec["base_plan_regen_agreement"], gpu_seconds=rec["seconds"])


def decide(res):
    """PROTOCOL_HRC.md §13 rules, applied mechanically."""
    def pos(x):
        return x["ci95"][0] > 0
    r1 = {}
    for arm, v in res.items():
        e_f, e_b = v["readout1"]["EDIT.ORACLE - FINE.ORACLE"], v["readout1"]["EDIT.ORACLE - BASE"]
        r1[arm] = dict(beats_fine=pos(e_f["LEGAL"]) and pos(e_f["VREF"]), beats_realization=pos(e_b["LEGAL"]) and pos(e_b["VREF"]),
                       beats_whole=pos(v["readout1"]["EDIT.ORACLE - WHOLE.ORACLE"]["LEGAL"]) and pos(v["readout1"]["EDIT.ORACLE - WHOLE.ORACLE"]["VREF"]))
    go = all(x["beats_fine"] and x["beats_realization"] for x in r1.values())
    rc = {}
    for arm, v in res.items():
        if not v["regen_control"]:
            continue
        dd = v["regen_control"]["diffs"]
        a, b = dd["REGEN_RERUN - Z1_Z2PRIOR"]["LEGAL"], dd["REGEN_RERUN - COARSE"]["LEGAL"]
        rc[arm] = ("coarse-to-fine organization contributes" if a["ci95"][0] > 0 else
                   "filler effect" if b["ci95"][0] > 0 else "inconclusive (REGEN does not beat COARSE here)")
    return dict(readout1=r1, GO_B_learn=go, regen_control=rc,
                note="GO_B_learn needs EDIT.ORACLE > FINE.ORACLE and > BASE (fresh realizations), LEGAL and VREF paired "
                     "CIs above 0, at both seeds (§13.3). beats_whole is reported, not gating. Readout 2 does not gate.")


def stage_analyze(a):
    torch.set_num_threads(4)
    ev = C.dev2()
    res = {arm: analyze_arm(arm, ev) for arm in ARMS if os.path.exists(os.path.join(H.RUNS, "bopp", arm, "DONE_score"))}
    out = dict(label="EXPLORATORY B-opp (PROTOCOL_HRC.md §13; user approval 2026-12-31); inference only on E2 checkpoints",
               passes_per_context=passes_per_context(), results=res, decision=decide(res) if len(res) == len(ARMS) else "incomplete")
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(os.path.join(RES, "bopp.json"), "w", newline="\n"), indent=1)
    print("wrote", os.path.join(RES, "bopp.json"), flush=True)
    assert not torch.cuda.is_initialized()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("gen", "score", "analyze"))
    ap.add_argument("--arm", default="")
    a = ap.parse_args()
    dict(gen=stage_gen, score=stage_score, analyze=stage_analyze)[a.stage](a)


if __name__ == "__main__":
    main()
