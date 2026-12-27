"""Study 3 follow-up F2 GPU / CPU jobs (exploratory, training-free; PROTOCOL_F2.md). Frozen G-LAT checkpoints s40 / s41.
Nothing is trained. Outputs runs/s3/f2/<name>/ ; ledger results/s3/f2/gpu_ledger.json (cap 1.0 h, f2common).

  profile --seed S          (GPU) reproduction + cost profile on dev2 val batch 0 (256 contexts): the plan sampler of
                            this module at (par4, T 1.0) vs the stored S draws (F1 repro S_c1.pt) and vs the stored
                            fwd2 codes; per-batch seconds of S sampling (par4, seq20) and of realization (C1)
  std --seed S --sched X --T t   (GPU) Phase 2 condition (X in par4, seq20; t in 1.0, 0.85, 0.7; par4 at 1.0 is the
                            existing evaluation and is not regenerated): dev2 fwd2 2,048 x 1 + COV 256 x 16, the same
                            contexts, S keys and R keys as the existing evaluation (eval3.std_stage), realization C1
                            unchanged. Saves fwd2.pt (as eval3) + the plans + per-batch timing and generator calls
  latents --seed S          (GPU) Phase 3: posterior plans of 16 simulated valid futures per COV context 0..255
                            (the Study 2 ceiling futures: rng splits.seed('dev2') + 99, frame-4 state), and C1
                            realization (COV R keys) of the plan sets VALID, OTHER, RECOMB
  score --dir NAME          (CPU) eval3.score_stage on runs/s3/f2/NAME (std items)
  score3 --seed S           (CPU) Phase 3 COV scoring + per-sample legality of every plan set
"""
import os, sys
STAGE = sys.argv[1] if len(sys.argv) > 1 else ""
_CPU_ONLY = STAGE in ("score", "score3")
if _CPU_ONLY and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":      # eval3.py header (VM pickle crash)
    os.environ.pop("CUDA_VISIBLE_DEVICES")
import argparse, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f2common as F  # noqa: E402  (ledger -> F2's own file)
if _CPU_ONLY:
    sys.argv[1] = "score"                    # eval3 reads argv[1] at import: CPU-only mode
import eval3 as E3  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
C = F.C
import models as Mo  # noqa: E402
import s3sampler as SS  # noqa: E402
import latent_gen as LG  # noqa: E402
import lat_order as L  # noqa: E402
assert C.ledger.PATH == F.LEDGER_F2 and C.ledger.CAP_H == F.CAP_F2

SCHED = {"par4": SS.S_COUNTS, "seq20": (1,) * LG.N_S}
TEMPS = (1.0, 0.85, 0.7)
RESERVE_H = 0.12                          # kept free for Phase 3 (protocol §6)
N3, K3 = 256, 16                          # Phase 3: COV contexts x valid futures


def cname(seed, sched, T):
    return f"GLAT_s{seed}_{sched}_T{T:.2f}"


# ------------------------------------------------------------------------------------------------ plan sampler
@torch.no_grad()
def draw_S(gen, ctx, ids, s_seed, sched="par4", T=1.0, timer=None):
    """s3sampler.draw_S(gen, 'lat', ...) with the plan's commit counts SCHED[sched] and Gumbel temperature T. The same
    S-keyed order (kd.perm(20, a=7)) and the same per-pass noise tags (800, pass index): (par4, 1.0) is the existing
    sampler bit for bit; seq20 commits the same order one token per pass (its first pass draws the same token)."""
    B, dev = ctx.shape[0], ctx.device
    codes = torch.zeros(B, Mo.N_TOK, dtype=torch.long, device=dev)
    mask = torch.ones(B, Mo.N_TOK, dtype=torch.bool, device=dev)
    kd = SS.KeyDraw(ids, s_seed, dev)
    s = torch.zeros(B, LG.N_S, dtype=torch.long, device=dev)
    hid = torch.ones(B, LG.N_S, dtype=torch.bool, device=dev)
    order = kd.perm(LG.N_S, a=7)
    done = 0
    for j, c in enumerate(SCHED[sched]):
        pick = torch.zeros(B, LG.N_S, dtype=torch.bool, device=dev)
        pick.scatter_(1, order[:, done:done + c], True)
        _, ls = SS._logits(gen, ctx, codes, mask, gen.s_embed_ids(s), hid)
        s = torch.where(pick, kd.gumbel(ls, 800, j + 1, T=T), s)
        hid = hid & ~pick
        done += c
    assert not bool(hid.any())
    return dict(codes=codes, mask=mask, s=s, passes=len(SCHED[sched]))


def realize(gen, ctx, ids, r_seed, s):
    """C1 = the existing realization (random order, cosine counts 26 / 74 / 110 / 130), 4 generator calls."""
    B = ctx.shape[0]
    st = dict(codes=torch.zeros(B, Mo.N_TOK, dtype=torch.long, device=ctx.device),
              mask=torch.ones(B, Mo.N_TOK, dtype=torch.bool, device=ctx.device), s=s)
    return L.draw_R_variant(gen, ctx, ids, r_seed, st, "random", "cosine")


def sync():
    torch.cuda.synchronize()
    return time.time()


def job(label):
    E3.JOB = C.ledger.Job(f"S3 F2 {label}", mem_gib=C.MEM_EVAL)
    return E3.JOB


def load(seed):
    return C.load_tok("A_ovr"), E3.load_gen("lat", F.GEN_PATH(seed))


# ------------------------------------------------------------------------------------------------ profile
@torch.no_grad()
def stage_profile(seed):
    j = job(f"profile s{seed}")
    d = F.rdir(f"profile_s{seed}")
    tok, gen = load(seed)
    ev = C.dev2()
    _, ctx = C.encode(tok, ev.frames[:E3.N_VAL])                # as eval3.std_stage (one call, bs 256)
    c0, ids = ctx[:E3.BS], torch.arange(E3.BS, device=E3.dev)
    stored_S = torch.load(os.path.join(F.F1, f"GLAT_s{seed}_repro", "S_c1.pt"), weights_only=False)["S_val"][:E3.BS].long()
    stored_codes = torch.load(os.path.join(F.REF_EVAL(seed), "fwd2.pt"), weights_only=False)["codes"][:E3.BS].long()
    out = {}
    st = draw_S(gen, c0, ids, E3.SEED_VAL, "par4", 1.0)
    codes = realize(gen, c0, ids, E3.SEED_VAL + 500, st["s"])
    out["par4_T1_S_equals_stored_rows"] = float((st["s"].cpu() == stored_S).all(1).float().mean())
    out["par4_T1_codes_equal_stored_rows"] = float((codes.cpu() == stored_codes).all(1).float().mean())
    out["equals_s3sampler_draw_S"] = bool(torch.equal(st["s"], SS.draw_S(gen, "lat", c0, ids, E3.SEED_VAL)["s"]))
    sq = draw_S(gen, c0, ids, E3.SEED_VAL, "seq20", 1.0)
    out["seq20_T1_first_token_equals_par4"] = float((sq["s"].gather(1, SS.KeyDraw(ids, E3.SEED_VAL, E3.dev).perm(LG.N_S, a=7)[:, :1])
                                                     == st["s"].gather(1, SS.KeyDraw(ids, E3.SEED_VAL, E3.dev).perm(LG.N_S, a=7)[:, :1])).float().mean())
    tm = {"S_par4": [], "S_seq20": [], "R_C1": [], "decode_detect": []}
    import evalmetrics as EM
    for rep in range(3):
        t = sync(); s4 = draw_S(gen, c0, ids, E3.SEED_VAL, "par4", 0.85)["s"]; tm["S_par4"].append(sync() - t)
        t = sync(); draw_S(gen, c0, ids, E3.SEED_VAL, "seq20", 0.85); tm["S_seq20"].append(sync() - t)
        t = sync(); cd = realize(gen, c0, ids, E3.SEED_VAL + 500, s4); tm["R_C1"].append(sync() - t)
        t = sync(); EM.detect(C.decode(tok, cd)[:, None]); tm["decode_detect"].append(time.time() - t)
        E3.tick()
    out["sec_per_batch_256"] = {k: dict(each=v, median=float(np.median(v))) for k, v in tm.items()}
    med = {k: float(np.median(v)) for k, v in tm.items()}
    nb = (E3.N_VAL + E3.N_COV * E3.K_COV) // E3.BS                 # 24 batches per condition
    out["projected_h_per_condition"] = {sc: nb * (med[f"S_{sc}"] + med["R_C1"] + med["decode_detect"]) / 3600 for sc in SCHED}
    out["gpu_note"] = "shared TITAN RTX; other users' processes may run; medians of 3 interleaved repetitions"
    json.dump(out, open(os.path.join(d, "profile.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1), flush=True)
    j.close()


# ------------------------------------------------------------------------------------------------ Phase 2
@torch.no_grad()
def stage_std(seed, sched, T):
    assert not (sched == "par4" and T == 1.0), "par4 at T 1.0 is the existing evaluation (not regenerated)"
    name = cname(seed, sched, T)
    d = F.rdir(name)
    if os.path.exists(os.path.join(d, "DONE_gen")):
        print("done already", name); return
    prof = json.load(open(os.path.join(F.RUNS, f"profile_s{seed}", "profile.json"), encoding="utf-8"))
    proj = prof["projected_h_per_condition"][sched]
    live = C.ledger.live_total()
    if live + proj > F.CAP_F2 - RESERVE_H:                          # protocol §6: never start what cannot finish
        open(os.path.join(d, "SKIPPED_budget"), "w").write(json.dumps(dict(live_h=live, projected_h=proj, at=time.strftime("%Y-%m-%d %H:%M:%S"))))
        print("SKIPPED (budget projection)", name, live, proj, flush=True); return
    j = job(name)
    import evalmetrics as EM
    tok, gen = load(seed)
    ev = C.dev2()
    _, ctx = C.encode(tok, ev.frames[:E3.N_VAL])
    t0 = time.time()
    tS, tR, calls = [], [], []

    def run(cx, idsv, s_seed, r_seed):
        outc, outs = [], []
        for i in range(0, len(cx), E3.BS):
            cc = L.CallCounter(gen)
            t = sync(); st = draw_S(gen, cx[i:i + E3.BS], idsv[i:i + E3.BS], s_seed, sched, T); t1 = sync()
            outc.append(realize(gen, cx[i:i + E3.BS], idsv[i:i + E3.BS], r_seed, st["s"])); t2 = sync()
            cc.restore()
            tS.append(t1 - t); tR.append(t2 - t1); calls.append(cc.n); outs.append(st["s"])
            E3.tick()
        return torch.cat(outc), torch.cat(outs)
    ids = torch.arange(E3.N_VAL, device=E3.dev)
    codes, S_val = run(ctx, ids, E3.SEED_VAL, E3.SEED_VAL + 500)
    fr = C.decode(tok, codes)
    cids = torch.arange(E3.N_COV * E3.K_COV, device=E3.dev)
    cc_, S_cov = run(ctx[:E3.N_COV].repeat_interleave(E3.K_COV, 0), cids, E3.SEED_COV, E3.SEED_COV + 500)
    cfr = C.decode(tok, cc_)
    torch.save(dict(item="fwd2", det=EM.detect(fr[:, None])[:, 0], frames_u8=C.u8(fr), codes=codes.short().cpu(),
                    cov_det=EM.detect(cfr[:, None])[:, 0].view(E3.N_COV, E3.K_COV, 10, 2, 2), sharp=E3.lap(fr) / E3.lap(ev.frames[:E3.N_VAL, 5:].float()),
                    sec=time.time() - t0), os.path.join(d, "fwd2.pt"))
    torch.save(dict(S_val=S_val.short().cpu(), S_cov=S_cov.short().cpu(), sched=sched, T=T, counts=SCHED[sched],
                    sec_S_per_batch=tS, sec_R_per_batch=tR, generator_calls_per_batch=calls, batch=E3.BS,
                    wall_sec=time.time() - t0), os.path.join(d, "plans.pt"))
    open(os.path.join(d, "DONE_gen"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(name, "done", round(time.time() - t0, 1), "s; calls/batch", calls[0], flush=True)
    j.close()


# ------------------------------------------------------------------------------------------------ Phase 3
def futures_codes(tok):
    """codes (256 x 16, 340) of 16 simulated valid futures per COV context (Study 2's ceiling futures), encoded in
    chunks of 256 videos (one fixed batch shape); cached in runs/s3/f2/futures/ (shared by both seeds)."""
    import simcoupled as S
    p = os.path.join(F.rdir("futures"), "futures_codes.pt")
    if os.path.exists(p):
        return torch.load(p, weights_only=False)
    ev = C.dev2()
    rng = np.random.default_rng(C.C2.splits.seed("dev2") + 99)
    st = np.repeat(ev.state4[:N3], K3, 0)
    g = ev.glyphs[:N3].numpy().repeat(K3, 0)
    U = rng.random((len(st), 2, S.KMAX, 2))
    sim = S.simulate(st, U, 11, g)
    fut = torch.from_numpy(sim["frames"][:, 1:])
    vids = torch.cat([ev.frames[:N3].repeat_interleave(K3, 0)[:, :5], fut], 1)
    codes, _ = C.encode(tok, vids)
    r = dict(codes=codes.short().cpu(), pos=torch.from_numpy(sim["pos"]).short(), n_ctx=N3, k=K3,
             source="simcoupled.simulate from ev.state4, rng default_rng(splits.seed('dev2') + 99): eval3 / Study 2 recon_truth futures")
    torch.save(r, p)
    return r


def recombine(P, seed=7):
    """P (n, k, 20) -> within each context and each HALF of its k plans (0..k/2-1, k/2..k-1), every position's tokens
    permuted independently: each per-context, per-half, per-position multiset of tokens is preserved exactly, the
    dependencies between positions are broken. Halves (protocol §3.2): plans of half A never borrow from half B, so
    half B stays an uncontaminated reference set for half A's recombined plans and vice versa."""
    rng = np.random.default_rng(seed)
    out = P.clone()
    n, k, m = P.shape
    h = k // 2
    for i in range(n):
        for j in range(m):
            for lo in (0, h):
                out[i, lo:lo + h, j] = P[i, lo + torch.from_numpy(rng.permutation(h)), j]
    return out


@torch.no_grad()
def stage_latents(seed):
    j = job(f"phase3 latents s{seed}")
    import evalmetrics as EM
    d = F.rdir(f"P3_s{seed}")
    tok, gen = load(seed)
    fc = futures_codes(tok)
    ev = C.dev2()
    _, ctx = C.encode(tok, ev.frames[:E3.N_VAL])                # the same context latents as every std item
    cx = ctx[:N3].repeat_interleave(K3, 0)
    fcodes = fc["codes"].long().to(E3.dev)
    VALID = torch.cat([gen.post(cx[i:i + E3.BS], fcodes[i:i + E3.BS])[2] for i in range(0, len(cx), E3.BS)]).view(N3, K3, LG.N_S).cpu()
    sets = dict(VALID=VALID, OTHER=VALID.roll(-1, 0), RECOMB=recombine(VALID))
    torch.save(dict(VALID=VALID.short(), RECOMB=sets["RECOMB"].short(), note="OTHER = VALID rolled by one context (context i takes context i+1's)"),
               os.path.join(d, "plans.pt"))
    cids = torch.arange(N3 * K3, device=E3.dev)
    for tag, P in sets.items():
        p = os.path.join(d, f"{tag}.pt")
        if os.path.exists(p):
            continue
        t = time.time()
        s_all = P.reshape(-1, LG.N_S).to(E3.dev)
        codes = torch.cat([realize(gen, cx[i:i + E3.BS], cids[i:i + E3.BS], E3.SEED_COV + 500, s_all[i:i + E3.BS]) for i in range(0, len(cx), E3.BS)])
        det = EM.detect(C.decode(tok, codes)[:, None])[:, 0].view(N3, K3, 10, 2, 2)
        torch.save(dict(cov_det=det, plans=P.short(), sec=time.time() - t, realization="C1, COV R keys (SEED_COV + 500, ids 0..4095)"), p)
        E3.tick(); print(seed, tag, round(time.time() - t, 1), "s", flush=True)
    open(os.path.join(d, "DONE_gen"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    j.close()


# ------------------------------------------------------------------------------------------------ Phase 4E probe
GHIER_GEN = {40: os.path.join(C.RNCM, "runs", "s2", "gen_A_ovr", "gen.pt"), 41: os.path.join(C.RUNS3, "gen_GHIER_s41", "gen.pt")}
PROBE = {"R16": dict(passes=16, T=1.0), "RT07": dict(passes=4, T=0.7)}      # realization-only variations


@torch.no_grad()
def realize_var(gen, ctx, ids, r_seed, s, passes, T):
    """G-LAT realization with `passes` cosine-schedule passes and Gumbel temperature T; the existing R-keyed order and
    noise tag (passes 4, T 1 = C1 exactly)."""
    B, dev = ctx.shape[0], ctx.device
    codes = torch.zeros(B, Mo.N_TOK, dtype=torch.long, device=dev)
    mask = torch.ones(B, Mo.N_TOK, dtype=torch.bool, device=dev)
    kd = SS.KeyDraw(ids, r_seed, dev)
    s_vec, s_hid = gen.s_embed_ids(s), torch.zeros(s.shape, dtype=torch.bool, device=dev)
    order, done = kd.perm(Mo.N_TOK), 0
    for j, c in enumerate(SS.cosine_counts(Mo.N_TOK, passes)):
        pick = torch.zeros(B, Mo.N_TOK, dtype=torch.bool, device=dev)
        pick.scatter_(1, order[:, done:done + c], True)
        lc, _ = SS._logits(gen, ctx, codes, mask, s_vec, s_hid)
        codes = torch.where(pick, kd.gumbel(lc, L.TAG_R, j + 1, T=T), codes)
        mask = mask & ~pick
        done += c
    assert not bool(mask.any())
    return codes


@torch.no_grad()
def stage_probe(seed):
    """protocol §4: realization-only variations. G-HIER: the existing S draw (G0 u G1, CSampler 2 passes per group),
    then G2, G3 with 8 passes per group (R16) or 2 passes per group at temperature 0.7 (RT07); dev2 fwd2 + COV.
    G-LAT: the ORACLE latent (posterior of the true future, as F1) realized with R16 / RT07; dev2 fwd2 (val) only."""
    from csampler import CSampler
    import evalmetrics as EM
    ev = C.dev2()
    tok = C.load_tok("A_ovr")
    true, ctx = C.encode(tok, ev.frames[:E3.N_VAL])
    for arm in ("GHIER", "GLAT"):
        gen = E3.load_gen("hier" if arm == "GHIER" else "lat", GHIER_GEN[seed] if arm == "GHIER" else F.GEN_PATH(seed))
        if arm == "GLAT":
            post = torch.cat([gen.post(ctx[i:i + E3.BS], true[i:i + E3.BS])[2] for i in range(0, E3.N_VAL, E3.BS)])
        for tag, cfg in PROBE.items():
            d = F.rdir(f"probe_{arm}_s{seed}_{tag}")
            if os.path.exists(os.path.join(d, "DONE_gen")):
                continue
            j = job(f"probe {arm} s{seed} {tag}")
            t0 = time.time()

            def run(cx, idsv, s_seed, r_seed, S_all=None):
                out = []
                for i in range(0, len(cx), E3.BS):
                    c_, i_ = cx[i:i + E3.BS], idsv[i:i + E3.BS]
                    if arm == "GHIER":
                        cd, mk = CSampler(gen, c_, i_, s_seed).forward(2, groups=(0, 1))          # S unchanged
                        out.append(CSampler(gen, c_, i_, r_seed, temperature=cfg["T"]).forward(cfg["passes"] // 2, cd, mk, groups=(2, 3))[0])
                    else:
                        out.append(realize_var(gen, c_, i_, r_seed, S_all[i:i + E3.BS], cfg["passes"], cfg["T"]))
                    E3.tick()
                return torch.cat(out)
            ids = torch.arange(E3.N_VAL, device=E3.dev)
            codes = run(ctx, ids, E3.SEED_VAL, E3.SEED_VAL + 500, None if arm == "GHIER" else post)
            fr = C.decode(tok, codes)
            rec = dict(item="fwd2", det=EM.detect(fr[:, None])[:, 0], frames_u8=C.u8(fr), codes=codes.short().cpu(),
                       sharp=E3.lap(fr) / E3.lap(ev.frames[:E3.N_VAL, 5:].float()), cfg=cfg)
            if arm == "GHIER":
                cids = torch.arange(E3.N_COV * E3.K_COV, device=E3.dev)
                cc = run(ctx[:E3.N_COV].repeat_interleave(E3.K_COV, 0), cids, E3.SEED_COV, E3.SEED_COV + 500)
                rec["cov_det"] = EM.detect(C.decode(tok, cc)[:, None])[:, 0].view(E3.N_COV, E3.K_COV, 10, 2, 2)
            else:
                rec["latent"] = post.short().cpu()
            rec["sec"] = time.time() - t0
            torch.save(rec, os.path.join(d, "fwd2.pt"))
            open(os.path.join(d, "DONE_gen"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
            print("probe", arm, seed, tag, round(time.time() - t0, 1), "s", flush=True)
            j.close()
        del gen
        torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------ CPU scoring
def stage_score(name):
    """eval3.score_stage's fwd2 scoring (the same calls and keys) on runs/s3/f2/NAME/fwd2.pt; COV only when the item
    has COV detections (the G-LAT probe items are val-only)."""
    torch.set_num_threads(4)
    d = F.rdir(name)
    p, q = os.path.join(d, "fwd2.pt"), os.path.join(d, "fwd2.npz")
    if os.path.exists(q):
        return
    ev = C.dev2()
    r = torch.load(p, weights_only=False)
    cache = os.path.join(d, "chunks", "fwd2"); os.makedirs(os.path.dirname(cache), exist_ok=True)
    out = {f"val_{k}": v for k, v in C.score_chunked(cache + "_val", r["det"], ev, frames=r["frames_u8"]).items()}
    if "cov_det" in r:
        out.update({f"cov_{k}": v for k, v in C.score_chunked(cache + "_cov", r["cov_det"], ev, cov=True, chunk=32).items()})
    np.savez(q, **out)
    open(os.path.join(d, "DONE_score"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    print("scored", name, flush=True)
    assert not torch.cuda.is_initialized()


def per_sample_ill(det, ev, idx):
    """(n, k) per-sample illegality, the per-sample flag that evalmetrics.score averages into ILL."""
    import evalmetrics as EM
    import metrics as M
    raw = EM.with_frame4(det, ev, idx)
    ill, _ = M.illegal_videos(raw.numpy(), [ev.graphs[i] for i in idx], EM.TOL_ILL, unordered=True, w=2)
    return ill


def stage_score3(seed):
    torch.set_num_threads(4)
    ev = C.dev2()
    d = F.rdir(f"P3_s{seed}")
    srcs = {t: os.path.join(d, f"{t}.pt") for t in ("VALID", "OTHER", "RECOMB")}
    srcs["PRIOR_par4_T1"] = os.path.join(F.REF_EVAL(seed), "fwd2.pt")
    for T in TEMPS:
        srcs[f"PRIOR_seq20_T{T:.2f}"] = os.path.join(F.RUNS, cname(seed, "seq20", T), "fwd2.pt")
        if T != 1.0:
            srcs[f"PRIOR_par4_T{T:.2f}"] = os.path.join(F.RUNS, cname(seed, "par4", T), "fwd2.pt")
    for tag, p in srcs.items():
        q = os.path.join(d, f"score_{tag}.npz")
        if not os.path.exists(p) or os.path.exists(q):
            continue
        det = torch.load(p, weights_only=False)["cov_det"].float()
        cache = os.path.join(d, "chunks", tag); os.makedirs(os.path.dirname(cache), exist_ok=True)
        out = {f"cov_{k}": v for k, v in C.score_chunked(cache, det, ev, cov=True, chunk=32).items()}
        out["sample_ill"] = per_sample_ill(det, ev, np.arange(det.shape[0]))
        np.savez(q, **out); print("scored", seed, tag, flush=True)
    assert not torch.cuda.is_initialized()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("profile", "std", "latents", "probe", "score", "score3"))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--sched", choices=tuple(SCHED))
    ap.add_argument("--T", type=float)
    ap.add_argument("--dir")
    a = ap.parse_args([STAGE] + sys.argv[2:])
    if a.stage == "score":
        return stage_score(a.dir)
    if a.stage == "score3":
        return stage_score3(a.seed)
    {"profile": lambda: stage_profile(a.seed), "std": lambda: stage_std(a.seed, a.sched, a.T),
     "latents": lambda: stage_latents(a.seed), "probe": lambda: stage_probe(a.seed)}[a.stage]()


if __name__ == "__main__":
    main()
