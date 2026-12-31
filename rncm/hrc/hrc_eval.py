"""HRC evaluation (PROTOCOL_HRC.md §4). GPU stage `gen`, CPU stage `score`. Every random choice is keyed; every item is
skipped when its output exists (resumable). Outputs: runs/hrc/eval/<arm>/<item>.pt (GPU) and <item>.npz (CPU).

Items (dev2 only; confirm pools sealed):
  fwd2     PRIOR (ancestral) samples, the Study 3 std item: 2,048 contexts x 1 (plan keys 41_001, realization 41_501) and
           COV 256 x 16 (41_002 / 41_502); same contexts, sizes and seeds as the G-FLAT / G-HIER fwd2 files
  oracle   posterior plan of the TRUE future (keys 44_001), realized with the fwd2 realization keys (41_501): 2,048
  cond     hierarchy conditions on contexts 0..511 (true futures), all realized with keys 41_501 unless marked K2 (44_501):
             FULL (z1*, z2*) [= oracle rows 0..511]   COARSE (z1*, z2 hidden)   FINE (z1 hidden, z2*)   NOPLAN (both hidden)
             RANDZ1 (uniform z1, z2*)   RANDZ2 (z1*, uniform z2)   FULL_K2, RANDZ1_K2, RANDZ2_K2 (split-half pairs, T4)
             SWAPZ1 (z1 of context i+1's posterior, z2*): direct effect of z1 on decoding
             REGEN (z1*, z2 ~ p(z2 | c, z1*), keys 44_201) and SWAPZ1_REGEN (z1 of i+1, z2 ~ p(z2 | c, z1'), same keys):
             total effect of z1 through the generation of z2
  fixc     fix the coarse draw, resample the fine level (contexts 0..255): z1 ~ prior (45_001); z2 ~ p(z2 | c, z1) x 8
           (45_100 + j), realized with 45_200 + j; and 8 independent ancestral draws (45_300 + j, realized 45_200 + j)
  post     posterior probabilities q1, q2 (fp16) of the dev2 true futures (2,048) and of the F2 valid futures (contexts
           0..255 x 16), plus p_fac(z2 | c, z1*) vs p_fac(z2 | c, z1') KL (indirect influence in plan space)
  lik      hrc_lik.lik_stats on dev2 0..1023 (4 keyed ARDM masks), plus the T6 shortcut measure
  cost     HRC parameters, FLOPs per training step and per generated sample, latency per 256-sample batch (G-FLAT's
           reference numbers are reused from Stage 0 / hrc_cost.py, not re-measured)
  curve    PRIOR vs ORACLE LEGAL / VREF at every preserved checkpoint (every 1,000 steps and the final), contexts 0..255
  visual   fix z1 / resample z2, fix z2 / swap z1, independent draws, oracle and truth (6 contexts; PNG grids on CPU)
  mid      midpoint check (gen_120k.pt): oracle + NOPLAN on 0..511, lik on 0..255 -> T1 / T2 inputs
Exploratory-continuation items (PROTOCOL_HRC.md §11; labelled, not preregistered):
  curve2   learning curves at EVERY preserved checkpoint (gen_step*.pt and gen_120k.pt = step 3,750), contexts 0..255,
           fwd2 / oracle keys: PRIOR (independently predicted concepts), ORACLE (posterior concepts of the true future),
           NOPLAN (no concepts, R_VAL keys), and COV 64 x 16 PRIOR draws (the first 64 contexts of the fwd2 COV protocol,
           same keys 41_002 / 41_502)
  passes8  DIAGNOSTIC, not compute-matched: 8 instead of 4 realization passes (cosine_counts(340, 8)), the concept draw
           held fixed: PRIOR plans with the fwd2 plan keys (= fwd2's plans) and ORACLE plans (= oracle's), 2,048 each,
           realized with R_VAL
An arm whose prefix is in hrc_common.CONTINUATIONS (HRCv2x) reads the original run's directory, requires the approval
marker and passes the midpoint gate EXPLICITLY (logged, EXPLORATORY_CONTINUATION marker in its eval directory); the
original arm's midpoint verdict is not touched.
usage: venv python rncm/hrc/hrc_eval.py gen --arm HRC_s40 [--ckpt path] --items fwd2,oracle,...
       venv python rncm/hrc/hrc_eval.py score --arm HRC_s40
       venv python rncm/hrc/hrc_eval.py basevref     (CPU, once: VREF of the frozen baselines' EXISTING fwd2 samples;
                                                     nothing is regenerated; LEGAL is checked to reproduce exactly)"""
import os, sys
STAGE = sys.argv[1] if len(sys.argv) > 1 else ""
import argparse, json, time  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
H.set_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
C = H.C
import models as Mo  # noqa: E402
import hrc_model as HM, hrc_sample as HS, hrc_lik as HK  # noqa: E402

N_VAL, N_COV, K_COV = 2048, 256, 16
SEED_VAL, SEED_COV = 41_001, 41_002
R_VAL, R_COV = SEED_VAL + 500, SEED_COV + 500
SEED_POST, R_K2, SEED_REGEN = 44_001, 44_501, 44_201
SEED_RAND1, SEED_RAND2 = 44_301, 44_302
N_COND, N_FIX, K_FIX = 512, 256, 8
SEED_FIX_Z1, SEED_FIX_Z2, SEED_FIX_R, SEED_FIX_IND = 45_001, 45_100, 45_200, 45_300
BS = 256
F2_FUT = os.path.join(C.RUNS3, "f2", "futures", "futures_codes.pt")
JOB = None


def tick():
    if JOB is not None:
        JOB.tick(force=True)


def load_model(path, dev):
    m = HM.HRCGen()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.to(dev).eval()


def batched(fn, n, bs=BS):
    outs = [fn(i, min(n, i + bs)) for i in range(0, n, bs)]
    if isinstance(outs[0], tuple):
        return tuple(torch.cat([o[k] for o in outs]) for k in range(len(outs[0])))
    return torch.cat(outs)


def decode_detect(tok, codes):
    import evalmetrics as EM
    fr = C.decode(tok, codes)
    return EM.detect(fr[:, None])[:, 0], C.u8(fr)


def save(d, item, **rec):
    torch.save(dict(item=item, at=time.strftime("%Y-%m-%d %H:%M:%S"), **rec), os.path.join(d, f"{item}.pt.tmp"))
    os.replace(os.path.join(d, f"{item}.pt.tmp"), os.path.join(d, f"{item}.pt"))
    tick(); print("saved", item, flush=True)


# ------------------------------------------------------------------------------------------------------------ GPU items
@torch.no_grad()
def item_fwd2(d, tok, m, ctx, ev):
    ids = torch.arange(N_VAL, device=ctx.device)
    v, z1, z2 = batched(lambda i, j: HS.sample(m, ctx[i:j], ids[i:j], SEED_VAL, R_VAL), N_VAL)
    det, fr = decode_detect(tok, v)
    cctx = ctx[:N_COV].repeat_interleave(K_COV, 0)
    cids = torch.arange(N_COV * K_COV, device=ctx.device)
    cv, cz1, cz2 = batched(lambda i, j: HS.sample(m, cctx[i:j], cids[i:j], SEED_COV, R_COV), len(cids))
    cdet, _ = decode_detect(tok, cv)
    from eval3 import lap
    save(d, "fwd2", det=det, frames_u8=fr, codes=v.short().cpu(), z1=z1.cpu(), z2=z2.cpu(),
         cov_det=cdet.view(N_COV, K_COV, 10, 2, 2), cov_z1=cz1.cpu(), cov_z2=cz2.cpu(),
         sharp=lap(fr.float() / 255) / lap(ev.frames[:N_VAL, 5:].float()))


@torch.no_grad()
def posterior_all(m, ctx, true, n):
    ids = torch.arange(n, device=ctx.device)
    z1, z2, _, _ = batched(lambda i, j: HS.posterior_plan(m, ctx[i:j], true[i:j], ids[i:j], SEED_POST), n)
    return z1, z2


@torch.no_grad()
def item_oracle(d, tok, m, ctx, true, n=N_VAL, name="oracle"):
    z1, z2 = posterior_all(m, ctx, true, n)
    ids = torch.arange(n, device=ctx.device)
    v = batched(lambda i, j: HS.realize(m, ctx[i:j], ids[i:j], R_VAL, z1[i:j], z2[i:j]), n)
    det, fr = decode_detect(tok, v)
    save(d, name, det=det, frames_u8=fr, z1=z1.cpu(), z2=z2.cpu(), n=n)
    return z1, z2


@torch.no_grad()
def item_cond(d, tok, m, ctx, true, n=N_COND, conds=None):
    dev = ctx.device
    ids = torch.arange(n, device=dev)
    x = ctx[:n]
    z1, z2 = posterior_all(m, ctx, true, n)
    z1s = z1.roll(-1, 0)                                              # context i + 1's posterior z1
    r1 = HS.random_codes(ids, SEED_RAND1, HM.K1, HM.C1, dev)
    r2 = HS.random_codes(ids, SEED_RAND2, HM.K2, HM.C2, dev, tag=871)
    T = torch.ones_like(z1, dtype=torch.bool); F1 = ~T
    T2 = torch.ones_like(z2, dtype=torch.bool); F2 = ~T2
    zr = batched(lambda i, j: HS.prior_plan(m, x[i:j], ids[i:j], SEED_REGEN, z1_fixed=z1[i:j])[1], n)
    zrs = batched(lambda i, j: HS.prior_plan(m, x[i:j], ids[i:j], SEED_REGEN, z1_fixed=z1s[i:j])[1], n)
    spec = dict(FULL=(z1, z2, F1, F2, R_VAL), COARSE=(z1, z2, F1, T2, R_VAL), FINE=(z1, z2, T, F2, R_VAL),
                NOPLAN=(z1, z2, T, T2, R_VAL), RANDZ1=(r1, z2, F1, F2, R_VAL), RANDZ2=(z1, r2, F1, F2, R_VAL),
                FULL_K2=(z1, z2, F1, F2, R_K2), RANDZ1_K2=(r1, z2, F1, F2, R_K2), RANDZ2_K2=(z1, r2, F1, F2, R_K2),
                SWAPZ1=(z1s, z2, F1, F2, R_VAL), REGEN=(z1, zr, F1, F2, R_VAL), SWAPZ1_REGEN=(z1s, zrs, F1, F2, R_VAL))
    out = {}
    for name, (a, b, ha, hb, rs) in spec.items():
        if conds and name not in conds:
            continue
        v = batched(lambda i, j: HS.realize(m, x[i:j], ids[i:j], rs, a[i:j], b[i:j], ha[i:j], hb[i:j]), n)
        det, fr = decode_detect(tok, v)
        out[name] = dict(det=det, frames_u8=fr)
        tick()
    save(d, "cond" if not conds else "cond_" + "_".join(conds), conds=out, z1=z1.cpu(), z2=z2.cpu(), z1_swap=z1s.cpu(),
         z2_regen=zr.cpu(), z2_swap_regen=zrs.cpu(), n=n,
         regen_code_agreement=float((zr == zrs).float().mean()))


@torch.no_grad()
def item_fixc(d, tok, m, ctx):
    dev = ctx.device
    ids = torch.arange(N_FIX, device=dev)
    x = ctx[:N_FIX]
    z1 = batched(lambda i, j: HS.prior_plan(m, x[i:j], ids[i:j], SEED_FIX_Z1)[0], N_FIX)
    dets, dets_ind, zz = [], [], []
    for j in range(K_FIX):
        z2 = batched(lambda a, b: HS.prior_plan(m, x[a:b], ids[a:b], SEED_FIX_Z2 + j, z1_fixed=z1[a:b])[1], N_FIX)
        v = batched(lambda a, b: HS.realize(m, x[a:b], ids[a:b], SEED_FIX_R + j, z1[a:b], z2[a:b]), N_FIX)
        dets.append(decode_detect(tok, v)[0]); zz.append(z2.cpu())
        v2 = batched(lambda a, b: HS.sample(m, x[a:b], ids[a:b], SEED_FIX_IND + j, SEED_FIX_R + j)[0], N_FIX)
        dets_ind.append(decode_detect(tok, v2)[0])
        tick()
    save(d, "fixc", det_fixed=torch.stack(dets, 1), det_indep=torch.stack(dets_ind, 1), z1=z1.cpu(), z2=torch.stack(zz, 1))


@torch.no_grad()
def item_post(d, m, ctx, true, tok):
    dev = ctx.device
    ids = torch.arange(N_VAL, device=dev)

    def q_of(x, c, ii):
        z1, z2, lq1, lq2 = HS.posterior_plan(m, x, c, ii, SEED_POST)
        return z1, z2, F.softmax(lq1, -1).half(), F.softmax(lq2, -1).half()
    z1, z2, q1, q2 = batched(lambda i, j: q_of(ctx[i:j], true[i:j], ids[i:j]), N_VAL)
    f = torch.load(F2_FUT, weights_only=False)
    fc = f["codes"].long().to(dev)
    nf = fc.shape[0]
    fctx = ctx[:nf // 16].repeat_interleave(16, 0)
    fids = torch.arange(nf, device=dev)
    fz1, fz2, fq1, fq2 = batched(lambda i, j: q_of(fctx[i:j], fc[i:j], fids[i:j]), nf)
    # indirect influence in plan space: KL(p(z2 | c, z1*) || p(z2 | c, z1')) with z1' = context i+1's posterior z1
    no2 = torch.ones_like(z2, dtype=torch.bool)

    def kl_swap(i, j):
        h1 = torch.zeros_like(z1[i:j], dtype=torch.bool)
        _, a = HS.plan_logprobs(m, ctx[i:j], z1[i:j], z2[i:j], h1, no2[i:j])
        _, b = HS.plan_logprobs(m, ctx[i:j], z1.roll(-1, 0)[i:j], z2[i:j], h1, no2[i:j])
        _, c0 = HS.plan_logprobs(m, ctx[i:j], z1[i:j], z2[i:j], ~h1, no2[i:j])
        return (a.exp() * (a - b)).sum(-1), (a.exp() * (a - c0)).sum(-1)
    kls, klc = batched(kl_swap, N_VAL)
    save(d, "post", z1=z1.cpu(), z2=z2.cpu(), q1=q1.cpu(), q2=q2.cpu(), f_z1=fz1.cpu(), f_z2=fz2.cpu(), f_q1=fq1.cpu(),
         f_q2=fq2.cpu(), f_pos=f["pos"], kl_z2_swapz1=kls.cpu(), kl_z2_vs_hidden_z1=klc.cpu())


@torch.no_grad()
def item_lik(d, m, ctx, true, n=1024, name="lik"):
    ids = torch.arange(n, device=ctx.device)
    parts = []
    for i in range(0, n, 128):
        j = min(i + 128, n)                                                # n need not be a multiple of 128
        r = HK.lik_stats(m, ctx[i:j], true[i:j], ids[i:j], SEED_POST, n_masks=4)
        r.update(shortcut(m, ctx[i:j], true[i:j], ids[i:j]))
        parts.append(r)
    res = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    save(d, name, res=res, summary=HK.summarize(res))


@torch.no_grad()
def shortcut(m, ctx, codes, ids):
    """T6 (PPL-3 shortcut measure on p_mask): mean CE of a level's hidden slots with m = 0 vs m = 1 visible same-level
    slot (keyed slot), the coarser level visible for level 2."""
    z1, z2, _, _ = HS.posterior_plan(m, ctx, codes, ids, SEED_POST)
    out = {}
    for lv, K, z in ((1, HM.K1, z1), (2, HM.K2, z2)):
        j = (HS.SS.keyed(ids, SEED_POST, lv, 0, 890, (1,), ctx.device)[:, 0] * K).long().clamp_(0, K - 1)
        vis = F.one_hot(j, K).bool()
        h1 = torch.zeros_like(z1, dtype=torch.bool) if lv == 2 else torch.ones_like(z1, dtype=torch.bool)
        h2 = torch.ones_like(z2, dtype=torch.bool)
        r = []
        for hid in (torch.ones_like(vis), ~vis):
            if lv == 1:
                lp, _ = HS.plan_logprobs(m, ctx, z1, z2, hid, h2)
            else:
                _, lp = HS.plan_logprobs(m, ctx, z1, z2, h1, hid)
            nll = -lp.gather(-1, z[..., None])[..., 0]
            sel = ~vis                                                  # the same slots in both conditions
            r.append((nll * sel).sum(1) / sel.sum(1))
        out[f"ce_m0_l{lv}"], out[f"ce_m1_l{lv}"] = r[0].cpu().numpy(), r[1].cpu().numpy()
    return out


def item_cost(d, m, ctx, tok):
    """HRC's own FLOPs (FlopCounterMode) per training step (batch 32) and per generated sample, and latency per 256-sample
    batch. G-FLAT is NOT re-measured: its numbers are Stage 0's (results/s3/stage0/stage0_analysis.json: 17.68 GFLOPs
    per pass, 8 passes = 141.4 GFLOPs per sample, 8.9-9.4 ms per sample) and its training-step FLOPs are counted once on
    CPU in hrc_cost.py."""
    from torch.utils.flop_counter import FlopCounterMode
    import hrc_loss as HL
    dev = ctx.device
    res = dict(params=HM.param_report(m))
    x = ctx[:32]
    codes, _ = C.encode(tok, C.dev2().frames[:32], bs=32)
    m.train()
    with FlopCounterMode(display=False) as fc:
        with torch.autocast("cuda", dtype=torch.float16):
            loss, _ = HL.step_loss(m, x, codes)
        loss.backward()
    res["train_step_flops_hrc_b32"] = fc.get_total_flops()
    m.zero_grad(set_to_none=True); m.eval()
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            HS.sample(m, x, torch.arange(32, device=dev), SEED_VAL, R_VAL)
    res["infer_flops_per_sample_hrc"] = fc.get_total_flops() / 32

    def sync():
        torch.cuda.synchronize(); return time.time()
    xb, ib = ctx[:256], torch.arange(256, device=dev)
    tm = {k: [] for k in ("hrc_plan", "hrc_realize", "hrc_total")}
    for rep in range(4):
        t = sync(); z1, z2 = HS.prior_plan(m, xb, ib, SEED_VAL + rep); tm["hrc_plan"].append(sync() - t)
        t = sync(); HS.realize(m, xb, ib, R_VAL + rep, z1, z2); tm["hrc_realize"].append(sync() - t)
        tm["hrc_total"].append(tm["hrc_plan"][-1] + tm["hrc_realize"][-1])
    res["latency_sec_per_256"] = {k: dict(each=v, median_after_first=float(np.median(v[1:]))) for k, v in tm.items()}
    res["passes_per_sample"] = len(HS.Z1_COUNTS) + len(HS.Z2_COUNTS) + len(HS.V_COUNTS)
    res["note"] = "shared TITAN RTX; latency medians exclude the first (warm-up) repetition; G-FLAT reference: Stage 0"
    json.dump(res, open(os.path.join(d, "cost.json"), "w"), indent=1)
    tick()


N_CURVE, SEED_VIS, N_VIS, K_VIS = 256, 46_001, 6, 4


@torch.no_grad()
def item_curve(d, tok, arm, ctx, true, dev):
    """sampled-plan (PRIOR) vs posterior-plan (ORACLE) quality through training: every preserved checkpoint at steps
    1,000, 2,000, ..., plus the final one, on dev2 contexts 0..255 with the fwd2 / oracle keys."""
    import glob
    gd = H.run_dir(arm)
    paths = sorted(p for p in glob.glob(os.path.join(gd, "gen_step*.pt")) if int(p[-8:-3]) % 1000 == 0 or p.endswith("07500.pt"))
    out = {}
    ids = torch.arange(N_CURVE, device=dev)
    x, t = ctx[:N_CURVE], true[:N_CURVE]
    for p in paths:
        step = int(p[-8:-3])
        m = load_model(p, dev)
        v, _, _ = batched(lambda i, j: HS.sample(m, x[i:j], ids[i:j], SEED_VAL, R_VAL), N_CURVE)
        z1, z2, _, _ = batched(lambda i, j: HS.posterior_plan(m, x[i:j], t[i:j], ids[i:j], SEED_POST), N_CURVE)
        vo = batched(lambda i, j: HS.realize(m, x[i:j], ids[i:j], R_VAL, z1[i:j], z2[i:j]), N_CURVE)
        out[step] = dict(prior_det=decode_detect(tok, v)[0], oracle_det=decode_detect(tok, vo)[0])
        tick()
    save(d, "curve", steps=out, n=N_CURVE)


N_CURVE_COV = 64


def curve2_paths(arm):
    """{step: checkpoint} for every preserved checkpoint of the run (gen_120k.pt is step 3,750)."""
    import glob
    gd = H.run_dir(arm)
    out = {int(os.path.basename(p)[8:13]): p for p in glob.glob(os.path.join(gd, "gen_step*.pt"))}
    g120 = os.path.join(gd, "gen_120k.pt")
    if os.path.exists(g120) and 3750 not in out:
        out[3750] = g120
    return dict(sorted(out.items()))


@torch.no_grad()
def item_curve2(d, tok, arm, ctx, true, dev):
    """learning curves (exploratory continuation, PROTOCOL_HRC.md §11): PRIOR / ORACLE / NOPLAN on contexts 0..255 and
    COV 64 x 16 PRIOR draws at every preserved checkpoint. Resumable per step (curve2_<step>.pt)."""
    ids = torch.arange(N_CURVE, device=dev)
    x, t = ctx[:N_CURVE], true[:N_CURVE]
    cctx = ctx[:N_CURVE_COV].repeat_interleave(K_COV, 0)
    cids = torch.arange(N_CURVE_COV * K_COV, device=dev)
    for step, p in curve2_paths(arm).items():
        if os.path.exists(os.path.join(d, f"curve2_{step:05d}.pt")):
            continue
        m = load_model(p, dev)
        v, _, _ = batched(lambda i, j: HS.sample(m, x[i:j], ids[i:j], SEED_VAL, R_VAL), N_CURVE)
        z1, z2, _, _ = batched(lambda i, j: HS.posterior_plan(m, x[i:j], t[i:j], ids[i:j], SEED_POST), N_CURVE)
        vo = batched(lambda i, j: HS.realize(m, x[i:j], ids[i:j], R_VAL, z1[i:j], z2[i:j]), N_CURVE)
        hid1, hid2 = torch.ones_like(z1, dtype=torch.bool), torch.ones_like(z2, dtype=torch.bool)
        vn = batched(lambda i, j: HS.realize(m, x[i:j], ids[i:j], R_VAL, z1[i:j], z2[i:j], hid1[i:j], hid2[i:j]), N_CURVE)
        cv, _, _ = batched(lambda i, j: HS.sample(m, cctx[i:j], cids[i:j], SEED_COV, R_COV), len(cids))
        rec = dict(step=step, ckpt=p, n=N_CURVE, n_cov=N_CURVE_COV)
        for k, vv in (("prior", v), ("oracle", vo), ("noplan", vn)):
            det, fr = decode_detect(tok, vv)
            rec[f"{k}_det"], rec[f"{k}_frames_u8"] = det, fr
        rec["cov_det"] = decode_detect(tok, cv)[0].view(N_CURVE_COV, K_COV, 10, 2, 2)
        save(d, f"curve2_{step:05d}", **rec)
        del m


@torch.no_grad()
def item_passes8(d, tok, m, ctx, true):
    """DIAGNOSTIC (not compute-matched): 8 realization passes instead of 4, concept draws held fixed (PRIOR plans with the
    fwd2 plan keys, ORACLE plans with the posterior keys), 2,048 contexts, realization keys R_VAL."""
    dev = ctx.device
    ids = torch.arange(N_VAL, device=dev)
    c8 = HS.SS.cosine_counts(Mo.N_TOK, 8)
    z1p, z2p = batched(lambda i, j: HS.prior_plan(m, ctx[i:j], ids[i:j], SEED_VAL), N_VAL)
    z1o, z2o = posterior_all(m, ctx, true, N_VAL)
    out = dict(counts8=tuple(c8), counts4=tuple(HS.V_COUNTS), n=N_VAL,
               label="DIAGNOSTIC: 8 vs 4 video-realization passes with the concept draw held fixed; NOT a compute-matched comparison")
    for k, (a, b) in (("prior", (z1p, z2p)), ("oracle", (z1o, z2o))):
        v = batched(lambda i, j: HS.realize(m, ctx[i:j], ids[i:j], R_VAL, a[i:j], b[i:j], counts=c8), N_VAL)
        det, fr = decode_detect(tok, v)
        out[f"{k}8_det"], out[f"{k}8_frames_u8"] = det, fr
        tick()
    save(d, "passes8", z1_prior=z1p.cpu(), z2_prior=z2p.cpu(), z1_oracle=z1o.cpu(), z2_oracle=z2o.cpu(), **out)


@torch.no_grad()
def item_visual(d, tok, m, ctx, true):
    """visual comparisons on N_VIS contexts, every row realized with the SAME realization key:
      fixz1   z1 = one prior draw, z2 resampled from p(z2 | c, z1) K_VIS times
      fixz2   z2 = one prior draw (given its own z1), z1 replaced by K_VIS other prior draws (z2 held fixed; a direct
              intervention: no z1 is drawn given z2, since the coarse-given-fine conditional is disabled)
      indep   K_VIS independent ancestral draws
      oracle  the posterior plan of the true future, and the true future itself"""
    dev = ctx.device
    x = ctx[:N_VIS]
    ids = torch.arange(N_VIS, device=dev)
    z1a, z2a = HS.prior_plan(m, x, ids, SEED_VIS)
    rows = dict(fixz1=[], fixz2=[], indep=[])
    for j in range(K_VIS):
        z2j = HS.prior_plan(m, x, ids, SEED_VIS + 10 + j, z1_fixed=z1a)[1]
        rows["fixz1"].append(HS.realize(m, x, ids, SEED_VIS + 99, z1a, z2j))
        z1j = HS.prior_plan(m, x, ids, SEED_VIS + 20 + j)[0]
        rows["fixz2"].append(HS.realize(m, x, ids, SEED_VIS + 99, z1j, z2a))
        rows["indep"].append(HS.sample(m, x, ids, SEED_VIS + 30 + j, SEED_VIS + 99)[0])
    z1o, z2o, _, _ = HS.posterior_plan(m, x, true[:N_VIS], ids, SEED_POST)
    vo = HS.realize(m, x, ids, SEED_VIS + 99, z1o, z2o)
    fr = {k: torch.stack([C.u8(C.decode(tok, v)) for v in vs], 1) for k, vs in rows.items()}     # N_VIS, K, 10, 64, 64
    save(d, "visual", frames=fr, oracle=C.u8(C.decode(tok, vo)), truth=C.u8(C.dev2().frames[:N_VIS, 5:].float()),
         context_last=C.u8(C.dev2().frames[:N_VIS, 4].float()))


def render_visual(d):
    """CPU: PNG grids (results/hrc/visual/<arm>_<mode>_ctx<i>.png): rows = truth, oracle, then the K_VIS variants;
    columns = frames 5..14 (the last context frame first)."""
    from PIL import Image
    r = torch.load(os.path.join(d, "visual.pt"), weights_only=False)
    arm = os.path.basename(d)
    out = os.path.join(H.RES, "visual"); os.makedirs(out, exist_ok=True)
    for mode, fr in r["frames"].items():
        for i in range(fr.shape[0]):
            rows = [r["truth"][i], r["oracle"][i]] + [fr[i, k] for k in range(fr.shape[1])]
            ctxf = r["context_last"][i]
            grid = np.concatenate([np.concatenate([ctxf.numpy()] + [f.numpy() for f in row], 1) for row in rows], 0)
            Image.fromarray(grid.astype(np.uint8)).resize((grid.shape[1] * 2, grid.shape[0] * 2), Image.NEAREST).save(
                os.path.join(out, f"{arm}_{mode}_ctx{i}.png"))


# ------------------------------------------------------------------------------------------------------------ stages
ITEMS = ("fwd2", "oracle", "cond", "fixc", "post", "lik", "cost", "curve", "visual", "mid", "curve2", "passes8")


def midpoint_gate(arm, wait_s=30, max_wait_h=4.0):
    """preregistered midpoint rule (PROTOCOL_HRC.md §4): a run stopped by the rule gets no final evaluation. For a final
    (non-mid) arm whose run has a midpoint checkpoint, wait until the midpoint analysis exists; return True if the rule
    stopped the run (the evaluation is then skipped and SKIPPED_MIDPOINT_STOP is written). Added 2026-12-30 because the
    midpoint decision can arrive after training has finished (the evaluation gate waits for the CPU dry run)."""
    c = H.continuation_of(arm)
    if c is not None:                       # documented post-hoc amendment: explicit, logged, never silent
        H.require_continuation_approval(arm)
        msg = f"{c['label']} ({c['protocol']}); preregistered midpoint verdict of {c['run_prefix']} preserved"
        open(os.path.join(H.edir(arm), "EXPLORATORY_CONTINUATION"), "w", encoding="utf-8").write(msg)
        print("midpoint gate: exploratory continuation:", msg, flush=True)
        return False
    e = H.require_experiment_approval(arm)
    if e is not None:                       # §12 follow-up experiments: no midpoint rule (preregistered there); explicit
        open(os.path.join(H.edir(arm), "EXPLORATORY_EXPERIMENT"), "w", encoding="utf-8").write(f"{e['label']} ({e['protocol']})")
        print("midpoint gate: §12 experiment, no midpoint rule:", e["protocol"], flush=True)
        return False
    if arm.endswith("_mid") or not os.path.exists(os.path.join(H.run_dir(arm), "gen_120k.pt")):
        return False
    import hrc_analyze as HA
    mp = os.path.join(H.RES, HA.analysis_name(arm.rsplit("_s", 1)[0], True))
    t0 = time.time()
    while not os.path.exists(mp):
        if time.time() - t0 > max_wait_h * 3600:
            raise RuntimeError(f"no midpoint analysis after {max_wait_h} h: {mp}")
        time.sleep(wait_s)
    time.sleep(2)
    if json.load(open(mp)).get("midpoint_stop"):
        open(os.path.join(H.edir(arm), "SKIPPED_MIDPOINT_STOP"), "w").write(f"final evaluation skipped: midpoint stop rule ({mp})")
        print("midpoint stop rule fired: final evaluation skipped", arm, flush=True)
        return True
    return False


def stage_gen(a):
    global JOB
    if midpoint_gate(a.arm):
        return
    H.require_gpu_approval(f"evaluation {a.arm}")
    if H.continuation_of(a.arm) is not None:
        H.require_continuation_approval(a.arm)
    dev = torch.device("cuda")
    JOB = C.ledger.Job(f"HRC eval {a.arm} {a.items}", mem_gib=C.MEM_EVAL)
    d = H.edir(a.arm)
    if H.split_arm(a.arm)[2].startswith("_at") and not a.ckpt:
        raise SystemExit(f"refused: {a.arm} evaluates an intermediate checkpoint and needs --ckpt")
    ckpt = a.ckpt or H.GEN(a.arm)
    tok = C.load_tok("A_ovr")
    m = load_model(ckpt, dev)
    ev = C.dev2()
    true, ctx = C.encode(tok, ev.frames[:N_VAL])
    json.dump(dict(arm=a.arm, ckpt=ckpt, items=a.items, at=time.strftime("%Y-%m-%d %H:%M:%S"),
                   label=(H.continuation_of(a.arm) or H.EXPERIMENTS.get(H.split_arm(a.arm)[0]) or {}).get("label")),
              open(os.path.join(d, "config_gen.json"), "a"))
    done = lambda it: os.path.exists(os.path.join(d, f"{it}.pt")) or (it == "cost" and os.path.exists(os.path.join(d, "cost.json")))
    done_curve2 = lambda: all(os.path.exists(os.path.join(d, f"curve2_{st:05d}.pt")) for st in curve2_paths(a.arm))
    for it in a.items.split(","):
        if done(it) or (it == "curve2" and done_curve2()):
            continue
        if it == "fwd2":
            item_fwd2(d, tok, m, ctx, ev)
        elif it == "oracle":
            item_oracle(d, tok, m, ctx, true)
        elif it == "cond":
            item_cond(d, tok, m, ctx, true)
        elif it == "fixc":
            item_fixc(d, tok, m, ctx)
        elif it == "post":
            item_post(d, m, ctx, true, tok)
        elif it == "lik":
            item_lik(d, m, ctx, true)
        elif it == "cost":
            item_cost(d, m, ctx, tok)
        elif it == "curve":
            item_curve(d, tok, a.arm, ctx, true, dev)
        elif it == "visual":
            item_visual(d, tok, m, ctx, true)
        elif it == "curve2":
            item_curve2(d, tok, a.arm, ctx, true, dev)
        elif it == "passes8":
            item_passes8(d, tok, m, ctx, true)
        elif it == "mid":                                   # midpoint: run with --ckpt gen_120k.pt and a *_mid arm name
            item_cond(d, tok, m, ctx, true, n=N_COND, conds=("FULL", "NOPLAN"))
            item_lik(d, m, ctx, true, n=256, name="lik_mid")
            os.replace(os.path.join(d, "cond_FULL_NOPLAN.pt"), os.path.join(d, "mid.pt"))
        else:
            raise ValueError(it)
    JOB.close()


# ------------------------------------------------------------------------------------------------------------ CPU scoring
def per_video(det, ev, idx, frames=None):
    """det (n, 10, 2, 2) -> dict of per-video arrays: ill, worst, vref (distance to the nearest of 64 refs), det_px, idn,
    and the legal-graph tracked positions (n, 11, 2, 2) (frame 4 prepended)."""
    import evalmetrics as EM
    import metrics as M
    det = torch.as_tensor(det).float()
    sc = EM.score(det[:, None], ev, idx, frames=None if frames is None else torch.as_tensor(frames).float() / 255)
    raw = EM.with_frame4(det[:, None], ev, idx)[:, 0]
    tp = M.track_legal(raw, ev.pos[idx, 0], [ev.graphs[i] for i in idx]).numpy().astype(np.float64)
    refs = ev.refs[idx].numpy().astype(np.float64)
    dist = np.sqrt(((tp[:, None] - refs) ** 2).sum(-1).mean((-1, -2))).min(1)
    out = dict(ill=sc["ill"], worst=sc["ill_worst_px"], det_px=sc["det_px"], vref_dist=dist,
               vref=(dist <= EM.EPS_COV).astype(float), tracked=tp.astype(np.float32))
    if "idn" in sc:
        out["idn"] = sc["idn"]
    return out


def score_det(path_npz, det, ev, idx, frames=None, chunk=256):
    if os.path.exists(path_npz):
        return dict(np.load(path_npz))
    parts = []
    for i in range(0, len(idx), chunk):
        cp = f"{path_npz}.c{i // chunk}.npz"
        if not os.path.exists(cp):
            r = per_video(det[i:i + chunk], ev, idx[i:i + chunk], None if frames is None else frames[i:i + chunk])
            np.savez(cp + ".tmp.npz", **r); os.replace(cp + ".tmp.npz", cp)
        parts.append(dict(np.load(cp)))
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez(path_npz + ".tmp.npz", **out); os.replace(path_npz + ".tmp.npz", path_npz)
    for i in range(0, len(idx), chunk):
        os.remove(f"{path_npz}.c{i // chunk}.npz")
    return out


def stage_score(a):
    torch.set_num_threads(4)
    d = H.edir(a.arm)
    if os.path.exists(os.path.join(d, "SKIPPED_MIDPOINT_STOP")):
        print("skipped (midpoint stop rule)", a.arm, flush=True)
        return
    ev = C.dev2()
    p = os.path.join(d, "fwd2.pt")
    if os.path.exists(p) and not os.path.exists(os.path.join(d, "fwd2.npz")):          # eval3-compatible scoring
        r = torch.load(p, weights_only=False)
        cache = os.path.join(d, "chunks", "fwd2"); os.makedirs(os.path.dirname(cache), exist_ok=True)
        out = {f"val_{k}": v for k, v in C.score_chunked(cache + "_val", r["det"], ev, frames=r["frames_u8"]).items()}
        out.update({f"cov_{k}": v for k, v in C.score_chunked(cache + "_cov", r["cov_det"], ev, cov=True, chunk=32).items()})
        np.savez(os.path.join(d, "fwd2.npz"), **out); print("scored fwd2", flush=True)
    if os.path.exists(p):
        r = torch.load(p, weights_only=False)
        score_det(os.path.join(d, "fwd2_pv.npz"), r["det"], ev, np.arange(N_VAL))
    for item in ("oracle", "mid"):
        p = os.path.join(d, f"{item}.pt")
        if os.path.exists(p):
            r = torch.load(p, weights_only=False)
            if item == "oracle":
                score_det(os.path.join(d, "oracle_pv.npz"), r["det"], ev, np.arange(r["n"]), r["frames_u8"])
            else:
                for k, v in r["conds"].items():
                    score_det(os.path.join(d, f"mid_{k}_pv.npz"), v["det"], ev, np.arange(r["n"]), v["frames_u8"])
    p = os.path.join(d, "cond.pt")
    if os.path.exists(p):
        r = torch.load(p, weights_only=False)
        for k, v in r["conds"].items():
            score_det(os.path.join(d, f"cond_{k}_pv.npz"), v["det"], ev, np.arange(r["n"]), v["frames_u8"])
    p = os.path.join(d, "fixc.pt")
    if os.path.exists(p):
        r = torch.load(p, weights_only=False)
        for key in ("det_fixed", "det_indep"):
            det = r[key]                                                      # n, K, 10, 2, 2
            n, K = det.shape[:2]
            idx = np.repeat(np.arange(n), K)
            score_det(os.path.join(d, f"fixc_{key}_pv.npz"), det.reshape(n * K, 10, 2, 2), ev, idx)
    p = os.path.join(d, "curve.pt")
    if os.path.exists(p):
        r = torch.load(p, weights_only=False)
        for step, v in r["steps"].items():
            for k in ("prior", "oracle"):
                score_det(os.path.join(d, f"curve_{step:05d}_{k}_pv.npz"), v[f"{k}_det"], ev, np.arange(r["n"]))
    import glob
    for p in sorted(glob.glob(os.path.join(d, "curve2_*.pt"))):
        step = int(os.path.basename(p)[7:12])
        r = torch.load(p, weights_only=False)
        for k in ("prior", "oracle", "noplan"):
            if f"{k}_det" not in r:                                         # E1 curves (no concepts): prior only (§12.5)
                continue
            score_det(os.path.join(d, f"curve2_{step:05d}_{k}_pv.npz"), r[f"{k}_det"], ev, np.arange(r["n"]), r[f"{k}_frames_u8"])
        q = os.path.join(d, f"curve2_{step:05d}_cov.npz")
        if not os.path.exists(q):
            cache = os.path.join(d, "chunks", f"curve2_{step:05d}_cov"); os.makedirs(os.path.dirname(cache), exist_ok=True)
            np.savez(q, **C.score_chunked(cache, r["cov_det"], ev, cov=True, chunk=32))
    p = os.path.join(d, "passes8.pt")
    if os.path.exists(p):
        r = torch.load(p, weights_only=False)
        for k in ("prior8", "oracle8"):
            score_det(os.path.join(d, f"passes8_{k}_pv.npz"), r[f"{k}_det"], ev, np.arange(r["n"]), r[f"{k}_frames_u8"])
    if os.path.exists(os.path.join(d, "visual.pt")):
        render_visual(d)
    open(os.path.join(d, "DONE_score"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    assert not torch.cuda.is_initialized()


def stage_basevref(a):
    """per-video VREF / LEGAL / tracked positions of the frozen baselines' existing fwd2 samples (CPU; no GPU)."""
    torch.set_num_threads(4)
    ev = C.dev2()
    out = os.path.join(H.RUNS, "baselines"); os.makedirs(out, exist_ok=True)
    for (b, s), dd in H.BASE_FWD2.items():
        r = torch.load(os.path.join(dd, "fwd2.pt"), weights_only=False)
        res = score_det(os.path.join(out, f"{b}_s{s}_fwd2_pv.npz"), r["det"], ev, np.arange(N_VAL))
        z = np.load(os.path.join(dd, "fwd2.npz"))
        assert np.array_equal(res["ill"].astype(bool), z["val_ill"].astype(bool)), f"{b}_s{s}: ILL does not reproduce"
        print(b, s, "LEGAL", 1 - res["ill"].mean(), "VREF", res["vref"].mean(), flush=True)
    assert not torch.cuda.is_initialized()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("gen", "score", "basevref"))
    ap.add_argument("--arm", default="")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--items", default="fwd2,oracle,cond,fixc,post,lik,cost,curve,visual")      # + curve2, passes8 (§11)
    a = ap.parse_args()
    dict(gen=stage_gen, score=stage_score, basevref=stage_basevref)[a.stage](a)


if __name__ == "__main__":
    main()
