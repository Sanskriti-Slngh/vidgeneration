"""CGC training-free diagnostic, GPU stage (PROTOCOL_CGCDIAG.md). Existing checkpoints only; no training; dev2 COV
contexts 0..255 only (confirm3 sealed). Own ledger results/s3/cgcdiag/gpu_ledger.json, cap 1.0 (user approval
2026-12-29); the PPL-2/3/4 ledgers are never written.

Arms: C0 (categorical, soft target), SGSS (VQ sample, soft target), LAT40SG (VQ argmin, hard target); seeds 40, 41.

Parts (all keys new and fixed; module constants below):
  G  gate: 16 fresh prior plans per context (keyed sampler, path log-prob recorded), each realized R_G = 3 times with
     controlled realization keys; per plan: s0 (all-hidden realizer log-lik) of the observed future and of the 16 F2
     valid futures, the 4-pass teacher-forced path log-lik of the observed future, realizer entropy, posterior
     probability, code distances to the observed future's posterior plan, the actual prior loss's push on the plan,
     prior log-probs (sampler path, p0).
  U  plan use: per-token CE of the observed future's hidden tokens with the correct / shuffled / random / masked plan
     at visible fractions 0, 0.25, 0.5, 0.75 (keyed visible sets).
  W  candidate weights: 2 posterior candidates of the observed future (keyed) + the first 2 prior plans of part G;
     log Q under the sampler (posterior candidates: teacher-forced in an independent keyed order), log q, log R
     (path, s0), for the exact extended-space weights (CGC_ESTIMATOR.md §2) and the surrogates.
  E  equivalence: realizations of the observed future's posterior plan (REF) and of variants (independent posterior
     draws, nearest-code and random substitutions of 5 / 10 / 20 slots, shuffled, masked; single-slot random
     substitutions on contexts 0..63) under 2 fixed realization keys shared by all variants.
usage: python cgc_diag.py --arm C0_s40 [--limit 32]      (limit: profile on 32 contexts; outputs to a profile dir)
"""
import os, sys, time, argparse, json
HERE = os.path.dirname(os.path.abspath(__file__))
S3 = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(S3, "ppl4"))
import p4common as Q  # noqa: E402
Q.set_threads()
import p3eval as P3E  # noqa: E402
import p4eval as P4E  # noqa: E402,F401   (registers SG arms; patches loader and posterior plan)
import selvq as SV  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

EP, PS, C = P3E.EP, P3E.PS, Q.C
SS = PS.SS
Mo = PS.Mo
# ------------------------------------------------------------------ ledger: re-point AFTER the imports' asserts
RES = os.path.join(C.RES3, "cgcdiag")
RUNS = os.path.join(C.RUNS3, "cgcdiag")
os.makedirs(RES, exist_ok=True); os.makedirs(RUNS, exist_ok=True)
LEDGER = os.path.join(RES, "gpu_ledger.json")
CAP = 1.0
os.environ["RNCM_LEDGER"], os.environ["RNCM_LEDGER_CAP"] = LEDGER, str(CAP)
os.environ["RNCM_CRASH_LOG"] = os.path.join(RES, "cpu_crash_log.jsonl")
C.ledger.PATH, C.ledger.CAP_H = LEDGER, CAP
assert C.ledger.PATH.endswith(os.path.join("s3", "cgcdiag", "gpu_ledger.json"))

dev = EP.dev
N_S, V, NT = 20, 1024, Mo.N_TOK
NC, KP, R_G = 256, 16, 3
BS = 256
# keys (new; distinct from every earlier evaluation seed)
S_SEED = 71_001                  # prior plan draws
R_SEED_G = 71_010                # + r: realizations of gate plans
POST_SEED_E = 71_100             # + k: posterior draws (k = 0: REF; 1..3 variants; 1, 2 also W candidates)
SIG_SEED = 71_401                # independent sampler order for posterior candidates (W)
RHO_SEED = 71_402                # realizer order for the path log-lik
VIS_SEED = 71_301                # visible sets of part U
SUB_SEED, RND_SEED = 71_501, 71_502
R_SEED_E = 71_201                # + e: realization keys of part E (e = 0, 1)
FRACS = (0.0, 0.25, 0.5, 0.75)
MS = (5, 10, 20)
N_SLOT_CTX = 64
ARMS = {f"{a}_s{s}": a for s in (40, 41) for a in ("C0", "SGSS", "LAT40SG")}
FAMILY = dict(C0="categorical_soft", SGSS="vq_sample_soft", LAT40SG="vq_argmin_hard")


def lsm(x):
    return x.float().log_softmax(-1)


# ------------------------------------------------------------------ model access
def posterior_q(arm, gen, ctx, codes):
    """q (B, 20, V) fp32 and argmax / argmin codes."""
    if ARMS[arm] == "C0":
        q = gen.post.q_of(ctx, codes).float()
        return q, q.argmax(-1)
    q, idx = SV.posterior_q(gen, ctx, codes)
    return q.float(), idx


def posterior_draw(q, ids, seed):
    return SS.KeyDraw(ids, seed, q.device).gumbel(q.log(), SV.POST_TAG_A, 0)


def prior_logits(prior_fn, ctx, s, hid):
    return prior_fn(ctx, s, hid).float()


def order20(ids, seed):
    return SS.KeyDraw(ids, seed, dev).perm(N_S, a=7)


@torch.no_grad()
def draw_with_lp(prior_fn, ctx, ids, seed):
    """p2sample.draw_plan(order random, T 1) + log Q (path) and the per-slot draw probability."""
    B = ctx.shape[0]
    kd = SS.KeyDraw(ids, seed, dev)
    s = torch.zeros(B, N_S, dtype=torch.long, device=dev)
    hid = torch.ones(B, N_S, dtype=torch.bool, device=dev)
    o = kd.perm(N_S, a=7)
    lp = torch.zeros(B, device=dev)
    pj = torch.zeros(B, N_S, device=dev)
    done = 0
    for j, c in enumerate(SS.S_COUNTS):
        pick = torch.zeros(B, N_S, dtype=torch.bool, device=dev)
        pick.scatter_(1, o[:, done:done + c], True)
        ls = prior_logits(prior_fn, ctx, s, hid)
        new = kd.gumbel(ls, 800, j + 1)
        l = lsm(ls).gather(-1, new[..., None])[..., 0]
        lp += (l * pick).sum(1)
        pj = torch.where(pick, l.exp(), pj)
        s = torch.where(pick, new, s)
        hid = hid & ~pick
        done += c
    return s, lp, pj


@torch.no_grad()
def path_lq(prior_fn, ctx, z, ids, seed):
    """log Q(z | c, sigma) by teacher forcing z in the sampler's pass structure, sigma keyed by (ids, seed)."""
    B = ctx.shape[0]
    o = order20(ids, seed)
    s = torch.zeros(B, N_S, dtype=torch.long, device=dev)
    hid = torch.ones(B, N_S, dtype=torch.bool, device=dev)
    lp = torch.zeros(B, device=dev)
    done = 0
    for c in SS.S_COUNTS:
        pick = torch.zeros(B, N_S, dtype=torch.bool, device=dev)
        pick.scatter_(1, o[:, done:done + c], True)
        l = lsm(prior_logits(prior_fn, ctx, s, hid)).gather(-1, z[..., None])[..., 0]
        lp += (l * pick).sum(1)
        s = torch.where(pick, z, s)
        hid = hid & ~pick
        done += c
    return lp


def real_logits(gen, ctx, codes, mask, z, s_hid=None):
    s_hid = torch.zeros(z.shape, dtype=torch.bool, device=dev) if s_hid is None else s_hid
    return SS._logits(gen, ctx, codes, mask, gen.s_embed_ids(z), s_hid)[0]


@torch.no_grad()
def s0_all(gen, ctx, z, futures, s_hid=None):
    """all-hidden realizer: returns (B, n_fut) summed log-lik of each future (futures (B, n_fut, 340)) and the mean
    token entropy (B,). One forward."""
    B = ctx.shape[0]
    mask = torch.ones(B, NT, dtype=torch.bool, device=dev)
    lg = lsm(real_logits(gen, ctx, torch.zeros(B, NT, dtype=torch.long, device=dev), mask, z, s_hid))
    ent = -(lg.exp() * lg).sum(-1).mean(1)
    ll = torch.stack([lg.gather(-1, futures[:, k, :, None])[..., 0].sum(1) for k in range(futures.shape[1])], 1)
    return ll, ent


@torch.no_grad()
def path_lr(gen, ctx, z, x, ids, seed):
    """log R(x | z, c, rho): 4 teacher-forced realizer passes, rho keyed by (ids, seed), cosine counts 26/74/110/130."""
    B = ctx.shape[0]
    o = SS.KeyDraw(ids, seed, dev).perm(NT)
    mask = torch.ones(B, NT, dtype=torch.bool, device=dev)
    lp = torch.zeros(B, device=dev)
    done = 0
    for c in SS.cosine_counts(NT, 4):
        pick = torch.zeros(B, NT, dtype=torch.bool, device=dev)
        pick.scatter_(1, o[:, done:done + c], True)
        lg = lsm(real_logits(gen, ctx, torch.where(mask, torch.zeros_like(x), x), mask, z))
        lp += (lg.gather(-1, x[..., None])[..., 0] * pick).sum(1)
        mask = mask & ~pick
        done += c
    return lp


@torch.no_grad()
def ce_visible(gen, ctx, z, x, ids, frac, s_hid=None):
    """mean and summed CE of the HIDDEN tokens of x when a keyed fraction frac of x is visible."""
    B = ctx.shape[0]
    rank = SS.KeyDraw(ids, VIS_SEED, dev).perm(NT, a=int(round(frac * 100))).argsort(1)
    vis = rank < int(round(frac * NT))
    mask = ~vis
    lg = lsm(real_logits(gen, ctx, torch.where(mask, torch.zeros_like(x), x), mask, z, s_hid))
    ce = -lg.gather(-1, x[..., None])[..., 0]
    m = mask.float()
    return (ce * m).sum(1) / m.sum(1), (ce * m).sum(1)


@torch.no_grad()
def realize_detect(tok, gen, ctx, z, ids, r_seed, s_hid=None, keep_frames=False):
    import evalmetrics as EM
    codes = PS.realize(gen, ctx, ids, r_seed, z, s_hid)
    fr = C.decode(tok, codes)
    det = EM.detect(fr[:, None])[:, 0]
    return det, (fr if keep_frames else None)


def batched(fn, n, *tensors, bs=BS):
    outs = []
    for i in range(0, n, bs):
        outs.append(fn(*[t[i:i + bs] for t in tensors]))
    if isinstance(outs[0], tuple):
        return tuple(torch.cat([o[k] for o in outs]) if outs[0][k] is not None else None for k in range(len(outs[0])))
    return torch.cat(outs)


# ------------------------------------------------------------------ main
@torch.no_grad()
def run(arm, limit=None):
    nc = limit or NC
    out_dir = os.path.join(RUNS, "profile" if limit else "full", arm)
    os.makedirs(out_dir, exist_ok=True)
    job = C.ledger.Job(f"CGC diagnostic {arm}" + (" (profile)" if limit else ""))
    T = {}
    t0 = time.time()
    try:
        tok, gen, prior_fn = EP.load(arm)
        ev = C.dev2()
        x_obs, ctx = C.encode(tok, ev.frames[:nc])
        x_obs = x_obs.long().to(dev)
        fut = torch.load(os.path.join(C.RUNS3, "f2", "futures", "futures_codes.pt"), weights_only=False)["codes"].long()
        fut = fut[:nc * 16].view(nc, 16, NT).to(dev)
        cid = torch.arange(nc, device=dev)
        q_obs, amax = posterior_q(arm, gen, ctx, x_obs)
        soft = ARMS[arm] != "LAT40SG"
        z_ref = posterior_draw(q_obs, cid, POST_SEED_E) if soft else amax
        cb = F.normalize(gen.post.vq.cb.float(), dim=-1)
        job.tick(); T["setup"] = time.time() - t0

        # ---------------- part G
        t = time.time()
        n = nc * KP
        cR = ctx.repeat_interleave(KP, 0)
        pid = torch.arange(n, device=dev)
        z, lq, pdraw = batched(lambda c, i: draw_with_lp(prior_fn, c, i, S_SEED), n, cR, pid)
        z_chk, _ = PS.draw_plan(prior_fn, cR[:64], pid[:64], S_SEED)          # sampler equivalence (protocol §3.1)
        assert torch.equal(z_chk, z[:64]), "draw_with_lp differs from p2sample.draw_plan"
        l0 = lsm(batched(lambda c: prior_logits(prior_fn, c, torch.zeros(c.shape[0], N_S, dtype=torch.long, device=dev),
                                                torch.ones(c.shape[0], N_S, dtype=torch.bool, device=dev)), nc, ctx))
        lp0 = l0.repeat_interleave(KP, 0).gather(-1, z[..., None])[..., 0].sum(1)
        futs = torch.cat([x_obs[:, None], fut], 1).repeat_interleave(KP, 0)          # (n, 17, 340): obs + 16 valid
        s0, ent = batched(lambda c, zz, f: s0_all(gen, c, zz, f), n, cR, z, futs)
        lr_path = batched(lambda c, zz, x, i: path_lr(gen, c, zz, x, i, RHO_SEED), n, cR, z, x_obs.repeat_interleave(KP, 0), cid.repeat_interleave(KP, 0))
        qR, refR = q_obs.repeat_interleave(KP, 0), z_ref.repeat_interleave(KP, 0)
        lqpost = torch.log(qR.gather(-1, z[..., None])[..., 0]).sum(1)
        ham = (z != refR).float().mean(1)
        emb = (1 - (cb[z] * cb[refR]).sum(-1)).mean(1)
        qz = qR.gather(-1, z[..., None])[..., 0]
        ham_exp = (1 - qz).mean(1)                                            # E_q Hamming (soft arms; AH: = ham)
        emb_exp = (1 - (cb[z] * (qR @ cb)).sum(-1)).mean(1)                    # E_q cosine distance
        tgt = qR.gather(-1, z[..., None])[..., 0] if soft else (z == amax.repeat_interleave(KP, 0)).float()
        push = (tgt - pdraw).sum(1)                       # net push of the actual prior loss on the sampled codes
        job.tick()
        dets = []
        for r in range(R_G):
            d, _ = batched(lambda c, zz, i: realize_detect(tok, gen, c, zz, i, R_SEED_G + r), n, cR, z, pid)
            dets.append(d); job.tick()
        torch.save(dict(z=z.short().cpu(), lq_path=lq.cpu(), pdraw=pdraw.cpu(), lp0=lp0.cpu(), s0=s0.cpu(), ent=ent.cpu(),
                        lr_path_obs=lr_path.cpu(), lq_post=lqpost.cpu(), ham=ham.cpu(), emb=emb.cpu(), ham_exp=ham_exp.cpu(), emb_exp=emb_exp.cpu(), push=push.cpu(),
                        det=torch.stack(dets, 1).cpu(), z_ref=z_ref.short().cpu(), nc=nc, soft=soft),
                   os.path.join(out_dir, "gate.pt"))
        T["G"] = time.time() - t

        # ---------------- part U
        t = time.time()
        z_shuf = z_ref.roll(1, 0)
        z_rand = (SS.KeyDraw(cid, RND_SEED, dev).nu() if hasattr(SS.KeyDraw, "nu") else torch.randint(0, V, z_ref.shape, device=dev))
        hid_all = torch.ones(nc, N_S, dtype=torch.bool, device=dev)
        U = {}
        for name, zz, sh in (("correct", z_ref, None), ("shuffled", z_shuf, None), ("random", z_rand, None), ("masked", z_ref, hid_all)):
            for f in FRACS:
                m, s_ = batched(lambda c, a, x, i, h: ce_visible(gen, c, a, x, i, f, h), nc, ctx, zz, x_obs, cid,
                                sh if sh is not None else torch.zeros(nc, N_S, dtype=torch.bool, device=dev))
                U[f"{name}|{f}"] = dict(mean=m.cpu(), sum=s_.cpu())
        torch.save(U, os.path.join(out_dir, "usage.pt"))
        job.tick(); T["U"] = time.time() - t

        # ---------------- part W
        t = time.time()
        W = {}
        if soft:
            for k in (1, 2):
                zp = posterior_draw(q_obs, cid, POST_SEED_E + k)
                W[f"post{k}"] = dict(z=zp.short().cpu(),
                                     lq=batched(lambda c, a, i: path_lq(prior_fn, c, a, i, SIG_SEED + k), nc, ctx, zp, cid).cpu(),
                                     lqpost=torch.log(q_obs.gather(-1, zp[..., None])[..., 0]).sum(1).cpu(),
                                     lp0=l0.gather(-1, zp[..., None])[..., 0].sum(1).cpu(),
                                     lr_path=batched(lambda c, a, x, i: path_lr(gen, c, a, x, i, RHO_SEED), nc, ctx, zp, x_obs, cid).cpu(),
                                     s0=batched(lambda c, a, x: s0_all(gen, c, a, x[:, None])[0][:, 0], nc, ctx, zp, x_obs).cpu())
            zg = z.view(nc, KP, N_S)
            for p in (0, 1):
                W[f"prior{p}"] = dict(z=zg[:, p].short().cpu(), lq=lq.view(nc, KP)[:, p].cpu(), lp0=lp0.view(nc, KP)[:, p].cpu(), lqpost=lqpost.view(nc, KP)[:, p].cpu(),
                                      lr_path=lr_path.view(nc, KP)[:, p].cpu(), s0=s0.view(nc, KP, 17)[:, p, 0].cpu())
            torch.save(W, os.path.join(out_dir, "weights.pt"))
        job.tick(); T["W"] = time.time() - t

        # ---------------- part E
        t = time.time()
        sim = cb @ cb.T
        sim.fill_diagonal_(-2)
        nn_code = sim.argmax(1)                                        # nearest OTHER code (cosine)
        srank = SS.KeyDraw(cid, SUB_SEED, dev).perm(N_S, a=3).argsort(1)
        rnd = torch.stack([SS.KeyDraw(cid, RND_SEED + 1 + i, dev).nu() for i in range(3)], 0) if hasattr(SS.KeyDraw, "nu") else None
        var = dict(REF=(z_ref, None), SHUF=(z_shuf, None), MASK=(z_ref, hid_all))
        if soft:
            for k in (1, 2, 3):
                var[f"POST{k}"] = (posterior_draw(q_obs, cid, POST_SEED_E + k), None)
        for i, m in enumerate(MS):
            sel = srank < m
            var[f"NEAR{m}"] = (torch.where(sel, nn_code[z_ref], z_ref), None)
            var[f"RAND{m}"] = (torch.where(sel, rnd[i], z_ref), None)
        E = {}
        ref_fr = {}
        for e in (0, 1):
            for name, (zz, sh) in var.items():
                d, fr = batched(lambda c, a, i, h: realize_detect(tok, gen, c, a, i, R_SEED_E + e, h, keep_frames=True), nc, ctx, zz, cid,
                                sh if sh is not None else torch.zeros(nc, N_S, dtype=torch.bool, device=dev))
                if name == "REF":
                    ref_fr[e] = fr
                l1 = (fr - ref_fr[e]).abs().mean((1, 2, 3)).cpu()
                E[f"{name}|{e}"] = dict(det=d.cpu(), l1=l1, z=zz.short().cpu(), frames_u8=(fr.clamp(0, 1) * 255).round().to(torch.uint8).cpu())
                job.tick()
        # single-slot random substitutions on contexts 0..63
        ns = min(N_SLOT_CTX, nc)
        rj = SS.KeyDraw(cid[:ns], RND_SEED + 9, dev).nu()
        for e in (0, 1):
            for j in range(N_S):
                zz = z_ref[:ns].clone(); zz[:, j] = rj[:, j]
                d, fr = realize_detect(tok, gen, ctx[:ns], zz, cid[:ns], R_SEED_E + e, None, keep_frames=True)
                E[f"SLOT{j}|{e}"] = dict(det=d.cpu(), l1=(fr - ref_fr[e][:ns]).abs().mean((1, 2, 3)).cpu(), z=zz.short().cpu(),
                                        frames_u8=(fr.clamp(0, 1) * 255).round().to(torch.uint8).cpu())
            job.tick()
        E["_cb"] = cb.half().cpu()
        E["_variants"] = list(var)
        torch.save(E, os.path.join(out_dir, "equiv.pt"))
        T["E"] = time.time() - t
        T["total"] = time.time() - t0
        json.dump(dict(arm=arm, nc=nc, sec=T, done=time.strftime("%Y-%m-%d %H:%M:%S")), open(os.path.join(out_dir, "DONE.json"), "w"), indent=1)
        print(arm, "done", {k: round(v, 1) for k, v in T.items()}, flush=True)
    finally:
        job.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    run(a.arm, a.limit)
