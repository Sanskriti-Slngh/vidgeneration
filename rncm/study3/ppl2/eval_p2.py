"""PPL-2 evaluation (PROTOCOL_PPL2.md §4). GPU stage `gen --arm NAME --parts a,b,...`; CPU stage `score --arm NAME`.

Arms (ARMS below): frozen references GLAT_s40/41 (Study 3), the dedicated prior DP_s40/41 (frozen G-LAT realizer),
G-LAT-40 LAT40_s40/41, the 2 x 2 C0 / CA / CB / CAB _s40/41, G-FLAT GFLAT_s40 (existing std; p3 here) / GFLAT_s41,
pilot PIL_b{beta} (seed 39).

Parts (each skipped when its output exists; every random choice keyed):
  std      eval3.std_stage with the arm's plan sampler installed (prior, order 'random', T 1.0): dev2 fwd2 2,048 x 1 +
           COV 256 x 16, the existing contexts and keys -> runs/s3/eval/P2_<arm>__dev3t/fwd2.pt; and the plans of those
           samples (re-drawn with the same keys) -> runs/s3/ppl2/eval/<arm>/plans_std.pt
  p3       eval3.p3_stage on dev3t (nested 256 x 16 x 8, coupled 256 x 16 x 4, pathway), the same sampler
           -> runs/s3/eval/P2_<arm>__dev3t/   (coordination kappa_T; identical sizes and keys to every Study 3 arm)
  swap     latent swap: ORACLE (posterior plan of the true future) and SHUF (of context i + 1), C1 realization with the
           std R keys, dev2 val 2,048 + COV 256 x 16 (as F1)
  cond     F2 Phase 3 sets for this arm's posterior: VALID (posterior plans of the 16 simulated valid futures of each COV
           context), OTHER (context i + 1's), RECOMB (within-half per-position recombination); C1 with the COV R keys
  ctxuse   context use (user point 2): prior CE of VALID posterior tokens with the correct vs a shuffled context (i + 1),
           everything else fixed, for visible prefixes m = 0, 1, 2, 4, 8, 16 of the random and the slot order; KL and TV
           between the two predicted distributions; per slot at m = 0; plan agreement under a context swap with fixed
           keys vs under a key swap with fixed context (dev2 val 2,048)
  prefixce only the realization CE gains of `prefix` (cheap; also for the VQ references)
  latency  seconds per 256-sample batch: plan sampling, realization, decode + detect
  prefix   plan prefixes (Stage III): ORACLE plan with only m = 1, 2, 4, 8 slots visible (slot order 'first' vs a keyed
           random subset 'rand'), PRIOR plan of only m slots (slot order vs random order), C1; dev2 val contexts 0..1023;
           and realization CE gains (all codes hidden) for m = 0, 1, 2, 4, 8, 20 on 512 contexts
  T07      std with plan temperature 0.7 (secondary, declared)
  slot     std with the slot-order plan sampler (inference-order factor, identical weights)
  pilot    pilot pool (p2splits 'pilot2', 1,024 contexts): PRIOR samples (T 1.0, random order), posterior gain, ORACLE
           realization CE, rate, context use at m = 0
"""
import os, sys
STAGE = sys.argv[1] if len(sys.argv) > 1 else ""
if STAGE == "score" and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":       # eval3.py header (VM pickle crash)
    os.environ.pop("CUDA_VISIBLE_DEVICES")
import argparse, json, time, types
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p2common as P  # noqa: E402  (PPL-2 ledger)
if STAGE == "score":
    sys.argv[1] = "score"
import eval3 as E3  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402
C = P.C
import models as Mo  # noqa: E402
import latent_gen as LG  # noqa: E402
import s3sampler as SS  # noqa: E402
import catgen as CG  # noqa: E402
import p2sample as PS  # noqa: E402
assert C.ledger.PATH == P.LEDGER_P2

dev = E3.dev
N_S, V = LG.N_S, LG.V
N3, K3 = 256, 16
SEED_CU, SEED_PFX, SEED_PIL = 43_001, 43_002, 43_003
MS_CU = (0, 1, 2, 4, 8, 16)
MS_PFX = (1, 2, 4, 8)
N_PFX, N_PFX_CE = 1024, 512


def arms():
    A = {}
    for s in P.SEEDS:
        A[f"GLAT_s{s}"] = dict(kind="lat", gen=P.GLAT_GEN(s), seed=s, prior="joint", frozen_ref=True)
        A[f"DP_s{s}"] = dict(kind="lat", gen=P.GLAT_GEN(s), dprior=P.GEN(f"DP_s{s}"), seed=s, prior="dedicated")
        A[f"LAT40_s{s}"] = dict(kind="lat", gen=P.GEN(f"LAT40_s{s}"), seed=s, prior="joint")
        for c in ("C0", "CA", "CB", "CAB"):
            A[f"{c}_s{s}"] = dict(kind="cat", gen=P.GEN(f"{c}_s{s}"), seed=s, prior="joint")
        A[f"GFLAT_s{s}"] = dict(kind="flat", gen=P.GFLAT_GEN(s), seed=s)
    for b in ("0", "0.1", "0.3", "1"):
        A[f"PIL_b{b}"] = dict(kind="cat", gen=os.path.join(P.RUNS, f"gen_PIL_b{b}", "gen_stop.pt"), seed=P.PILOT_SEED, prior="joint")
    # implementation smoke only (pipeline check + evaluation profile; PROTOCOL_PPL2.md §2.6): the C0 smoke checkpoint
    A["SMOKE_C0"] = dict(kind="cat", gen=os.path.join(P.RUNS, "gen_smoke_C0", "gen_stop.pt"), seed=40, prior="joint", smoke=True)
    return A


ARMS = arms()


def edir(arm, *sub):
    d = os.path.join(P.RUNS, "eval", arm, *sub)
    os.makedirs(d, exist_ok=True)
    return d


def e3name(arm):
    return f"P2_{arm}"


def load(arm):
    spec = ARMS[arm]
    tok = C.load_tok("A_ovr")
    if spec["kind"] == "cat":
        gen = CG.CatGenS(); gen.load_state_dict(torch.load(spec["gen"], map_location="cpu")); gen = gen.to(dev).eval()
    elif spec["kind"] == "flat":
        gen = E3.load_gen("flat", spec["gen"])
    else:
        gen = E3.load_gen("lat", spec["gen"])
    prior_fn = None
    if spec.get("prior") == "joint":
        prior_fn = PS.joint_prior(gen)
    elif spec.get("prior") == "dedicated":
        dp = CG.DPrior(); dp.load_state_dict(torch.load(spec["dprior"], map_location="cpu")); dp = dp.to(dev).eval()
        prior_fn = PS.dedicated_prior(dp)
    return tok, gen, prior_fn


def ns(arm, pool="dev3t"):
    spec = ARMS[arm]
    return types.SimpleNamespace(name=f"{e3name(arm)}__{pool}", arm="flat" if spec["kind"] == "flat" else "lat", tok="A_ovr",
                                 limit=0, pool=pool, marker="")


def save_item(d, codes, tok, ev, n_val, cov_codes=None, **extra):
    import evalmetrics as EM
    fr = C.decode(tok, codes)
    rec = dict(item="fwd2", det=EM.detect(fr[:, None])[:, 0], frames_u8=C.u8(fr), codes=codes.short().cpu(),
               sharp=E3.lap(fr) / E3.lap(ev.frames[:n_val, 5:].float()), **extra)
    if cov_codes is not None:
        rec["cov_det"] = EM.detect(C.decode(tok, cov_codes)[:, None])[:, 0].view(-1, K3, 10, 2, 2)
    torch.save(rec, os.path.join(d, "fwd2.pt"))
    open(os.path.join(d, "DONE_gen"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


def batched(fn, n, bs=E3.BS):
    return torch.cat([fn(i, min(n, i + bs)) for i in range(0, n, bs)])


# ------------------------------------------------------------------------------------------------ std / p3 / variants
def part_std(arm, tok, gen, prior_fn, order="random", T=1.0, sub=None):
    ev = C.dev2()
    if sub is None:                                         # main std item: eval3's own stage, eval3-compatible dir
        a = ns(arm)
        d = E3.out_dir(a.name)
        json.dump(dict(vars(a), arm_spec=ARMS[arm]), open(os.path.join(d, "config.json"), "w"), indent=1)
        if prior_fn is not None:
            PS.install(prior_fn, order, T)
        try:
            E3.std_stage(a, d, tok, gen)
        finally:
            PS.uninstall()
        if prior_fn is None:
            return
        pp = os.path.join(edir(arm), "plans_std.pt")
    else:                                                   # variant item: own dir
        d = edir(arm, sub)
        pp = os.path.join(d, "plans.pt")
        if os.path.exists(os.path.join(d, "DONE_gen")):
            return
    if os.path.exists(pp) and sub is None:
        return
    _, ctx = C.encode(tok, ev.frames[:E3.N_VAL])
    t0 = time.time()
    ids = torch.arange(E3.N_VAL, device=dev)
    S_val = batched(lambda i, j: PS.draw_plan(prior_fn, ctx[i:j], ids[i:j], E3.SEED_VAL, order, T)[0], E3.N_VAL)
    cctx = ctx[:E3.N_COV].repeat_interleave(E3.K_COV, 0)
    cids = torch.arange(E3.N_COV * E3.K_COV, device=dev)
    S_cov = batched(lambda i, j: PS.draw_plan(prior_fn, cctx[i:j], cids[i:j], E3.SEED_COV, order, T)[0], len(cids))
    if sub is not None:
        codes = batched(lambda i, j: PS.realize(gen, ctx[i:j], ids[i:j], E3.SEED_VAL + 500, S_val[i:j]), E3.N_VAL)
        cc = batched(lambda i, j: PS.realize(gen, cctx[i:j], cids[i:j], E3.SEED_COV + 500, S_cov[i:j]), len(cids))
        save_item(d, codes, tok, ev, E3.N_VAL, cc, order=order, T=T, sec=time.time() - t0)
    torch.save(dict(S_val=S_val.short().cpu(), S_cov=S_cov.short().cpu(), order=order, T=T, sec=time.time() - t0), pp)
    E3.tick()


def part_p3(arm, tok, gen, prior_fn):
    a = ns(arm)
    if ARMS[arm].get("smoke"):
        a.limit = 8                                       # smoke arm only: eval3's own reduced p3 (8 contexts)
    d = E3.out_dir(a.name)
    if prior_fn is not None:
        PS.install(prior_fn)
    try:
        E3.p3_stage(a, d, tok, gen)
    finally:
        PS.uninstall()
    open(os.path.join(d, "DONE_gen_p3"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


# ------------------------------------------------------------------------------------------------ swap / cond
def part_swap(arm, tok, gen):
    ev = C.dev2()
    true, ctx = C.encode(tok, ev.frames[:E3.N_VAL])
    ids = torch.arange(E3.N_VAL, device=dev)
    post = batched(lambda i, j: PS.posterior_plan(gen, ctx[i:j], true[i:j], ids[i:j]), E3.N_VAL)
    for tag, S_all in (("ORACLE", post), ("SHUF", post.roll(-1, 0))):
        d = edir(arm, tag)
        if os.path.exists(os.path.join(d, "DONE_gen")):
            continue
        t0 = time.time()
        codes = batched(lambda i, j: PS.realize(gen, ctx[i:j], ids[i:j], E3.SEED_VAL + 500, S_all[i:j]), E3.N_VAL)
        cids = torch.arange(E3.N_COV * E3.K_COV, device=dev)
        cS = S_all[:E3.N_COV].repeat_interleave(E3.K_COV, 0)
        cctx = ctx[:E3.N_COV].repeat_interleave(E3.K_COV, 0)
        cc = batched(lambda i, j: PS.realize(gen, cctx[i:j], cids[i:j], E3.SEED_COV + 500, cS[i:j]), len(cids))
        save_item(d, codes, tok, ev, E3.N_VAL, cc, latent=S_all.short().cpu(), latent_kind=tag, sec=time.time() - t0)
        E3.tick()


def futures(tok):
    """F2's 16 simulated valid futures per COV context (runs/s3/f2/futures/futures_codes.pt, read-only, shared)."""
    p = os.path.join(P.F2RUNS, "futures", "futures_codes.pt")
    return torch.load(p, weights_only=False)


def cond_plans(arm, tok, gen):
    p = os.path.join(edir(arm, "cond"), "plans.pt")
    if os.path.exists(p):
        return torch.load(p, weights_only=False)
    spec = ARMS[arm]
    if spec["kind"] == "lat" and spec["gen"] == P.GLAT_GEN(spec["seed"]):        # frozen G-LAT posterior: F2's sets
        r = torch.load(os.path.join(P.F2RUNS, f"P3_s{spec['seed']}", "plans.pt"), weights_only=False)
        out = dict(VALID=r["VALID"].long(), RECOMB=r["RECOMB"].long(), source="F2 P3 (frozen G-LAT posterior)")
    else:
        fc = futures(tok)["codes"].long().to(dev)
        ev = C.dev2()
        _, ctx = C.encode(tok, ev.frames[:E3.N_VAL])
        cx = ctx[:N3].repeat_interleave(K3, 0)
        ids = 10 ** 6 + torch.arange(N3 * K3, device=dev)
        VALID = batched(lambda i, j: PS.posterior_plan(gen, cx[i:j], fc[i:j], ids[i:j]), N3 * K3).view(N3, K3, N_S).cpu()
        RECOMB = recombine(VALID)
        out = dict(VALID=VALID, RECOMB=RECOMB, source="this arm's posterior (keyed draws, ids 10^6 + 16 i + f)" if spec["kind"] == "cat" else "this arm's VQ posterior")
    torch.save(out, p)
    return out


def recombine(P_, seed=7):
    """f2_jobs.recombine, verbatim (within-half per-position permutation; per-context, per-half, per-position multisets
    preserved). Copied rather than imported: importing f2_jobs re-points the GPU ledger to F2's file."""
    rng = np.random.default_rng(seed)
    out = P_.clone()
    n, k, m = P_.shape
    h = k // 2
    for i in range(n):
        for j in range(m):
            for lo in (0, h):
                out[i, lo:lo + h, j] = P_[i, lo + torch.from_numpy(rng.permutation(h)), j]
    return out


def part_cond(arm, tok, gen):
    spec = ARMS[arm]
    if spec["kind"] == "lat" and spec["gen"] == P.GLAT_GEN(spec["seed"]):
        cond_plans(arm, tok, gen)                             # frozen realizer + posterior: F2's realizations apply
        return
    import evalmetrics as EM
    pl = cond_plans(arm, tok, gen)
    ev = C.dev2()
    _, ctx = C.encode(tok, ev.frames[:E3.N_VAL])
    cx = ctx[:N3].repeat_interleave(K3, 0)
    cids = torch.arange(N3 * K3, device=dev)
    sets = dict(VALID=pl["VALID"], OTHER=pl["VALID"].roll(-1, 0), RECOMB=pl["RECOMB"])
    for tag, Pl in sets.items():
        p = os.path.join(edir(arm, "cond"), f"{tag}.pt")
        if os.path.exists(p):
            continue
        t0 = time.time()
        s_all = Pl.reshape(-1, N_S).to(dev)
        codes = batched(lambda i, j: PS.realize(gen, cx[i:j], cids[i:j], E3.SEED_COV + 500, s_all[i:j]), N3 * K3)
        det = EM.detect(C.decode(tok, codes)[:, None])[:, 0].view(N3, K3, 10, 2, 2)
        torch.save(dict(cov_det=det, plans=Pl.short(), sec=time.time() - t0), p)
        E3.tick()


# ------------------------------------------------------------------------------------------------ context use
@torch.no_grad()
def ctx_use_measures(prior_fn, ctx, plans, ids, ms=MS_CU, orders=("random", "slot"), bs=256):
    """ctx (n, ...) the plans' contexts; plans (n, 20) posterior tokens; shuffled context = ctx rolled by one context
    block (the caller orders rows context-major, so roll(K) moves every row to the next context)."""
    out = {}
    n = len(plans)
    for order in orders:
        for m in ms:
            acc = dict(ce_c=torch.zeros(N_S), ce_x=torch.zeros(N_S), kl=torch.zeros(N_S), tv=torch.zeros(N_S), n=torch.zeros(N_S))
            for i in range(0, n, bs):
                j = min(n, i + bs)
                s = plans[i:j].to(dev)
                kd = SS.KeyDraw(ids[i:j], SEED_CU, dev)
                o = PS.order_of(kd, order, j - i, dev)
                vis = torch.zeros(j - i, N_S, dtype=torch.bool, device=dev)
                if m:
                    vis.scatter_(1, o[:, :m], True)
                hid = ~vis
                lc = prior_fn(ctx["c"][i:j], s, hid).float().log_softmax(-1)
                lx = prior_fn(ctx["x"][i:j], s, hid).float().log_softmax(-1)
                ce_c = -lc.gather(-1, s[..., None])[..., 0]
                ce_x = -lx.gather(-1, s[..., None])[..., 0]
                kl = (lc.exp() * (lc - lx)).sum(-1)
                tv = 0.5 * (lc.exp() - lx.exp()).abs().sum(-1)
                h = hid.float()
                for k_, v_ in (("ce_c", ce_c), ("ce_x", ce_x), ("kl", kl), ("tv", tv)):
                    acc[k_] += (v_ * h).sum(0).cpu()
                acc["n"] += h.sum(0).cpu()
            tot = acc["n"].sum()
            out[f"{order}_m{m}"] = dict(ce_correct=float(acc["ce_c"].sum() / tot), ce_shuffled=float(acc["ce_x"].sum() / tot),
                                        delta_ce=float((acc["ce_x"].sum() - acc["ce_c"].sum()) / tot), kl=float(acc["kl"].sum() / tot),
                                        tv=float(acc["tv"].sum() / tot), n_tokens=int(tot),
                                        per_slot=dict(ce_correct=(acc["ce_c"] / acc["n"].clamp_min(1)).tolist(),
                                                      ce_shuffled=(acc["ce_x"] / acc["n"].clamp_min(1)).tolist(),
                                                      kl=(acc["kl"] / acc["n"].clamp_min(1)).tolist()))
    return out


@torch.no_grad()
def posterior_gain(arm, tok, gen, n=1024):
    """PROTOCOL_PPL2.md §4.1 posterior gain: realization CE per code token, all codes hidden, the context's own
    posterior plan vs another context's (rolled by one), dev2 val 0..n-1 (the training log's val_stats definition on
    a fixed, larger evaluation set; identical for every arm, G-LAT included)."""
    p = os.path.join(edir(arm), "pgain.json")
    if os.path.exists(p):
        return
    ev = C.dev2()
    true, ctx = C.encode(tok, ev.frames[:n])
    ids = torch.arange(n, device=dev)
    post = batched(lambda i, j: PS.posterior_plan(gen, ctx[i:j], true[i:j], ids[i:j]), n)
    allh = torch.ones(128, Mo.N_TOK, dtype=torch.bool, device=dev)
    noh = torch.zeros(128, N_S, dtype=torch.bool, device=dev)
    ce = {}
    for tag, S_all in (("own", post), ("other", post.roll(1, 0))):
        tot = 0.0
        for i in range(0, n, 128):
            with torch.autocast("cuda", dtype=torch.float16):
                lc, _ = gen.forward_s(ctx[i:i + 128], true[i:i + 128], allh, gen.s_embed_ids(S_all[i:i + 128]), noh)
            tot += Fn.cross_entropy(lc.float().reshape(-1, Mo.VOCAB), true[i:i + 128].reshape(-1), reduction="sum").item()
        ce[tag] = tot / (n * Mo.N_TOK)
    json.dump(dict(posterior_gain=ce["other"] - ce["own"], ce_own_plan=ce["own"], ce_other_plan=ce["other"], n_contexts=n),
              open(p, "w", encoding="utf-8"), indent=1)


def part_ctxuse(arm, tok, gen, prior_fn):
    posterior_gain(arm, tok, gen)
    p = os.path.join(edir(arm), "ctxuse.json")
    if os.path.exists(p):
        return
    t0 = time.time()
    ev = C.dev2()
    _, ctx = C.encode(tok, ev.frames[:E3.N_VAL])
    pl = cond_plans(arm, tok, gen)["VALID"].reshape(-1, N_S)                  # 4096, context-major (16 per context)
    cx = ctx[:N3].repeat_interleave(K3, 0)
    cxs = cx.roll(-K3, 0)                                                    # every row -> context i + 1
    ids = 10 ** 6 + torch.arange(N3 * K3, device=dev)
    res = dict(valid_tokens=ctx_use_measures(prior_fn, dict(c=cx, x=cxs), pl, ids))
    # plan agreement: context swap with fixed keys vs key swap with fixed context (dev2 val 2,048, four-pass)
    vids = torch.arange(E3.N_VAL, device=dev)
    xs = ctx.roll(-1, 0)
    agr = {}
    for order in ("random", "slot"):
        s_c = batched(lambda i, j: PS.draw_plan(prior_fn, ctx[i:j], vids[i:j], E3.SEED_VAL, order)[0], E3.N_VAL)
        s_x = batched(lambda i, j: PS.draw_plan(prior_fn, xs[i:j], vids[i:j], E3.SEED_VAL, order)[0], E3.N_VAL)
        s_k = batched(lambda i, j: PS.draw_plan(prior_fn, ctx[i:j], vids[i:j], E3.SEED_VAL + 7, order)[0], E3.N_VAL)
        agr[order] = dict(agreement_context_swap_fixed_keys=float((s_c == s_x).float().mean()),
                          agreement_key_swap_fixed_context=float((s_c == s_k).float().mean()),
                          agreement_context_and_key_swap=float((s_x == s_k).float().mean()),
                          per_slot_context_swap=(s_c == s_x).float().mean(0).tolist())
    res["plan_agreement"] = agr
    # context-only rate KL(q || p(. | c)) = CE(q, p(. | c)) - H(q): CE estimated by valid_tokens random_m0 (sampled
    # tokens); H(q) of the posterior over the same 4,096 futures (VQ arms: deterministic, H = 0)
    if getattr(gen, "kind", "") == "cat":
        fc = futures(tok)["codes"].long().to(dev)
        ent, mx = [], []
        for i in range(0, N3 * K3, E3.BS):
            with torch.no_grad():
                q = gen.post.q_of(cx[i:i + E3.BS], fc[i:i + E3.BS])
            ent.append((-(q * q.log()).sum(-1)).mean().item()); mx.append(q.max(-1).values.mean().item())
        res["posterior_entropy_nats"] = float(np.mean(ent)); res["posterior_maxp"] = float(np.mean(mx))
        res["kappa"] = float(gen.post.log_kappa.exp())
    else:
        res["posterior_entropy_nats"] = 0.0
    res["context_only_rate_nats"] = res["valid_tokens"]["random_m0"]["ce_correct"] - res["posterior_entropy_nats"]
    res["sec"] = time.time() - t0
    json.dump(res, open(p, "w", encoding="utf-8"), indent=1)
    E3.tick()


# ------------------------------------------------------------------------------------------------ prefixes
def rand_subset(ids, m, seed=SEED_PFX):
    kd = SS.KeyDraw(ids, seed, dev)
    o = kd.perm(N_S, a=11)
    vis = torch.zeros(len(ids), N_S, dtype=torch.bool, device=dev)
    vis.scatter_(1, o[:, :m], True)
    return vis


def first_subset(n, m):
    vis = torch.zeros(n, N_S, dtype=torch.bool, device=dev)
    vis[:, :m] = True
    return vis


@torch.no_grad()
def part_prefix(arm, tok, gen, prior_fn, ce_only=False):
    ev = C.dev2()
    true, ctx = C.encode(tok, ev.frames[:E3.N_VAL])
    n = N_PFX
    ids = torch.arange(n, device=dev)
    post = batched(lambda i, j: PS.posterior_plan(gen, ctx[i:j], true[i:j], ids[i:j]), n)
    # realization CE gains (all codes hidden), 512 contexts
    pce = os.path.join(edir(arm, "prefix"), "ce.json")
    if not os.path.exists(pce):
        k = N_PFX_CE
        allh = torch.ones(k, Mo.N_TOK, dtype=torch.bool, device=dev)
        out = {}
        for kind in ("first", "rand"):
            for m in (0, 1, 2, 4, 8, 20):
                vis = first_subset(k, m) if kind == "first" else rand_subset(ids[:k], m)
                tot = 0.0
                for i in range(0, k, 128):
                    with torch.autocast("cuda", dtype=torch.float16):
                        lc, _ = gen.forward_s(ctx[i:i + 128], true[i:i + 128], allh[i:i + 128], gen.s_embed_ids(post[i:i + 128]), ~vis[i:i + 128])
                    tot += Fn.cross_entropy(lc.float().reshape(-1, Mo.VOCAB), true[i:i + 128].reshape(-1), reduction="sum").item()
                out[f"{kind}_m{m}"] = tot / (k * Mo.N_TOK)
        json.dump(dict(ce_per_token=out, gain_vs_m0={kk: out[f"{kk.split('_')[0]}_m0"] - v for kk, v in out.items()}), open(pce, "w"), indent=1)
    if ce_only:
        return
    for m in MS_PFX:
        for kind in ("first", "rand"):
            d = edir(arm, "prefix", f"ORACLE_{kind}{m}")
            if not os.path.exists(os.path.join(d, "DONE_gen")):
                vis = first_subset(n, m) if kind == "first" else rand_subset(ids, m)
                codes = batched(lambda i, j: PS.realize(gen, ctx[i:j], ids[i:j], E3.SEED_VAL + 500, post[i:j], ~vis[i:j]), n)
                save_item(d, codes, tok, ev, n, visible=vis.cpu())
                E3.tick()
            d = edir(arm, "prefix", f"PRIOR_{'slot' if kind == 'first' else 'random'}{m}")
            if prior_fn is not None and not os.path.exists(os.path.join(d, "DONE_gen")):
                order = "slot" if kind == "first" else "random"
                outs = [PS.draw_plan(prior_fn, ctx[i:i + E3.BS], ids[i:i + E3.BS], E3.SEED_VAL, order, m=m) for i in range(0, n, E3.BS)]
                s = torch.cat([o[0] for o in outs]); h = torch.cat([o[1] for o in outs])
                codes = batched(lambda i, j: PS.realize(gen, ctx[i:j], ids[i:j], E3.SEED_VAL + 500, s[i:j], h[i:j]), n)
                save_item(d, codes, tok, ev, n, plans=s.short().cpu(), hidden=h.cpu())
                E3.tick()


# ------------------------------------------------------------------------------------------------ pilot
def pilot_pool():
    import p2splits
    return p2splits.pilot_pool()


@torch.no_grad()
def part_pilot(arm, tok, gen, prior_fn):
    d = edir(arm, "pilot")
    if os.path.exists(os.path.join(d, "DONE_gen")):
        return
    pv = pilot_pool()
    n = len(pv.frames)
    true, ctx = C.encode(tok, pv.frames)
    ids = torch.arange(n, device=dev)
    S = batched(lambda i, j: PS.draw_plan(prior_fn, ctx[i:j], ids[i:j], SEED_PIL)[0], n)
    codes = batched(lambda i, j: PS.realize(gen, ctx[i:j], ids[i:j], SEED_PIL + 500, S[i:j]), n)
    post = batched(lambda i, j: PS.posterior_plan(gen, ctx[i:j], true[i:j], ids[i:j]), n)
    allh = torch.ones(n, Mo.N_TOK, dtype=torch.bool, device=dev)
    noh = torch.zeros(n, N_S, dtype=torch.bool, device=dev)
    ce = {}
    for tag, s in (("own", post), ("other", post.roll(1, 0))):
        tot = 0.0
        for i in range(0, n, 128):
            with torch.autocast("cuda", dtype=torch.float16):
                lc, _ = gen.forward_s(ctx[i:i + 128], true[i:i + 128], allh[i:i + 128], gen.s_embed_ids(s[i:i + 128]), noh[i:i + 128])
            tot += Fn.cross_entropy(lc.float().reshape(-1, Mo.VOCAB), true[i:i + 128].reshape(-1), reduction="sum").item()
        ce[tag] = tot / (n * Mo.N_TOK)
    # rate: KL(q || p(. | c)) per slot with all slots hidden, and the prior CE of the posterior draw
    rate, n_tok = 0.0, 0
    for i in range(0, n, 128):
        q = gen.post.probs(gen.post.logits(ctx[i:i + 128], true[i:i + 128]))
        lp = prior_fn(ctx[i:i + 128], post[i:i + 128], torch.ones(len(q), N_S, dtype=torch.bool, device=dev)).float().log_softmax(-1)
        rate += float((q * (q.log() - lp)).sum()); n_tok += q.shape[0] * N_S
    cu = ctx_use_measures(prior_fn, dict(c=ctx, x=ctx.roll(-1, 0)), post, ids, ms=(0,), orders=("random",))
    save_item(d, codes, tok, pv, n, plans=S.short().cpu())
    json.dump(dict(posterior_gain=ce["other"] - ce["own"], ce_oracle=ce["own"], ce_other_plan=ce["other"], rate_nats_all_hidden=rate / n_tok,
                   live_codes_aggregate=int(torch.unique(post).numel()), ctxuse_m0=cu["random_m0"]),
              open(os.path.join(d, "pilot_stats.json"), "w"), indent=1)
    E3.tick()


# ------------------------------------------------------------------------------------------------ latency
@torch.no_grad()
def part_latency(arm, tok, gen, prior_fn):
    """seconds per 256-sample batch (dev2 val 0..255): plan sampling, realization, decode + detect; median of 3
    interleaved repetitions on the shared GPU (other users' load included, as noted)."""
    import evalmetrics as EM
    p = os.path.join(edir(arm), "latency.json")
    if os.path.exists(p):
        return
    ev = C.dev2()
    _, ctx = C.encode(tok, ev.frames[:E3.BS])
    ids = torch.arange(E3.BS, device=dev)
    sync = lambda: (torch.cuda.synchronize(), time.time())[1]                                    # noqa: E731
    tm = dict(plan=[], realization=[], decode_detect=[])
    for _ in range(3):
        t = sync()
        if prior_fn is not None:
            s, _ = PS.draw_plan(prior_fn, ctx, ids, E3.SEED_VAL)
            tm["plan"].append(sync() - t); t = sync()
            codes = PS.realize(gen, ctx, ids, E3.SEED_VAL + 500, s)
            tm["realization"].append(sync() - t)
        else:
            codes = SS.sample(gen, "flat", ctx, ids, E3.SEED_VAL, E3.SEED_VAL + 500)[0]
            tm["realization"].append(sync() - t)
        t = sync(); EM.detect(C.decode(tok, codes)[:, None]); tm["decode_detect"].append(sync() - t)
    json.dump(dict(sec_per_batch_256={k: dict(each=v, median=float(np.median(v)) if v else None) for k, v in tm.items()},
                   generator_calls_per_sample=8, note="shared TITAN RTX; other processes may run; plan calls of DP use a 340-token model"),
              open(p, "w"), indent=1)


# ------------------------------------------------------------------------------------------------ CPU scoring
def score_dir(d, ev, cov_sample_ill=False):
    p, q = os.path.join(d, "fwd2.pt"), os.path.join(d, "fwd2.npz")
    if not os.path.exists(p) or os.path.exists(q):
        return
    r = torch.load(p, weights_only=False)
    cache = os.path.join(d, "chunks", "fwd2"); os.makedirs(os.path.dirname(cache), exist_ok=True)
    out = {f"val_{k}": v for k, v in C.score_chunked(cache + "_val", r["det"], ev, frames=r["frames_u8"]).items()}
    if "cov_det" in r:
        out.update({f"cov_{k}": v for k, v in C.score_chunked(cache + "_cov", r["cov_det"], ev, cov=True, chunk=32).items()})
    np.savez(q, **out)
    print("scored", d, flush=True)


def per_sample_ill(det, ev, idx):
    import evalmetrics as EM
    import metrics as M
    raw = EM.with_frame4(det, ev, idx)
    ill, _ = M.illegal_videos(raw.numpy(), [ev.graphs[i] for i in idx], EM.TOL_ILL, unordered=True, w=2)
    return ill


def stage_score(arm, marker="DONE_score_extra"):
    torch.set_num_threads(4)
    ev = C.dev2()
    base = os.path.join(P.RUNS, "eval", arm)
    for root, dirs, files in os.walk(base):
        if "fwd2.pt" in files:
            if os.path.basename(root) == "pilot":
                score_dir(root, pilot_pool())
            else:
                score_dir(root, ev)
    cd = os.path.join(base, "cond")
    srcs = {t: os.path.join(cd, f"{t}.pt") for t in ("VALID", "OTHER", "RECOMB")}
    srcs["PRIOR"] = os.path.join(E3.out_dir(f"{e3name(arm)}__dev3t"), "fwd2.pt")
    for tag, p in srcs.items():
        q = os.path.join(cd, f"score_{tag}.npz")
        if not os.path.exists(p) or os.path.exists(q):
            continue
        det = torch.load(p, weights_only=False)["cov_det"].float()
        cache = os.path.join(cd, "chunks", tag); os.makedirs(os.path.dirname(cache), exist_ok=True)
        out = {f"cov_{k}": v for k, v in C.score_chunked(cache, det, ev, cov=True, chunk=32).items()}
        out["sample_ill"] = per_sample_ill(det, ev, np.arange(det.shape[0]))
        np.savez(q, **out); print("scored cond", arm, tag, flush=True)
    open(os.path.join(base, marker), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    assert not torch.cuda.is_initialized()


# ------------------------------------------------------------------------------------------------ main
PARTS = ("std", "p3", "swap", "cond", "ctxuse", "prefix", "prefixce", "T07", "slot", "pilot", "latency")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("gen", "score"))
    ap.add_argument("--arm", required=True, choices=tuple(ARMS))
    ap.add_argument("--parts", default="std")
    ap.add_argument("--done", default="", help="marker file name written in runs/s3/ppl2/eval/<arm>/ when all parts finish")
    a = ap.parse_args([STAGE] + sys.argv[2:])
    if a.stage == "score":
        return stage_score(a.arm, a.done or "DONE_score_extra")
    parts = a.parts.split(",")
    assert all(p in PARTS for p in parts), parts
    E3.JOB = C.ledger.Job(f"PPL2 eval {a.arm} {a.parts}", mem_gib=C.MEM_EVAL)
    tok, gen, prior_fn = load(a.arm)
    for part in parts:
        t = time.time()
        if part == "std":
            part_std(a.arm, tok, gen, prior_fn)
        elif part == "p3":
            part_p3(a.arm, tok, gen, prior_fn)
        elif part == "swap":
            part_swap(a.arm, tok, gen)
        elif part == "cond":
            part_cond(a.arm, tok, gen)
        elif part == "ctxuse":
            part_ctxuse(a.arm, tok, gen, prior_fn)
        elif part == "prefix":
            part_prefix(a.arm, tok, gen, prior_fn)
        elif part == "prefixce":
            part_prefix(a.arm, tok, gen, prior_fn, ce_only=True)
        elif part == "T07":
            part_std(a.arm, tok, gen, prior_fn, T=0.7, sub="std_T0.70")
        elif part == "slot":
            part_std(a.arm, tok, gen, prior_fn, order="slot", sub="std_slot")
        elif part == "pilot":
            part_pilot(a.arm, tok, gen, prior_fn)
        elif part == "latency":
            part_latency(a.arm, tok, gen, prior_fn)
        print(a.arm, part, f"{time.time() - t:.0f}s", flush=True)
        E3.tick()
    if a.done:
        open(os.path.join(edir(a.arm), a.done), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    E3.JOB.close()


if __name__ == "__main__":
    main()
