"""PPL-3 evaluation (PROTOCOL_PPL3.md §3, §5). Wraps study3/ppl2/eval_p2.py UNCHANGED (its parts run exactly as for the
PPL-2 arms) and adds PPL-3 parts. Outputs of this tier go under runs/s3/ppl3/eval/<arm> and runs/s3/eval/P3_<arm>__dev3t;
PPL-2 outputs are read from runs/s3/ppl2/eval/<arm> and never written.

  gen   --arm NAME --parts a,b,...   (GPU, PPL-3 ledger)      score --arm NAME   (CPU scoring of this tier's dirs)

New arms (Phase 2):
  LAT40SG_s40/41  G-LAT-40 recipe, prior CE's gradient through prior rows' visible plan inputs BLOCKED (VQ, path off)
  C0ST_s40/41     C0 recipe, that path OPEN (categorical, path on)
eval_p2 parts (identical code): std, p3, swap, cond, ctxuse, prefixce, latency, ...
PPL-3 parts:
  ctxdep    direct context dependence of the prior with PER-ROW outputs (bootstrap over contexts): the arm's VALID
            posterior plans (256 COV contexts x 16 simulated futures, as ctxuse), m = 0, 1, 8 visible plan tokens in
            ctxuse's random order (keys SEED_CU) and slot order; per row, mean over hidden slots of CE(correct
            context), CE(context i + 1), KL(p(.|c) || p(.|c')), TV. Arms of PPL-2 read their VALID plans from PPL-2.
  compact   Phase 4 (frozen C0 / CB / CAB): dev2 val contexts 0..1023 (eval_p2 prefix's contexts and keys)
              NONE          no plan token visible (m = 0), C1 realization
              SHUF_first m / SHUF_rand m (m = 1, 2, 4, 8): context i + 1's posterior plan with m slots visible
              PRIOR_slot m with COV (m = 0 is NONE): 256 COV contexts x 16, prior plan of m slots in slot order
              (m = 1, 2, 4, 8; m = 20 is eval_p2's `slot` item), so coverage / spread are measured
  flatcalls G-FLAT at reduced generator-call budgets: all 340 positions in an R-keyed random order with the cosine
            schedule of n passes (n = 4, 5, 6, 7, 8; s3sampler's standard G-FLAT sampler is 4 S + 4 R passes = 8), dev2
            val 0..1023 + COV 256 x 16, std keys
  p3short   coordination of a short plan: eval3's nested / coupled p3 items (dev3t, identical sizes and keys) with
            the prior plan restricted to its first m = 1 slot (slot order) and the other 19 slots hidden at realization
"""
import os, sys
STAGE = sys.argv[1] if len(sys.argv) > 1 else ""
if STAGE == "score" and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":       # eval3.py header (VM pickle crash)
    os.environ.pop("CUDA_VISIBLE_DEVICES")
import argparse, json, time  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p3common as Q  # noqa: E402  (PPL-3 ledger)
import eval_p2 as EP  # noqa: E402  (arm table built with the PPL-2 checkpoint paths)
Q.redirect_outputs()
import numpy as np  # noqa: E402
import torch  # noqa: E402
C = Q.C
E3, PS, SS, CG, LG, Mo = EP.E3, EP.PS, EP.SS, EP.CG, EP.LG, EP.Mo
dev = EP.dev
N_S, V, N3, K3 = EP.N_S, EP.V, EP.N3, EP.K3
assert C.ledger.PATH == Q.LEDGER_P3

for s in Q.SEEDS:
    EP.ARMS[f"LAT40SG_s{s}"] = dict(kind="lat", gen=Q.GEN3(f"LAT40SG_s{s}"), seed=s, prior="joint")
    EP.ARMS[f"C0ST_s{s}"] = dict(kind="cat", gen=Q.GEN3(f"C0ST_s{s}"), seed=s, prior="joint")
EP.e3name = lambda arm: f"P3_{arm}"
NEW_ARMS = tuple(f"{a}_s{s}" for s in Q.SEEDS for a in ("LAT40SG", "C0ST"))
MS_DEP = (0, 1, 8)
MS_CMP = (1, 2, 4, 8)
FLAT_PASSES = (4, 5, 6, 7, 8)
N_CMP = EP.N_PFX                                                          # 1,024 contexts (prefix item's)


def ppl2_or_ppl3(arm, *sub):
    """an existing PPL-2 output of this arm if there is one, else this tier's."""
    p2 = os.path.join(Q.EDIR2(arm), *sub)
    return p2 if os.path.exists(p2) else os.path.join(Q.EDIR3(arm), *sub)


# ------------------------------------------------------------------------------------------------ ctxdep
@torch.no_grad()
def part_ctxdep(arm, tok, gen, prior_fn):
    p = os.path.join(EP.edir(arm), "ctxdep.pt")
    if os.path.exists(p):
        return
    t0 = time.time()
    pp = ppl2_or_ppl3(arm, "cond", "plans.pt")
    if os.path.exists(pp):
        VALID = torch.load(pp, weights_only=False)["VALID"].long()
        src = pp
    else:
        VALID = EP.cond_plans(arm, tok, gen)["VALID"].long(); src = "computed (eval_p2.cond_plans)"
    ev = C.dev2()
    _, ctx = C.encode(tok, ev.frames[:E3.N_VAL])
    plans = VALID.reshape(-1, N_S)
    cx = ctx[:N3].repeat_interleave(K3, 0)
    cxs = cx.roll(-K3, 0)
    ids = 10 ** 6 + torch.arange(N3 * K3, device=dev)
    out = dict(plans_source=src, n_rows=len(plans), rows_per_context=K3)
    for order in ("random", "slot"):
        for m in MS_DEP:
            rows = {k: [] for k in ("ce_c", "ce_x", "kl", "tv", "n_hidden")}
            for i in range(0, len(plans), 256):
                j = min(len(plans), i + 256)
                s = plans[i:j].to(dev)
                kd = SS.KeyDraw(ids[i:j], EP.SEED_CU, dev)
                o = PS.order_of(kd, order, j - i, dev)
                vis = torch.zeros(j - i, N_S, dtype=torch.bool, device=dev)
                if m:
                    vis.scatter_(1, o[:, :m], True)
                hid = ~vis
                lc = prior_fn(cx[i:j], s, hid).float().log_softmax(-1)
                lx = prior_fn(cxs[i:j], s, hid).float().log_softmax(-1)
                h = hid.float(); nh = h.sum(1)
                ce_c = -lc.gather(-1, s[..., None])[..., 0]; ce_x = -lx.gather(-1, s[..., None])[..., 0]
                kl = (lc.exp() * (lc - lx)).sum(-1); tv = 0.5 * (lc.exp() - lx.exp()).abs().sum(-1)
                for k_, v_ in (("ce_c", ce_c), ("ce_x", ce_x), ("kl", kl), ("tv", tv)):
                    rows[k_].append(((v_ * h).sum(1) / nh).cpu())
                rows["n_hidden"].append(nh.cpu())
            out[f"{order}_m{m}"] = {k: torch.cat(v) for k, v in rows.items()}
    out["sec"] = time.time() - t0
    torch.save(out, p)
    E3.tick()


# ------------------------------------------------------------------------------------------------ compact (Phase 4)
@torch.no_grad()
def part_compact(arm, tok, gen, prior_fn):
    ev = C.dev2()
    true, ctx = C.encode(tok, ev.frames[:E3.N_VAL])
    n = N_CMP
    ids = torch.arange(n, device=dev)
    post = EP.batched(lambda i, j: PS.posterior_plan(gen, ctx[i:j], true[i:j], ids[i:j]), n)
    shuf = post.roll(-1, 0)                                                 # context i + 1's posterior plan
    d = EP.edir(arm, "compact", "NONE")
    if not os.path.exists(os.path.join(d, "DONE_gen")):
        hid = torch.ones(n, N_S, dtype=torch.bool, device=dev)
        codes = EP.batched(lambda i, j: PS.realize(gen, ctx[i:j], ids[i:j], E3.SEED_VAL + 500, post[i:j], hid[i:j]), n)
        cids = torch.arange(E3.N_COV * E3.K_COV, device=dev)
        cctx = ctx[:E3.N_COV].repeat_interleave(E3.K_COV, 0)
        chid = torch.ones(len(cids), N_S, dtype=torch.bool, device=dev)
        cS = torch.zeros(len(cids), N_S, dtype=torch.long, device=dev)
        cc = EP.batched(lambda i, j: PS.realize(gen, cctx[i:j], cids[i:j], E3.SEED_COV + 500, cS[i:j], chid[i:j]), len(cids))
        EP.save_item(d, codes, tok, ev, n, cc, visible=torch.zeros(n, N_S, dtype=torch.bool), note="m = 0: every plan slot hidden")
        E3.tick()
    for m in MS_CMP:
        for kind in ("first", "rand"):
            d = EP.edir(arm, "compact", f"SHUF_{kind}{m}")
            if not os.path.exists(os.path.join(d, "DONE_gen")):
                vis = EP.first_subset(n, m) if kind == "first" else EP.rand_subset(ids, m)
                codes = EP.batched(lambda i, j: PS.realize(gen, ctx[i:j], ids[i:j], E3.SEED_VAL + 500, shuf[i:j], ~vis[i:j]), n)
                EP.save_item(d, codes, tok, ev, n, visible=vis.cpu(), plan_source="posterior plan of context i + 1")
                E3.tick()
    cids = torch.arange(E3.N_COV * E3.K_COV, device=dev)
    cctx = ctx[:E3.N_COV].repeat_interleave(E3.K_COV, 0)
    for m in MS_CMP:
        d = EP.edir(arm, "compact", f"PRIORCOV_slot{m}")
        if os.path.exists(os.path.join(d, "DONE_gen")):
            continue
        t0 = time.time()
        outs = [PS.draw_plan(prior_fn, ctx[i:i + E3.BS], ids[i:i + E3.BS], E3.SEED_VAL, "slot", m=m) for i in range(0, n, E3.BS)]
        s = torch.cat([o[0] for o in outs]); h = torch.cat([o[1] for o in outs])
        codes = EP.batched(lambda i, j: PS.realize(gen, ctx[i:j], ids[i:j], E3.SEED_VAL + 500, s[i:j], h[i:j]), n)
        co = [PS.draw_plan(prior_fn, cctx[i:i + E3.BS], cids[i:i + E3.BS], E3.SEED_COV, "slot", m=m) for i in range(0, len(cids), E3.BS)]
        cs = torch.cat([o[0] for o in co]); ch = torch.cat([o[1] for o in co])
        cc = EP.batched(lambda i, j: PS.realize(gen, cctx[i:j], cids[i:j], E3.SEED_COV + 500, cs[i:j], ch[i:j]), len(cids))
        EP.save_item(d, codes, tok, ev, n, cc, plans=s.short().cpu(), hidden=h.cpu(), cov_plans=cs.short().cpu(), sec_gen=time.time() - t0)
        E3.tick()


# ------------------------------------------------------------------------------------------------ G-FLAT call budgets
@torch.no_grad()
def flat_sample(gen, ctx, ids, r_seed, n_pass):
    """G-FLAT with n_pass generator calls: every position in an R-keyed random order, cosine counts (s3sampler.cosine_counts,
    the realization schedule of the plan arms), keyed Gumbel draws (tag 902)."""
    B = ctx.shape[0]
    codes = torch.zeros(B, Mo.N_TOK, dtype=torch.long, device=dev)
    mask = torch.ones(B, Mo.N_TOK, dtype=torch.bool, device=dev)
    kd = SS.KeyDraw(ids, r_seed, dev)
    order = kd.perm(Mo.N_TOK)
    codes, _ = SS._commit_positions(gen, ctx, codes, mask, order, SS.cosine_counts(Mo.N_TOK, n_pass), kd, 902)
    return codes


@torch.no_grad()
def part_flatcalls(arm, tok, gen):
    assert EP.ARMS[arm]["kind"] == "flat"
    ev = C.dev2()
    _, ctx = C.encode(tok, ev.frames[:E3.N_VAL])
    n = N_CMP
    ids = torch.arange(n, device=dev)
    cids = torch.arange(E3.N_COV * E3.K_COV, device=dev)
    cctx = ctx[:E3.N_COV].repeat_interleave(E3.K_COV, 0)
    for k in FLAT_PASSES:
        d = EP.edir(arm, "flatcalls", f"FLAT_pass{k}")
        if os.path.exists(os.path.join(d, "DONE_gen")):
            continue
        t0 = time.time()
        codes = EP.batched(lambda i, j: flat_sample(gen, ctx[i:j], ids[i:j], E3.SEED_VAL + 500, k), n)
        cc = EP.batched(lambda i, j: flat_sample(gen, cctx[i:j], cids[i:j], E3.SEED_COV + 500, k), len(cids))
        EP.save_item(d, codes, tok, ev, n, cc, passes=k, counts=SS.cosine_counts(Mo.N_TOK, k), sec_gen=time.time() - t0)
        E3.tick()


# ------------------------------------------------------------------------------------------------ short-plan coordination
def install_short(prior_fn, m, order="slot"):
    """s3sampler.draw_S / draw_R (arm 'lat') -> a plan of only m slots (draw_plan(m)) and C1 realization with the other
    slots hidden. Other arms unchanged."""
    def draw_S(g, arm, ctx, ids, s_seed):
        if arm != "lat":
            return PS._ORIG_DRAW_S(g, arm, ctx, ids, s_seed)
        s, hid = PS.draw_plan(prior_fn, ctx, ids, s_seed, order, m=m)
        B = ctx.shape[0]
        return dict(codes=torch.zeros(B, Mo.N_TOK, dtype=torch.long, device=dev), mask=torch.ones(B, Mo.N_TOK, dtype=torch.bool, device=dev),
                    s=torch.where(hid, torch.zeros_like(s), s), s_hid=hid, passes=len(PS.prefix_counts(m)))

    def draw_R(g, arm, ctx, ids, r_seed, st):
        if arm != "lat":
            return ORIG_DRAW_R(g, arm, ctx, ids, r_seed, st)
        return PS.realize(g, ctx, ids, r_seed, st["s"], st["s_hid"])
    SS.draw_S, SS.draw_R = draw_S, draw_R


ORIG_DRAW_R = SS.draw_R


def part_p3short(arm, tok, gen, prior_fn, m=1):
    a = EP.ns(arm)
    a.name = f"P3_{arm}_short{m}__dev3t"
    d = E3.out_dir(a.name)
    pool = E3.SE.p3_pool(a.pool)
    _, ctx = C.encode(tok, pool.frames[:E3.N_P3])
    install_short(prior_fn, m)
    try:
        nested = [(p, 1000 + 10 * p + f) for p in range(E3.P_S) for f in range(E3.F_R)]
        E3.p3_item(a, d, "nested", tok, gen, ctx, pool, E3.N_P3, nested, E3.SEED_P3, E3.SEED_P3 + 1)
        pairs = []
        for q in range(E3.N_PAIR):
            sa, sb, ra, rb = 100 + 2 * q, 101 + 2 * q, 5000 + 2 * q, 5001 + 2 * q
            pairs += [(sa, ra), (sa, rb), (sb, ra), (sb, rb)]
        E3.p3_item(a, d, "coupled", tok, gen, ctx, pool, E3.N_P3, pairs, E3.SEED_CPL, E3.SEED_CPL + 1)
    finally:
        SS.draw_S, SS.draw_R = PS._ORIG_DRAW_S, ORIG_DRAW_R
    json.dump(dict(arm=arm, m=m, order="slot", note="plan of m slots, others hidden at realization"), open(os.path.join(d, "config.json"), "w"), indent=1)
    open(os.path.join(d, "DONE_gen_p3"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


# ------------------------------------------------------------------------------------------------ main
NEW_PARTS = ("ctxdep", "compact", "flatcalls", "p3short")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("gen", "score"))
    ap.add_argument("--arm", required=True, choices=tuple(EP.ARMS))
    ap.add_argument("--parts", default="std")
    ap.add_argument("--done", default="")
    a = ap.parse_args([STAGE] + sys.argv[2:])
    if a.stage == "score":
        return EP.stage_score(a.arm, a.done or "DONE_score_extra")
    parts = a.parts.split(",")
    assert all(p in EP.PARTS or p in NEW_PARTS for p in parts), parts
    E3.JOB = C.ledger.Job(f"PPL3 eval {a.arm} {a.parts}", mem_gib=C.MEM_EVAL)
    tok, gen, prior_fn = EP.load(a.arm)
    for part in parts:
        t = time.time()
        if part == "ctxdep":
            part_ctxdep(a.arm, tok, gen, prior_fn)
        elif part == "compact":
            part_compact(a.arm, tok, gen, prior_fn)
        elif part == "flatcalls":
            part_flatcalls(a.arm, tok, gen)
        elif part == "p3short":
            part_p3short(a.arm, tok, gen, prior_fn)
        elif part == "std":
            EP.part_std(a.arm, tok, gen, prior_fn)
        elif part == "p3":
            EP.part_p3(a.arm, tok, gen, prior_fn)
        elif part == "swap":
            EP.part_swap(a.arm, tok, gen)
        elif part == "cond":
            EP.part_cond(a.arm, tok, gen)
        elif part == "ctxuse":
            EP.part_ctxuse(a.arm, tok, gen, prior_fn)
        elif part == "prefixce":
            EP.part_prefix(a.arm, tok, gen, prior_fn, ce_only=True)
        elif part == "latency":
            EP.part_latency(a.arm, tok, gen, prior_fn)
        else:
            raise ValueError(f"part {part} not enabled in PPL-3")
        print(a.arm, part, f"{time.time() - t:.0f}s", flush=True)
        E3.tick()
    if a.done:
        open(os.path.join(EP.edir(a.arm), a.done), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    E3.JOB.close()


if __name__ == "__main__":
    main()
