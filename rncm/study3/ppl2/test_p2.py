"""PPL-2 pre-training tests (PROTOCOL_PPL2.md §5). Every test must pass before any PPL-2 training is launched; the
scheduler requires results/s3/ppl2/TESTS_PASSED. GPU, about a minute; PPL-2 ledger.

A  gradient flow + real parameter updates under the EXACT production wrapper (study3/gradflow.check: CUDA fp16
   autocast, GradScaler, unscale, clip 1, AdamW 4e-4 / wd 0.01), FULL-SIZE models, the production step functions
   (train_p2.make_step): C0, CA, CB, CAB (beta 0.3 for the A arms; warm-up and sampled phases), G-LAT-40 (warm-up and
   quantized phases), the
   dedicated prior (its frozen G-LAT receives no gradient and does not change)
B  each gradient pathway of the categorical loss alone (one backward of one term, no optimizer):
     L_real  -> every encoder tensor (straight-through) and the generator; not the prior head
     L_commit-> encoder only (not kappa)
     L_prior -> generator / prior head / code embedding; NOT the encoder (visible posterior tokens in prior rows are hard)
     L_enc   -> encoder only (beta > 0); exactly nothing at beta = 0
   and, documented for comparison, G-LAT's prior CE: it DOES reach the VQ encoder through the visible STE tokens
C  sampler reproduction: p2sample (joint, random, T 1) == s3sampler.draw_S / draw_R on G-LAT s40 (256 dev2 contexts);
   the eval3 hook reproduces the original; batch invariance (keyed per row)
D  no information from future frames: context latents, every prior's plan draw and the realized codes are identical
   for two inputs that share frames 0..4 and differ in frames 5..14 (G-LAT, CatGenS, DPrior); the posterior differs
   (the test can see a dependence when there is one)
E  nested-dropout truncation: E[m] = 7.99 (formula and 200k draws)
usage: venv python rncm/study3/ppl2/test_p2.py"""
import json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p2common as P  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402
C = P.C
import models as Mo  # noqa: E402
import latent_gen as LG  # noqa: E402
import s3sampler as SS  # noqa: E402
import gradflow as GF  # noqa: E402
import catgen as CG  # noqa: E402
import p2sample as PS  # noqa: E402
import train_p2 as TP  # noqa: E402

dev = "cuda"
B = 16
R = {}


def data(seed, Bn=B):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(Bn, 64, 5, 8, 8, generator=g).to(dev), torch.randint(0, Mo.VOCAB, (Bn, Mo.N_TOK), generator=g).to(dev)


def stepper(arm, model, beta=0.0, nd=False, glat=None):
    f = TP.make_step(arm, model, beta, nd, glat)
    it = iter(range(10 ** 6))

    def step():
        ctx, codes = data(next(it))
        return f(ctx, codes)[0]
    return step


def grad_case(name, make, step_of, exclude=None, n_steps=6):
    t = time.time()
    torch.manual_seed(40)
    m = make().to(dev)
    rep = GF.check(m, step_of(m), n_steps=n_steps, device=dev)
    GF.assert_trainable(rep, exclude)
    R["A_" + name] = dict(status="PASS", share_of_weights_trained=round(rep["share_of_weights_trained"], 4), n_params=len(rep["rows"]),
                          missing=rep["missing"], exclusions=exclude or {}, skipped_steps=rep["skipped_steps"], sec=round(time.time() - t, 1))
    print(f"PASS A {name:16s} trained share {rep['share_of_weights_trained']:.4f} missing {len(rep['missing'])}", flush=True)
    del m; torch.cuda.empty_cache()


def grads_of(model, loss):
    """backward of one term scaled by GradScaler's initial scale 2^16 (as production: without it the fp16 backward
    underflows in the straight-through path; found 2026-12-27, single unscaled backward reached 2 of 56 encoder tensors)."""
    model.zero_grad(set_to_none=True)
    (loss * 65536.0).backward()
    return {n: (p.grad is not None and float(p.grad.abs().sum()) > 0) for n, p in model.named_parameters()}


def pathways():
    torch.manual_seed(41)
    g = CG.CatGenS().to(dev).train()
    g.post.vq.steps.fill_(LG.LatVQ.WARM)                 # past the warm-up: the next forward initializes the codebook
    with torch.no_grad():
        f, _ = g.post.vq.features(g.post.raw(*data(99)))  # initialize now (outside the per-term replays)
    torch.manual_seed(1000)
    ctx, codes = data(0)
    st = torch.random.get_rng_state(), torch.cuda.get_rng_state()
    out = {}
    cb0, cs0, w0 = (g.post.vq.cb.clone(), g.post.vq.cs.clone(), g.post.vq.w.clone())
    for term in ("real", "commit", "prior", "enc"):
        g.post.vq.cb.copy_(cb0); g.post.vq.cs.copy_(cs0); g.post.vq.w.copy_(w0)       # identical codebook per term
        if term == "enc":       # sharpen the posterior: right after initialization every slot's KL is below the 1-nat
            with torch.no_grad():   # free-bits floor and L_enc has (correctly) no gradient; above it the path is tested
                g.post.log_kappa.fill_(math.log(3000.0))   # (real / commit / prior are tested at the initial kappa)
        torch.random.set_rng_state(st[0]); torch.cuda.set_rng_state(st[1])          # identical batch draws per term
        with torch.autocast(dev, dtype=torch.float16):
            loss, s, parts = CG.step_loss_cat(g, ctx, codes, beta=0.3, terms=(term,), return_parts=True)
        gr = grads_of(g, loss)
        if term == "enc":
            assert s["rate_fb_share"] < 1.0, f"every slot below the free-bits floor: the L_enc test would be vacuous ({s})"
            out["enc_batch_rate_nats"] = s["rate_nats"]
        enc = {n: v for n, v in gr.items() if n.startswith("post.")}
        gen = {n: v for n, v in gr.items() if not n.startswith("post.")}
        out[term] = dict(encoder_params_with_grad=sum(enc.values()), encoder_params=len(enc), generator_params_with_grad=sum(gen.values()),
                         generator_params=len(gen), s_head=gr["s_head.weight"], from_c=gr["from_c.weight"], to_c=gr["post.to_c.weight"],
                         log_kappa=gr["post.log_kappa"])
    assert out["real"]["encoder_params_with_grad"] == out["real"]["encoder_params"] and not out["real"]["s_head"], out["real"]
    assert out["commit"]["generator_params_with_grad"] == 0 and out["commit"]["to_c"] and not out["commit"]["log_kappa"], out["commit"]
    assert out["prior"]["encoder_params_with_grad"] == 0, f"L_prior reaches the encoder: {out['prior']}"
    assert out["prior"]["s_head"] and out["prior"]["from_c"], out["prior"]
    assert out["enc"]["generator_params_with_grad"] == 0 and out["enc"]["to_c"] and out["enc"]["log_kappa"], out["enc"]
    torch.random.set_rng_state(st[0]); torch.cuda.set_rng_state(st[1])
    with torch.autocast(dev, dtype=torch.float16):
        loss0, _, _ = CG.step_loss_cat(g, ctx, codes, beta=0.0, terms=("enc",), return_parts=True)
    assert sum(grads_of(g, loss0 + 0 * g.s_head.weight.sum()).values()) == 0, "beta 0 must give no encoder-side gradient"
    out["enc_beta0"] = "no parameter receives a gradient"
    # non-vacuous: L_prior's batch had prior rows with VISIBLE posterior tokens (from_c's gradient comes only from
    # them, asserted above), so 'no encoder gradient' tests the blocked straight-through path, not an empty one
    # G-LAT (VQ) comparison: its prior CE alone (replica of latent_gen.step_loss's prior-row lines, quantized phase)
    torch.manual_seed(42)
    gl = LG.AOGenS("lat").to(dev).train()
    gl.post.vq.steps.fill_(LG.LatVQ.WARM)
    ctx, codes = data(7)
    with torch.autocast(dev, dtype=torch.float16):
        zq, commit, idx = gl.post(ctx, codes)
        s_vec = gl.from_c(zq)
        prior = torch.ones(B, dtype=torch.bool, device=dev)
        ks = torch.full((B,), 10, device=dev)
        s_hid = (torch.rand(B, LG.N_S, device=dev).argsort(1).argsort(1) < ks[:, None]) & prior[:, None]
        lc, ls = gl.forward_s(ctx, codes, torch.ones_like(codes, dtype=torch.bool), s_vec, s_hid)
        loss_s = Fn.cross_entropy(ls[s_hid].float(), idx[s_hid])
    gr = grads_of(gl, loss_s)
    n_enc = sum(v for n, v in gr.items() if n.startswith("post."))
    assert n_enc > 0, "expected: G-LAT's prior CE reaches its encoder through the visible STE tokens"
    out["glat_vq_prior_ce_reaches_encoder"] = dict(encoder_params_with_grad=n_enc, encoder_params=sum(n.startswith("post.") for n in gr),
                                                  reading="G-LAT / G-LAT-40 (unchanged): the prior-fitting CE trains the posterior encoder through visible "
                                                          "STE tokens (pressure to make visible slots predictive of hidden slots); the categorical arms block it")
    R["B_pathways"] = dict(status="PASS", **out)
    print("PASS B pathways", json.dumps({k: v for k, v in out.items() if k in ("real", "prior", "enc")}), flush=True)
    del g, gl; torch.cuda.empty_cache()


@torch.no_grad()
def sampler_repro():
    tok = C.load_tok("A_ovr")
    glat = TP.load_frozen_glat(40)
    ev = C.dev2()
    _, ctx = C.encode(tok, ev.frames[:256])
    ids = torch.arange(256, device=dev)
    ref = SS.draw_S(glat, "lat", ctx, ids, 41_001)
    s, hid = PS.draw_plan(PS.joint_prior(glat), ctx, ids, 41_001)
    assert torch.equal(s, ref["s"]) and not hid.any()
    c_ref = SS.draw_R(glat, "lat", ctx, ids, 41_501, ref)
    c = PS.realize(glat, ctx, ids, 41_501, s)
    assert torch.equal(c, c_ref)
    PS.install(PS.joint_prior(glat))
    try:
        c_hook, st = SS.sample(glat, "lat", ctx, ids, 41_001, 41_501)
    finally:
        PS.uninstall()
    assert torch.equal(c_hook, c_ref) and torch.equal(st["s"], ref["s"])
    s64, _ = PS.draw_plan(PS.joint_prior(glat), ctx[64:128], ids[64:128], 41_001)
    assert torch.equal(s64, s[64:128]), "batch invariance"
    s_slot, _ = PS.draw_plan(PS.joint_prior(glat), ctx, ids, 41_001, order="slot")
    R["C_sampler"] = dict(status="PASS", plan_equal=True, codes_equal=True, hook_equal=True, batch_invariant=True,
                          slot_vs_random_token_agreement=float((s_slot == s).float().mean()))
    print("PASS C sampler reproduction", flush=True)
    return tok, glat, ev


@torch.no_grad()
def leakage(tok, glat, ev):
    x = ev.frames[:64].clone()
    y = x.clone()
    y[:, 5:] = ev.frames[64:128, 5:]                     # same frames 0..4, other futures
    ca, cx = C.encode(tok, x)
    cb, cy = C.encode(tok, y)
    assert torch.equal(cx, cy), "context latents depend on frames 5..14"
    assert not torch.equal(ca, cb)
    ids = torch.arange(64, device=dev)
    torch.manual_seed(5)
    cat = CG.CatGenS().to(dev).eval()
    dp = CG.DPrior().to(dev).eval()
    res = {}
    for nm, prior_fn, real in (("glat_joint", PS.joint_prior(glat), glat), ("cat_joint", PS.joint_prior(cat), cat), ("dprior", PS.dedicated_prior(dp), glat)):
        outs = []
        for cc in (cx, cy):
            s, _ = PS.draw_plan(prior_fn, cc, ids, 41_001)
            s_slot, _ = PS.draw_plan(prior_fn, cc, ids, 41_001, order="slot", T=0.7)
            s_m, h_m = PS.draw_plan(prior_fn, cc, ids, 41_001, m=4)
            outs.append((s, s_slot, s_m, PS.realize(real, cc, ids, 41_501, s), PS.realize(real, cc, ids, 41_501, s_m, h_m)))
        assert all(torch.equal(u, v) for u, v in zip(*outs)), f"{nm}: output depends on frames 5..14"
        res[nm] = "identical plans (random, slot T0.7, prefix 4) and realized codes"
    pa = PS.posterior_plan(glat, cx, ca, ids); pb = PS.posterior_plan(glat, cy, cb, ids)
    assert not torch.equal(pa, pb), "posterior should depend on the future"
    res["posterior_depends_on_future"] = float((pa != pb).float().mean())
    R["D_leakage"] = dict(status="PASS", **res)
    print("PASS D leakage", flush=True)


def nd_check():
    torch.manual_seed(3)
    m = CG.nd_truncation(200_000, dev).float()
    assert abs(CG.nd_mean() - 7.99) < 0.01 and abs(float(m.mean()) - CG.nd_mean()) < 0.05
    R["E_nested_dropout"] = dict(status="PASS", formula_mean=CG.nd_mean(), empirical_mean=float(m.mean()), p_m20=float((m == 20).float().mean()))
    print("PASS E nested dropout", R["E_nested_dropout"], flush=True)


def main():
    job = C.ledger.Job("PPL2 pre-training tests", mem_gib=C.MEM_TRAIN)
    t0 = time.time()
    cat_q = lambda: (lambda g: (g.post.vq.steps.fill_(LG.LatVQ.WARM), g)[1])(CG.CatGenS())
    for nm, beta, nd in (("C0", 0.0, False), ("CA", 0.3, False), ("CB", 0.0, True), ("CAB", 0.3, True)):
        grad_case(nm + "_sampled", cat_q, lambda m, b=beta, n=nd: stepper("cat", m, b, n))
        ex = {"s_head.weight": "no prior loss during the warm-up (as G-LAT)", "s_head.bias": "as G-LAT",
              "post.log_kappa": "the sampled assignment starts after the warm-up"}
        if not nd:
            ex["s_mask"] = "S never hidden during the warm-up without nested dropout (as G-LAT)"
        grad_case(nm + "_warmup", CG.CatGenS, lambda m, b=beta, n=nd: stepper("cat", m, b, n), exclude=ex)
    lat_q = lambda: (lambda g: (g.post.vq.steps.fill_(LG.LatVQ.WARM), g)[1])(LG.AOGenS("lat"))
    grad_case("lat40_quantized", lat_q, lambda m: stepper("lat40", m))
    grad_case("lat40_warmup", lambda: LG.AOGenS("lat"), lambda m: stepper("lat40", m),
              exclude={"s_head.weight": "no prior loss during the VQ warm-up (as G-LAT)", "s_head.bias": "as G-LAT",
                       "s_mask": "S never hidden during warm-up (as G-LAT)"})
    glat = TP.load_frozen_glat(40)
    before = {n: p.detach().clone() for n, p in glat.named_parameters()}
    bufs = {n: b.detach().clone() for n, b in glat.named_buffers()}
    grad_case("dprior", CG.DPrior, lambda m: stepper("dprior", m, glat=glat))
    assert all(p.grad is None for p in glat.parameters()), "frozen G-LAT received a gradient"
    assert all(torch.equal(p, before[n]) for n, p in glat.named_parameters()), "frozen G-LAT changed"
    assert all(torch.equal(b, bufs[n]) for n, b in glat.named_buffers()), "frozen G-LAT buffers (VQ codebook) changed"
    R["A_dprior"]["frozen_glat"] = "no gradient, parameters and buffers unchanged"
    del glat; torch.cuda.empty_cache()
    pathways()
    tok, glat, ev = sampler_repro()
    leakage(tok, glat, ev)
    nd_check()
    job.close()
    R["torch"] = torch.__version__
    R["sec"] = round(time.time() - t0, 1)
    json.dump(R, open(os.path.join(P.RES, "tests_p2.json"), "w", encoding="utf-8"), indent=1, default=str)
    open(os.path.join(P.RES, "TESTS_PASSED"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    print("ALL PPL-2 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
