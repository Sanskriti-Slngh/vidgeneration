"""Gradient-flow regression tests for every Study 3 generator arm (2026-12-27; PROTOCOL_F2.md §6). Required to pass
before any future training (a new arm adds its own case here, with its real step function).

Each case runs the arm's training step as train_gen3.py does (CUDA fp16 autocast around the loss, GradScaler, unscale,
clip 1.0, AdamW) on a small model (D 64, 2 layers: the autocast cast-cache mechanism does not depend on size) and
checks, via study3/gradflow.py, that every intended trainable parameter receives a finite non-zero gradient AND a
gradient-driven update (beyond AdamW's decoupled weight decay).

  hier / mask / flat   AOGen with train_masks / gmask_masks / flat_masks (train_gen3's S-free branch, mirrored)
  lat (quantized)      latent_gen.step_loss, kind lat, after the posterior's continuous warm-up: every parameter
  lat (warm-up)        the same during warm-up: every parameter except the prior head s_head and the S mask
                       embedding s_mask, which by design get no loss until quantization starts (latent_gen.step_loss)
  naive                latent_gen.step_loss, kind naive (one nu draw)
  noise (as trained)   latent_gen.step_loss, kind noise, K 4: the test must DETECT the G-NOISE defect (REPORT_S3 §4):
                       assert_trainable must fail, with transformer weights among the untrained (13.6% of weights
                       trained at full size; about half in this embedding-heavy small model)
  noise (fixed, 2 forms) the same min-of-K step with the cast cache not shared: (a) candidates and gradient forward in
                       separate top-level autocast regions; (b) inside the training wrapper, candidates in a nested
                       region with cache_enabled=False. Every parameter must train (latent_gen.py is NOT modified)

GPU: a few seconds, logged in the F2 ledger (f2common). Writes results/s3/f2/grad_flow_tests.json.
usage: venv python rncm/study3/tests/test_grad_flow.py"""
import json, os, sys, time
S3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, S3); sys.path.insert(0, os.path.join(S3, "f2"))
import f2common as F  # noqa: E402  (F2 ledger)
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402
import models as Mo  # noqa: E402
import latent_gen as LG  # noqa: E402
import gradflow as GF  # noqa: E402

dev = "cuda"
SMALL = dict(D=64, layers=2, heads=4)
B = 16
R = {}


def data(gen, seed):
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, Mo.VOCAB, (B, Mo.N_TOK), generator=g).to(dev)
    ctx = torch.randn(B, gen.ctx_proj.in_features, 5, 8, 8, generator=g).to(dev)
    return ctx, codes


def s_free_step(gen, maskfn):
    it = iter(range(10 ** 6))

    def step():
        ctx, codes = data(gen, next(it))
        mask = maskfn()
        lg = gen(ctx, Mo.corrupt(codes, mask), mask)
        return Fn.cross_entropy(lg[mask].float(), codes[mask])
    return step


def s_step(gen, K):
    it = iter(range(10 ** 6))

    def step():
        ctx, codes = data(gen, next(it))
        return LG.step_loss(gen, ctx, codes, K=K)[0]
    return step


def noise_fixed_step(gen, K=4, mode="separate"):
    """min-of-K with the cast cache NOT shared between the no-grad candidate forwards and the gradient forward.
    mode "separate": candidates and gradient forward in two separate top-level autocast regions (exiting the outermost
    region clears the cache; run with check(autocast=False)). mode "cache_off": inside the training step's autocast
    region, the candidates run in a nested region with cache_enabled=False (nested regions never clear the cache, so
    this is the form that works inside train_gen3's wrapper)."""
    it = iter(range(10 ** 6))

    def step():
        ctx, codes = data(gen, next(it))
        mask = LG.r_masks(B, dev); inp = Mo.corrupt(codes, mask)
        s_hid = torch.zeros(B, LG.N_S, dtype=torch.bool, device=dev)
        nus = torch.randint(0, LG.V, (K, B, LG.N_S), device=dev)
        kw = dict(dtype=torch.float16) if mode == "separate" else dict(dtype=torch.float16, cache_enabled=False)
        with torch.no_grad(), torch.autocast(dev, **kw):
            per = torch.stack([LG.ce_masked_per_example(gen.forward_s(ctx, inp, mask, gen.s_embed_ids(nus[k]), s_hid)[0], codes, mask)
                               for k in range(K)])
        nu = nus[per.argmin(0), torch.arange(B, device=dev)]
        with torch.autocast(dev, dtype=torch.float16):
            lc, _ = gen.forward_s(ctx, inp, mask, gen.s_embed_ids(nu), s_hid)
            return Fn.cross_entropy(lc[mask].float(), codes[mask])
    return step


def run(name, make, step_of, exclude=None, expect_defect=False, n_steps=6, autocast=True):
    t = time.time()
    torch.manual_seed(40)
    gen = make().to(dev)
    rep = GF.check(gen, step_of(gen), n_steps=n_steps, device=dev, autocast=autocast)
    if expect_defect:                    # the check must FAIL, and fail on transformer weights (the cast-cache signature)
        try:
            GF.assert_trainable(rep, exclude)
            raise AssertionError(f"{name}: the known G-NOISE defect was NOT detected")
        except AssertionError as e:
            if "NOT detected" in str(e):
                raise
        assert any(n.startswith("tf.") for n in rep["missing"]), f"{name}: defect detected but not on transformer weights"
        status = "PASS (defect detected)"
    else:
        GF.assert_trainable(rep, exclude)
        status = "PASS"
    R[name] = dict(status=status, share_of_weights_trained=round(rep["share_of_weights_trained"], 4), skipped_steps=rep["skipped_steps"],
                   n_params=len(rep["rows"]), missing=rep["missing"][:20], n_missing=len(rep["missing"]), exclusions=exclude or {},
                   components=rep["components"], sec=round(time.time() - t, 1))
    print(f"{status:24s} {name:22s} trained share {rep['share_of_weights_trained']:.3f}  missing {len(rep['missing'])}", flush=True)


def lat_quantized():
    g = LG.AOGenS("lat", **SMALL)
    g.post.vq.steps.fill_(LG.LatVQ.WARM)          # the next training forward initializes the codebook and quantizes
    return g


UNUSED_S_MASK = {"s_mask": "defined for every S arm, used only where S is hidden; noise / naive never hide S (unused by design, harmless)"}


def main():
    job = F.C.ledger.Job("S3 F2 grad-flow regression tests", mem_gib=2.0)
    run("hier", lambda: Mo.AOGen(**SMALL), lambda g: s_free_step(g, lambda: Mo.train_masks(B, dev)[0]))
    run("mask", lambda: Mo.AOGen(**SMALL), lambda g: s_free_step(g, lambda: LG.gmask_masks(B, dev)[0]))
    run("flat", lambda: Mo.AOGen(**SMALL), lambda g: s_free_step(g, lambda: LG.flat_masks(B, dev)))
    run("lat_quantized", lat_quantized, lambda g: s_step(g, 1))
    run("lat_warmup", lambda: LG.AOGenS("lat", **SMALL), lambda g: s_step(g, 1),
        exclude={"s_head.weight": "prior head: no loss during the posterior's continuous warm-up (by design)",
                 "s_head.bias": "prior head: no loss during warm-up (by design)",
                 "s_mask": "S mask embedding: S is never hidden during warm-up (by design)"})
    run("naive", lambda: LG.AOGenS("naive", **SMALL), lambda g: s_step(g, 1), exclude=UNUSED_S_MASK)
    run("noise_as_trained", lambda: LG.AOGenS("noise", **SMALL), lambda g: s_step(g, 4), expect_defect=True, exclude=UNUSED_S_MASK)
    run("noise_fixed_separate_regions", lambda: LG.AOGenS("noise", **SMALL), lambda g: noise_fixed_step(g, mode="separate"), autocast=False, exclude=UNUSED_S_MASK)
    run("noise_fixed_cache_disabled", lambda: LG.AOGenS("noise", **SMALL), lambda g: noise_fixed_step(g, mode="cache_off"), exclude=UNUSED_S_MASK)
    job.close()
    R["torch"] = torch.__version__
    R["note"] = __doc__.split("\n\n")[0]
    json.dump(R, open(os.path.join(F.RES, "grad_flow_tests.json"), "w", encoding="utf-8"), indent=1)
    print("all grad-flow tests passed; wrote", os.path.join(F.RES, "grad_flow_tests.json"))


if __name__ == "__main__":
    main()
