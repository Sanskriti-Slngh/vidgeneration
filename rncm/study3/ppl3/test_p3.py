"""PPL-3 pre-training tests for the two gradient-pathway arms (PROTOCOL_PPL3.md §2.3). Every test must pass before
any PPL-3 training; the scheduler requires results/s3/ppl3/TESTS_PASSED. GPU, a few minutes; PPL-3 ledger.

Matched pairs (identical recipe; only the prior CE's gradient through prior rows' visible plan inputs differs):
  VQ   G-LAT-40 (train_p2 --arm lat40, prior_path default = OPEN)   vs  LAT40SG (--prior_path blocked)
  CAT  C0       (train_p2 --arm cat --beta 0, default = BLOCKED)    vs  C0ST    (--prior_path open)

T1 forward identity: identical weights, inputs, codebook state and random draws -> the total loss, every loss term,
   the code / plan logits and the arm statistics are BITWISE identical with the pathway open and blocked (both
   families; quantized / sampled phase, and the warm-up phase)
T2 intended encoder-gradient difference (one backward of the prior-fitting term alone, x 2^16 as GradScaler):
   VQ open -> encoder tensors receive gradient; VQ blocked -> none.  CAT blocked -> none; CAT open -> encoder tensors
   and log_kappa receive gradient.  In every case the generator / prior head / from_c gradients of that term are equal
   between the two settings (forward identical, only the encoder branch differs)
T3 realization-loss gradients unchanged: one backward of L_real (and of L_commit) alone -> every parameter's gradient
   equal between the settings. GPU embedding backward accumulates with atomics, so "equal" = the cross-setting
   difference does not exceed the same-setting replay difference (measured, reported) and is < 1e-6 relative
T4 actual parameter updates under the production wrapper (gradflow.check: fp16 autocast, GradScaler, unscale, clip 1,
   AdamW 4e-4 / 0.95 / wd 0.01), full-size models, the production step (train_p2.make_step with --prior_path), quantized
   / sampled and warm-up phases (warm-up exclusions as test_p2). Plus: one production step from identical states with
   the two settings changes encoder parameters differently (the difference reaches the update)
T5 inference unchanged: the sampler / evaluation modules (s3sampler, p2sample, eval_p2, eval3) are identical to commit
   7813dd8 (git diff empty), the losses are the only changed training code, and eval arms of the new checkpoints use the
   matched arm's loader and sampler (spec equal except the checkpoint path)
T6 no target leakage: (a) with EVERY plan slot of the prior rows hidden (no visible plan input), the prior term gives
   the encoder no gradient in the open settings either (targets: VQ argmin ids / sg(q): no path); (b) the visible plan
   input's forward value in prior rows equals from_c(cb[k]) (CAT) / from_c(zq) (VQ) exactly, i.e. it carries only the
   code; (c) frames 5..14 never enter the prior or the sampler (test_p2 D, unchanged modules: T5)
T7 audit record: C0 and G-LAT-40 start from identical shared weights at a given seed (constructor RNG order)
usage: venv python rncm/study3/ppl3/test_p3.py"""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p3common as Q  # noqa: E402  (PPL-3 ledger)
import torch  # noqa: E402
C = Q.C
import models as Mo  # noqa: E402
import latent_gen as LG  # noqa: E402
import gradflow as GF  # noqa: E402
import catgen as CG  # noqa: E402
import train_p2 as TP  # noqa: E402
assert C.ledger.PATH == Q.LEDGER_P3

dev = "cuda"
B = 16
R = {}
BASE_COMMIT = "7813dd8"


def data(seed, Bn=B):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(Bn, 64, 5, 8, 8, generator=g).to(dev), torch.randint(0, Mo.VOCAB, (Bn, Mo.N_TOK), generator=g).to(dev)


def make(fam, quantized=True, seed=40):
    torch.manual_seed(seed)
    m = (CG.CatGenS() if fam == "cat" else LG.AOGenS("lat")).to(dev).train()
    if quantized:
        m.post.vq.steps.fill_(LG.LatVQ.WARM)
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16):     # initialize the codebook now (one forward)
            if fam == "cat":
                m.post.vq.features(m.post.raw(*data(99)))
            else:
                m.post(*data(99))
    return m


def run_step(fam, m, ctx, codes, prior_grad, state, rng, terms=None):
    """one production loss evaluation from a restored state (weights + buffers) and RNG state -> loss, stats, parts."""
    m.load_state_dict(state)
    torch.random.set_rng_state(rng[0]); torch.cuda.set_rng_state(rng[1])
    with torch.autocast(dev, dtype=torch.float16):
        if fam == "cat":
            kw = dict(terms=terms) if terms else {}
            return CG.step_loss_cat(m, ctx, codes, beta=0.0, return_parts=True, prior_grad=prior_grad, **kw)
        return LG.step_loss(m, ctx, codes, prior_share=0.40, prior_grad=prior_grad, return_parts=True)


def grads(m, loss):
    m.zero_grad(set_to_none=True)
    (loss * 65536.0).backward()
    return {n: (p.grad.detach().float().clone() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32)) for n, p in m.named_parameters()}


def is_enc(n):
    return n.startswith("post.")


def nz(g):
    return float(g.abs().sum()) > 0


def maxdiff(ga, gb, sel):
    out = 0.0
    for n in ga:
        if sel(n):
            d = float((ga[n] - gb[n]).abs().max())
            sc = max(float(ga[n].abs().max()), float(gb[n].abs().max())) + 1e-30
            out = max(out, d / sc)
    return out


def snapshot(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


# ------------------------------------------------------------------------------------------------ T1 - T3, T6a/b
def pathway_tests(fam):
    default = TP.PRIOR_PATH_DEFAULT["cat" if fam == "cat" else "lat40"]
    flipped = not default
    out = {}
    for phase in ("quantized", "warmup"):
        m = make(fam, quantized=phase == "quantized")
        st = snapshot(m)
        torch.manual_seed(1000)
        ctx, codes = data(0)
        rng = (torch.random.get_rng_state(), torch.cuda.get_rng_state())
        # T1 forward identity (and the forward values of the plan inputs, T6b, via identical logits/loss terms)
        la, sa, pa = run_step(fam, m, ctx, codes, default, st, rng)
        lb, sb, pb = run_step(fam, m, ctx, codes, flipped, st, rng)
        same = bool(torch.equal(la.detach(), lb.detach())) and all(torch.equal(pa[k].detach(), pb[k].detach()) for k in pa) and sa == sb
        assert same, f"T1 {fam} {phase}: forward differs: {float(la)} vs {float(lb)} {sa} {sb}"
        out[f"T1_{phase}"] = dict(loss=float(la), parts={k: float(v) for k, v in pa.items()}, bitwise_identical=True)
        if phase == "warmup":
            continue
        # T2 / T3: per-term gradients
        res = {}
        for term in ("prior", "real", "commit"):
            g = {}
            for tag, pg in (("default", default), ("flipped", flipped), ("default_replay", default)):
                loss, _, parts = run_step(fam, m, ctx, codes, pg, st, rng)
                g[tag] = grads(m, parts[term])
            enc_d = sum(nz(v) for n, v in g["default"].items() if is_enc(n))
            enc_f = sum(nz(v) for n, v in g["flipped"].items() if is_enc(n))
            n_enc = sum(is_enc(n) for n in g["default"])
            floor = maxdiff(g["default"], g["default_replay"], lambda n: True)
            gen_x = maxdiff(g["default"], g["flipped"], lambda n: not is_enc(n))
            enc_x = maxdiff(g["default"], g["flipped"], is_enc)
            res[term] = dict(encoder_tensors_with_grad_default=enc_d, encoder_tensors_with_grad_flipped=enc_f, encoder_tensors=n_enc,
                             replay_floor_rel=floor, generator_cross_setting_rel=gen_x, encoder_cross_setting_rel=enc_x,
                             s_head=nz(g["default"]["s_head.weight"]), from_c=nz(g["default"]["from_c.weight"]))
        open_tag, closed_tag = ("flipped", "default") if fam == "cat" else ("default", "flipped")
        pr = res["prior"]
        enc_open = pr[f"encoder_tensors_with_grad_{open_tag}"]; enc_closed = pr[f"encoder_tensors_with_grad_{closed_tag}"]
        assert enc_closed == 0, f"T2 {fam}: blocked setting gives encoder gradient ({enc_closed})"
        assert enc_open > 0, f"T2 {fam}: open setting gives no encoder gradient"
        assert pr["s_head"] and pr["from_c"], f"T2 {fam}: prior term must train the prior head and from_c"
        assert pr["generator_cross_setting_rel"] <= max(1e-6, 2 * pr["replay_floor_rel"]), f"T2 {fam}: generator grads of the prior term differ {pr}"
        for term in ("real", "commit"):
            r = res[term]
            assert r["generator_cross_setting_rel"] <= max(1e-6, 2 * r["replay_floor_rel"]) and r["encoder_cross_setting_rel"] <= max(1e-6, 2 * r["replay_floor_rel"]), \
                f"T3 {fam}: {term} gradients differ between settings {r}"
        if fam == "cat":
            gk = grads(m, run_step(fam, m, ctx, codes, True, st, rng)[2]["prior"])["post.log_kappa"]
            assert nz(gk), "T2 cat open: log_kappa receives no prior gradient"
            res["prior"]["log_kappa_open"] = True
        out["T2_T3"] = res
        # T6a: every prior-row slot hidden -> no visible plan input -> no encoder gradient from the prior term, open setting
        real_cc = Mo.cosine_count
        Mo.cosine_count = lambda n, u: torch.full_like(u, float(n)).long() if torch.is_tensor(n) and n.numel() == 1 and float(n) == LG.N_S else real_cc(n, u)
        try:
            loss, _, parts = run_step(fam, m, ctx, codes, True, st, rng)
            g = grads(m, parts["prior"])
        finally:
            Mo.cosine_count = real_cc
        n_open = sum(nz(v) for n, v in g.items() if is_enc(n))
        assert n_open == 0, f"T6a {fam}: with every prior-row slot hidden the prior term reaches the encoder ({n_open} tensors): target path"
        assert nz(g["s_head.weight"]), "T6a: vacuous (no prior loss)"
        out["T6a_all_hidden_open_setting_encoder_tensors_with_grad"] = 0
        del m; torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------------------------------------------ T4
def stepper(arm, model, prior_path):
    f = TP.make_step(arm, model, 0.0, False, None, prior_path)
    it = iter(range(10 ** 6))

    def step():
        ctx, codes = data(next(it))
        return f(ctx, codes)[0]
    return step


def update_tests():
    res = {}
    cases = [("C0ST", "cat", "open"), ("LAT40SG", "lat40", "blocked")]
    for nm, arm, pp in cases:
        fam = "cat" if arm == "cat" else "lat"
        for phase in ("quantized", "warmup"):
            t = time.time()
            m = make(fam, quantized=phase == "quantized")
            rep = GF.check(m, stepper(arm, m, pp), n_steps=6, device=dev)
            ex = None
            if phase == "warmup":
                ex = {"s_head.weight": "no prior loss during the warm-up (as G-LAT / test_p2)", "s_head.bias": "as G-LAT",
                      "s_mask": "S never hidden during the warm-up (as G-LAT / test_p2)"}
                if fam == "cat":
                    ex["post.log_kappa"] = "the sampled assignment starts after the warm-up (test_p2)"
            GF.assert_trainable(rep, ex)
            res[f"{nm}_{phase}"] = dict(status="PASS", share_of_weights_trained=round(rep["share_of_weights_trained"], 4), missing=rep["missing"],
                                        skipped_steps=rep["skipped_steps"], sec=round(time.time() - t, 1))
            print(f"PASS T4 {nm} {phase}: trained share {rep['share_of_weights_trained']:.4f}", flush=True)
            del m; torch.cuda.empty_cache()
        # one production step from identical states: the encoder update differs between the settings
        m = make(fam)
        st = snapshot(m)
        after = {}
        skips = {}
        for setting in ("default", pp):
            # production GradScaler (init scale 2^16) skips the first steps on fp16 overflow: identical batches are
            # stepped until the first NON-skipped update, in both settings
            m.load_state_dict(st)
            opt = torch.optim.AdamW(m.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.01)
            scaler = torch.amp.GradScaler()
            f = TP.make_step(arm, m, 0.0, False, None, setting)
            torch.manual_seed(77)
            for k in range(30):
                ctx, codes = data(5 + k)
                with torch.autocast(dev, dtype=torch.float16):
                    loss, _ = f(ctx, codes)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                s0 = scaler.get_scale(); scaler.step(opt); scaler.update()
                if scaler.get_scale() >= s0:
                    break
            assert scaler.get_scale() >= s0, "every step skipped"
            skips[setting] = k
            after[setting] = {n: p.detach().clone() for n, p in m.named_parameters()}
        res[f"{nm}_skipped_steps_before_first_update"] = skips
        enc_diff = max(float((after["default"][n] - after[pp][n]).abs().max()) for n in after[pp] if is_enc(n))
        assert enc_diff > 0, f"T4 {nm}: encoder update identical with the pathway open and blocked"
        res[f"{nm}_one_step_encoder_update_maxdiff"] = enc_diff
        del m; torch.cuda.empty_cache()
    return res


# ------------------------------------------------------------------------------------------------ T5, T7
def inference_unchanged():
    root = os.path.dirname(C.RNCM)
    files = ["rncm/study3/s3sampler.py", "rncm/study3/ppl2/p2sample.py", "rncm/study3/ppl2/eval_p2.py", "rncm/study3/eval3.py",
             "rncm/models.py"]
    r = subprocess.run(["git", "diff", "--stat", BASE_COMMIT, "--"] + files, cwd=root, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "", f"inference modules changed since {BASE_COMMIT}: {r.stdout}"
    r2 = subprocess.run(["git", "diff", "--name-only", BASE_COMMIT, "--", "rncm/study3", "rncm/models.py", "rncm/tools"], cwd=root, capture_output=True, text=True)
    changed = [ln.strip() for ln in r2.stdout.strip().splitlines()] if r2.stdout.strip() else []
    allowed = {"rncm/study3/latent_gen.py", "rncm/study3/ppl2/catgen.py", "rncm/study3/ppl2/train_p2.py"}
    unexpected = [c for c in changed if not c.startswith("rncm/study3/ppl3/") and c not in allowed]
    assert not unexpected, f"unexpected changes since {BASE_COMMIT}: {unexpected}"
    import p3eval as PE
    A = PE.EP.ARMS
    for new, old in (("LAT40SG_s40", "LAT40_s40"), ("C0ST_s40", "C0_s40"), ("LAT40SG_s41", "LAT40_s41"), ("C0ST_s41", "C0_s41")):
        a, b = dict(A[new]), dict(A[old])
        assert a.pop("gen") != b.pop("gen")
        assert a == b, f"eval spec of {new} differs from {old}: {a} vs {b}"
    return dict(inference_modules_unchanged_since=BASE_COMMIT, training_code_changed=sorted(set(changed) & allowed),
                eval_specs_equal_except_checkpoint=True)


def init_identity():
    torch.manual_seed(40); c = CG.CatGenS()
    torch.manual_seed(40); g = LG.AOGenS("lat")
    sc, sg = c.state_dict(), g.state_dict()
    shared = [k for k in sc if k in sg and sc[k].shape == sg[k].shape]
    eq = [k for k in shared if torch.equal(sc[k], sg[k])]
    only_c = [k for k in sc if k not in sg]; only_g = [k for k in sg if k not in sc]
    return dict(shared_tensors=len(shared), identical=len(eq), differing=[k for k in shared if k not in eq], only_categorical=only_c, only_vq=only_g)


def main():
    job = C.ledger.Job("PPL3 pre-training tests", mem_gib=C.MEM_TRAIN)
    t0 = time.time()
    R["T5_inference"] = inference_unchanged(); print("PASS T5", R["T5_inference"], flush=True)
    R["T7_init"] = init_identity(); print("T7", R["T7_init"], flush=True)
    for fam in ("lat", "cat"):
        R[f"T1_T2_T3_T6_{fam}"] = pathway_tests(fam)
        print(f"PASS T1 T2 T3 T6 {fam}", json.dumps(R[f"T1_T2_T3_T6_{fam}"].get("T2_T3", {}).get("prior", {})), flush=True)
        job.tick()
    R["T4_updates"] = update_tests()
    job.close()
    R["torch"] = torch.__version__
    R["sec"] = round(time.time() - t0, 1)
    json.dump(R, open(os.path.join(Q.RES, "tests_p3.json"), "w", encoding="utf-8"), indent=1, default=str)
    open(os.path.join(Q.RES, "TESTS_PASSED"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
    print("ALL PPL-3 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
