"""PPL-4 pre-training tests (PROTOCOL_PPL4.md §2.4). Every test must pass before any PPL-4 training; the scheduler
requires results/s3/ppl4/TESTS_PASSED. GPU, minutes; PPL-4 ledger.

T0 routing: the GPU ledger is PPL-4's; the closed ledgers (Study 3, F2, PPL-2, PPL-3, older) are byte-identical
   before and after the tests
T1 AH = LAT40SG (in-process, quantized and warm-up phases): from identical weights, buffers, inputs and RNG state,
   selvq.step_loss_p4 with SelVQ (argmin, hard) gives a total loss, every loss term and the statistics BITWISE equal
   to latent_gen.step_loss(prior_share 0.40, prior_grad False) with the original LatVQ; codebook buffers and the
   global RNG state after the step are bitwise equal; per-term gradients equal within the replay floor
T2 matched mechanics (in-process, every new cell vs AH from identical states, one step):
   (a) the global torch CPU / CUDA RNG states after the step are equal (sampling draws no global randomness:
       masks, prior rows, dead-code restarts unchanged);
   (b) codebook EMA buffers (cb, cs, w) after the step are equal (EMA with the argmin, in-forward timing);
   (c) the commitment term is equal; the realization term is equal for AS (same selection);
   (d) sample cells: the selected code differs from the argmin on some slots; P(selected == argmin) matches the mean
       q(argmin) over 64 keyed forwards (|diff| < 0.02); identical n_fwd gives identical draws; n_fwd counts
       quantized training forwards
T3 soft target: loss_s equals -sum sg(q) log softmax(prior logits) over hidden prior slots (recomputed independently);
   the prior term's gradient reaches NO encoder parameter in every cell (blocked path, and sg(q)), and does reach
   s_head and from_c
T4 production updates (gradflow.check: fp16 autocast, GradScaler, clip 1, AdamW), every new cell, quantized and warm-up
   phases (warm-up exclusions as test_p3)
T5 evaluation posterior: argmin cells give exactly p2sample.posterior_plan's plan; sample cells give keyed draws that
   are deterministic in (ids), differ between ids, use catgen's evaluation keys; eval forwards change no buffer;
   argmax q == argmin
T6 state: the n_fwd counter is in the state dict and restores the draw sequence; LAT40SG's gen.pt loads into the
   PPL-4 loader and gives the same posterior plans and logits as the PPL-3 loader
T7 unchanged code: every reused module is identical to the PPL-3 final commit (git diff empty)
T8 production runs (subprocesses; synthetic checkpoint at step 3,750 = LAT40SG_s40's gen_120k weights, fresh
   optimizer / scaler, LR schedule at 3,750, data stream at its start), steps 3,751..3,800:
   BASE  train_p2 --arm lat40 --prior_path blocked (PPL-3 LAT40SG code path; default threads)   and BASE2 (replay)
   AH, AS, SH, SSa  p4train (2 threads);  SSb  p4train SS paused at 3,775 (exit 5) and resumed
   (a) data fingerprints identical across all runs and steps (data stream; CPU thread limit does not change data);
   (b) RNG fingerprints identical across all runs at step 3,752 (identical global-RNG use in a step);
   (c) AH vs BASE: losses within 3 x the BASE / BASE2 replay difference + 1e-4 (AH = LAT40SG in production);
   (d) SSb vs SSa: data, RNG and LR identical at every step; parameters and losses within 3 x the replay floor;
       final n_fwd equal (50 steps + 1 training-mode validation forward, §2.3 D9); exit 5, then resumed at 3,775;
   (e) ledger: one PPL-4 entry per process (two for SSb), none in the closed ledgers
T9 pausectl4 (simulated clock): normal throughput never pauses; a sustained 5 x slowdown with busy CPU and a high
   data-time fraction pauses and is attributed "cpu"; resume waits for low machine CPU as well as low GPU load
usage: venv python rncm/study3/ppl4/test_p4.py"""
import hashlib, json, os, shutil, subprocess, sys, time
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")      # T1 gradient check under deterministic algorithms
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p4common as Q  # noqa: E402
Q.set_threads()
import torch  # noqa: E402
C = Q.C
import models as Mo  # noqa: E402
import latent_gen as LG  # noqa: E402
import gradflow as GF  # noqa: E402
import selvq as SV  # noqa: E402
import train_p2 as TP  # noqa: E402
Q.redirect_outputs()
assert C.ledger.PATH == Q.LEDGER_P4

dev = "cuda"
B = 16
R = {}
BASE_COMMIT = "07c5b05"
RNCM = C.RNCM
PY = sys.executable


def save():
    json.dump(R, open(os.path.join(Q.RES, "tests_p4.json"), "w", encoding="utf-8"), indent=1, default=str)


def data(seed, Bn=B):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(Bn, 64, 5, 8, 8, generator=g).to(dev), torch.randint(0, Mo.VOCAB, (Bn, Mo.N_TOK), generator=g).to(dev)


def make(cell=None, quantized=True, seed=40):
    torch.manual_seed(seed)
    m = LG.AOGenS("lat").to(dev).train()
    if cell is not None:
        SV.install(m, *Q.CELLS[cell], seed)
    if quantized:
        m.post.vq.steps.fill_(LG.LatVQ.WARM)
        with torch.no_grad(), torch.autocast(dev, dtype=torch.float16):
            m.post(*data(99))
    return m


def snapshot(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def restore(m, st, rng):
    sd = {k: v for k, v in st.items() if k in m.state_dict()}
    m.load_state_dict(sd, strict=False)
    torch.random.set_rng_state(rng[0]); torch.cuda.set_rng_state(rng[1])


def run_base(m, ctx, codes, st, rng):
    restore(m, st, rng)
    with torch.autocast(dev, dtype=torch.float16):
        return LG.step_loss(m, ctx, codes, prior_share=0.40, prior_grad=False, return_parts=True)


def run_p4(m, ctx, codes, st, rng):
    restore(m, st, rng)
    with torch.autocast(dev, dtype=torch.float16):
        return SV.step_loss_p4(m, ctx, codes, return_parts=True)


def rng_now():
    return (torch.random.get_rng_state().clone(), torch.cuda.get_rng_state().clone())


def rng_eq(a, b):
    return bool(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))


def grads(m, loss):
    m.zero_grad(set_to_none=True)
    (loss * 65536.0).backward()
    return {n: (p.grad.detach().float().clone() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32)) for n, p in m.named_parameters()}


def nz(g):
    return float(g.abs().sum()) > 0


def maxdiff(ga, gb, sel=lambda n: True):
    out = 0.0
    for n in ga:
        if sel(n):
            d = float((ga[n] - gb[n]).abs().max())
            sc = max(float(ga[n].abs().max()), float(gb[n].abs().max())) + 1e-30
            out = max(out, d / sc)
    return out


is_enc = lambda n: n.startswith("post.")
VQBUF = ("post.vq.cb", "post.vq.cs", "post.vq.w", "post.vq.initialized", "post.vq.steps")


# ------------------------------------------------------------------------------------------------ T0
def closed_ledgers():
    out = {}
    for root, _, files in os.walk(os.path.join(RNCM, "results")):
        for f in files:
            if f.startswith("gpu_ledger") and f.endswith(".json") and "ppl4" not in root:
                p = os.path.join(root, f)
                out[os.path.relpath(p, RNCM)] = hashlib.sha1(open(p, "rb").read()).hexdigest()
    return out


# ------------------------------------------------------------------------------------------------ T1
def t1():
    out = {}
    for phase in ("quantized", "warmup"):
        mb = make(None, phase == "quantized"); ma = make("AH", phase == "quantized")
        st = snapshot(mb)
        torch.manual_seed(1000); ctx, codes = data(0); rng = rng_now()
        lb, sb, pb = run_base(mb, ctx, codes, st, rng); rb = rng_now(); bb = {k: mb.state_dict()[k].clone() for k in VQBUF}
        la, sa, pa = run_p4(ma, ctx, codes, st, rng); ra = rng_now(); ba = {k: ma.state_dict()[k].clone() for k in VQBUF}
        same = torch.equal(la.detach(), lb.detach()) and all(torch.equal(pa[k].detach(), pb[k].detach()) for k in pa) and sa == sb
        assert same, f"T1 {phase}: forward differs {float(la)} {float(lb)} {sa} {sb}"
        assert rng_eq(ra, rb), f"T1 {phase}: RNG state after the step differs"
        assert all(torch.equal(ba[k], bb[k]) for k in VQBUF), f"T1 {phase}: codebook buffers differ"
        assert int(ma.post.vq.n_fwd) == 0
        r = dict(loss=float(la), parts={k: float(v) for k, v in pa.items()}, stats=sa, bitwise_forward=True, rng_after_equal=True,
                 codebook_after_equal=True)
        if phase == "quantized":
            # gradients under torch's deterministic algorithms (this check only; first version compared against a
            # single GPU-atomics replay floor, which itself varied 2x between runs and made the check flaky):
            # bitwise-equal gradients are required when replays are bitwise equal; else the cross difference must not
            # exceed 3 x the largest of three replay differences
            torch.use_deterministic_algorithms(True, warn_only=True)
            try:
                for term in ("prior", "real", "commit"):
                    gbs = [grads(mb, run_base(mb, ctx, codes, st, rng)[2][term]) for _ in range(3)]
                    ga_ = grads(ma, run_p4(ma, ctx, codes, st, rng)[2][term])
                    floor = max(maxdiff(gbs[0], gbs[1]), maxdiff(gbs[1], gbs[2]), maxdiff(gbs[0], gbs[2]))
                    cross = maxdiff(gbs[0], ga_)
                    ok = cross == 0.0 if floor == 0.0 else cross <= max(1e-6, 3 * floor)
                    assert ok, f"T1 {term}: gradients differ {cross} (floor {floor})"
                    r[f"grad_{term}"] = dict(cross_rel=cross, replay_floor_rel=floor, bitwise=cross == 0.0,
                                             encoder_tensors_with_grad=sum(nz(v) for n, v in ga_.items() if is_enc(n)))
            finally:
                torch.use_deterministic_algorithms(False)
            assert r["grad_prior"]["encoder_tensors_with_grad"] == 0, "T1: blocked path open"
        out[phase] = r
        del mb, ma; torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------------------------------------------ T2, T3
def t2_t3():
    out = {}
    base = make("AH"); st = snapshot(base)
    torch.manual_seed(1000); ctx, codes = data(0); rng = rng_now()
    la, sa, pa = run_p4(base, ctx, codes, st, rng); ra = rng_now(); ba = {k: base.state_dict()[k].clone() for k in VQBUF}
    ka = base.post.vq.last["k"].clone()
    del base
    for cell in Q.NEW_CELLS:
        m = make(cell)
        l, s, p = run_p4(m, ctx, codes, st, rng); r_ = rng_now(); b_ = {k: m.state_dict()[k].clone() for k in VQBUF}
        last = m.post.vq.last
        res = dict(rng_after_equal=rng_eq(r_, ra), codebook_after_equal=all(torch.equal(b_[k], ba[k]) for k in VQBUF),
                   commit_equal=bool(torch.equal(p["commit"].detach(), pa["commit"].detach())),
                   argmin_equal=bool(torch.equal(last["idx_nn"], ka)), stats=s, loss=float(l), parts={k: float(v) for k, v in p.items()})
        assert res["rng_after_equal"], f"T2a {cell}: global RNG consumption differs"
        assert res["codebook_after_equal"], f"T2b {cell}: codebook EMA differs"
        assert res["commit_equal"] and res["argmin_equal"], f"T2c {cell}: commitment / argmin differ"
        sel, tgt = Q.CELLS[cell]
        if sel == "argmin":
            assert torch.equal(p["real"].detach(), pa["real"].detach()), f"T2c {cell}: realization loss differs"
            assert torch.equal(last["k"], ka)
        else:
            frac = float((last["k"] == last["idx_nn"]).float().mean())
            assert frac < 1.0, f"T2d {cell}: sampling never departs from the argmin"
            assert int(m.post.vq.n_fwd) == 1
            # keyed determinism: same n_fwd -> same draw
            st_m = snapshot(m)
            restore(m, {**st, "post.vq.n_fwd": torch.zeros((), dtype=torch.long, device=dev)}, rng)
            with torch.no_grad(), torch.autocast(dev, dtype=torch.float16):
                m.post(ctx, codes)
            k_rep = m.post.vq.last["k"].clone()
            assert torch.equal(k_rep, last["k"]), f"T2d {cell}: keyed draw not reproducible"
            # frequency of the argmin vs mean q(argmin), 64 forwards with distinct n_fwd (codebook state restored)
            eq, qn = [], []
            for t in range(64):
                restore(m, {**st, "post.vq.n_fwd": torch.tensor(1000 + t, device=dev)}, rng)
                with torch.no_grad(), torch.autocast(dev, dtype=torch.float16):
                    m.post(ctx, codes)
                L = m.post.vq.last
                eq.append(float((L["k"] == L["idx_nn"]).float().mean()))
                qn.append(float(L["q"].gather(-1, L["idx_nn"][..., None]).mean()))
            res.update(sel_eq_argmin_one_step=frac, freq_argmin_64=sum(eq) / 64, mean_q_argmin_64=sum(qn) / 64)
            assert abs(res["freq_argmin_64"] - res["mean_q_argmin_64"]) < 0.02, f"T2d {cell}: draws do not follow q {res}"
            m.load_state_dict(st_m)
        # T3
        g = grads(m, run_p4(m, ctx, codes, st, rng)[2]["prior"])
        res["T3_prior_encoder_tensors_with_grad"] = sum(nz(v) for n, v in g.items() if is_enc(n))
        res["T3_prior_s_head"] = nz(g["s_head.weight"]); res["T3_prior_from_c"] = nz(g["from_c.weight"])
        assert res["T3_prior_encoder_tensors_with_grad"] == 0, f"T3 {cell}: prior term reaches the encoder"
        assert res["T3_prior_s_head"] and res["T3_prior_from_c"], f"T3 {cell}: prior term trains no prior head / from_c"
        if tgt == "soft":
            res["T3_soft_recomputed"] = soft_recompute(m, ctx, codes, st, rng)
        out[cell] = res
        del m; torch.cuda.empty_cache()
    return out


def soft_recompute(m, ctx, codes, st, rng):
    """recompute the soft prior loss from the same draws with an independent implementation of step_loss's choices."""
    caught = {}
    orig = m.forward_s

    def spy(ctx_, inp, mask, s_vec, s_hid):
        lc, ls = orig(ctx_, inp, mask, s_vec, s_hid)
        caught.update(ls=ls.detach().float(), s_hid=s_hid.clone())
        return lc, ls
    m.forward_s = spy
    try:
        _, _, p = run_p4(m, ctx, codes, st, rng)
    finally:
        del m.forward_s
    q = m.post.vq.last["q"]
    h = caught["s_hid"]
    ref = float(-(q[h] * caught["ls"][h].log_softmax(-1)).sum(-1).mean())
    got = float(p["prior"])
    assert abs(ref - got) <= 1e-4 * max(1.0, abs(ref)), f"T3 soft target {got} vs {ref}"
    return dict(loss_s=got, recomputed=ref, hidden_slots=int(h.sum()))


# ------------------------------------------------------------------------------------------------ T4
def t4():
    res = {}
    it = iter(range(10 ** 6))
    for cell in Q.NEW_CELLS:
        for phase in ("quantized", "warmup"):
            t = time.time()
            m = make(cell, phase == "quantized")
            step = lambda: SV.step_loss_p4(m, *data(next(it)))[0]
            rep = GF.check(m, step, n_steps=6, device=dev)
            ex = None
            if phase == "warmup":
                ex = {"s_head.weight": "no prior loss during the warm-up (as LAT40SG / test_p3)", "s_head.bias": "as LAT40SG",
                      "s_mask": "S never hidden during the warm-up (as LAT40SG / test_p3)"}
            GF.assert_trainable(rep, ex)
            res[f"{cell}_{phase}"] = dict(status="PASS", share_of_weights_trained=round(rep["share_of_weights_trained"], 4),
                                          missing=rep["missing"], skipped_steps=rep["skipped_steps"], sec=round(time.time() - t, 1))
            print(f"PASS T4 {cell} {phase}: trained share {rep['share_of_weights_trained']:.4f}", flush=True)
            del m; torch.cuda.empty_cache()
    return res


# ------------------------------------------------------------------------------------------------ T5, T6
def t5_t6():
    import p2sample as PS
    res = {}
    ctx, codes = data(3, 64)
    ids = torch.arange(64, device=dev)
    for cell in Q.CELLS:
        m = make(cell).eval()
        before = snapshot(m)
        k1 = SV.posterior_plan(m, ctx, codes, ids); k2 = SV.posterior_plan(m, ctx, codes, ids)
        k3 = SV.posterior_plan(m, ctx, codes, ids + 10 ** 6)
        q, nn_ = SV.posterior_q(m, ctx, codes)
        unchanged = all(torch.equal(before[k], v) for k, v in m.state_dict().items())
        r = dict(deterministic=bool(torch.equal(k1, k2)), buffers_unchanged=unchanged, argmax_q_is_argmin=bool(torch.equal(q.argmax(-1), nn_)))
        assert r["deterministic"] and unchanged and r["argmax_q_is_argmin"], f"T5 {cell}: {r}"
        if Q.CELLS[cell][0] == "argmin":
            d = make(None).eval(); d.load_state_dict({k: v for k, v in before.items() if k != "post.vq.n_fwd"})
            r["equals_p2sample_plan"] = bool(torch.equal(k1, PS.posterior_plan(d, ctx, codes, ids)))
            assert r["equals_p2sample_plan"], f"T5 {cell}: argmin plan differs from p2sample"
            del d
        else:
            r["ids_change_draws_share"] = float((k1 != k3).float().mean())
            ref = SV.SS.KeyDraw(ids, SV.POST_SEED, dev).gumbel(q.log(), SV.POST_TAG_A, 0)
            r["catgen_keys"] = bool(torch.equal(ref, k1))
            assert r["ids_change_draws_share"] > 0 and r["catgen_keys"], f"T5 {cell}: {r}"
        res[cell] = r
        del m
    # T6: state dict round trip with n_fwd
    m = make("SS"); m.post.vq.n_fwd.fill_(123)
    sd = snapshot(m)
    assert "post.vq.n_fwd" in sd
    m2 = LG.AOGenS("lat"); SV.install(m2, *Q.CELLS["SS"], 40); m2.load_state_dict(sd); m2 = m2.to(dev).train()
    ctx, codes = data(4)
    with torch.no_grad(), torch.autocast(dev, dtype=torch.float16):
        m.post(ctx, codes); a = m.post.vq.last["k"].clone()
        m2.post(ctx, codes); b = m2.post.vq.last["k"].clone()
    res["T6_state_roundtrip"] = dict(n_fwd_restored=int(sd["post.vq.n_fwd"]), same_draws=bool(torch.equal(a, b)))
    assert res["T6_state_roundtrip"]["same_draws"]
    del m, m2
    # T6: LAT40SG_s40 through the PPL-4 loader vs the PPL-3 / PPL-2 loader
    import eval3 as E3
    path = os.path.join(Q.RUNS3, "gen_LAT40SG_s40", "gen.pt")
    g_old = E3.load_gen("lat", path)
    g_new = LG.AOGenS("lat"); SV.install(g_new, "argmin", "hard", 40)
    sd = torch.load(path, map_location="cpu"); sd["post.vq.n_fwd"] = torch.zeros((), dtype=torch.long)
    g_new.load_state_dict(sd); g_new = g_new.to(dev).eval()
    ctx, codes = data(5, 64)
    p_old = PS.posterior_plan(g_old, ctx, codes, ids); p_new = SV.posterior_plan(g_new, ctx, codes, ids)
    mask = torch.ones_like(codes, dtype=torch.bool)
    s_hid = torch.zeros(64, LG.N_S, dtype=torch.bool, device=dev)
    torch.cuda.empty_cache()
    with torch.no_grad():
        lo = PS.SS._logits(g_old, ctx[:16], codes[:16], mask[:16], g_old.s_embed_ids(p_old[:16]), s_hid[:16])[0]
        ln = PS.SS._logits(g_new, ctx[:16], codes[:16], mask[:16], g_new.s_embed_ids(p_new[:16]), s_hid[:16])[0]
    res["T6_LAT40SG_loader"] = dict(plans_equal=bool(torch.equal(p_old, p_new)), logits_equal=bool(torch.equal(lo, ln)))
    assert all(res["T6_LAT40SG_loader"].values()), res["T6_LAT40SG_loader"]
    return res


# ------------------------------------------------------------------------------------------------ T7
def t7():
    root = os.path.dirname(RNCM)
    files = ["rncm/study3/s3sampler.py", "rncm/study3/ppl2/p2sample.py", "rncm/study3/ppl2/eval_p2.py", "rncm/study3/eval3.py",
             "rncm/models.py", "rncm/study3/latent_gen.py", "rncm/study3/ppl2/catgen.py", "rncm/study3/ppl2/train_p2.py",
             "rncm/study3/ppl3/p3eval.py", "rncm/study3/ppl3/p3common.py", "rncm/study3/ppl2/p2common.py", "rncm/tools/ledger.py",
             "rncm/tools/rngstate.py", "rncm/study3/s3common.py", "rncm/study2/csampler.py", "rncm/simcoupled.py",
             "rncm/study3/gradflow.py"]
    files = [f for f in files if os.path.exists(os.path.join(root, f))]
    r = subprocess.run(["git", "diff", "--stat", BASE_COMMIT, "--"] + files, cwd=root, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "", f"reused modules changed since {BASE_COMMIT}: {r.stdout}"
    return dict(unchanged_since=BASE_COMMIT, files=files)


# ------------------------------------------------------------------------------------------------ T8
STEP0, STOP, PAUSE_AT = 3750, 3800, 3775
BASE_SCRIPT = r"""
import os, sys, torch
nthreads = torch.get_num_threads()
sys.path.insert(0, {here!r})
import p4common as Q
import train_p2 as TP
Q.redirect_outputs()
assert TP.ledger.PATH == Q.LEDGER_P4
print("BASE torch threads", nthreads, "ledger", TP.ledger.PATH, flush=True)
sys.argv = [sys.argv[0]] + sys.argv[1:]
TP.main()
"""


def synth_ckpt(name, with_nfwd):
    import simcoupled as S
    import rngstate
    d = os.path.join(Q.RUNS, f"gen_{name}")
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    torch.manual_seed(40)
    m = LG.AOGenS("lat")
    sd = torch.load(os.path.join(Q.RUNS3, "gen_LAT40SG_s40", "gen_120k.pt"), map_location="cpu")
    m.load_state_dict(sd)
    if with_nfwd:
        sd = dict(sd); sd["post.vq.n_fwd"] = torch.zeros((), dtype=torch.long)
    import math
    total = math.ceil(240_000 / 32); warm = max(1, int(0.02 * total))
    opt = torch.optim.AdamW(m.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(STEP0):
            sched.step()
    scaler = torch.amp.GradScaler()
    src = S.Source(1000 * 40)
    torch.save(dict(model=sd, opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(), step=STEP0, sec=0.0,
                    rng=rngstate.capture(src=src), compute={"units": 0.0}), os.path.join(d, "ckpt.pt"))
    return d


def launch(name, cell, extra_env, logf):
    env = dict(os.environ, RNCM_STEP_TRACE=os.path.join(Q.RUNS, f"gen_{name}", "trace.jsonl"), **extra_env)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    args = ["--name", name, "--seed", "40", "--stop_videos", str(STOP * 32)]
    if cell is None:
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RNCM_THREADS"):
            env.pop(k, None)
        sp = os.path.join(Q.RUNS, "t8_base.py")
        open(sp, "w").write(BASE_SCRIPT.format(here=HERE))
        cmd = [PY, "-u", sp, "--arm", "lat40", "--prior_path", "blocked"] + args
    else:
        sel, tgt = Q.CELLS[cell]
        cmd = [PY, "-u", os.path.join(HERE, "p4train.py"), "--select", sel, "--target", tgt] + args
    return subprocess.Popen(cmd, cwd=RNCM, env=env, stdout=open(logf, "a"), stderr=subprocess.STDOUT)


def trace(name):
    return {r["step"]: r for r in (json.loads(l) for l in open(os.path.join(Q.RUNS, f"gen_{name}", "trace.jsonl")))}


def t8():
    runs = dict(BASE=None, BASE2=None, AH="AH", AS="AS", SH="SH", SSa="SS", SSb="SS")
    names = {k: f"t8{k}" for k in runs}
    for k, cell in runs.items():
        synth_ckpt(names[k], cell is not None)
    logs = {k: os.path.join(Q.RUNS, f"test_{names[k]}.log") for k in runs}
    for f in logs.values():
        open(f, "w").close()
    n_led0 = len(C.ledger._load()["jobs"])
    t_start = time.time()
    rc = {}
    # two waves (GPU memory on the shared card): BASE, BASE2, AH, SSb first; then AS, SH, SSa
    wave1 = {k: launch(names[k], runs[k], {"RNCM_PAUSE_AFTER_STEP": str(PAUSE_AT)} if k == "SSb" else {}, logs[k])
             for k in ("BASE", "BASE2", "AH", "SSb")}
    for k, p in wave1.items():
        rc[k] = p.wait()
    rc_ssb1 = rc.pop("SSb")
    ck = torch.load(os.path.join(Q.RUNS, f"gen_{names['SSb']}", "ckpt.pt"), map_location="cpu", weights_only=False)
    ssb_pause = dict(exit=rc_ssb1, step=ck["step"], n_fwd=int(ck["model"]["post.vq.n_fwd"]))
    wave2 = {k: launch(names[k], runs[k], {}, logs[k]) for k in ("SSb", "AS", "SH", "SSa")}
    for k, p in wave2.items():
        rc[k] = p.wait()
    res = dict(exit_codes=rc, ssb_pause=ssb_pause, sec=round(time.time() - t_start, 1))
    assert all(v == 0 for v in rc.values()), f"T8 exit codes {rc}; logs {logs}"
    assert ssb_pause["exit"] == 5 and ssb_pause["step"] == PAUSE_AT and ssb_pause["n_fwd"] == PAUSE_AT - STEP0, ssb_pause
    tr = {k: trace(names[k]) for k in runs}
    steps = list(range(STEP0 + 1, STOP + 1))
    for k, t in tr.items():
        assert sorted(t) == steps, f"T8 {k}: traced steps {sorted(t)[:3]}..{sorted(t)[-3:]}"
    res["a_data_identical_all"] = all(tr[k][s]["data"] == tr["BASE"][s]["data"] for k in tr for s in steps)
    res["b_rng_identical_step2"] = all(tr[k][STEP0 + 2]["rng"] == tr["BASE"][STEP0 + 2]["rng"] for k in tr)
    res["rng_first_divergence_vs_BASE"] = {k: next((s for s in steps if tr[k][s]["rng"] != tr["BASE"][s]["rng"]), None) for k in tr}
    lossd = lambda a, b: max(abs(tr[a][s]["loss"] - tr[b][s]["loss"]) for s in steps)
    res["loss_maxabs"] = {f"{a}_{b}": lossd(a, b) for a, b in (("BASE", "BASE2"), ("BASE", "AH"), ("SSa", "SSb"), ("BASE", "AS"), ("BASE", "SH"), ("BASE", "SSa"))}
    floor_l = res["loss_maxabs"]["BASE_BASE2"]
    res["c_AH_vs_BASE"] = res["loss_maxabs"]["BASE_AH"] <= 3 * floor_l + 1e-4
    g = {k: torch.load(os.path.join(Q.RUNS, f"gen_{names[k]}", "gen_stop.pt"), map_location="cpu") for k in runs}

    def pdiff(x, y):
        ks = [k for k in x if x[k].is_floating_point() and k in y]
        return max((x[k].float() - y[k].float()).abs().max().item() for k in ks) / max(x[k].float().abs().max().item() for k in ks)
    res["param_rel"] = dict(BASE_BASE2=pdiff(g["BASE"], g["BASE2"]), BASE_AH=pdiff(g["BASE"], g["AH"]), SSa_SSb=pdiff(g["SSa"], g["SSb"]))
    fp = res["param_rel"]["BASE_BASE2"]
    res["c_AH_vs_BASE"] = res["c_AH_vs_BASE"] and res["param_rel"]["BASE_AH"] <= 3 * fp + 1e-7
    res["d_SSb_identical_stream"] = all(tr["SSa"][s][k] == tr["SSb"][s][k] for s in steps for k in ("data", "rng", "lr"))
    res["n_fwd_final"] = {k: int(g[k]["post.vq.n_fwd"]) for k in ("AS", "SH", "SSa", "SSb", "AH")}
    res["d_SSb_vs_SSa"] = (res["d_SSb_identical_stream"] and res["param_rel"]["SSa_SSb"] <= 3 * fp + 1e-7
                           and res["loss_maxabs"]["SSa_SSb"] <= 3 * floor_l + 1e-4
                           and res["n_fwd_final"]["SSa"] == res["n_fwd_final"]["SSb"] == STOP - STEP0 + 1)
    # + 1: train_p2.val_stats runs its posterior forward in TRAINING mode (train_gen3.val_ce ends with gen.train()), at
    # every VAL_EVERY step and the stop step, in every lat40 arm incl. LAT40SG (pre-existing; kept for matching; the
    # forward also updates the EMA codebook with 256 validation features, PROTOCOL_PPL4.md §2.3 D9)
    res["n_fwd_argmin_cells_zero"] = res["n_fwd_final"]["AS"] == 0 and res["n_fwd_final"]["AH"] == 0
    lb = {k: open(logs[k]).read() for k in runs}
    res["threads"] = dict(BASE=[l for l in lb["BASE"].splitlines() if l.startswith("BASE torch threads")][:1],
                          AH=[l for l in lb["AH"].splitlines() if l.startswith("PPL-4 cell")][:1])
    # every T8 run starts by resuming the synthetic step-3,750 checkpoint; SSb then resumes once more at the pause step
    res["ssb_resumed_lines"] = [l for l in lb["SSb"].splitlines() if l.startswith("resumed at")]
    res["ssb_resume_sequence_ok"] = res["ssb_resumed_lines"] == [f"resumed at {STEP0}", f"resumed at {PAUSE_AT}"]
    jobs = C.ledger._load()["jobs"][n_led0:]
    mine = [j for j in jobs if j["t0"] >= t_start - 5 and any(j["label"].endswith(" " + n) for n in names.values())]
    per = {k: sum(j["label"].endswith(" " + names[k]) for j in mine) for k in runs}
    res["e_ledger_entries"] = per
    res["e_ok"] = all(v == (2 if k == "SSb" else 1) for k, v in per.items()) and all(j["done"] for j in mine)
    res["test_union_h"] = round(C.ledger._union_h(mine), 4)
    # train-time posterior statistics logged at step 3,800 (sample / soft cells)
    res["logged_stats_3800"] = {}
    for k in ("AS", "SH", "SSa"):
        rows = [json.loads(l) for l in open(os.path.join(Q.RUNS, f"gen_{names[k]}", "log.jsonl"))]
        r = [x for x in rows if x.get("step") == STOP]
        res["logged_stats_3800"][k] = {kk: r[0].get(kk) for kk in ("q_entropy", "q_maxp", "sel_eq_argmin", "loss_s")} if r else None
    ok = res["a_data_identical_all"] and res["b_rng_identical_step2"] and res["c_AH_vs_BASE"] and res["d_SSb_vs_SSa"] \
        and res["n_fwd_argmin_cells_zero"] and res["ssb_resume_sequence_ok"] and res["e_ok"]
    res["pass"] = ok
    return res


# ------------------------------------------------------------------------------------------------ T9
def t9():
    """pausectl4 on a simulated clock: CPU attribution recorded; resume needs low GPU AND low machine CPU."""
    import tempfile
    import pausectl4 as P4C
    PC = P4C.PC
    tmp = tempfile.mkdtemp(prefix="ctl4_")
    prof = os.path.join(tmp, "profile.json")
    json.dump(dict(base_1=0.5, base_n=1.1, n_prof=4, data_frac={"1": 0.10, "3": 0.12, "4": 0.13}, max_gpu=4), open(prof, "w"))
    clock = [1_000_000.0]
    cpu_v = [0.3]; gpu_v = [5.0]
    real = dict(time=P4C.time.time, prof=P4C.PROFILE, gpu=PC.gpu_util, ptime=PC.time.time)
    P4C.time.time = PC.time.time = lambda: clock[0]
    P4C.PROFILE = prof
    PC.gpu_util = lambda: gpu_v[0]
    logs = []
    try:
        ctl = P4C.Controller(os.path.join(tmp, "state.json"), logs.append)
        ctl.meter.util = lambda: cpu_v[0]
        tp = os.path.join(tmp, "gen_x", "tput.jsonl"); os.makedirs(os.path.dirname(tp))
        dp = os.path.join(tmp, "gen_x", "dtime.jsonl")
        ctl.changed()
        step, dsec = 0, 0.0

        def advance(sec, s_per_step, dfrac, cpu):
            nonlocal step, dsec
            cpu_v[0] = cpu
            for _ in range(int(sec // 10)):
                clock[0] += 10; step += 10 / s_per_step; dsec += 10 * dfrac
                open(tp, "a").write(json.dumps(dict(t=clock[0], step=int(step), pid=1)) + "\n")
                open(dp, "a").write(json.dumps(dict(t=clock[0], calls=int(step), data_sec=dsec, pid=1)) + "\n")
                if ctl.check_degraded([tp], 3):
                    return True                                       # the scheduler pauses at the first True
            return False
        r_norm = advance(1800, 0.8, 0.12, 0.4)                       # base(3) = 0.8: normal
        r_cpu = advance(2400, 4.0, 0.60, 0.95)                       # 5 x slower, CPU busy, data-time 5 x profile
        att = [w.get("attributed") for w in ctl.st["degraded_windows"]]
        ctl.pause("test")
        clock[0] += 1300
        for _ in range(70):                                          # cooldown over; GPU idle; CPU still busy
            clock[0] += 10; cpu_v[0] = 0.9; ctl.sample_util(False)
        res_busy = ctl.may_resume()
        for _ in range(70):
            clock[0] += 10; cpu_v[0] = 0.2; ctl.sample_util(False)
        res_ok = ctl.may_resume()
    finally:
        P4C.time.time = real["time"]; PC.time.time = real["ptime"]; P4C.PROFILE = real["prof"]; PC.gpu_util = real["gpu"]
        shutil.rmtree(tmp, ignore_errors=True)
    out = dict(normal_no_pause=r_norm is False, degraded_pause=r_cpu is True, attributed=att, resume_blocked_cpu_busy=res_busy is False,
               resume_when_cpu_and_gpu_low=res_ok is True, base_3=round(0.5 + 2 * 0.2, 3))
    assert out["normal_no_pause"] and out["degraded_pause"] and out["resume_blocked_cpu_busy"] and out["resume_when_cpu_and_gpu_low"], out
    assert att and att[-1] == "cpu", out                         # the window that triggered the pause
    return out


def main():
    t0 = time.time()
    job = C.ledger.Job("PPL4 pre-training tests", mem_gib=C.MEM_TRAIN)
    R["T0_closed_ledgers_before"] = closed_ledgers()
    R["T0_ledger"] = dict(path=C.ledger.PATH, cap=C.ledger.CAP_H, env=os.environ["RNCM_LEDGER"])
    R["T7_unchanged"] = t7(); print("PASS T7", flush=True); save()
    R["T1_AH_equals_LAT40SG"] = t1(); print("PASS T1", flush=True); save(); job.tick()
    R["T2_T3_cells"] = t2_t3(); print("PASS T2 T3", json.dumps({c: {k: v for k, v in r.items() if k.startswith(('sel', 'freq', 'mean'))} for c, r in R["T2_T3_cells"].items()}), flush=True); save(); job.tick()
    R["T4_updates"] = t4(); save(); job.tick()
    R["T5_T6_eval_state"] = t5_t6(); print("PASS T5 T6", flush=True); save(); job.tick()
    R["T9_pausectl4"] = t9(); print("PASS T9", R["T9_pausectl4"], flush=True); save()
    job.close()
    if "--skip_t8" not in sys.argv:
        R["T8_production"] = t8(); save()
        print("T8", json.dumps({k: v for k, v in R["T8_production"].items() if k != "logged_stats_3800"}, default=str), flush=True)
        assert R["T8_production"]["pass"], "T8 failed"
    R["T0_closed_ledgers_after"] = closed_ledgers()
    assert R["T0_closed_ledgers_after"] == R["T0_closed_ledgers_before"], "T0: a closed ledger changed"
    R["torch"] = torch.__version__; R["threads"] = Q.THREADS; R["sec"] = round(time.time() - t0, 1)
    save()
    if "--skip_t8" not in sys.argv:
        open(os.path.join(Q.RES, "TESTS_PASSED"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
        print("ALL PPL-4 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
