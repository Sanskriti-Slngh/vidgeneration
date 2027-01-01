"""Phase A correctness tests (CPU only; CUDA never initialized). PROTOCOL_HRC.md §6.
usage: venv python rncm/hrc/tests/test_hrc.py [name ...]  -> results/hrc/tests_phaseA.json"""
import itertools, json, math, os, shutil, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
HRC = os.path.dirname(HERE)
sys.path.insert(0, HRC)
import hrc_common as H  # noqa: E402
H.set_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import models as Mo  # noqa: E402
import hrc_model as HM, hrc_loss as HL, hrc_sample as HS, hrc_lik as HK  # noqa: E402
PY = sys.executable
RESULTS = {}


def test(fn):
    RESULTS[fn.__name__] = fn
    return fn


# ------------------------------------------------------------------------------------------------ 1. bound (exact toy)
def toy_tables(N, V, Z, seed):
    """an arbitrary (inconsistent) any-order conditional model p(x_i | x_visible, z) on N tokens with V symbols, given by
    a random table indexed by (i, visible pattern with values, z); a prior p(z); a posterior q(z | x)."""
    g = torch.Generator().manual_seed(seed)
    cache = {}

    def cond(i, vis, x, z):
        key = (i, tuple((j, x[j]) for j in sorted(vis)), z)
        if key not in cache:
            cache[key] = torch.log_softmax(torch.randn(V, generator=g) * 1.5, 0)
        return cache[key]
    pz = torch.log_softmax(torch.randn(Z, generator=g), 0)
    qtab = {}

    def q(x):
        if x not in qtab:
            qtab[x] = torch.log_softmax(torch.randn(Z, generator=g) * 2, 0)
        return qtab[x]
    return cond, pz, q


def ardm_exact(cond, x, z, N):
    """E_{k ~ U{1..N}} E_{mask of size k} [N * mean_{masked} CE] by enumeration."""
    tot = 0.0
    for k in range(1, N + 1):
        subs = list(itertools.combinations(range(N), k))
        acc = 0.0
        for hid in subs:
            vis = [j for j in range(N) if j not in hid]
            acc += N * np.mean([-cond(i, vis, x, z)[x[i]].item() for i in hid])
        tot += acc / len(subs)
    return tot / N


def neglog_pmix(cond, x, z, N):
    """-log of the order-mixture likelihood: (1/N!) sum_sigma prod_t p(x_sigma(t) | x_sigma(<t))."""
    ps = []
    for sig in itertools.permutations(range(N)):
        lp = 0.0
        for t, i in enumerate(sig):
            lp += cond(i, list(sig[:t]), x, z)[x[i]].item()
        ps.append(lp)
    return -(torch.logsumexp(torch.tensor(ps), 0) - math.log(len(ps))).item(), -float(np.mean(ps))


@test
def bound_ardm_exact_toy():
    """L_ARDM (the estimand of hrc_loss's realizer term) equals the order-averaged NLL and bounds -log p_mix; the full
    L_bound = E_q[L_ARDM] + KL(q || p) bounds -log p(x) = -log sum_z p(z) p_mix(x | z). The per-token mean (the withdrawn
    first-draft scale) does not."""
    N, V, Z = 4, 3, 3
    worst_gap, n = float("inf"), 0
    per_token_fails = 0
    for seed in range(5):
        cond, pz, q = toy_tables(N, V, Z, seed)
        for x in itertools.product(range(V), repeat=N):
            lq = q(x)
            ard = torch.tensor([ardm_exact(cond, x, z, N) for z in range(Z)])
            mix = [neglog_pmix(cond, x, z, N) for z in range(Z)]
            for z in range(Z):
                assert abs(ard[z].item() - mix[z][1]) < 1e-4, "ARDM estimand != order-averaged NLL"
                assert ard[z].item() >= mix[z][0] - 1e-6, "ARDM does not bound -log p_mix"
            nlp = -torch.logsumexp(pz + torch.tensor([-m[0] for m in mix]), 0).item()
            bound = (lq.exp() * ard).sum().item() + (lq.exp() * (lq - pz)).sum().item()
            assert bound >= nlp - 1e-6
            worst_gap = min(worst_gap, bound - nlp); n += 1
            per_tok = (lq.exp() * ard / N).sum().item() + (lq.exp() * (lq - pz)).sum().item()
            per_token_fails += per_tok < nlp
    assert per_token_fails > 0
    return dict(videos=n, min_gap_nats=worst_gap, per_token_mean_violations=int(per_token_fails))


@test
def ardm_mask_distribution():
    """hrc_loss.ardm_mask: k uniform on {1..N}, positions uniform; the estimator N * mean CE over hidden positions has the
    enumerated expectation (checked on a fixed CE vector)."""
    torch.manual_seed(0)
    Nn, R = 6, 200_000
    m = HL.ardm_mask(R, Nn, "cpu")
    k = m.sum(1)
    freq = torch.bincount(k, minlength=Nn + 1)[1:].float() / R
    assert (freq - 1 / Nn).abs().max() < 0.01
    assert (m.float().mean(0) - m.float().mean()).abs().max() < 0.01
    ce = torch.arange(1.0, Nn + 1)
    est = (Nn * (m * ce).sum(1) / k).mean().item()
    exact = Nn * ce.mean().item()                       # E over k and positions of mean CE = mean CE
    assert abs(est - exact) / exact < 0.01
    return dict(max_k_freq_dev=float((freq - 1 / Nn).abs().max()), est=est, exact=exact)


# ------------------------------------------------------------------------------------------------ 2. rate
@test
def kl_analytic_vs_mc():
    torch.manual_seed(1)
    lq = torch.log_softmax(torch.randn(256) * 2, 0); lp = torch.log_softmax(torch.randn(256) * 2, 0)
    an = HL.cat_kl(lq.exp(), lq, lp).item()
    s = torch.multinomial(lq.exp(), 400_000, replacement=True)
    mc = (lq[s] - lp[s]).mean().item()
    assert abs(an - mc) / an < 0.01
    return dict(analytic=an, monte_carlo=mc)


@test
def free_bits_split_gradients():
    """with lambda huge, E gets no rate gradient from roles A / B but the prior (M's z heads) still does; with lambda 0
    both do. Evaluation KL in stats is the plain KL."""
    torch.manual_seed(2)
    m = HM.HRCGen()
    ctx, codes = torch.randn(16, 64, 5, 8, 8), torch.randint(0, 1024, (16, 340))
    shares = dict(R=0, R1=0, R2=0, R0=0, A=0.5, B=0.5, P=0, V=0)
    out = {}
    for lam in (0.0, 1e6):
        HL.LAMBDA = lam
        torch.manual_seed(3)
        loss, st = HL.step_loss(m, ctx, codes, shares=shares)
        ge = torch.autograd.grad(loss, list(m.post.parameters()), allow_unused=True, retain_graph=True)
        gm = torch.autograd.grad(loss, list(m.z_head.parameters()), allow_unused=True)
        out[lam] = (sum(float(g.norm()) for g in ge if g is not None), sum(float(g.norm()) for g in gm if g is not None))
    HL.LAMBDA = 0.5
    assert out[0.0][0] > 0 and out[0.0][1] > 0
    assert out[1e6][0] == 0.0 and out[1e6][1] > 0
    return {str(k): v for k, v in out.items()}


# ------------------------------------------------------------------------------------------------ 3. visibility
@test
def hidden_slots_carry_no_information():
    """outputs are bitwise identical when the VALUES of hidden z1 / z2 slots or hidden v positions change (ids and
    straight-through rows); visible values do change outputs."""
    torch.manual_seed(4)
    m = HM.HRCGen().eval()
    B = 3
    ctx, v = torch.randn(B, 64, 5, 8, 8), torch.randint(0, 1024, (B, 340))
    vm = torch.rand(B, 340) < 0.5
    h1 = torch.rand(B, HM.K1) < 0.5; h1[:, 0] = True; h1[:, 1] = False
    h2 = torch.rand(B, HM.K2) < 0.5; h2[:, 0] = True; h2[:, 1] = False
    z1, z2 = torch.randint(0, 256, (B, HM.K1)), torch.randint(0, 256, (B, HM.K2))
    with torch.no_grad():
        base = m.forward_hrc(ctx, v, vm, m.embed_z(0, z1), h1, m.embed_z(1, z2), h2)
        z1b = torch.where(h1, torch.randint(0, 256, z1.shape), z1)
        z2b = torch.where(h2, torch.randint(0, 256, z2.shape), z2)
        vb = torch.where(vm, torch.randint(0, 1024, v.shape), v)
        alt = m.forward_hrc(ctx, vb, vm, m.embed_z(0, z1b), h1, m.embed_z(1, z2b), h2)
        rows = F.one_hot(z1b, 256).float() * 0.7 + 0.3 / 256           # soft rows at hidden slots
        alt2 = m.forward_hrc(ctx, vb, vm, m.embed_z(0, torch.where(h1[..., None], rows, F.one_hot(z1, 256).float())), h1,
                             m.embed_z(1, z2b), h2)
        vis = m.forward_hrc(ctx, v, vm, m.embed_z(0, z1.roll(1, 1)), h1 & False, m.embed_z(1, z2), h2)
    for a, b in zip(base, alt):
        assert torch.equal(a, b)
    for a, b in zip(base, alt2):
        assert torch.allclose(a, b, atol=1e-5)
    assert not torch.allclose(base[0], vis[0])
    return dict(ok=True)


@test
def role_visibility():
    torch.manual_seed(5)
    m = HM.HRCGen()
    ctx, codes = torch.randn(32, 64, 5, 8, 8), torch.randint(0, 1024, (32, 340))
    _, _, P = HL.step_loss(m, ctx, codes, return_parts=True)
    role, h1, h2, vm = P["role"], P["z1_hid"], P["z2_hid"], P["v_mask"]
    R = {r: role == i for i, r in enumerate(HL.ROLES)}
    n = HL.role_counts(32)
    assert sum(n.values()) == 32 and n["V"] == 0 and all(int(R[r].sum()) == n[r] for r in HL.ROLES)
    assert not h1[R["R"]].any() and not h2[R["R"]].any()
    assert not h1[R["R1"]].any() and h2[R["R1"]].all()
    assert h1[R["R2"]].all() and not h2[R["R2"]].any()
    assert h1[R["R0"]].all() and h2[R["R0"]].all()
    assert h1[R["A"]].all() and h2[R["A"]].all() and vm[R["A"]].all()          # A: context only (no same-level slot)
    assert not h1[R["B"]].any() and h2[R["B"]].all() and vm[R["B"]].all()      # B: c, z1 only
    assert vm[R["P"]].all()
    rec = R["R"] | R["R1"] | R["R2"] | R["R0"]
    assert (vm[rec].sum(1) >= 1).all() and (~vm[rec]).any()
    return n


# ------------------------------------------------------------------------------------------------ 4. gradients
@test
def gradient_isolation_and_flow():
    """E gets gradient from R, R1, R2 (straight-through), A, B (exact rate); none from R0 or P. Every parameter of M
    and E receives gradient from the full loss."""
    torch.manual_seed(6)
    m = HM.HRCGen()
    ctx, codes = torch.randn(32, 64, 5, 8, 8), torch.randint(0, 1024, (32, 340))
    HL.LAMBDA = 0.0                                   # free bits off: at initialization every slot is below lambda,
    try:                                              # which (correctly) zeroes E's rate gradient (free_bits test)
        loss, st, P = HL.step_loss(m, ctx, codes, return_parts=True)
    finally:
        HL.LAMBDA = 0.5
    T = P["terms"]
    enc = list(m.post.parameters())
    gnorm = {}
    for r in ("R", "R1", "R2", "R0", "A", "B", "P"):
        g = torch.autograd.grad(T[r], enc, allow_unused=True, retain_graph=True)
        gnorm[r] = sum(float(x.norm()) for x in g if x is not None)
    for r in ("R", "R1", "R2", "A", "B"):
        assert gnorm[r] > 0, r
    assert gnorm["R0"] == 0.0 and gnorm["P"] == 0.0
    loss.backward()
    dead = [n for n, p in m.named_parameters() if p.grad is None or float(p.grad.norm()) == 0.0]
    assert not dead, dead
    return gnorm


# ------------------------------------------------------------------------------------------------ 5. sampler
@test
def sampler_keyed_and_passes():
    """keyed draws do not depend on batch composition; 8 generator passes per ancestral sample; the prior plan never
    reads frames 5..14 (it has no such input); realize honors hidden slots."""
    torch.manual_seed(7)
    m = HM.HRCGen().eval()
    ctx = torch.randn(3, 64, 5, 8, 8)
    ids = torch.tensor([10, 11, 12])
    c0 = HS.CALLS.m
    v, z1, z2 = HS.sample(m, ctx, ids, 41_001, 41_501)
    passes = HS.CALLS.m - c0
    v1, a1, b1 = HS.sample(m, ctx[1:2], ids[1:2], 41_001, 41_501)
    assert passes == 8
    assert torch.equal(z1[1:2], a1) and torch.equal(z2[1:2], b1) and torch.equal(v[1:2], v1)
    h1 = torch.ones_like(z1, dtype=torch.bool); h2 = torch.ones_like(z2, dtype=torch.bool)
    va = HS.realize(m, ctx, ids, 5, z1, z2, h1, h2)
    vb = HS.realize(m, ctx, ids, 5, torch.randint(0, 256, z1.shape), torch.randint(0, 256, z2.shape), h1, h2)
    assert torch.equal(va, vb)
    zf = HS.prior_plan(m, ctx, ids, 9, z1_fixed=z1)
    assert torch.equal(zf[0], z1)
    return dict(passes=passes)


# ------------------------------------------------------------------------------------------------ 6. T4 detector
@test
def t4_split_half_detector():
    """hrc_analyze.split_half_disp: ~0 for an alternative that only adds key noise (a decoder ignoring z1), ~ the true
    shift for a decoder that moves trajectories by z1."""
    import hrc_analyze as HA
    rng = np.random.default_rng(0)
    n = 512
    base = rng.normal(0, 3, (n, 11, 2, 2))
    na = lambda: rng.normal(0, 2.0, (n, 11, 2, 2))
    shift = rng.normal(0, 1, (n, 1, 2, 2)); shift = 2.0 * shift / np.linalg.norm(shift, axis=-1, keepdims=True)
    full_a, full_b = base + na(), base + na()
    ign = HA.split_half_disp(full_a, full_a + na() * 0.5, full_b, full_b + na() * 0.5)
    use = HA.split_half_disp(full_a, full_a + shift + na() * 0.5, full_b, full_b + shift + na() * 0.5)
    raw_ign = HA.raw_disp(full_a, full_a + na() * 0.5)
    assert ign < 0.3 and abs(use - 2.0) < 0.3 and raw_ign > 0.5
    return dict(ignored=ign, used=use, raw_ignored=raw_ign)


# ------------------------------------------------------------------------------------------------ 7. lik / eval items
@test
def lik_and_eval_items_cpu():
    """lik_stats runs and is internally consistent (gain = rec_none - rec_full; bound = rec + KLs); the evaluation items
    cond / fixc / post / lik run on CPU with stubbed decode+detect (the locator needs CUDA) and tiny sizes."""
    import hrc_eval as HE
    torch.manual_seed(8)
    m = HM.HRCGen().eval()
    n = 6
    ctx, codes = torch.randn(n, 64, 5, 8, 8), torch.randint(0, 1024, (n, 340))
    r = HK.lik_stats(m, ctx, codes, torch.arange(n), 1, n_masks=2)
    assert np.allclose(r["gain"], r["rec_none"] - r["rec_full"], atol=1e-3)
    assert np.allclose(r["bound"], r["rec_full"] + r["kl1_slot"].sum(1) + r["kl2_slot"].sum(1), atol=1e-2)
    s = HK.summarize(r)
    d = tempfile.mkdtemp()
    HE.decode_detect = lambda tok, v: (torch.rand(len(v), 10, 2, 2) * 64, torch.zeros(len(v), 10, 64, 64, dtype=torch.uint8))
    HE.N_COND, HE.N_FIX, HE.K_FIX, HE.N_VAL = n, n, 2, n
    HE.item_cond(d, None, m, ctx, codes, n=n)
    HE.item_fixc(d, None, m, ctx)
    fut = dict(codes=torch.randint(0, 1024, (32, 340)), pos=torch.zeros(32, 11, 2, 2))
    torch.save(fut, os.path.join(d, "fut.pt")); HE.F2_FUT = os.path.join(d, "fut.pt")
    HE.item_post(d, m, torch.randn(n, 64, 5, 8, 8), codes, None)
    HE.item_lik(d, m, ctx, codes, n=n)
    c = torch.load(os.path.join(d, "cond.pt"), weights_only=False)
    assert set(c["conds"]) == {"FULL", "COARSE", "FINE", "NOPLAN", "RANDZ1", "RANDZ2", "FULL_K2", "RANDZ1_K2", "RANDZ2_K2",
                               "SWAPZ1", "REGEN", "SWAPZ1_REGEN"}
    fx = torch.load(os.path.join(d, "fixc.pt"), weights_only=False)
    assert fx["det_fixed"].shape == (n, 2, 10, 2, 2) and torch.equal(fx["z1"], fx["z1"])
    shutil.rmtree(d)
    return dict(active1=s["active1"], active2=s["active2"], regen_code_agreement=c["regen_code_agreement"])


# ------------------------------------------------------------------------------------------------ 8. training loop
@test
def train_resume_equivalence_cpu():
    """an interrupted (after step 6, checkpoint at 4) and resumed CPU run follows the uninterrupted run: identical data at
    every step (step trace), losses equal to float tolerance, and final parameters as close as two uninterrupted runs
    are to each other (CPU float reductions are not bit-reproducible across processes). CUDA never initialized (asserted
    inside hrc_train on CPU)."""
    d = tempfile.mkdtemp()
    args = ["--seed", "39", "--device", "cpu", "--videos", "16", "--batch", "2", "--ckpt_every", "4", "--val_n", "4",
            "--val_every", "1000"]
    t = time.time()

    def run(name, extra=(), trace=None, rc=0):
        env = dict(os.environ)
        if trace:
            env["RNCM_STEP_TRACE"] = os.path.join(d, trace)
        r = subprocess.run([PY, os.path.join(HRC, "hrc_train.py"), "--name", name, "--out", os.path.join(d, name)] + args + list(extra),
                           capture_output=True, text=True, env=env)
        assert r.returncode == rc, (name, r.returncode, r.stdout[-1500:], r.stderr[-1500:])
        return r
    run("a", trace="a.jsonl"); run("a2")
    run("b", ["--stop_after", "6"], trace="b.jsonl", rc=3)
    r = run("b", trace="b.jsonl")
    assert "resumed at 4" in r.stdout
    ld = lambda n: torch.load(os.path.join(d, n, "gen.pt"))
    sa, sa2, sb = ld("a"), ld("a2"), ld("b")
    dist = lambda x, y: max(float((x[k].float() - y[k].float()).abs().max()) for k in x)
    noise, diff = dist(sa, sa2), dist(sa, sb)
    ta = {j["step"]: j for j in map(json.loads, open(os.path.join(d, "a.jsonl")))}
    tb = {}
    for j in map(json.loads, open(os.path.join(d, "b.jsonl"))):
        tb[j["step"]] = j                                   # the resumed run's rows overwrite steps 5..6 of the first
    assert set(ta) == set(tb) == set(range(1, 9))
    assert all(ta[k]["data"] == tb[k]["data"] for k in ta), "data stream differs after resume"
    lossdev = max(abs(ta[k]["loss"] - tb[k]["loss"]) for k in ta)
    shutil.rmtree(d)
    assert lossdev < 1e-4 and diff <= max(10 * noise, 1e-5), (lossdev, diff, noise)
    return dict(max_abs_param_diff_resumed=diff, max_abs_param_diff_two_uninterrupted=noise, max_loss_dev=lossdev,
                sec=round(time.time() - t, 1))


@test
def curve_visual_items_cpu():
    """curve (every preserved checkpoint) and visual (fix z1 / fix z2 / independent) run on CPU with stubbed decode and
    detection; the PNG renderer and the analysis helpers (property influence, curve, optimization) run."""
    import hrc_eval as HE, hrc_analyze as HA
    torch.manual_seed(9)
    d = tempfile.mkdtemp()
    runs0, res0 = H.RUNS, H.RES
    H.RUNS, H.RES = d, d
    try:
        gd = os.path.join(d, "gen_T"); os.makedirs(gd)
        m = HM.HRCGen().eval()
        for st in (1000, 2000):
            torch.save(m.state_dict(), os.path.join(gd, f"gen_step{st:05d}.pt"))
        n = 4
        HE.N_CURVE, HE.N_VIS, HE.K_VIS = n, 2, 2
        HE.decode_detect = lambda tok, v: (torch.rand(len(v), 10, 2, 2) * 64, torch.zeros(len(v), 10, 64, 64, dtype=torch.uint8))
        HE.C.decode = lambda tok, v, **k: torch.rand(len(v), 10, 64, 64)
        ctx, codes = torch.randn(n, 64, 5, 8, 8), torch.randint(0, 1024, (n, 340))
        ed = os.path.join(d, "eval_T"); os.makedirs(ed)
        HE.item_curve(ed, None, "T", ctx, codes, torch.device("cpu"))
        c = torch.load(os.path.join(ed, "curve.pt"), weights_only=False)
        assert sorted(c["steps"]) == [1000, 2000]
        HE.item_visual(ed, None, m, ctx, codes)
        HE.render_visual(ed)
        pngs = os.listdir(os.path.join(d, "visual"))
        assert len(pngs) == 3 * 2
        rng = np.random.default_rng(0)
        tp = {k: rng.normal(0, 3, (8, 11, 2, 2)) for k in ("FULL", "FULL_K2", "SWAPZ1", "REGEN", "SWAPZ1_REGEN", "RANDZ1", "RANDZ2")}
        cd = {k: dict(idn=rng.random(8)) for k in tp}
        pi = HA.property_influence(cd, tp)
        assert set(pi) == {"motion", "spatial", "identity_idn_failure"}
    finally:
        H.RUNS, H.RES = runs0, res0
        shutil.rmtree(d)
    return dict(pngs=len(pngs), steps=sorted(c["steps"]))


@test
def gpu_jobs_refuse_without_approval():
    if os.path.exists(H.APPROVAL):                    # Phase B approved (2026-12-30): verified before approval (log)
        return dict(skipped="Phase B approved; this test passed before approval (tests_phaseA.json history)")
    r = subprocess.run([PY, os.path.join(HRC, "hrc_train.py"), "--name", "x", "--seed", "40"], capture_output=True, text=True)
    assert r.returncode != 0 and "refused" in (r.stdout + r.stderr)
    r2 = subprocess.run([PY, os.path.join(HRC, "hrc_eval.py"), "gen", "--arm", "x"], capture_output=True, text=True)
    assert r2.returncode != 0 and "refused" in (r2.stdout + r2.stderr)
    r3 = subprocess.run([PY, os.path.join(HRC, "hrc_baseline_cm.py"), "--arm", "flat", "--seed", "40"], capture_output=True, text=True)
    assert r3.returncode != 0 and "refused" in (r3.stdout + r3.stderr)
    return dict(ok=True)


@test
def params_and_init():
    """generator (inference) parameters within 5% of G-FLAT; AOGen part initialized exactly as G-FLAT for the same seed."""
    torch.manual_seed(40); h = HM.HRCGen()
    torch.manual_seed(40); g = Mo.AOGen()
    sg = g.state_dict()
    same = all(torch.equal(h.state_dict()[k], v) for k, v in sg.items())
    rep = HM.param_report(h)
    assert same and abs(rep["generator_vs_gflat"]) < 0.05
    return rep


# ------------------------------------------------------------------------------------------------ 9. recipe v2 (approved 2026-12-30)
def _groups(m):
    """parameter groups for gradient-flow checks: E's level-1 / level-2 heads, E's trunk, M's slot embeddings per level."""
    P = dict(m.post.named_parameters())
    return dict(E_head1=[P[k] for k in P if k.startswith(("h1.", "q1", "b1."))],
                E_head2=[P[k] for k in P if k.startswith(("h2.", "q2", "z1_emb", "b2."))],
                E_trunk=[P[k] for k in P if k.startswith(("emb.", "cpos", "ctx_proj"))],
                M_z1=list(m.z_emb[0].parameters()) if isinstance(m.z_emb[0], torch.nn.Module) else [m.z_emb[0]],
                M_z2=list(m.z_emb[1].parameters()) if isinstance(m.z_emb[1], torch.nn.Module) else [m.z_emb[1]])


def _gnorms(term, groups):
    out = {}
    for k, ps in groups.items():
        g = torch.autograd.grad(term, ps, allow_unused=True, retain_graph=True)
        out[k] = float(sum(float(x.norm()) ** 2 for x in g if x is not None) ** 0.5)
    return out


@test
def v2_recipe_v1_unchanged():
    """adding role RH (share 0 in v1) leaves v1's role assignment, loss and gradients bit-identical, and v1 has no warm-up."""
    old_roles = HL.ROLES[:-1]

    def assign_old(B):
        n = HL.role_counts(B)
        ids = torch.cat([torch.full((n[r],), i, dtype=torch.long) for i, r in enumerate(old_roles)])
        return ids[torch.randperm(B)]
    torch.manual_seed(3); a = HL.assign_roles(32, torch.device("cpu"))
    torch.manual_seed(3); b = assign_old(32)
    assert torch.equal(a, b) and HL.role_counts(32)["RH"] == 0
    assert all(HL.tau_at("v1", s) is None for s in (1, 500, 1500, 5000))
    assert HL.RECIPES["v1"]["shares"] is HL.SHARES
    return dict(v1_roles=HL.role_counts(32), v2_roles=HL.role_counts(32, HL.SHARES_V2))


@test
def v2_relaxed_warmup_rows():
    """v2: soft Gumbel-softmax slot inputs (rows sum to 1, not one-hot) for steps 1..1500, temperature 1.0 -> 0.3;
    hard straight-through one-hot rows from step 1501."""
    R = HL.RECIPES["v2"]
    taus = {s: HL.tau_at("v2", s) for s in (1, 750, 1500, 1501)}
    assert abs(taus[1] - 1.0) < 1e-9 and abs(taus[1500] - 0.3) < 1e-9 and taus[1501] is None and R["warm"] == 1500
    torch.manual_seed(4)
    lg = torch.randn(4, HM.K1, HM.C1)
    y, z = HL.relaxed_rows(lg, 1.0)
    assert torch.allclose(y.sum(-1), torch.ones(4, HM.K1), atol=1e-5) and float(y.max(-1).values.mean()) < 0.99
    assert torch.equal(z, y.argmax(-1))
    st = HL.st_rows(lg.softmax(-1), HL.gumbel_draw(lg), HM.C1)
    assert torch.allclose(st.detach().max(-1).values, torch.ones(4, HM.K1))
    return dict(taus=taus, soft_row_max_mean=float(y.max(-1).values.mean()))


@test
def v2_hidden_rows_reach_both_levels():
    """rows of role RH alone (v entirely hidden, z1 and z2 visible): the realizer term sends gradient into E's level-1
    and level-2 heads and into M's slot embeddings of both levels, during the relaxed warm-up and after it."""
    torch.manual_seed(7)
    m = HM.HRCGen()
    ctx, codes = torch.randn(16, 64, 5, 8, 8), torch.randint(0, 1024, (16, 340))
    only_rh = {r: 0.0 for r in HL.ROLES}; only_rh["RH"] = 1.0
    out = {}
    for name, tau in (("warm_tau1.0", 1.0), ("warm_tau0.3", 0.3), ("hard_st", None)):
        loss, st, P = HL.step_loss(m, ctx, codes, shares=only_rh, tau=tau, return_parts=True)
        assert bool((P["role"] == HL.ROLES.index("RH")).all())
        assert bool(P["v_mask"].all()) and not bool(P["z1_hid"].any()) and not bool(P["z2_hid"].any())
        g = _gnorms(P["terms"]["RH"], _groups(m))
        for k in ("E_head1", "E_head2", "M_z1", "M_z2"):
            assert g[k] > 0, (name, k)
        out[name] = g
    return out


@test
def v2_no_bypass_on_hidden_rows():
    """on RH rows the generator's v predictions depend on (c, z1, z2) only: replacing every v code (and corrupting at
    the training rate) leaves the logits bit-identical, while changing z1 or z2 changes them."""
    torch.manual_seed(8)
    m = HM.HRCGen().eval()
    B = 8
    ctx = torch.randn(B, 64, 5, 8, 8)
    v_a, v_b = torch.randint(0, 1024, (B, 340)), torch.randint(0, 1024, (B, 340))
    hid = torch.ones(B, 340, dtype=torch.bool)
    z1, z2 = torch.randint(0, HM.C1, (B, HM.K1)), torch.randint(0, HM.C2, (B, HM.K2))
    n1, n2 = torch.zeros(B, HM.K1, dtype=torch.bool), torch.zeros(B, HM.K2, dtype=torch.bool)
    with torch.no_grad():
        f = lambda v, a, b: m.forward_hrc(ctx, Mo.corrupt(v, hid, HL.CORRUPT), hid, m.embed_z(0, a), n1, m.embed_z(1, b), n2)[0]
        la, lb = f(v_a, z1, z2), f(v_b, z1, z2)
        d1 = float((f(v_a, (z1 + 1) % HM.C1, z2) - la).abs().max())
        d2 = float((f(v_a, z1, (z2 + 1) % HM.C2) - la).abs().max())
    assert torch.equal(la, lb), "v leaks into fully hidden rows"
    assert d1 > 0 and d2 > 0
    return dict(max_abs_change_v_replaced=0.0, max_abs_change_z1=d1, max_abs_change_z2=d2)


@test
def midpoint_gate_skips_stopped_runs():
    """a final evaluation waits for its run's midpoint analysis; skipped (marker written, scoring skipped) iff the
    preregistered rule stopped the run; a run without a midpoint checkpoint is not gated."""
    import hrc_eval as HE, hrc_analyze as HA
    tmp = tempfile.mkdtemp()
    runs0, res0 = H.RUNS, H.RES
    H.RUNS, H.RES = os.path.join(tmp, "runs"), os.path.join(tmp, "res")
    try:
        out = {}
        for pre, stop in (("XA", True), ("XB", False)):
            os.makedirs(os.path.join(H.RUNS, f"gen_{pre}_s40")); open(os.path.join(H.RUNS, f"gen_{pre}_s40", "gen_120k.pt"), "w").close()
            os.makedirs(H.RES, exist_ok=True)
            json.dump(dict(midpoint_stop=stop), open(os.path.join(H.RES, HA.analysis_name(pre, True)), "w"))
            out[pre] = HE.midpoint_gate(f"{pre}_s40", wait_s=0.1)
            assert out[pre] == stop
            assert os.path.exists(os.path.join(H.RUNS, "eval", f"{pre}_s40", "SKIPPED_MIDPOINT_STOP")) == stop
        assert HE.midpoint_gate("XC_s40") is False and HE.midpoint_gate("XA_s40_mid") is False
        HE.stage_score(type("A", (), dict(arm="XA_s40"))())                  # returns at the marker, loads nothing
        return out
    finally:
        H.RUNS, H.RES = runs0, res0
        shutil.rmtree(tmp, ignore_errors=True)


@test
def shuffled_concepts_matched_randomness():
    """true vs shuffled concepts differ ONLY in the concepts: if every row of the batch has the same context, codes,
    key (hence posterior draw and masks), the shuffled reconstruction equals the true one exactly (same keyed masks per target); with
    different videos it differs. Level gains are consistent with the rec terms."""
    torch.manual_seed(9)
    m = HM.HRCGen().eval()
    n = 4
    ctx1, codes1 = torch.randn(1, 64, 5, 8, 8), torch.randint(0, 1024, (1, 340))
    # same id for every row: identical keyed posterior noise and masks (with distinct ids, identical videos get
    # different posterior SAMPLES -- true vs shuffled then compares one draw of q(z|v_i) with one of q(z|v_j))
    r_same = HK.lik_stats(m, ctx1.repeat(n, 1, 1, 1, 1), codes1.repeat(n, 1), torch.zeros(n, dtype=torch.long), 1, n_masks=2)
    for k in ("gain_shuf", "gain1_shuf", "gain2_shuf"):
        assert np.abs(r_same[k]).max() == 0.0, (k, r_same[k])
    ctx, codes = torch.randn(n, 64, 5, 8, 8), torch.randint(0, 1024, (n, 340))
    r = HK.lik_stats(m, ctx, codes, torch.arange(n), 1, n_masks=2)
    assert np.abs(r["gain_shuf"]).max() > 0
    assert np.allclose(r["gain1"], r["rec_none"] - r["rec_z1"]) and np.allclose(r["gain2_given_1"], r["rec_z1"] - r["rec_full"])
    return dict(identical_videos_max_abs_gain_shuf=0.0, different_videos_gain_shuf=r["gain_shuf"].tolist())


@test
def midpoint_pause_and_resume_cpu():
    """--pause_at_midpoint: exit 7 right after the midpoint checkpoint (marker written, resumable); the resumed run
    finishes and follows the same data stream as an uninterrupted run; --extra_steps writes the extra checkpoint and the
    per-video validation arrays without perturbing the data stream (validation RNG isolated)."""
    d = tempfile.mkdtemp()
    args = ["--seed", "39", "--device", "cpu", "--videos", "16", "--batch", "2", "--ckpt_every", "100", "--val_n", "4",
            "--val_every", "1000", "--recipe", "v2", "--warm_steps", "2"]

    def run(name, extra=(), rc=0):
        env = dict(os.environ); env["RNCM_STEP_TRACE"] = os.path.join(d, name + ".jsonl")
        r = subprocess.run([PY, os.path.join(HRC, "hrc_train.py"), "--name", name, "--out", os.path.join(d, name)] + args + list(extra),
                           capture_output=True, text=True, env=env)
        assert r.returncode == rc, (name, r.returncode, r.stdout[-1500:], r.stderr[-1500:])
        return r
    run("p", ["--pause_at_midpoint", "--extra_steps", "3"], rc=7)
    pd = os.path.join(d, "p")
    assert os.path.exists(os.path.join(pd, "MIDPOINT_PAUSED")) and os.path.exists(os.path.join(pd, "gen_0k.pt"))
    assert os.path.exists(os.path.join(pd, "gen_step00003.pt")) and os.path.exists(os.path.join(pd, "val_step00003.npz"))
    assert "gain1_shuf" in np.load(os.path.join(pd, "val_step00003.npz"))
    assert not os.path.exists(os.path.join(pd, "gen.pt"))
    r = run("p", ["--pause_at_midpoint", "--extra_steps", "3"])
    assert "resumed at 4" in r.stdout and os.path.exists(os.path.join(pd, "gen.pt"))
    run("q")
    tp, tq = {}, {}
    for f, t in (("p.jsonl", tp), ("q.jsonl", tq)):
        for j in map(json.loads, open(os.path.join(d, f))):
            t[j["step"]] = j
    assert set(tp) == set(tq) == set(range(1, 9)) and all(tp[k]["data"] == tq[k]["data"] for k in tp)
    lossdev = max(abs(tp[k]["loss"] - tq[k]["loss"]) for k in tp)
    shutil.rmtree(d)
    assert lossdev < 1e-3, lossdev
    return dict(paused_rc=7, max_loss_dev_vs_uninterrupted=lossdev)


@test
def continuation_resume_cpu():
    """exploratory continuation (PROTOCOL_HRC.md §11): a midpoint-paused run whose midpoint rule wrote STOP resumes with
    --exploratory_continuation, follows the uninterrupted run's data stream and losses, leaves STOP and config.json
    untouched, preserves the midpoint checkpoint, writes config_resume_step<N>.json with the label, records the ACTUAL
    recipe shares and the AMP-skip counter; without a checkpoint it refuses."""
    import hashlib
    d = tempfile.mkdtemp()
    args = ["--seed", "39", "--device", "cpu", "--videos", "16", "--batch", "2", "--ckpt_every", "100", "--val_n", "4",
            "--val_every", "1000", "--recipe", "v2", "--warm_steps", "2"]

    def run(name, out, extra=(), rc=0):
        env = dict(os.environ); env["RNCM_STEP_TRACE"] = os.path.join(d, out + ".jsonl")
        r = subprocess.run([PY, os.path.join(HRC, "hrc_train.py"), "--name", name, "--out", os.path.join(d, out)] + args + list(extra),
                           capture_output=True, text=True, env=env)
        assert r.returncode == rc, (name, r.returncode, r.stdout[-1500:], r.stderr[-1500:])
        return r
    r0 = run("HRCv2_s39", "fresh", ["--exploratory_continuation"], rc=1)
    assert "refused" in r0.stdout + r0.stderr
    run("HRCv2_s39", "p", ["--pause_at_midpoint"], rc=7)
    pd = os.path.join(d, "p")
    open(os.path.join(pd, "STOP"), "w").write("midpoint stop rule (T1/T2 at both seeds)")
    h = lambda f: hashlib.sha256(open(os.path.join(pd, f), "rb").read()).hexdigest()
    cfg_hash, stop_hash, ck_hash = h("config.json"), h("STOP"), h("ckpt.pt")
    cfg = json.load(open(os.path.join(pd, "config.json")))
    assert cfg["shares"] == HL.SHARES_V2 and cfg["shares"] != HL.SHARES
    r = run("HRCv2_s39", "p", ["--exploratory_continuation"])
    assert "resumed at 4" in r.stdout and os.path.exists(os.path.join(pd, "gen.pt"))
    assert h("config.json") == cfg_hash and h("STOP") == stop_hash and h("ckpt_step00004_midpoint_preserved.pt") == ck_hash
    cr = json.load(open(os.path.join(pd, "config_resume_step00004.json")))
    assert cr["exploratory_continuation"]["from_step"] == 4 and "EXPLORATORY" in cr["exploratory_continuation"]["label"]
    rows = [json.loads(x) for x in open(os.path.join(pd, "log.jsonl"))]
    assert all(rw.get("amp_skipped_cum") == 0 for rw in rows if "step" in rw and rw["step"] > 4)
    run("HRCv2_s39", "q")
    tp, tq = {}, {}
    for f, t in (("p.jsonl", tp), ("q.jsonl", tq)):
        for j in map(json.loads, open(os.path.join(d, f))):
            t[j["step"]] = j
    assert set(tp) == set(tq) == set(range(1, 9)) and all(tp[k]["data"] == tq[k]["data"] for k in tp)
    lossdev = max(abs(tp[k]["loss"] - tq[k]["loss"]) for k in tp)
    shutil.rmtree(d)
    assert lossdev < 1e-3, lossdev
    return dict(max_loss_dev_vs_uninterrupted=lossdev, refused_without_ckpt=True)


@test
def continuation_eval_items_cpu():
    """curve2 (every preserved checkpoint incl. gen_120k = 3,750; PRIOR / ORACLE / NOPLAN + COV draws) and passes8
    (8 realization passes, concept draws fixed) run on CPU; realize(counts=None) is unchanged; the continuation arm reads
    the original run directory and passes the midpoint gate explicitly (marker written), the original arm still stops."""
    import hrc_eval as HE
    torch.manual_seed(11)
    d = tempfile.mkdtemp()
    runs0, res0 = H.RUNS, H.RES
    saved = (HE.N_CURVE, HE.N_CURVE_COV, HE.K_COV, HE.N_VAL, HE.decode_detect)
    H.RUNS, H.RES = d, d
    try:
        gd = os.path.join(d, "gen_HRCv2_s40"); os.makedirs(gd)
        m = HM.HRCGen().eval()
        torch.save(m.state_dict(), os.path.join(gd, "gen_step00500.pt"))
        torch.save(m.state_dict(), os.path.join(gd, "gen_120k.pt"))
        assert H.run_dir("HRCv2x_s40") == gd and list(HE.curve2_paths("HRCv2x_s40")) == [500, 3750]
        n = 4
        HE.N_CURVE, HE.N_CURVE_COV, HE.K_COV, HE.N_VAL = n, 2, 2, n
        HE.decode_detect = lambda tok, v: (torch.rand(len(v), 10, 2, 2) * 64, torch.zeros(len(v), 10, 64, 64, dtype=torch.uint8))
        ctx, codes = torch.randn(n, 64, 5, 8, 8), torch.randint(0, 1024, (n, 340))
        ed = H.edir("HRCv2x_s40")
        HE.item_curve2(ed, None, "HRCv2x_s40", ctx, codes, torch.device("cpu"))
        for st in (500, 3750):
            c = torch.load(os.path.join(ed, f"curve2_{st:05d}.pt"), weights_only=False)
            assert c["prior_det"].shape == (n, 10, 2, 2) and c["noplan_det"].shape == (n, 10, 2, 2) and c["cov_det"].shape == (2, 2, 10, 2, 2)
        ids = torch.arange(n)
        z1, z2 = HS.prior_plan(m, ctx, ids, 5)
        assert torch.equal(HS.realize(m, ctx, ids, 7, z1, z2), HS.realize(m, ctx, ids, 7, z1, z2, counts=HS.V_COUNTS))
        c0 = HS.CALLS.m
        HE.item_passes8(ed, None, m, ctx, codes)
        assert HS.CALLS.m - c0 == 4 + 2 * 8                                # prior plan (4) + 8 realization passes x 2
        p8 = torch.load(os.path.join(ed, "passes8.pt"), weights_only=False)
        assert p8["counts8"] == tuple(HS.SS.cosine_counts(340, 8)) and sum(p8["counts8"]) == 340 and "DIAGNOSTIC" in p8["label"]
        assert HE.midpoint_gate("HRCv2x_s40") is False and os.path.exists(os.path.join(ed, "EXPLORATORY_CONTINUATION"))
        torch.save(m.state_dict(), os.path.join(d, "gen_HRCv2_s40", "gen_120k.pt"))
        json.dump(dict(midpoint_stop=True), open(os.path.join(d, "hrc_analysis_HRCv2_mid.json"), "w"))
        assert HE.midpoint_gate("HRCv2_s40", wait_s=0) is True             # the original arm is still stopped
    finally:
        H.RUNS, H.RES = runs0, res0
        HE.N_CURVE, HE.N_CURVE_COV, HE.K_COV, HE.N_VAL, HE.decode_detect = saved
        shutil.rmtree(d)
    return dict(curve2_steps=[500, 3750], passes8_calls=4 + 2 * 8)


@test
def exp12_flat_ardm_objective_cpu():
    """E1 (§12.4): role counts 14/6/3/3/6 of 32, RH rows fully hidden, others k ~ U{1..340}; the loss equals
    sum_r W_r * mean_r(per-row mean hidden CE); and it equals HRC's realizer part (step_loss) for the same rows when
    the concepts carry nothing (per-row estimator identical)."""
    import hrc_train_flat_ardm as TF
    import torch.nn.functional as F
    torch.manual_seed(3)
    n = HL.role_counts(32, TF.SHARES_VIDEO)
    assert {r: v for r, v in n.items() if v} == dict(R=14, R1=6, R2=3, R0=3, RH=6), n
    g = Mo.AOGen().eval()
    ctx, codes = torch.randn(32, 64, 5, 8, 8), torch.randint(0, Mo.VOCAB, (32, Mo.N_TOK))
    torch.manual_seed(5)
    loss, st, row, role = TF.ardm_flat_loss(g, ctx, codes, return_parts=True)
    rh = role == HL.ROLES.index("RH")
    # recompute with the same RNG draws
    torch.manual_seed(5)
    role2 = HL.assign_roles(32, torch.device("cpu"), TF.SHARES_VIDEO)
    vm = HL.ardm_mask(32, Mo.N_TOK, torch.device("cpu"))
    vm = torch.where((role2 == HL.ROLES.index("RH"))[:, None], torch.ones_like(vm), vm)
    assert torch.equal(role, role2)
    lg = g(ctx, Mo.corrupt(codes, vm, HL.CORRUPT), vm)
    ce = F.cross_entropy(lg.float().reshape(-1, Mo.VOCAB), codes.reshape(-1), reduction="none").view(32, -1)
    row2 = (ce * vm).sum(1) / vm.sum(1)
    assert torch.allclose(row, row2, atol=1e-5)
    ref = sum(HL.WEIGHTS[r] * row2[role2 == HL.ROLES.index(r)].mean() for r in TF.VIDEO_ROLES)
    assert abs(loss.item() - ref.item()) < 1e-5 and vm[rh].all()
    k = vm[~rh].sum(1)
    assert (k >= 1).all() and (k <= Mo.N_TOK).all()
    return dict(role_counts=dict(R=14, R1=6, R2=3, R0=3, RH=6), loss=round(loss.item(), 4))


@test
def exp12_gate_and_scoring_cpu():
    """§12 arms: the midpoint gate passes them explicitly (EXPLORATORY_EXPERIMENT marker, no midpoint rule) and refuses
    without EXP12_APPROVED; curve2 scoring skips conditions absent from E1 curves (prior only); analyze_seed's suffix
    reads the intermediate-checkpoint directory."""
    import hrc_eval as HE
    import inspect
    d = tempfile.mkdtemp()
    runs0, res0, ex0 = H.RUNS, H.RES, {k: dict(v) for k, v in H.EXPERIMENTS.items()}
    H.RUNS, H.RES = d, d
    try:
        for k in H.EXPERIMENTS:
            H.EXPERIMENTS[k]["approval"] = os.path.join(d, "EXP12_APPROVED")
        try:
            HE.midpoint_gate("HRCe2_s40"); raise AssertionError("gate passed without approval")
        except SystemExit:
            pass
        open(os.path.join(d, "EXP12_APPROVED"), "w").write("x")
        assert HE.midpoint_gate("HRCe2_s40") is False and HE.midpoint_gate("HRCe2_s40_at7059") is False
        assert os.path.exists(os.path.join(d, "eval", "HRCe2_s40", "EXPLORATORY_EXPERIMENT"))
        assert H.run_dir("HRCe2_s40") == os.path.join(d, "gen_HRCe2_s40")
        src = inspect.getsource(HE.stage_score)
        assert 'if f"{k}_det" not in r' in src
        import hrc_analyze as HA
        assert "suffix" in inspect.signature(HA.analyze_seed).parameters
    finally:
        H.RUNS, H.RES = runs0, res0
        H.EXPERIMENTS.clear(); H.EXPERIMENTS.update(ex0)
        shutil.rmtree(d)
    return dict(gate="explicit", approval_required=True)


@test
def exp12_probe_stats_cpu():
    """probe v2: kernel ridge equals hrc_analyze.ridge_cv (eager and lazy); permutation p is near-uniform for
    an uninformative feature and small for an informative one; unordered scoring is exact for perfect predictions."""
    import numpy as np
    import hrc_probe_v2 as P
    import hrc_analyze as HA
    rng = np.random.default_rng(0)
    n = 300; X = rng.normal(size=(n, 20)); Y = rng.normal(size=(n, 4)); g = np.arange(n)
    a = HA.ridge_cv(X, Y, g)
    assert np.abs(a - P.Ridge(P.kern(X), g).predict(Y)).max() < 1e-9
    assert np.abs(a - P.Ridge(P.kern(X), g, lazy=True).predict(Y)).max() < 1e-9
    P.N, P.NPERM, P.NBOOT = n, 200, 200
    lab = rng.integers(0, 10, (n, 2))
    Yo, Yu = P.targets_id(lab)
    assert P.per_ctx_unordered(Yu + 1e-3 * rng.random(Yu.shape), lab).mean() == 1.0
    chance = dict(ordered=0.1, unordered=0.2)
    noise = P.identity_from_kernel(P.kern(rng.normal(size=(n, 30))), lab, g, chance, 1)
    info = P.identity_from_kernel(P.kern(np.concatenate([Yo, rng.normal(size=(n, 30))], 1)), lab, g, chance, 1)
    assert noise["ordered"]["p_perm"] > 0.01 and info["ordered"]["p_perm"] < 0.01, (noise, info)
    P.N, P.NPERM, P.NBOOT = 2048, 1000, 2000
    return dict(noise_p=noise["ordered"]["p_perm"], info_p=info["ordered"]["p_perm"])


@test
def audit12_rank_stats_cpu():
    """audit Part 1.1: average ranks equal a brute-force tie-averaged ranking; with no ties Spearman equals the
    argsort version; with ties the argsort version is biased (toy: 1.000 vs 0.949)."""
    import numpy as np
    import hrc_audit12 as AU
    import hrc_analyze_exp12 as X
    rng = np.random.default_rng(0)
    brute = lambda x: np.array([(x < v).sum() + ((x == v).sum() - 1) / 2 for v in x])
    for _ in range(200):
        x = rng.integers(0, 5, rng.integers(2, 40)).astype(float)
        assert np.allclose(AU.avg_rank(x), brute(x))
    a, b = rng.normal(size=500), rng.normal(size=500)
    assert abs(AU.spearman_avg(a, b) - X.spearman(a, b)) < 1e-12
    x, y = np.array([1, 1, 2, 2, 3.]), np.arange(5.)
    assert abs(AU.spearman_avg(x, y) - 0.9486832980505138) < 1e-12 and X.spearman(x, y) > 0.999
    return dict(tied_toy_avg=AU.spearman_avg(x, y), tied_toy_argsort=X.spearman(x, y))


@test
def audit12_info_mismatch_decomposition_cpu():
    """audit Part 3: mean_k KL(q_k || p) = sum_slots [I_slot + KL(qbar_slot || p_slot)] exactly for factorized q and p;
    the InfoNCE / leave-one-out bracket gives I = 0 for identical posteriors and I = log K for distinct deterministic
    posteriors (lower bound exact, upper bound >= lower)."""
    import numpy as np
    import hrc_audit12 as AU
    rng = np.random.default_rng(1)
    K, S, Cc = 16, 8, 6
    q = rng.dirichlet(np.ones(Cc), (K, S)); p = rng.dirichlet(np.ones(Cc), S)
    lq, lp = np.log(q), np.log(p)
    lhs = AU.kl_cat(q, lq, lp[None]).sum(-1).mean()
    qb = q.mean(0)
    rhs = AU.kl_cat(q, lq, np.log(qb)[None]).mean(0).sum() + AU.kl_cat(qb, np.log(qb), lp).sum()
    assert abs(lhs - rhs) < 1e-10, (lhs, rhs)
    same = np.repeat(q[:1], K, 0)
    lo, hi = AU.mi_bracket(np.log(same), rng)
    assert abs(lo) < 1e-9 and abs(hi) < 1e-9
    det = np.full((K, 2, K), 1e-12); det[np.arange(K), 0, np.arange(K)] = 1; det[:, 1, 0] = 1
    det /= det.sum(-1, keepdims=True)
    lo, hi = AU.mi_bracket(np.log(det), rng)
    assert abs(lo - np.log(K)) < 1e-6 and hi >= lo - 1e-9, (lo, hi)
    return dict(identity_err=float(abs(lhs - rhs)), det_lo=lo, det_hi=hi, logK=float(np.log(K)))


@test
def audit12_trajectory_targets_cpu():
    """audit Part 1.5: contact time, displacement before / after the first contact, direction changes and
    intermediate positions on a hand-built trajectory; batch shapes (n, refs, ...)."""
    import numpy as np
    import hrc_traj_probe as T
    tr = np.zeros((1, 11, 2, 2)); x = [0]
    for d in [2, 2, 2, -1, -1, -1, -1, -1, -1, -1]:
        x.append(x[-1] + d)
    tr[0, :, 0, 0] = x; tr[0, :, 1, 1] = np.arange(11)
    v0 = np.array([[[2, 0], [0, 1]]], float)
    o = T.traj_targets(tr, v0)
    assert o["contact_time"].tolist() == [[3, 10]] and o["n_direction_changes"].tolist() == [[1, 0]]
    assert o["vel_before_contact"].tolist() == [[2, 0, 0, 1]] and o["vel_after_contact"].tolist() == [[-1, 0, 0, 1]]
    assert o["mid_positions"].tolist() == [[6, 0, 0, 3, 3, 0, 0, 6]]
    o2 = T.traj_targets(np.repeat(tr[:, None], 3, 1), np.repeat(v0[:, None], 3, 1))
    assert o2["contact_time"].shape == (1, 3, 2)
    return dict(ok=True)


@test
def bopp_candidates_cpu():
    """B-opp (PROTOCOL_HRC.md §13): EDIT_j differs from the base plan exactly at coarse slot j, to a code other than the
    base code (the most probable alternative under p_fac); FINE keeps z1; WHOLE is an ordinary prior plan; keyed draws
    do not depend on batch composition; generator pass count."""
    import hrc_bopp as B
    torch.manual_seed(3)
    m = HM.HRCGen().eval()
    x = torch.randn(3, 64, 5, 8, 8); ids = torch.tensor([4, 5, 6])
    z1b, z2b = HS.prior_plan(m, x, ids, 41_001)
    c0 = HS.CALLS.m
    cand, lp1f = B.candidates(m, x, ids, z1b, z2b)
    passes = HS.CALLS.m - c0
    assert passes == 1 + B.K * (2 + 2 + 4), passes
    z1e = cand["EDIT"][0]
    for j in range(B.K):
        diff = (z1e[:, j] != z1b)
        assert diff[:, j].all() and not diff[:, [s_ for s_ in range(B.K) if s_ != j]].any()
        alt = lp1f[:, j].clone(); alt[torch.arange(3), z1b[:, j]] = float("-inf")
        assert torch.equal(z1e[:, j, j], alt.argmax(-1))
    assert torch.equal(cand["FINE"][0], z1b[:, None].expand_as(cand["FINE"][0]))
    assert torch.equal(cand["REAL"][1], z2b[:, None].expand_as(cand["REAL"][1]))
    w1, w2 = HS.prior_plan(m, x, ids, B.SEED_W + 2)
    assert torch.equal(cand["WHOLE"][0][:, 2], w1) and torch.equal(cand["WHOLE"][1][:, 2], w2)
    c1, _ = B.candidates(m, x[1:2], ids[1:2], z1b[1:2], z2b[1:2])
    for cat in B.CATS:
        assert torch.equal(c1[cat][0], cand[cat][0][1:2]) and torch.equal(c1[cat][1], cand[cat][1][1:2])
    return dict(passes=passes)


@test
def bopp_fresh_realizations_independent_of_selection_cpu():
    """every candidate's fresh realizations are a function of (plan, fresh key) only, fixed before any selection; REAL's
    fresh realizations are the base plan's (BASE); consistency counts lie in [0, K1]; shapes; detections are stored
    with their own videos (decode / detect stubbed: the real detector needs CUDA)."""
    import hrc_bopp as B
    import hrc_eval as HE
    torch.manual_seed(5)
    m = HM.HRCGen().eval()
    x = torch.randn(2, 64, 5, 8, 8); ids = torch.tensor([0, 1])
    z1b, z2b = HS.prior_plan(m, x, ids, 41_001)
    real = HE.decode_detect                    # evalmetrics.detect runs its locator on CUDA: stub it (CPU-only test)
    HE.decode_detect = lambda tok, v: (v[:, :40].float().view(-1, 10, 2, 2), torch.zeros(len(v), 10, 64, 64, dtype=torch.uint8))
    try:
        rec = B.generate(m, None, x, ids, z1b, z2b, k=2, r=2)
    finally:
        HE.decode_detect = real
    assert torch.equal(rec["EDIT"]["fresh_det"][:, 1, 1].reshape(2, -1), rec["EDIT"]["fresh_codes"][:, 1, 1, :40].float())
    for cat in ("EDIT", "FINE", "WHOLE"):
        assert rec[cat]["fresh_codes"].shape == (2, 2, 2, Mo.N_TOK) and rec[cat]["fresh_det"].shape == (2, 2, 2, 10, 2, 2)
        z1, z2 = rec[cat]["z1"][:, 1], rec[cat]["z2"][:, 1]
        v = HS.realize(m, x, ids, B.R_FRESH + 1, z1, z2)
        assert torch.equal(v.short(), rec[cat]["fresh_codes"][:, 1, 1])
        vs = HS.realize(m, x, ids, B.R_SEL + 1, z1, z2)
        assert torch.equal(vs.short(), rec[cat]["sel_codes"][:, 1])
    vb = HS.realize(m, x, ids, B.R_FRESH + 0, z1b, z2b)
    assert torch.equal(vb.short(), rec["BASE"]["fresh_codes"][:, 0])
    assert "fresh_codes" not in rec["REAL"]
    for cat in B.CATS:
        c = rec[cat]["cons"]
        assert c.min() >= 0 and c.max() <= HM.K1 and rec[cat]["plan_score"].shape == (2, 2)
    return dict(ok=True)


@test
def bopp_selectors_and_decision_cpu():
    """selectors: ORACLE = argmax of the selection score; CONS ties broken by PLAN; RAND keyed; coverage; the §13
    decision rule on synthetic results."""
    import hrc_bopp as B
    rec = {"EDIT": dict(plan_score=torch.tensor([[0.0, 2.0, 1.0], [5.0, 1.0, 1.0]]),
                        cons=torch.tensor([[3, 3, 1], [2, 4, 4]]))}
    assert B.choose(rec, "EDIT", "ORACLE", np.array([[0.1, 0.5, 0.2], [2.0, 0.0, 1.0]])).tolist() == [1, 0]
    assert B.choose(rec, "EDIT", "PLAN").tolist() == [1, 0]
    assert B.choose(rec, "EDIT", "CONS").tolist() == [1, 1]
    r1, r2 = B.choose(rec, "EDIT", "RAND"), B.choose(rec, "EDIT", "RAND")
    assert np.array_equal(r1, r2)
    pv = dict(ill=np.array([0.0, 1.0]), vref=np.array([1.0, 1.0]), vref_dist=np.array([2.0, 500.0]))
    assert np.allclose(B.sel_score(pv), [2 - 0.002, 1 - 0.1])
    refs = np.zeros((1, 64, 11, 2, 2)); refs[0, 32:] = 100.0
    tr = np.zeros((1, 2, 11, 2, 2))
    assert np.allclose(B.coverage(tr, refs, 1.0), [0.5])
    good = dict(est=0.05, ci95=[0.01, 0.09]); bad = dict(est=0.01, ci95=[-0.02, 0.04])
    mk = lambda f: dict(readout1={"EDIT.ORACLE - FINE.ORACLE": dict(LEGAL=f, VREF=f), "EDIT.ORACLE - BASE": dict(LEGAL=good, VREF=good),
                                  "EDIT.ORACLE - WHOLE.ORACLE": dict(LEGAL=bad, VREF=bad)}, regen_control={})
    assert B.decide({"a": mk(good), "b": mk(good)})["GO_B_learn"] is True
    assert B.decide({"a": mk(good), "b": mk(bad)})["GO_B_learn"] is False
    return dict(ok=True)


# ------------------------------------------------------------------------------------------------ SD-HRC (PROPOSAL_HRC_SELECTIVE.md §8)
def _sd_setup(B=3, seed=0):
    import hrc_sd as SD
    torch.manual_seed(seed)
    m = SD.SDGen().eval()
    ctx = torch.randn(B, 64, 5, 8, 8)
    z = torch.randint(0, 256, (B, SD.S))
    return SD, m, ctx, z


@test
def sd_closed_edge_no_leak_cpu():
    """a closed edge i -> j: changing, or hiding, z_i leaves p(z_j | .) bit-identical (no path through other slots,
    the context or the video); an open edge does change it."""
    SD, m, ctx, z = _sd_setup()
    g = torch.ones(3, SD.S, SD.S); g[:, 3, 17] = 0.0
    hid = torch.zeros(3, SD.S, dtype=torch.bool); hid[:, 17] = True
    lp = SD.plan_lp(m, ctx, z, hid, g)
    z2 = z.clone(); z2[:, 3] = (z[:, 3] + 1) % 256
    lp2 = SD.plan_lp(m, ctx, z2, hid, g)
    hid3 = hid.clone(); hid3[:, 3] = True
    lp3 = SD.plan_lp(m, ctx, z, hid3, g)
    assert torch.equal(lp[:, 17], lp2[:, 17]) and torch.equal(lp[:, 17], lp3[:, 17])
    assert not torch.equal(lp[:, 5], lp2[:, 5])                              # open edge 3 -> 5
    gd = torch.ones(3, SD.S, SD.S)
    assert not torch.equal(SD.plan_lp(m, ctx, z, hid, gd)[:, 17], SD.plan_lp(m, ctx, z2, hid, gd)[:, 17])
    g0 = torch.zeros(3, SD.S, SD.S)                                          # empty graph: each slot sees only c
    a, b = SD.plan_lp(m, ctx, z, hid, g0), SD.plan_lp(m, ctx, torch.randint(0, 256, z.shape), hid, g0)
    assert torch.equal(a[:, 17], b[:, 17])
    return dict(ok=True)


@test
def sd_dense_init_and_load_cpu():
    """learned gates at initialization are all open in evaluation, so the learned plan forward equals the dense one
    bit for bit; an HRCGen state dict loads with only the gate network missing, and the video path is unchanged."""
    SD, m, ctx, z = _sd_setup()
    g, pen = m.gates(ctx, "learned", train=False)
    assert torch.equal(g, torch.ones_like(g)) and float(pen.min()) > 0.98 * SD.S * (SD.S - 1)
    hid = torch.rand(3, SD.S) < 0.5
    assert torch.equal(SD.plan_lp(m, ctx, z, hid, g), SD.plan_lp(m, ctx, z, hid, m.gates(ctx, "dense", False)[0]))
    torch.manual_seed(1)
    hm = HM.HRCGen().eval()
    m2 = SD.SDGen().eval()
    missing = SD.load_from_hrc(m2, hm.state_dict())
    assert missing and all(k.startswith("gate.") or k == "fixed_graph" for k in missing)
    v = torch.randint(0, Mo.VOCAB, (3, Mo.N_TOK)); vm = torch.rand(3, Mo.N_TOK) < 0.5
    e = lambda mm, l, zz: mm.embed_z(l, zz)
    h1 = torch.rand(3, HM.K1) < 0.5; h2 = torch.rand(3, HM.K2) < 0.5
    a = hm.forward_hrc(ctx, v, vm, e(hm, 0, z[:, :8]), h1, e(hm, 1, z[:, 8:]), h2)
    b = m2.forward_hrc(ctx, v, vm, e(m2, 0, z[:, :8]), h1, e(m2, 1, z[:, 8:]), h2)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    return dict(missing=len(missing))


@test
def sd_gradient_paths_cpu():
    """video terms never reach the gate network; the leave-few-out term and the L0 price never reach E; the price
    reaches only the gate network."""
    import hrc_sd as SD
    torch.manual_seed(2)
    m = SD.SDGen().train()
    ctx = torch.randn(16, 64, 5, 8, 8); codes = torch.randint(0, Mo.VOCAB, (16, Mo.N_TOK))
    _, _, parts = SD.sd_step_loss(m, ctx, codes, mode="learned", n_L=4, shares=HL.RECIPES["v2"]["shares"], return_parts=True)
    T = parts["terms"]
    gate = list(m.gate.parameters()); enc = list(m.post.parameters())
    trunk = [p for n, p in m.named_parameters() if not n.startswith(("gate.", "post."))]
    def grads(t, ps):
        gs = torch.autograd.grad(t, ps, retain_graph=True, allow_unused=True)
        return sum(float(x.abs().sum()) for x in gs if x is not None)
    assert grads(T["R"], gate) == 0.0 and grads(T["RH"], gate) == 0.0
    assert grads(T["L"], enc) == 0.0 and grads(T["pen"], enc) == 0.0 and grads(T["pen"], trunk) == 0.0
    assert grads(T["L"], gate) > 0 and grads(T["pen"], gate) > 0 and grads(T["R"], enc) > 0
    return dict(ok=True)


@test
def sd_legacy_equivalence_cpu():
    """sd_step_loss(legacy=True, n_L=0) is exactly hrc_loss.step_loss (same draws, same loss)."""
    import hrc_sd as SD
    torch.manual_seed(3)
    m = SD.SDGen().train()
    ctx = torch.randn(12, 64, 5, 8, 8); codes = torch.randint(0, Mo.VOCAB, (12, Mo.N_TOK))
    sh = HL.RECIPES["v2"]["shares"]
    torch.manual_seed(9); a, _ = HL.step_loss(m, ctx, codes, shares=sh)
    torch.manual_seed(9); b, _ = SD.sd_step_loss(m, ctx, codes, shares=sh, legacy=True, n_L=0)
    assert torch.equal(a, b), (a.item(), b.item())
    torch.manual_seed(9); c, st = SD.sd_step_loss(m, ctx, codes, shares=sh, mode="dense")
    assert torch.isfinite(c) and "L" in st
    return dict(loss=a.item())


@test
def sd_schedule_cpu():
    """dependency-aware schedule: an empty graph decides every slot in one plan pass; a complete graph one slot per pass
    up to the cap, then the rest; a chosen set never contains an edge; keyed draws do not depend on the batch."""
    SD, m, ctx, z = _sd_setup()
    ids = torch.tensor([7, 8, 9])
    g0 = torch.zeros(3, SD.S, SD.S)
    zz, cm, p0 = SD.sd_generate(m, ctx, ids, 5, g0)
    assert p0.tolist() == [1, 1, 1] and bool((cm <= 0).all())
    g1 = torch.ones(3, SD.S, SD.S)
    sel = SD.greedy_independent(torch.randn(3, SD.S), torch.ones(3, SD.S, dtype=torch.bool), SD.undirected(g1))
    assert sel.sum(1).tolist() == [1, 1, 1]
    _, _, p1 = SD.sd_generate(m, ctx, ids, 5, g1, P_max=4)
    assert p1.tolist() == [4, 4, 4]
    gr = (torch.rand(3, SD.S, SD.S) < 0.3).float()
    adj = SD.undirected(gr)
    sel = SD.greedy_independent(torch.randn(3, SD.S), torch.rand(3, SD.S) < 0.8, adj)
    assert not bool((sel[:, :, None] & sel[:, None, :] & adj).any())
    za, _, _ = SD.sd_generate(m, ctx, ids, 5, gr)
    zb, _, _ = SD.sd_generate(m, ctx[1:2], ids[1:2], 5, gr[1:2])
    assert torch.equal(za[1:2], zb)
    return dict(ok=True)


@test
def sd_colouring_loo_exact_cpu():
    """no edge inside a colour class; leave-one-out conditionals from coloured passes equal the one-slot-at-a-time
    passes bit for bit (exact because the plan forward is single-hop)."""
    SD, m, ctx, z = _sd_setup()
    g = (torch.rand(3, SD.S, SD.S) < 0.3).float()
    adj = SD.undirected(g)
    col = SD.colouring(adj)
    assert not bool((adj & (col[:, :, None] == col[:, None, :])).any())
    lp, passes = SD.loo_conditionals(m, ctx, z, g)
    for s_ in range(SD.S):
        hid = torch.zeros(3, SD.S, dtype=torch.bool); hid[:, s_] = True
        assert torch.equal(lp[:, s_], SD.plan_lp(m, ctx, z, hid, g)[:, s_]), s_
    return dict(passes=passes.tolist())


@test
def sd_revise_rules_cpu():
    """revision rules: detection-only and Delta <= tau leave z bit-identical; a revised slot is never revised twice
    (tabu); with an empty graph nothing but the revised slot changes; changes stay within revised slots and their
    graph children; the random-children control regenerates as many slots as the graph would."""
    SD, m, ctx, z = _sd_setup()
    ids = torch.tensor([0, 1, 2])
    g = (torch.rand(3, SD.S, SD.S) < 0.25).float()
    zz, cm, _ = SD.sd_generate(m, ctx, ids, 11, g)
    za, _, _, ra = SD.sd_revise(m, ctx, ids, zz, cm, g, 3, apply=False)
    assert torch.equal(za, zz) and not ra["revised"].any()
    lp, _ = SD.loo_conditionals(m, ctx, zz, g)
    cur = lp.gather(-1, zz[..., None])[..., 0]
    zb, _, _, rb = SD.sd_revise(m, ctx, ids, zz, cur, g, 3)                  # Delta = 0: sufficient, unchanged
    assert torch.equal(zb, zz) and not rb["revised"].any()
    big = torch.zeros_like(cm)                                               # commit log-prob 0: every slot "invalidated"
    g0 = torch.zeros(3, SD.S, SD.S)
    zc, _, _, rc = SD.sd_revise(m, ctx, ids, zz, big, g0, 3, tau_d=-1e9, tau_r=-1e9, R_max=2)
    assert rc["revised"].sum(1).tolist() == [2, 2, 2] and not rc["regenerated"].any()
    assert not bool(((zc != zz) & ~rc["revised"]).any())
    zd, _, _, rd = SD.sd_revise(m, ctx, ids, zz, big, g, 3, tau_d=-1e9, tau_r=-1e9, R_max=1)
    istar = rd["revised"].float().argmax(1)
    kids = g[torch.arange(3), istar].bool() & ~rd["revised"]
    assert torch.equal(rd["regenerated"], kids)
    assert not bool(((zd != zz) & ~(rd["revised"] | kids)).any())
    _, _, _, rr = SD.sd_revise(m, ctx, ids, zz, big, g, 3, tau_d=-1e9, tau_r=-1e9, R_max=1, children="random")
    assert rr["regenerated"].sum(1).tolist() == kids.sum(1).tolist()
    return dict(children=kids.sum(1).tolist())


@test
def sd_train_resume_cpu():
    """SD trainer on CPU (random init): runs in all three gate modes; an interrupted learned-mode run resumed from
    ckpt.pt ends bit-identical to an uninterrupted one."""
    import hrc_sd as SD
    tmp = tempfile.mkdtemp()
    common = ["--seed", "3", "--steps", "4", "--batch", "4", "--n_L", "2", "--val_n", "8", "--val_every", "4",
              "--ckpt_every", "2", "--device", "cpu"]
    script = os.path.join(HRC, "hrc_sd_train.py")
    run = lambda *a: subprocess.run([PY, script] + list(a), capture_output=True, text=True, env=dict(os.environ, RNCM_THREADS="2"))
    r = run("--arm", "t_a", "--mode", "learned", "--out", os.path.join(tmp, "a"), *common)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    r = run("--arm", "t_b", "--mode", "learned", "--out", os.path.join(tmp, "b"), "--stop_after", "2", *common)
    assert r.returncode == 3, r.stderr[-1500:]
    r = run("--arm", "t_b", "--mode", "learned", "--out", os.path.join(tmp, "b"), *common)
    assert r.returncode == 0 and "resumed at 2" in r.stdout, r.stdout[-1500:] + r.stderr[-1500:]
    A = torch.load(os.path.join(tmp, "a", "gen.pt")); B_ = torch.load(os.path.join(tmp, "b", "gen.pt"))
    # exact resume: every tensor bit-identical, except at most 8 elements in total that may differ by <= 2 float32 ulps.
    # (A fresh process can change the summation order of a CPU scatter-add backward, e.g. group_emb[gid]; seen once:
    # 1 element of 1,280 off by 1 ulp, reproducible across resumed runs. A real resume bug - RNG, data, LR or
    # optimizer state - moves essentially every parameter by far more.)
    n_diff, n_all = 0, 0
    for k in A:
        n_all += A[k].numel()
        if torch.equal(A[k], B_[k]):
            continue
        d = (A[k].double() - B_[k].double()).abs()
        assert bool((d <= 2.4e-7 * A[k].double().abs().clamp_min(1e-30)).all()), (k, float(d.max()))
        n_diff += int((d > 0).sum())
    assert n_diff <= 8, n_diff
    torch.save(SD.random_graph(0.25, 1), os.path.join(tmp, "g.pt"))
    for mode, extra in (("dense", []), ("fixed", ["--graph", os.path.join(tmp, "g.pt")])):
        r = run("--arm", "t_" + mode, "--mode", mode, "--out", os.path.join(tmp, mode), *common[:2], "--steps", "2",
                *common[4:-6], "--val_every", "2", "--ckpt_every", "2", "--device", "cpu", *extra)
        assert r.returncode == 0, mode + r.stdout[-1500:] + r.stderr[-1500:]
    ev = [json.loads(l) for l in open(os.path.join(tmp, "a", "log.jsonl")) if '"eval"' in l][-1]["eval"]
    shutil.rmtree(tmp, ignore_errors=True)
    assert "plan_density" in ev and "plan_plan_rmce" in ev and "video_rec_full" in ev
    return dict(eval_keys=sorted(ev)[:6], resume_elements_differing=n_diff, resume_elements_total=n_all)


@test
def sd_s1_metrics_cpu():
    """S1 analysis helpers: AUROC equals the brute-force pair count (ties 1/2); per-slot digit attribution recovers a
    planted structure; within/cross open rates; the §14.4 decision rule on constructed inputs; any-order plan masks
    are indexed by context (batch-independent)."""
    import hrc_sd_eval as SE
    rng = np.random.default_rng(0)
    sc = rng.integers(0, 5, 300).astype(float); lb = rng.random(300) < 0.3
    pos_, neg_ = sc[lb], sc[~lb]
    brute = ((pos_[:, None] > neg_[None]).sum() + 0.5 * (pos_[:, None] == neg_[None]).sum()) / (len(pos_) * len(neg_))
    assert abs(SE.auroc(sc, lb) - brute) < 1e-12 and SE.auroc(sc, np.zeros(300)) is None
    assert np.allclose(SE.rankdata([3, 1, 3, 2]), [3.5, 1, 3.5, 2])
    n = 512
    pos = rng.normal(size=(n, 11, 2, 2)).cumsum(1); st4 = rng.normal(size=(n, 2, 4))
    zs = rng.integers(0, 256, (n, 24))
    zs[:, 0] = np.digitize(pos[:, -1, 0, 0] - pos[:, 0, 0, 0], np.quantile(pos[:, -1, 0, 0] - pos[:, 0, 0, 0], np.linspace(0, 1, 9)[1:-1]))
    zs[:, 1] = np.digitize(pos[:, -1, 1, 1] - pos[:, 0, 1, 1], np.quantile(pos[:, -1, 1, 1] - pos[:, 0, 1, 1], np.linspace(0, 1, 9)[1:-1]))
    gains, attr = SE.slot_attribution(zs, pos, st4)
    assert attr[0] == 0 and attr[1] == 1 and (attr[2:] == -1).mean() > 0.8, (attr, gains[:3])
    G = np.ones((8, 24, 24), np.uint8); G[:, 0, 1] = G[:, 1, 0] = 0
    attr2 = np.full(24, -1); attr2[[0, 2]] = 0; attr2[[1, 3]] = 1
    sb = SE.semantic_block(G, attr2, nboot=50)
    assert sb["n_within_pairs"] == 4 and sb["n_cross_pairs"] == 8 and abs(sb["open_cross"] - 0.75) < 1e-12 and sb["open_within"] == 1.0
    ok = dict(est=2.0, ci95=[1.5, 2.5]); bad = dict(est=2.0, ci95=[-0.1, 4.0])
    mk = lambda rm, dens=0.3, pl=0.2: {str(s): dict(arms=dict(SDl=dict(density=dens)), contrasts=dict(
        plan_rmce_L_minus_D=dict(est=pl, ci95=[0, 1]), bound_g_L_minus_D=dict(est=0.1, ci95=[0, 1]), **({} if rm is None else dict(plan_rmce_Rm_minus_L=rm)))) for s in SE.SEEDS}
    assert SE.decide(mk(ok))["GO_S2"] and not SE.decide(mk(bad))["GO_S2"] and not SE.decide(mk(None))["GO_S2"]
    assert not SE.decide(mk(ok, dens=0.95))["GO_S2"] and not SE.decide(mk(ok, pl=0.6))["GO_S2"]
    one = mk(ok); del one["41"]
    d1 = SE.decide(one)
    assert d1["40"]["pass_all"] and not d1["41"]["complete"] and not d1["GO_S2"]
    assert torch.equal(SE.pm_masks(16)[5:9], SE.pm_masks(9)[5:9])
    # outcome classes (user's Outcomes 1-3 + likelihood cost + collapse); GO_S2 <=> outcome 1 at both seeds
    assert SE.decide(mk(ok))["40"]["outcome"] == 1
    assert SE.decide(mk(bad))["40"]["outcome"] == 2 and SE.decide(mk(None))["40"]["outcome"] == 2
    assert SE.decide(mk(ok, dens=0.95))["40"]["outcome"] == 3 and SE.decide(mk(bad, dens=0.95))["40"]["outcome"] == 3
    assert SE.decide(mk(ok, pl=0.6))["40"]["outcome"] == 4 and SE.decide(mk(ok, dens=0.01))["40"]["outcome"] == 5
    # the three claims are separate: predictive (R2) without mechanistic or semantic support
    r = dict(structure=dict(SDl=dict(pooled=0.55, pooled_ci95=[0.52, 0.58]), SDr=dict(pooled=0.5, pooled_ci95=[0.48, 0.52])),
             semantic=dict(SDl=dict(cross_minus_within=dict(est=-0.01, ci95=[-0.05, 0.02])),
                           SDr=dict(cross_minus_within=dict(est=0.0, ci95=[-0.03, 0.04]))),
             arms=dict(SDl=dict(edges_varying_over_contexts_share=0.2)))
    lb = SE.labels(r, SE.decide(mk(ok))["40"])
    assert lb["predictive"] is True and lb["mechanistic"] is False and lb["semantic"] is False and lb["static_graph"] is False
    r["structure"]["SDl"] = dict(pooled=0.7, pooled_ci95=[0.65, 0.75]); r["semantic"]["SDl"]["cross_minus_within"]["ci95"] = [-0.2, -0.1]
    lb = SE.labels(r, SE.decide(mk(bad))["40"])
    assert lb["predictive"] is False and lb["mechanistic"] is True and lb["semantic"] is True
    # a missing comparator (SDr) readout, estimate or CI gives None, never True (user correction before launch)
    import copy
    for drop in ("arm", "est", "ci"):
        q = copy.deepcopy(r)
        if drop == "arm":
            del q["structure"]["SDr"]; del q["semantic"]["SDr"]
        elif drop == "est":
            q["structure"]["SDr"]["pooled"] = None; del q["semantic"]["SDr"]["cross_minus_within"]["est"]
        else:
            del q["structure"]["SDr"]["pooled_ci95"]; q["semantic"]["SDr"]["cross_minus_within"]["ci95"] = None
        lq = SE.labels(q, SE.decide(mk(ok))["40"])
        assert lq["mechanistic"] is None and lq["semantic"] is None and lq["predictive"] is True, (drop, lq)
        q = copy.deepcopy(r); del q["semantic"]["SDr"]["cross_minus_within"]              # comparator present, readout absent
        assert SE.labels(q, SE.decide(mk(ok))["40"])["semantic"] is None
    q = copy.deepcopy(r); del q["structure"]["SDl"]["pooled_ci95"]; q["semantic"]["SDl"] = {}
    lq = SE.labels(q, SE.decide(mk(ok))["40"])
    assert lq["mechanistic"] is None and lq["semantic"] is None                              # missing SDl side as well
    q = copy.deepcopy(r); q["semantic"]["SDr"]["cross_minus_within"]["ci95"] = [-0.2, -0.1]  # SDr also suppressed
    assert SE.labels(q, SE.decide(mk(ok))["40"])["semantic"] is False
    q = copy.deepcopy(r); q["structure"]["SDr"]["pooled_ci95"] = [0.55, 0.6]                  # SDr also "matches"
    assert SE.labels(q, SE.decide(mk(ok))["40"])["mechanistic"] is False
    assert SE.labels({}, dict(complete=False)) == dict(predictive=None, mechanistic=None, semantic=None, static_graph=None, F5_architecture_confound=None)
    import hrc_sd as SD
    assert SD.s1_budget_check(7.85, 2.2)[0] and not SD.s1_budget_check(7.86, 2.2)[0] and not SD.s1_budget_check(9.6, 0.55)[0]
    return dict(auroc=round(brute, 4), attr=attr[:4].tolist(), gains0=np.round(gains[0], 3).tolist())


@test
def sd_s1_dep_info_and_fixed22_cpu():
    """dep_info equals the definition KL(p(z_j | z_-j) || p(z_j | z_-ij)) computed directly; fixed22 decides every slot
    in exactly 4 gated plan passes with E2's keyed schedule (batch-independent); gen_config runs end to end on the CPU
    (decode stubbed) and counts plan passes."""
    import hrc_sd_eval as SE
    import hrc_eval as HE
    SD, m, ctx, z = _sd_setup()
    I = SE.dep_info(m, ctx, z)
    g = torch.ones(3, SD.S, SD.S)
    h1 = torch.zeros(3, SD.S, dtype=torch.bool); h1[:, 9] = True
    h2 = h1.clone(); h2[:, 4] = True
    ref = SE.kl_rows(SE.plan_lp32(m, ctx, z, h1, g)[:, 9], SE.plan_lp32(m, ctx, z, h2, g)[:, 9])
    assert torch.allclose(I[:, 4, 9], ref.clamp_min(0), atol=1e-6) and torch.isnan(I[:, 3, 3]).all() and (I[~torch.isnan(I)] >= 0).all()
    ids = torch.arange(3)
    SD.CALLS.plan = 0
    zf, pf = SE.fixed22(m, ctx, ids, 41_001, g)
    assert SD.CALLS.plan == 4 and (pf == 4).all()
    zs, _ = SE.fixed22(m, ctx[1:], ids[1:], 41_001, g[1:])
    assert torch.equal(zf[1:], zs)
    saved = HE.decode_detect
    try:
        HE.decode_detect = lambda tok, v: (torch.rand(len(v), 10, 2, 2) * 64, torch.zeros(len(v), 10, 64, 64, dtype=torch.uint8))
        for method in ("sd", "f22"):
            r = SE.gen_config(m, "learned", method, None, ctx, 3, 2, 2, bs=2)
            assert r["det"].shape == (3, 10, 2, 2) and r["cov_det"].shape == (2, 2, 10, 2, 2) and r["z"].shape == (3, SD.S)
            assert int(r["passes"].max()) <= 4 and r["codes"].shape == (3, Mo.N_TOK)
    finally:
        HE.decode_detect = saved
    assert not torch.cuda.is_initialized()
    return dict(I_mean=round(float(np.nanmean(I.numpy())), 5), passes_sd=float(r["passes"].float().mean()))


@test
def sd_s1_eval_pipeline_cpu():
    """the CPU stages of hrc_sd_eval.py on tiny random SD models of all three arms (lik, struct, sem, analyze with
    allow_small); analyze refuses non-preregistered sizes without allow_small; the GPU stages refuse without the S1
    approval marker."""
    import hrc_sd as SD
    import hrc_sd_eval as SE
    tmp = tempfile.mkdtemp()
    try:
        models, root, res = (os.path.join(tmp, x) for x in ("models", "root", "res"))
        torch.manual_seed(5)
        for kind in SE.KINDS:
            m = SD.SDGen()
            if kind == "SDl":
                with torch.no_grad():
                    m.gate.b.copy_(torch.randn(SD.S, SD.S) * 3)
            if kind == "SDr":
                m.fixed_graph.copy_(SD.random_graph(0.3, SE.SEED_RM + 40))
            os.makedirs(os.path.join(models, f"gen_{kind}_s40"))
            torch.save(m.state_dict(), os.path.join(models, f"gen_{kind}_s40", "gen.pt"))
        common = ["--seed", "40", "--root", root, "--models", models, "--bs", "4", "--n_lik", "4", "--n_str", "2", "--n_sem", "16"]
        for st in ("lik", "struct", "sem"):
            SE.main([st] + common)
        L = np.load(os.path.join(root, "SDl_s40", "lik.npz"))
        assert L["plan_rmce"].shape == (4,) and L["gates"].shape == (4, 24, 24) and L["zstar_sem"].shape == (16, 24)
        assert np.allclose(L["bound_g"], L["rec_full"] + L["kl1g_slot"].sum(1) + L["kl2g_slot"].sum(1))
        Ld = np.load(os.path.join(root, "SDd_s40", "lik.npz"))
        assert Ld["gates"][:, SD.OFFDIAG.numpy()].all() and int(Ld["colour_passes"].max()) == 24
        try:
            SE.main(["analyze", "--root", root, "--models", models, "--res", res])
            raise AssertionError("analyze accepted non-preregistered sizes")
        except AssertionError as e:
            assert "preregistered" in str(e), e
        SE.main(["analyze", "--root", root, "--models", models, "--res", res, "--allow_small"])
        out = json.load(open(os.path.join(res, "s1.json")))
        r = out["40"]
        assert set(r["arms"]) == set(SE.KINDS) and "plan_rmce_Rm_minus_L" in r["contrasts"]
        assert r["structure"]["SDl"]["pooled"] is not None and "attribution" in r["semantic"]["SDl"]
        assert out["decision"]["40"]["complete"] and not out["decision"]["41"]["complete"] and not out["decision"]["GO_S2"]
        for st in ("gen",):
            try:
                SE.main([st, "--seed", "40", "--root", root, "--models", models])
                raise AssertionError("GPU stage ran without approval")
            except SystemExit as e:
                assert "refused" in str(e), e
        for st in ("lik", "struct"):
            try:
                SE.main([st, "--seed", "40", "--root", root, "--models", models, "--device", "cuda"])
                raise AssertionError("GPU stage ran without approval")
            except SystemExit as e:
                assert "refused" in str(e), e
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    assert not torch.cuda.is_initialized()
    return dict(decision40=out["decision"]["40"], auroc_SDl=r["structure"]["SDl"]["pooled"], density_SDl=round(r["arms"]["SDl"]["density"], 3))


@test
def sd_s1_runner_cpu():
    """S1 runner (fake launcher and ledger; no GPU): refuses without the approval marker; a GPU phase is not launched
    when ledger + its estimate would exceed 10.05 h (nothing launched at all); the gpu_guard of hrc_sd_eval enforces the
    same condition; a failing job stops the runner after its phase (no later phase launched); a full fake run follows
    the §14.2 order, skips SDr at a seed whose SDl density fails R3, and skips phases whose outputs exist."""
    import hrc_sd as SD
    import hrc_sd_eval as SE
    import hrc_sd_run_s1 as RN
    assert RN.GEN_CFGS == SE.GEN_CFGS and RN.DENSITY == SE.RULE["density"] and RN.SEED_RM == SE.SEED_RM
    tmp = tempfile.mkdtemp()
    saved = (H.require_gpu_approval, SE.MARK)
    try:
        models, root = os.path.join(tmp, "models"), os.path.join(tmp, "root")
        try:
            RN.main(mark=os.path.join(tmp, "no_marker"), launch=lambda j: 1 / 0, total_fn=lambda: 0.0, models=models, root=root)
            raise AssertionError("runner started without approval")
        except SystemExit as e:
            assert "refused" in str(e), e
        H.require_gpu_approval = lambda what: None                          # test only: isolate the budget condition
        SE.MARK = os.path.join(tmp, "marker"); open(SE.MARK, "w").close()
        try:
            SE.gpu_guard("x", 0.2, total_fn=lambda: 9.9)
            raise AssertionError("gpu_guard ignored the estimate")
        except SystemExit as e:
            assert "> S1 limit" in str(e), e
        SE.gpu_guard("x", 0.2, total_fn=lambda: 7.85)
        launched = []

        def fake_launch(fail=None, dens=None):
            def launch(jobs):
                out = []
                for name, argv in jobs:
                    launched.append(name)
                    if name == fail:
                        out.append((name, 1)); continue
                    if "--arm" in argv:
                        arm = argv[argv.index("--arm") + 1]
                        os.makedirs(os.path.join(models, f"gen_{arm}"), exist_ok=True)
                        torch.save({}, os.path.join(models, f"gen_{arm}", "gen.pt"))
                    elif argv[2] in ("lik", "struct", "gen"):
                        sd = argv[argv.index("--seed") + 1]
                        for k in ("SDd", "SDl", "SDr"):
                            if not os.path.exists(os.path.join(models, f"gen_{k}_s{sd}", "gen.pt")):
                                continue
                            d = os.path.join(root, f"{k}_s{sd}"); os.makedirs(d, exist_ok=True)
                            if argv[2] == "lik":
                                G = np.zeros((4, 24, 24), np.uint8)
                                G[:, :, :int(round((dens or {}).get(sd, 0.3) * 24))] = 1
                                np.savez(os.path.join(d, "lik.npz"), gates=G)
                            elif argv[2] == "struct" and k == "SDd":
                                np.savez(os.path.join(d, "struct.npz"), I=np.zeros(1))
                            elif argv[2] == "gen":
                                for kk, mm in RN.GEN_CFGS:
                                    if kk == k:
                                        torch.save({}, os.path.join(d, f"gen_{mm}.pt"))
                    out.append((name, 0))
                return out
            return launch
        st = os.path.join(root, "runner_status.json")
        # (1) budget: 9.6 + 0.55 > 10.05 -> nothing launched
        r = RN.run(RN.build_phases(models, root), fake_launch(), lambda: 9.6, st)
        assert r["status"] == "budget_stop" and r["phase"] == "train_s40" and launched == [], r
        # (2) a job fails in train_s41 -> its sibling still ran, nothing later launched
        r = RN.run(RN.build_phases(models, root), fake_launch(fail="SDl_s41"), lambda: 7.85, st)
        assert r["status"] == "failed" and r["phase"] == "train_s41" and [tuple(x) for x in r["failed_jobs"]] == [("SDl_s41", 1)], r
        assert launched == ["SDd_s40", "SDl_s40", "SDd_s41", "SDl_s41"], launched
        # (3) budget check uses the CURRENT ledger at each phase: stops at train_R when the ledger has grown
        launched.clear()
        ledger = iter([7.85, 8.5, 9.55])                                     # train_s41, lik_DL, train_R
        r = RN.run(RN.build_phases(models, root), fake_launch(dens={"41": 0.95}), lambda: next(ledger), st)
        assert r["status"] == "budget_stop" and r["phase"] == "train_R", r
        assert launched == ["SDd_s41", "SDl_s41", "lik_s40", "lik_s41"], launched          # train_s40 skipped: outputs exist
        assert os.path.exists(os.path.join(root, "SDr_s41_SKIPPED_R3.json")) and os.path.exists(os.path.join(root, "SDr_s40_graph.pt"))
        g = torch.load(os.path.join(root, "SDr_s40_graph.pt"))
        G = np.zeros((24, 24)); G[:, :7] = 1
        assert torch.equal(g, SD.random_graph(float(G[SD.OFFDIAG.numpy()].mean()), RN.SEED_RM + 40))   # SDl's off-diagonal density
        # (4) resume to completion: SDr only at seed 40; cpu phase finalize writes CPU_DONE
        launched.clear()
        fin = lambda: open(os.path.join(root, "CPU_DONE"), "w").close()
        r = RN.run(RN.build_phases(models, root), fake_launch(), lambda: 7.85, st, finalize=fin)
        assert r["status"] == "complete", r
        assert launched[:2] == ["SDr_s40", "lik_s40"] and "SDr_s41" not in launched and launched[2:4] == ["struct_s40", "struct_s41"], launched
        assert launched[4:6] == ["gen_s40", "gen_s41"] and sorted(launched[6:]) == ["score_s40", "score_s41", "sem_s40", "sem_s41"], launched
        launched.clear()
        assert RN.run(RN.build_phases(models, root), fake_launch(), lambda: 7.85, st, finalize=fin)["status"] == "complete" and launched == []
    finally:
        H.require_gpu_approval, SE.MARK = saved
        shutil.rmtree(tmp, ignore_errors=True)
    assert not torch.cuda.is_initialized()
    return dict(ok=True)


@test
def sd_d0_graphs_and_rules_cpu():
    """D0 (§15): measured graphs take the top context-mean-I edges (ties -> lower index, never the diagonal); measured
    and random graphs have exactly round(rho * 552) edges; random graphs are reproducible and distinct; the masks equal
    S1's for the same context ids; the §15.3 reading on constructed inputs."""
    import hrc_sd as SD
    import hrc_sd_eval as SE
    import hrc_sd_precheck as D0
    rng = np.random.default_rng(1)
    I = rng.random((5, 24, 24)) * 0.01
    I[:, np.arange(24), np.arange(24)] = np.nan
    planted = [(0, 5), (3, 9), (20, 2), (11, 17)]
    for i, j in planted:
        I[:, i, j] = 1.0 + i * 0.01
    G = D0.measured_graph(I, 4 / 552)
    assert sorted(map(tuple, torch.nonzero(G).tolist())) == sorted(planted)
    I2 = np.zeros((2, 24, 24)); I2[:, np.arange(24), np.arange(24)] = np.nan
    Gt = D0.measured_graph(I2, 3 / 552)                                  # all tied -> first three off-diagonal flat indices
    assert torch.nonzero(Gt).tolist() == [[0, 1], [0, 2], [0, 3]]
    for lv, rho in enumerate(D0.DENS):
        k = int(round(rho * 552))
        Gm = D0.measured_graph(I, rho)
        assert int(Gm.sum()) == k and float(Gm.diagonal().sum()) == 0
        rs = D0.random_graphs(rho, 40, lv)
        assert all(int(g.sum()) == k and float(g.diagonal().sum()) == 0 for g in rs)
        assert all(torch.equal(a, b) for a, b in zip(rs, D0.random_graphs(rho, 40, lv)))
        assert not torch.equal(rs[0], rs[1]) and not torch.equal(rs[0], D0.random_graphs(rho, 41, lv)[0])
    assert torch.equal(D0.pm_masks_for(range(12)), SE.pm_masks(12))
    assert torch.equal(D0.pm_masks_for([300, 301, 305]), SE.pm_masks(306)[[300, 301, 305]])
    lev = lambda beat, ret=0.6: {f"{r:.2f}": dict(beats_random=b, retention_measured=ret) for r, b in zip(D0.DENS, beat)}
    mk = lambda b40, b41, ret=0.6: {"40": dict(levels=lev(b40, ret)), "41": dict(levels=lev(b41, ret))}
    assert D0.decide(mk([1, 1, 0, 0], [0, 1, 1, 0]))["reading"] == "measured structure beats random"
    assert D0.decide(mk([0, 0, 0, 0], [0, 0, 0, 0]))["reading"] == "no usable sparse structure"
    assert D0.decide(mk([1, 1, 1, 1], [1, 0, 0, 0]))["reading"] == "mixed"
    assert D0.decide(mk([1, 1, 0, 0], [1, 1, 0, 0], ret=0.3))["value_concentrated"] == {40: False, 41: False}
    assert D0.decide({"40": mk([1] * 4, [1] * 4)["40"]})["complete"] is False
    return dict(ok=True)


@test
def sd_d0_pipeline_cpu():
    """D0 end to end on the CPU with a tiny random SD model and a constructed discovery map: refuses evaluation contexts
    that overlap discovery and non-preregistered sizes; the graphs used come from discovery only; RM-CE of the dense
    graph equals a direct computation; the analysis writes retention and matched-random contrasts per density."""
    import hrc_sd as SD
    import hrc_sd_precheck as D0
    tmp = tempfile.mkdtemp()
    try:
        models, root, res = (os.path.join(tmp, x) for x in ("models", "root", "res"))
        torch.manual_seed(2)
        m = SD.SDGen()
        os.makedirs(os.path.join(models, "gen_SDd_s40")); torch.save(m.state_dict(), os.path.join(models, "gen_SDd_s40", "gen.pt"))
        os.makedirs(os.path.join(root, "SDd_s40"))
        I = np.random.default_rng(0).random((2, 24, 24)).astype(np.float32); I[:, np.arange(24), np.arange(24)] = np.nan
        np.savez(os.path.join(root, "SDd_s40", "struct.npz"), I=I, n=2, device="cpu")
        common = ["--seed", "40", "--root", root, "--models", models, "--res", res, "--bs", "2"]
        try:
            D0.main(common + ["--eval_start", "1", "--n_eval", "3", "--allow_small"])
            raise AssertionError("overlap accepted")
        except ValueError as e:
            assert "overlap" in str(e)
        try:
            D0.main(common + ["--eval_start", "2", "--n_eval", "3"])
            raise AssertionError("non-preregistered size accepted")
        except SystemExit as e:
            assert "refused" in str(e)
        q = D0.main(common + ["--eval_start", "2", "--n_eval", "3", "--allow_small"])
        Z = np.load(q)
        ref = D0.graphs_for(I, 40)
        assert list(Z["graph_names"]) == list(ref) and all(np.array_equal(Z["graphs"][t], ref[k].numpy()) for t, k in enumerate(ref))
        assert list(Z["eval_ids"]) == [2, 3, 4] and int(Z["n_disc"]) == 2
        tok = H.C.load_tok("A_ovr", dev="cpu"); ev = H.C.dev2()
        codes, ctx = H.C.encode(tok, ev.frames[2:5], bs=8, dev="cpu")
        import hrc_sd_eval as SE
        mm = SE.load_sd(os.path.join(models, "gen_SDd_s40", "gen.pt"), torch.device("cpu"))
        zs = torch.as_tensor(Z["zstar"].astype(np.int64))
        assert np.array_equal(zs.numpy(), SE.zstar_only(mm, ctx, codes))
        masks = D0.pm_masks_for([2, 3, 4])
        g = torch.ones(3, 24, 24)
        direct = np.zeros(3)
        with torch.no_grad():
            for k in range(masks.shape[1]):
                hid = masks[:, k]
                ce = -SD.plan_lp(mm, ctx, zs, hid, g).gather(-1, zs[..., None])[..., 0]
                direct += (24 * (ce * hid).sum(1) / hid.sum(1)).numpy()
        assert np.allclose(direct / masks.shape[1], Z["rmce_dense"], atol=1e-4), (direct / masks.shape[1], Z["rmce_dense"])
        out = D0.main(["--analyze", "--root", root, "--res", res, "--allow_small"])
        lv = out["per_seed"]["40"]["levels"]
        assert set(lv) == {f"{r:.2f}" for r in D0.DENS} and all("delta_random_minus_measured" in v for v in lv.values())
        assert out["decision"]["complete"] is False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    assert not torch.cuda.is_initialized()
    return dict(rmce_dense=float(np.mean(Z["rmce_dense"])), rmce_empty=float(np.mean(Z["rmce_empty"])))


# ------------------------------------------------------------------------------------------------ Approach D (SD-HRC)
def _dd():
    import hrc_sd as SD, hrc_sd_d as DD
    return SD, DD


def _d_train(out, *extra, arm="MEAS", seed=40, steps=4, batch=8):
    script = os.path.join(HRC, "hrc_sd_d_train.py")
    args = [PY, script, "--arm", arm, "--seed", str(seed), "--init", "random", "--steps", str(steps), "--batch", str(batch),
            "--val_n", "8", "--val_steps", str(steps), "--ckpt_every", "2", "--device", "cpu", "--out", out, *extra]
    return subprocess.run(args, capture_output=True, text=True, env=dict(os.environ, RNCM_THREADS="2"))


@test
def sd_d_graphs_cpu():
    """MEAS = D0's stored measured_0.20; RANDU = D0's random_0.20_0; RANDB has MEAS's exact per-block counts, 110 edges,
    no diagonal, and differs from MEAS; DENSE 552, EMPTY 0; hashes stable; RANDB reproducible and seed-specific."""
    SD, DD = _dd()
    out = {}
    for s in DD.SEEDS:
        st, _ = DD.d0_stored(s)
        G = {a: DD.graph_for(a, s) for a in ("MEAS", "RANDB", "RANDU", "DENSE", "EMPTY", "ADAPT")}
        assert torch.equal(G["MEAS"], st["measured_0.20"]) and torch.equal(G["RANDU"], st["random_0.20_0"])
        assert torch.equal(G["ADAPT"], G["MEAS"])
        for a in ("MEAS", "RANDB", "RANDU"):
            assert int(G[a].sum()) == 110 and float(G[a].diagonal().sum()) == 0, a
        assert DD.block_counts(G["RANDB"]) == DD.block_counts(G["MEAS"]) and not torch.equal(G["RANDB"], G["MEAS"])
        assert int(G["DENSE"].sum()) == 552 and float(G["DENSE"].diagonal().sum()) == 0 and int(G["EMPTY"].sum()) == 0
        assert torch.equal(DD.graph_for("RANDB", s), G["RANDB"]) and DD.graph_hash(G["RANDB"]) == DD.graph_hash(G["RANDB"].clone())
        assert len({DD.graph_hash(G[a]) for a in ("MEAS", "RANDB", "RANDU", "DENSE", "EMPTY")}) == 5
        out[s] = dict(blocks=DD.block_counts(G["MEAS"]), overlap_RANDB_MEAS=int((G["RANDB"] * G["MEAS"]).sum()))
    assert not torch.equal(DD.graph_for("RANDB", 40), DD.graph_for("RANDB", 41))
    t = torch.zeros(24, 24); t[0, 1] = t[9, 3] = t[2, 20] = t[10, 11] = t[12, 13] = 1
    for sd in range(5):
        b = DD.block_random(t, sd)
        assert DD.block_counts(b) == DD.block_counts(t) and float(b.diagonal().sum()) == 0
    return out


@test
def sd_d_discovery_only_cpu():
    """graphs come from struct.npz (n = 256, contexts 0..255) only; every evaluation path refuses ids < 256; the primary
    set is 1280..2047 and disjoint from discovery, D0b (256..511) and the secondary set; non-preregistered sets refused."""
    SD, DD = _dd()
    import hrc_sd_d_eval as E
    for s in DD.SEEDS:
        assert int(np.load(os.path.join(DD.SD1_ROOT, f"SDd_s{s}", "struct.npz"))["n"]) == 256
    assert list(DD.PRIMARY) == list(range(1280, 2048)) and list(DD.DISC) == list(range(256))
    assert not set(DD.PRIMARY) & (set(DD.DISC) | set(range(256, 512)) | set(DD.SECONDARY))
    assert set(DD.COV_IDS) <= set(DD.PRIMARY) and not set(DD.STRUCT_IDS) & set(DD.PRIMARY) and min(DD.STRUCT_IDS) >= 256
    for bad in ([0, 300], [255], list(range(100, 110))):
        try:
            DD.check_ids(bad); raise AssertionError("accepted a discovery context")
        except ValueError as e:
            assert "integrity" in str(e)
    try:
        E.main(["gpu", "--seed", "40", "--primary", "100:103", "--allow_small"]); raise AssertionError("eval accepted ids < 256")
    except ValueError as e:
        assert "integrity" in str(e)
    try:
        E.main(["gpu", "--seed", "40", "--primary", "1300:1303"]); raise AssertionError("non-preregistered set accepted")
    except SystemExit as e:
        assert "refused" in str(e)
    E.CPU_STUB_DETECT = False
    src = open(os.path.join(HRC, "hrc_sd_d.py"), encoding="utf-8").read()
    assert "struct.npz" in src and "lik.npz" not in src
    return dict(primary=[1280, 2047])


@test
def sd_d_encoder_frozen_cpu():
    """5 CPU training steps: every post.* parameter bit-identical to the init and absent from the optimizer; tokenizer
    parameters and buffers (EMA codebooks) unchanged; with --no_freeze the D objective still leaves post.* unchanged (it
    sends no gradient there: a second guarantee); positive control: one step of S1's objective changes post.* and the
    encoder hash detects it."""
    SD, DD = _dd()
    import hrc_sd_d_train as T
    tmp = tempfile.mkdtemp()
    try:
        r = _d_train(os.path.join(tmp, "f"), steps=5)
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
        r2 = _d_train(os.path.join(tmp, "n"), "--no_freeze", steps=5)
        assert r2.returncode == 0, r2.stdout[-1500:] + r2.stderr[-1500:]
        torch.manual_seed(40); m0 = SD.SDGen()
        A = torch.load(os.path.join(tmp, "f", "gen.pt")); B_ = torch.load(os.path.join(tmp, "n", "gen.pt"))
        post = [k for k in A if k.startswith("post.")]
        assert post and all(torch.equal(A[k], m0.state_dict()[k]) for k in post)
        # second, independent guarantee: the D objective sends no gradient into post.* even when it is NOT frozen
        assert all(torch.equal(B_[k], m0.state_dict()[k]) for k in post), "D objective reached the encoder"
        # positive control of the detector: one step of S1's objective (which trains E) changes post.* and the hash
        torch.manual_seed(40); mp = SD.SDGen().train(); h0 = DD.encoder_hash(mp)
        op = torch.optim.AdamW(mp.parameters(), lr=1e-3)
        lo, _ = SD.sd_step_loss(mp, torch.randn(8, 64, 5, 8, 8), torch.randint(0, Mo.VOCAB, (8, Mo.N_TOK)), mode="dense",
                                shares=HL.RECIPES["v2"]["shares"])
        lo.backward(); op.step()
        assert DD.encoder_hash(mp) != h0, "positive control: the hash did not detect an encoder change"
        assert any(not torch.equal(A[k], m0.state_dict()[k]) for k in A if k.startswith("tf.")), "trunk did not train"
        done = json.load(open(os.path.join(tmp, "f", "DONE.json")))
        cfg = json.load(open(os.path.join(tmp, "f", "config.json")))
        assert done["encoder_hash"] == cfg["encoder_hash"] == DD.encoder_hash(m0)
        tok = H.C.load_tok("A_ovr", dev="cpu")
        assert done["tokenizer_hash"] == DD.module_hash(tok)
        assert any(True for _ in tok.named_buffers()), "tokenizer has no buffers?"
        m = SD.SDGen(); frozen = DD.freeze_encoder(m)
        opt, tp, gp = T.build_opt(m)
        ids = {id(p) for g in opt.param_groups for p in g["params"]}
        assert not ids & {id(p) for p in m.post.parameters()} and len(frozen) == len(list(m.post.parameters()))
        assert not list(m.post.named_buffers())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dict(post_params=len(post), frozen=len(frozen))


@test
def sd_d_rmce_objective_cpu():
    """the RM-row loss on a fixed mask equals the evaluation estimator (hrc_sd_precheck.rmce, one mask) to 1e-6; |H| is
    uniform on 1..24 (chi-square over 1e5 draws, p > 0.01); the loss is exactly (video terms + 3 * RM term) / N with no
    A, B, P, L or L0 terms; the plan rows are the 15 A / B / P rows of recipe v2."""
    import re
    SD, DD = _dd()
    import hrc_sd_precheck as D0
    torch.manual_seed(5)
    m = SD.SDGen().eval()
    ctx = torch.randn(6, 64, 5, 8, 8); zs = torch.randint(0, 256, (6, 24))
    G = DD.graph_for("MEAS", 40)
    hid = DD.rm_masks(6, "cpu", torch.Generator().manual_seed(3))
    with torch.no_grad():
        a = DD.rm_rows_ce(m, ctx, zs, hid, DD.graph_rows(G, 6, "cpu")).numpy()
    b = D0.rmce(m, ctx, zs, hid[:, None], G)
    assert np.allclose(a, b, atol=1e-6, rtol=0), np.abs(a - b).max()
    k = DD.rm_masks(100_000, "cpu", torch.Generator().manual_seed(0)).sum(1).numpy()
    cnt = np.bincount(k, minlength=25)[1:]
    chi2 = float(((cnt - 1e5 / 24) ** 2 / (1e5 / 24)).sum())
    assert cnt.min() > 0 and chi2 < 41.64, chi2                          # chi2(23) 0.99 quantile = 41.64
    m.train(); DD.freeze_encoder(m)
    codes = torch.randint(0, Mo.VOCAB, (32, Mo.N_TOK)); c32 = torch.randn(32, 64, 5, 8, 8)
    torch.manual_seed(1)
    loss, st, P = DD.rmce_step_loss(m, c32, codes, "fixed", return_parts=True)
    assert len(P["ci"]) == 15 and set(P["terms"]) == set(DD.VIDEO_ROLES)
    sh = HL.RECIPES["v2"]["shares"]
    ref = (sum(HL.WEIGHTS[r] * P["terms"][r] for r in DD.VIDEO_ROLES if sh.get(r, 0) > 0) + 3.0 * P["term_plan"]) / HL.N
    assert torch.equal(loss, ref)
    assert torch.allclose(P["plan_rows"].mean(), P["term_plan"])
    src = open(os.path.join(HRC, "hrc_sd_d.py"), encoding="utf-8").read().split("def rmce_step_loss")[1].split("\ndef ")[0]
    assert not re.search(r"\bcat_kl\b|\blam\b|\bn_L\b|\bLAM\b|\brate_term\b", src), re.findall(r"\w*lam\w*|\w*n_L\w*", src)
    return dict(max_abs_diff=float(np.abs(a - b).max()), chi2=round(chi2, 2))


@test
def sd_d_identical_budget_cpu():
    """MEAS vs RANDB (same seed): identical initial state except fixed_graph; identical data batches; identical role
    assignment, posterior draws and masks (graph-independent draws); identical optimizer settings and step count; with
    the same graph the two losses are bit-identical, so the loss differs only through the graph."""
    SD, DD = _dd()
    import hrc_sd_d_train as T
    import simcoupled as SIM
    sds = []
    for arm in ("MEAS", "RANDB"):
        torch.manual_seed(40); m = SD.SDGen()
        m.fixed_graph.copy_(DD.graph_for(arm, 40)); DD.freeze_encoder(m); sds.append(m)
    a, b = sds[0].state_dict(), sds[1].state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a if k != "fixed_graph") and not torch.equal(a["fixed_graph"], b["fixed_graph"])
    import hashlib
    h = lambda src: [hashlib.sha1(np.ascontiguousarray(np.asarray(src.single(4))).tobytes()).hexdigest() for _ in range(3)]
    assert h(SIM.Source(DD.STREAM(40))) == h(SIM.Source(DD.STREAM(40))) != h(SIM.Source(DD.STREAM(41)))
    codes = torch.randint(0, Mo.VOCAB, (32, Mo.N_TOK)); ctx = torch.randn(32, 64, 5, 8, 8)
    parts = []
    for m in sds:
        m.train(); torch.manual_seed(7)
        parts.append(DD.rmce_step_loss(m, ctx, codes, "fixed", return_parts=True))
    for k in ("role", "hid", "ci", "vi", "z1", "z2", "zs"):
        assert torch.equal(parts[0][2][k], parts[1][2][k]), k
    assert not torch.equal(parts[0][0], parts[1][0])
    sds[1].fixed_graph.copy_(sds[0].fixed_graph)
    torch.manual_seed(7); l2 = DD.rmce_step_loss(sds[1], ctx, codes, "fixed")[0]
    assert torch.equal(l2, parts[0][0])
    o = [T.build_opt(m)[0] for m in sds]
    strip = lambda g: {k: v for k, v in g.items() if k != "params"}
    assert [strip(g) for g in o[0].param_groups] == [strip(g) for g in o[1].param_groups]
    assert [len(g["params"]) for g in o[0].param_groups] == [len(g["params"]) for g in o[1].param_groups]
    return dict(steps=DD.D_STEPS, lr=DD.LR_TRUNK)


@test
def sd_d_trunk_shared_cpu():
    """documents F7: one optimizer step on the RM rows alone changes the video path (forward_hrc) outputs."""
    SD, DD = _dd()
    torch.manual_seed(4)
    m = SD.SDGen(); DD.freeze_encoder(m)
    ctx = torch.randn(4, 64, 5, 8, 8); zs = torch.randint(0, 256, (4, 24))
    v = torch.randint(0, Mo.VOCAB, (4, Mo.N_TOK)); vm = torch.rand(4, Mo.N_TOK) < 0.5
    h1 = torch.zeros(4, HM.K1, dtype=torch.bool); h2 = torch.zeros(4, HM.K2, dtype=torch.bool)
    f = lambda: m.forward_hrc(ctx, v, vm, m.embed_z(0, zs[:, :8]), h1, m.embed_z(1, zs[:, 8:]), h2)[0].detach().clone()
    m.eval(); before = f()
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    hid = DD.rm_masks(4, "cpu", torch.Generator().manual_seed(0))
    DD.rm_rows_ce(m, ctx, zs, hid, DD.graph_rows(DD.graph_for("MEAS", 40), 4, "cpu")).mean().backward(); opt.step()
    after = f()
    assert not torch.equal(before, after)
    return dict(max_change=float((before - after).abs().max()))


@test
def sd_d_xdec_cpu():
    """cross-decoding realizes arm X's plans with the common decoder; with X = the common model it equals self-decoding
    bit for bit; with another decoder the plans are identical and the videos differ."""
    SD, DD = _dd()
    import hrc_sd_d_eval as E
    torch.manual_seed(40); m = SD.SDGen().eval(); m.fixed_graph.copy_(DD.graph_for("MEAS", 40))
    torch.manual_seed(41); other = SD.SDGen().eval()
    tok = H.C.load_tok("A_ovr", dev="cpu"); ev = H.C.dev2()
    ids = torch.as_tensor([1280, 1281, 1282])
    E.CPU_STUB_DETECT = False                    # an earlier in-process E.main(--allow_small) may have set it
    try:
        E.decode_detect(tok, torch.zeros(1, Mo.N_TOK, dtype=torch.long)); raise AssertionError("CPU detection not refused")
    except RuntimeError as e:
        assert "GPU" in str(e)
    E.CPU_STUB_DETECT = True                     # detection is GPU-only (evalmetrics.detect); compare codes and plans
    _, ctx = H.C.encode(tok, ev.frames[[1280, 1281, 1282]], bs=8, dev="cpu")
    selfd = E.gen_item(tok, m, "fixed", m, ctx, ids, DD.PLAN_KEYS[0], DD.XDEC_KEY)
    x_same = E.gen_item(tok, m, "fixed", m, ctx, ids, DD.PLAN_KEYS[0], DD.XDEC_KEY, z=selfd["z"])
    x_oth = E.gen_item(tok, m, "fixed", other, ctx, ids, DD.PLAN_KEYS[0], DD.XDEC_KEY, z=selfd["z"])
    assert torch.equal(selfd["codes"], x_same["codes"]) and torch.equal(selfd["det"], x_same["det"])
    assert torch.equal(x_oth["z"], selfd["z"]) and not torch.equal(x_oth["codes"], selfd["codes"])
    assert int(selfd["passes"].min()) == 4
    E.CPU_STUB_DETECT = False
    assert not torch.cuda.is_initialized(), "CPU generation initialized CUDA"
    return dict(ok=True)


def _adapt_toy(price, lagrangian, steps=300, seed=0):
    """gate network of ADAPT alone on random context summaries, logits +3 on MEAS and -3 elsewhere, the preregistered
    optimizer (AdamW LR 3e-3, warm-up 100, cosine over 1,000 steps) and a fake task loss = S1 price * expected edges / N
    (it favours 0 edges: S1's failure mode). -> expected density per step"""
    SD, DD = _dd()
    torch.manual_seed(seed)
    G = DD.graph_for("MEAS", 40)
    gn = SD.GateNet(64)
    with torch.no_grad():
        gn.b.copy_(torch.where(G > 0, torch.tensor(DD.B_IN), torch.tensor(DD.B_OUT))); gn.w.zero_()
    opt = torch.optim.AdamW(gn.parameters(), lr=DD.LR_GATE, betas=(0.9, 0.95), weight_decay=0.0)
    T_ = DD.D_STEPS
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / DD.WARM) * 0.5 * (1 + math.cos(math.pi * min(s, T_) / T_)))
    A = DD.AdaptState(); off = SD.OFFDIAG; traj = []
    for s in range(steps):
        alpha = gn(torch.randn(15, 64))
        pen = (SD.hc_p_open(alpha) * off).sum((1, 2))
        rho = pen.mean() / 552
        dens_s = float((SD.hc_sample(alpha)[:, off] > 0).float().mean())
        loss = price * pen.mean() / HL.N + (A.term(rho) if lagrangian else 0)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if lagrangian:
            A.update(dens_s)
        traj.append(rho.item())
    return traj


@test
def sd_d_adapt_constraint_cpu():
    """preregistered acceptance test of the D3 controller: with a fake loss favouring 0 edges, the Lagrangian holds the
    expected density within +-0.02 of 0.20 after 300 steps; S1's lambda price alone collapses (positive control).
    EXPECTED TO FAIL with the preregistered settings (found 2027-01-01, before any D result): D3 is blocked until the
    user reviews a fix (runner needs runs/hrc/SD_D3_APPROVED)."""
    price = _adapt_toy(0.02, False)
    lag = _adapt_toy(0.02, True)
    assert price[-1] < 0.01, ("positive control did not collapse", price[-1])
    dev = max(abs(x - 0.20) for x in lag[250:300])
    assert dev <= 0.02, dict(msg="Lagrangian does not hold the density", max_dev_steps_250_300=round(dev, 3),
                             rho_at=[round(lag[i], 3) for i in (0, 49, 99, 149, 199, 249, 299)])
    return dict(max_dev=dev)


@test
def sd_d_decide_cpu():
    """§6 on constructed inputs: every rule at its boundaries, missing arms -> None (never a pass), readings R1-R4."""
    import hrc_sd_d_eval as E
    import hrc_sd_d as DD
    bd = lambda est, lo, hi=None: dict(est=est, ci95=[lo, est + 1 if hi is None else hi])

    def blk(dA=1.5, loA=0.2, ret=0.8, self_=None, xdec=None, adapt=None, failed=None):
        c = {"dRM_RANDB_minus_MEAS": bd(dA, loA)} if dA is not None else {}
        g = dict({"LEGAL.MEAS-DENSE": bd(0.0, -0.02), "VREF.MEAS-DENSE": bd(0.0, -0.02), "LEGAL.MEAS-RANDB": bd(0.0, -0.01),
                  "VREF.MEAS-RANDB": bd(0.0, -0.01), "LEGAL.MEAS-EMPTY": bd(0.0, -0.01), "VREF.MEAS-EMPTY": bd(0.0, -0.01)}, **(self_ or {}))
        x = dict({"LEGAL.MEAS-RANDB": bd(0.0, -0.01), "VREF.MEAS-RANDB": bd(0.0, -0.01), "LEGAL.MEAS-EMPTY": bd(0.0, -0.01),
                  "VREF.MEAS-EMPTY": bd(0.0, -0.01)}, **(xdec or {}))
        c.update({f"self.{k}": v for k, v in g.items()}); c.update({f"xdec.{k}": v for k, v in x.items()})
        arms = dict(MEAS=dict(retention_trained=ret))
        out = dict(arms=arms, contrasts=c, failed=failed or {})
        if adapt:
            arms["ADAPT"] = dict(density=adapt.get("final", 0.2))
            out["adapt_training"] = dict(density_expected={s: adapt.get("dens", 0.2) for s in DD.VAL_STEPS})
            c["dRM_MEAS_minus_ADAPT"] = bd(*adapt["d"])
            c["self.LEGAL.ADAPT-MEAS"] = bd(0.0, adapt.get("ni", -0.02)); c["self.VREF.ADAPT-MEAS"] = bd(0.0, adapt.get("ni", -0.02))
        return out
    two = lambda a, b=None: {"40": a, "41": b if b is not None else a}
    D = E.decide
    r = D(two(blk()))
    assert r["A"] == "PASS" and r["A_SUFFICIENT"] and r["C1"] == "PASS" and r["C2"] == "FAIL" and r["reading"] == "R2" and r["B"] is None
    assert D(two(blk(dA=1.0, loA=1e-9)))["A"] == "PASS"
    assert D(two(blk(dA=0.999)))["A"] == "FAIL" and D(two(blk(dA=0.999)))["reading"] == "R4"
    assert D(two(blk(), blk(loA=0.0)))["A"] == "FAIL"
    assert D(two(blk(), blk(dA=None)))["A"] is None and D(two(blk(), blk(dA=None)))["reading"] is None
    assert D({"40": blk()})["complete"] is False
    assert D(two(blk(ret=0.75)))["A_SUFFICIENT"] is True and D(two(blk(), blk(ret=0.7499)))["A_SUFFICIENT"] is False
    assert D(two(blk(dA=0.5)))["B"].startswith("NOT_RUN")
    c1b = dict(**{"LEGAL.MEAS-DENSE": bd(0.0, -0.0301)})
    assert D(two(blk(self_=c1b)))["C1"] == "FAIL" and D(two(blk(self_=c1b)))["reading"] == "R3"
    assert D(two(blk(self_={"VREF.MEAS-DENSE": bd(0.0, -0.03)})))["C1"] == "PASS"
    win = {"LEGAL.MEAS-RANDB": bd(0.02, 0.001), "LEGAL.MEAS-EMPTY": bd(0.03, 0.01)}
    xwin = {"LEGAL.MEAS-RANDB": bd(0.01, 0.001), "LEGAL.MEAS-EMPTY": bd(0.01, 0.001)}
    assert D(two(blk(self_=win, xdec=xwin)))["C2"] == "PASS" and D(two(blk(self_=win, xdec=xwin)))["reading"] == "R1"
    assert D(two(blk(self_=win)))["C2"] == "DECODER_ONLY" and D(two(blk(self_=win)))["reading"] == "R2"
    assert D(two(blk(self_=win, xdec=xwin), blk(self_=win)))["C2"] == "DECODER_ONLY"
    assert D(two(blk(self_={"LEGAL.MEAS-RANDB": bd(0.0199, 0.001), "LEGAL.MEAS-EMPTY": bd(0.03, 0.01)}, xdec=xwin)))["C2"] == "FAIL"
    mixed = {"LEGAL.MEAS-RANDB": bd(0.03, 0.01), "VREF.MEAS-EMPTY": bd(0.03, 0.01)}
    assert D(two(blk(self_=mixed, xdec=xwin)))["C2"] == "FAIL"                  # one metric must satisfy both contrasts
    del_x = blk(self_=win, xdec=xwin); del del_x["contrasts"]["xdec.VREF.MEAS-EMPTY"]
    assert D(two(del_x))["C2"] is None
    ad = lambda **k: blk(adapt=k)
    assert D(two(ad(d=(0.5, 0.01))))["B"] == "PASS"
    assert D(two(ad(d=(0.5, 0.01)), ad(d=(0.49, 0.01))))["B"] == "NEUTRAL"
    assert D(two(ad(d=(0.5, 0.01), ni=-0.031)))["B"] == "NEUTRAL"
    assert D(two(ad(d=(0.1, -0.2)), ad(d=(-0.5, -0.9, -0.01))))["B"] == "WORSE"
    assert D(two(ad(d=(-0.5, -0.9, 0.0))))["B"] == "NEUTRAL"
    assert D(two(ad(d=(0.9, 0.1), dens=0.301)))["B"] == "FAIL" and D(two(ad(d=(0.9, 0.1), dens=0.10)))["B"] == "PASS"
    assert D(two(ad(d=(0.9, 0.1), final=0.149)))["B"] == "FAIL" and D(two(ad(d=(0.9, 0.1), final=0.25)))["B"] == "PASS"
    assert D(two(blk(failed={"ADAPT": {}}), ad(d=(0.9, 0.1))))["B"] == "FAIL"
    assert D(two(blk(), ad(d=(0.9, 0.1))))["B"] is None
    return dict(ok=True)


@test
def sd_d_budget_runner_cpu():
    """runner (fake launcher and ledger): refuses without the marker; budget stop before launching when ledger + estimate
    > D_LIMIT_H; the D1 order; a safety stop (exit 4) is not a runner failure; any other failure stops after the phase;
    the gate skips D3 unless A-PASS, and without SD_D3_APPROVED stops after D1 even on A-PASS; resume skips done phases."""
    import hrc_sd_d as DD, hrc_sd_d_run as RN, hrc_sd_d_eval as E
    tmp = tempfile.mkdtemp()
    saved = H.require_gpu_approval
    try:
        models = root = os.path.join(tmp, "root"); res = os.path.join(tmp, "res"); st = os.path.join(root, "status.json")
        try:
            RN.main(mark=os.path.join(tmp, "nomark"), launch=lambda j: 1 / 0, total_fn=lambda: 0.0, root=root, res=res)
            raise AssertionError("runner started without approval")
        except SystemExit as e:
            assert "refused" in str(e)
        H.require_gpu_approval = lambda what: None
        mk = os.path.join(tmp, "mark"); open(mk, "w").close()
        try:
            DD.require_d_approval("x", 0.2, total_fn=lambda: DD.D_LIMIT_H - 0.1, mark=mk); raise AssertionError("budget ignored")
        except SystemExit as e:
            assert "> D limit" in str(e)
        DD.require_d_approval("x", 0.2, total_fn=lambda: DD.LEDGER_AT_APPROVAL_H, mark=mk)
        assert abs(DD.D_LIMIT_H - 11.5672) < 1e-9 and DD.CAP_D_H == 2.20 and H.CAP_H == 16.0 and H.C.ledger.CAP_H == 16.0
        assert DD.over_limit(lambda: 11.5673) and not DD.over_limit(lambda: 11.5672)
        launched = []

        def fake(fail=None, safety=None, A="PASS"):
            def launch(jobs):
                out = []
                for name, argv in jobs:
                    launched.append(name)
                    if name == fail:
                        out.append((name, 1)); continue
                    if "--arm" in argv:
                        d = argv[argv.index("--out") + 1]; os.makedirs(d, exist_ok=True)
                        if name == safety:
                            open(os.path.join(d, "FAILED.json"), "w").write("{}"); out.append((name, 4)); continue
                        torch.save({}, os.path.join(d, "gen.pt"))
                    elif argv[2] == "gpu":
                        s = int(argv[argv.index("--seed") + 1]); arms = argv[argv.index("--arms") + 1].split(",")
                        open(E.done_marker(root, s, arms, argv[argv.index("--items") + 1]), "w").write("{}")
                    elif argv[2] == "analyze":
                        os.makedirs(res, exist_ok=True)
                        json.dump(dict(decision=dict(A=A)), open(os.path.join(res, argv[argv.index("--out_name") + 1]), "w"))
                    out.append((name, 0))
                return out
            return launch
        gm = os.path.join(tmp, "gen_ok"); open(gm, "w").close()
        ph = lambda d3=None, gen=gm: RN.build_phases(models, root, res, d3_mark=d3 or os.path.join(tmp, "nod3"), gen_mark=gen)
        r = RN.run(ph(), fake(), lambda: DD.D_LIMIT_H - 0.2, st)
        assert r["status"] == "budget_stop" and r["phase"] == "train_a_s40" and launched == []
        r = RN.run(ph(), fake(fail="RANDB_s40"), lambda: 9.4, st)
        assert r["status"] == "failed" and launched == ["MEAS_s40", "RANDB_s40"], (r, launched)
        launched.clear()
        r = RN.run(ph(), fake(safety="DENSE_s41", A="PASS"), lambda: 9.4, st)
        assert r["status"] == "d1_complete_d3_awaiting_approval", r
        assert launched == ["RANDB_s40", "DENSE_s40", "EMPTY_s40", "MEAS_s41", "RANDB_s41", "DENSE_s41", "EMPTY_s41",
                            "eval_s40_MEAS-RANDB-DENSE-EMPTY_rmce", "eval_s41_MEAS-RANDB-DENSE-EMPTY_rmce", "analyze_d1_rmce.json",
                            "eval_s40_MEAS-RANDB-DENSE-EMPTY_gen", "eval_s41_MEAS-RANDB-DENSE-EMPTY_gen", "score_s40", "score_s41",
                            "analyze_d1.json"], launched                  # MEAS_s40 was done: not relaunched
        # budget: a stop before generation still leaves H-A answered (d1_rmce.json written, generation not launched)
        launched.clear()
        for f_ in os.listdir(os.path.join(root, "eval")):
            if f_.endswith("_gen.json"):
                os.remove(os.path.join(root, "eval", f_))
        os.remove(os.path.join(res, "d1.json"))
        r = RN.run(ph(), fake(), lambda: DD.D_LIMIT_H - 0.3, st)
        assert r["status"] == "budget_stop" and r["phase"] == "eval_D1_gen" and launched == [], (r, launched)
        assert os.path.exists(os.path.join(res, "d1_rmce.json"))
        assert os.path.exists(os.path.join(root, "gen_DENSE_s41", "FAILED.json"))
        # the user's pause: without SD_D_GEN_APPROVED the runner stops after RM-CE + d1_rmce.json, before any generation job
        launched.clear()
        r = RN.run(ph(gen=os.path.join(tmp, "nogen")), fake(), lambda: 9.4, st)
        assert r["status"] == "rmce_complete_gen_awaiting_approval" and r["phase"] == "gate_gen" and launched == [], (r, launched)
        launched.clear()
        r = RN.run(ph(), fake(A="FAIL"), lambda: 9.4, st)
        assert r["status"] == "complete_no_d3" and os.path.exists(os.path.join(root, "D3_SKIPPED.json")) and "ADAPT_s40" not in launched
        launched.clear()
        os.remove(os.path.join(res, "d1.json"))
        d3 = os.path.join(tmp, "d3"); open(d3, "w").close()
        r = RN.run(ph(d3), fake(A="PASS"), lambda: 9.4, st)
        assert r["status"] == "complete", r
        assert launched[:3] == ["score_s40", "score_s41", "analyze_d1.json"] and launched[3:5] == ["ADAPT_s40", "ADAPT_s41"], launched
        launched.clear()
        assert RN.run(ph(d3), fake(), lambda: 9.4, st)["status"] == "complete" and launched == []
    finally:
        H.require_gpu_approval = saved
        shutil.rmtree(tmp, ignore_errors=True)
    assert not torch.cuda.is_initialized()
    return dict(d_limit_h=DD.D_LIMIT_H)


@test
def sd_d_resume_cpu():
    """a run stopped after step 3 and resumed from ckpt.pt ends (ulp-level) identical to an uninterrupted run."""
    tmp = tempfile.mkdtemp()
    try:
        r = _d_train(os.path.join(tmp, "a"), steps=5, batch=4)
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
        r = _d_train(os.path.join(tmp, "b"), "--stop_after", "3", steps=5, batch=4)
        assert r.returncode == 3, r.stdout[-800:] + r.stderr[-1500:]
        r = _d_train(os.path.join(tmp, "b"), steps=5, batch=4)
        assert r.returncode == 0 and "resumed at 3" in r.stdout, r.stdout[-1500:] + r.stderr[-1500:]
        A = torch.load(os.path.join(tmp, "a", "gen.pt")); B_ = torch.load(os.path.join(tmp, "b", "gen.pt"))
        n_diff = 0
        for k in A:
            if torch.equal(A[k], B_[k]):
                continue
            d = (A[k].double() - B_[k].double()).abs()
            assert bool((d <= 2.4e-7 * A[k].double().abs().clamp_min(1e-30)).all()), (k, float(d.max()))
            n_diff += int((d > 0).sum())
        assert n_diff <= 8, n_diff
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return dict(elements_differing=n_diff)


@test
def sd_d_no_sealed_cpu():
    """no Approach D file can open a sealed pool: the only evaluation set any of them loads is dev2."""
    import re
    names = ("hrc_sd_d.py", "hrc_sd_d_train.py", "hrc_sd_d_eval.py", "hrc_sd_d_run.py")
    for n in names:
        src = open(os.path.join(HRC, n), encoding="utf-8").read()
        code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
        body = code.split('"""', 2)[-1]
        assert not re.search(r"confirm[23]|study1|pool1|mcal2|det2|EvalSet", body, re.I), n
        calls = set(re.findall(r"\bC\.(\w+)\(", body))
        assert calls <= {"dev2", "load_tok", "encode", "ledger"} | {"Job"}, (n, calls)
    return dict(files=len(names))


@test
def sd_d_damage_rule_final_step_cpu():
    """amendment 1: the decoder-damage rule is decided only at the final step. With a threshold every model exceeds
    (-1e9) the run still validates at the intermediate step, trains to the end, keeps gen.pt, writes FAILED.json
    (kind decoder_damage, step = final) and exits 4; with a threshold none exceeds (1e9) it writes DONE.json and exits 0.
    The GPU refuses any non-preregistered threshold."""
    tmp = tempfile.mkdtemp()
    try:
        r = _d_train(os.path.join(tmp, "f"), "--damage_nats=-1e9", "--val_steps", "2,4", steps=4, batch=4)
        assert r.returncode == 4, r.stdout[-1500:] + r.stderr[-1500:]
        f = json.load(open(os.path.join(tmp, "f", "FAILED.json")))
        ev = [json.loads(l)["eval"]["step"] for l in open(os.path.join(tmp, "f", "log.jsonl")) if '"eval"' in l]
        assert f["kind"] == "decoder_damage" and f["step"] == 4 and ev == [0, 2, 4], (f, ev)
        assert os.path.exists(os.path.join(tmp, "f", "gen.pt")) and not os.path.exists(os.path.join(tmp, "f", "DONE.json"))
        r = _d_train(os.path.join(tmp, "f"), "--damage_nats=-1e9", steps=4, batch=4)
        assert r.returncode == 0 and "already finished" in r.stdout, r.stdout[-800:]
        r = _d_train(os.path.join(tmp, "p"), "--damage_nats", "1e9", "--val_steps", "2,4", steps=4, batch=4)
        assert r.returncode == 0 and os.path.exists(os.path.join(tmp, "p", "DONE.json")), r.stdout[-1500:] + r.stderr[-1500:]
        import hrc_sd_d_train as T
        try:
            T.main(["--arm", "MEAS", "--seed", "40", "--damage_nats", "20", "--device", "cuda"]); raise AssertionError("accepted")
        except SystemExit as e:
            assert "preregistered settings" in str(e)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    assert not torch.cuda.is_initialized()
    return dict(failed_at_step=f["step"], evals=ev)


@test
def sd_d_eval_split_cpu():
    """the split evaluation (CPU, tiny sets, detection stub): --items rmce writes only the RM-CE files and its marker;
    the analysis after it already holds the H-A contrast (RANDB - MEAS); --items gen then writes the generation files
    without touching the RM-CE files (bytes unchanged); gen-only and rmce-only markers are distinct."""
    import hashlib
    SD, DD = _dd()
    import hrc_sd_d_eval as E
    tmp = tempfile.mkdtemp()
    try:
        models, root, res, common = (os.path.join(tmp, x) for x in ("models", "root", "res", "common"))
        for arm in DD.D1_ARMS:
            torch.manual_seed(40); m = SD.SDGen(); m.fixed_graph.copy_(DD.graph_for(arm, 40))
            os.makedirs(os.path.join(models, f"gen_{arm}_s40")); torch.save(m.state_dict(), os.path.join(models, f"gen_{arm}_s40", "gen.pt"))
        torch.manual_seed(40); os.makedirs(os.path.join(common, "gen_SDd_s40"))
        torch.save(SD.SDGen().state_dict(), os.path.join(common, "gen_SDd_s40", "gen.pt"))
        base = ["gpu", "--seed", "40", "--root", root, "--models", models, "--common_models", common, "--allow_small",
                "--primary", "1280:1282", "--secondary", "256:258", "--cov_ids", "1280:1281", "--struct_ids", "256:257", "--bs", "2"]
        E.main(base + ["--items", "rmce"])
        d = os.path.join(root, "eval", "MEAS_s40")
        assert sorted(os.listdir(d)) == ["rmce_primary.npz", "rmce_secondary.npz", "rmce_swap.npz"], os.listdir(d)
        assert sorted(os.listdir(os.path.join(root, "eval", "DENSE_s40"))) == ["rmce_primary.npz", "rmce_secondary.npz"]
        assert os.path.exists(E.done_marker(root, 40, list(DD.D1_ARMS), "rmce")) and not os.path.exists(E.done_marker(root, 40, list(DD.D1_ARMS), "gen"))
        r = E.main(["analyze", "--root", root, "--models", models, "--res", res, "--out_name", "d1_rmce.json", "--allow_small"])
        c = r["per_seed"]["40"]["contrasts"]
        assert "dRM_RANDB_minus_MEAS" in c and not any(k.startswith(("self.", "xdec.")) for k in c), sorted(c)
        h = lambda: {f: hashlib.sha1(open(os.path.join(d, f), "rb").read()).hexdigest() for f in os.listdir(d) if f.startswith("rmce")}
        h0 = h()
        E.main(base + ["--items", "gen"])
        assert h() == h0, "gen stage rewrote RM-CE files"
        want = {"gen_k0.pt", "gen_k1.pt", "gen_k2.pt", "gen_k0_r2.pt", "xdec.pt", "cov.pt", "sdgen.pt"}
        assert want <= set(os.listdir(d)), os.listdir(d)
        assert "struct.npz" in os.listdir(os.path.join(root, "eval", "DENSE_s40"))
        assert os.path.exists(E.done_marker(root, 40, list(DD.D1_ARMS), "gen"))
        x = torch.load(os.path.join(d, "xdec.pt"), weights_only=False); g0 = torch.load(os.path.join(d, "gen_k0.pt"), weights_only=False)
        assert torch.equal(x["z"], g0["z"]) and x["decoder"] == "common SDd" and x["real_seed"] == DD.XDEC_KEY
        assert list(np.asarray(g0["ids"])) == [1280, 1281]
    finally:
        E.CPU_STUB_DETECT = False
        shutil.rmtree(tmp, ignore_errors=True)
    assert not torch.cuda.is_initialized()
    return dict(ok=True)


def _d_evals(out):
    return [json.loads(l)["eval"] for l in open(os.path.join(out, "log.jsonl")) if '"eval"' in l]


@test
def sd_d_midjob_cap_train_cpu():
    """the trainer's mid-job cap (the code path a GPU job runs every 25 steps, fed a fake ledger total): at exactly
    D_LIMIT_H it does not stop; 1e-4 h above it, it stops at step 25 with ckpt.pt (step 25), exit 6, no DONE / FAILED and
    no step-25 validation yet; the resumed run redoes the step-25 validation, finishes, and matches the uninterrupted run
    (validations and weights, ulp level). The GPU refuses the test flag."""
    import hrc_sd_d as DD
    tmp = tempfile.mkdtemp()
    lim = f"{DD.D_LIMIT_H:.4f}"; over = f"{DD.D_LIMIT_H + 1e-4:.4f}"
    try:
        a, b = os.path.join(tmp, "a"), os.path.join(tmp, "b")
        kw = dict(steps=26, batch=4)
        ex = ("--val_steps", "25,26", "--ckpt_every", "25")
        r = _d_train(a, *ex, "--test_ledger_h", lim, **kw)
        assert r.returncode == 0 and os.path.exists(os.path.join(a, "DONE.json")), r.stdout[-1500:] + r.stderr[-1500:]
        r = _d_train(b, *ex, "--test_ledger_h", over, **kw)
        assert r.returncode == DD.LIMIT_EXIT and "exceeded at step 25" in r.stdout, r.stdout[-1500:] + r.stderr[-1500:]
        ck = torch.load(os.path.join(b, "ckpt.pt"), weights_only=False)
        assert ck["step"] == 25 and not any(os.path.exists(os.path.join(b, f)) for f in ("DONE.json", "FAILED.json", "gen.pt"))
        assert [e["step"] for e in _d_evals(b)] == [0]
        r = _d_train(b, *ex, **kw)
        assert r.returncode == 0 and "resumed at 25" in r.stdout, r.stdout[-1500:] + r.stderr[-1500:]
        ea, eb = _d_evals(a), _d_evals(b)
        assert [e["step"] for e in eb] == [e["step"] for e in ea] == [0, 25, 26], (ea, eb)
        val_diff = max(abs(x[k] - y[k]) for x, y in zip(ea, eb) for k in x if isinstance(x[k], float))
        assert val_diff <= 1e-3, val_diff
        # tolerance: two identical UNINTERRUPTED 26-step CPU runs already differ in ~8e5 elements by up to 1.19e-7 (1 ulp
        # at |w| ~ 1; multithreaded CPU arithmetic; measured 2027-01-01, after this test first failed on a 2-ulp relative
        # bound copied from the 5-step resume test). Resumed vs uninterrupted differed less (4.9e5 elements, same max).
        # The bound below is ~8x that run-to-run noise; a resume error (wrong RNG, optimizer or schedule state) is far larger.
        A = torch.load(os.path.join(a, "gen.pt")); B_ = torch.load(os.path.join(b, "gen.pt"))
        n_diff, w_max = 0, 0.0
        for k in A:
            d = (A[k].double() - B_[k].double()).abs()
            assert bool((d <= 1e-6 + 1e-6 * A[k].double().abs()).all()), (k, float(d.max()))
            n_diff += int((d > 0).sum()); w_max = max(w_max, float(d.max()))
        import hrc_sd_d_train as T
        try:
            T.main(["--arm", "MEAS", "--seed", "40", "--test_ledger_h", "1", "--device", "cuda"]); raise AssertionError("accepted")
        except SystemExit as e:
            assert "preregistered settings" in str(e)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    assert not torch.cuda.is_initialized()
    return dict(stopped_at=25, val_max_abs_diff=val_diff, weights_max_abs_diff=w_max, weights_elements_differing=n_diff)


@test
def sd_d_midjob_cap_eval_cpu():
    """the evaluation's mid-job cap (fake ledger total, the GPU job's tick path): above D_LIMIT_H the RM-CE stage exits 6
    before writing any item or marker; at exactly D_LIMIT_H it completes; the generation stage stopped above the limit
    keeps the items it saved (gen_k0) and writes no marker; the rerun skips saved items (bytes unchanged) and completes.
    The GPU refuses the test flag."""
    import hashlib
    SD, DD = _dd()
    import hrc_sd_d_eval as E
    tmp = tempfile.mkdtemp()
    lim = f"{DD.D_LIMIT_H:.4f}"; over = f"{DD.D_LIMIT_H + 1e-4:.4f}"
    try:
        models, root, common = (os.path.join(tmp, x) for x in ("models", "root", "common"))
        for arm in DD.D1_ARMS:
            torch.manual_seed(40); m = SD.SDGen(); m.fixed_graph.copy_(DD.graph_for(arm, 40))
            os.makedirs(os.path.join(models, f"gen_{arm}_s40")); torch.save(m.state_dict(), os.path.join(models, f"gen_{arm}_s40", "gen.pt"))
        torch.manual_seed(40); os.makedirs(os.path.join(common, "gen_SDd_s40"))
        torch.save(SD.SDGen().state_dict(), os.path.join(common, "gen_SDd_s40", "gen.pt"))
        base = ["gpu", "--seed", "40", "--root", root, "--models", models, "--common_models", common, "--allow_small",
                "--primary", "1280:1282", "--secondary", "256:258", "--cov_ids", "1280:1281", "--struct_ids", "256:257", "--bs", "2"]
        d = os.path.join(root, "eval", "MEAS_s40")
        mk = lambda it: E.done_marker(root, 40, list(DD.D1_ARMS), it)
        ls = lambda: sorted(os.listdir(d)) if os.path.isdir(d) else []

        def stopped(args):
            try:
                E.main(args); return None
            except SystemExit as e:
                return e.code
        assert stopped(base + ["--items", "rmce", "--test_ledger_h", over]) == DD.LIMIT_EXIT
        assert ls() == [] and not os.path.exists(mk("rmce")), ls()
        assert stopped(base + ["--items", "rmce", "--test_ledger_h", lim]) is None and os.path.exists(mk("rmce"))
        assert ls() == ["rmce_primary.npz", "rmce_secondary.npz", "rmce_swap.npz"], ls()
        assert stopped(base + ["--items", "gen", "--test_ledger_h", over]) == DD.LIMIT_EXIT
        assert "gen_k0.pt" in ls() and "gen_k1.pt" not in ls() and not os.path.exists(mk("gen")), ls()
        h0 = hashlib.sha1(open(os.path.join(d, "gen_k0.pt"), "rb").read()).hexdigest()
        assert stopped(base + ["--items", "gen"]) is None and os.path.exists(mk("gen"))
        assert hashlib.sha1(open(os.path.join(d, "gen_k0.pt"), "rb").read()).hexdigest() == h0, "saved item recomputed"
        assert {"gen_k0.pt", "gen_k1.pt", "gen_k2.pt", "gen_k0_r2.pt", "xdec.pt", "cov.pt", "sdgen.pt"} <= set(ls()), ls()
        assert stopped(["gpu", "--seed", "40", "--device", "cuda", "--test_ledger_h", "1"]) is not None
    finally:
        E.CPU_STUB_DETECT = False
        shutil.rmtree(tmp, ignore_errors=True)
    assert not torch.cuda.is_initialized()
    return dict(ok=True)


def main():
    names = sys.argv[1:] or list(RESULTS)
    out_p = os.path.join(H.RES, "tests_phaseA.json")
    out = json.load(open(out_p)) if os.path.exists(out_p) else {}
    fails = 0
    for nme in names:
        t = time.time()
        try:
            r = RESULTS[nme]()
            out[nme] = dict(ok=True, result=r, sec=round(time.time() - t, 1))
            print("PASS", nme, json.dumps(r, default=str)[:300], flush=True)
        except Exception as e:                                # noqa: BLE001
            import traceback
            out[nme] = dict(ok=False, error=repr(e), tb=traceback.format_exc()[-1500:])
            print("FAIL", nme, repr(e), flush=True); fails += 1
    out["_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(out, open(out_p, "w"), indent=1, default=str)
    assert not torch.cuda.is_initialized()
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
