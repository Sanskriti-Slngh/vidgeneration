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
