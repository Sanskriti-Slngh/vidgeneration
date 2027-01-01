"""S1 evaluation of SD-HRC (PROTOCOL_HRC.md §14, preregistered before any S1 result; PROPOSAL_HRC_SELECTIVE.md §7).
Written 2026-12-31 under the user's approval: "Proceed with the S1 preregistration and evaluation script on CPU only."
Nothing here has been run on the GPU; every GPU stage refuses without runs/hrc/SD_S1_APPROVED (not written).

Arms per seed s in {40, 41} (hrc_sd_train.py; init = E2 final of the same seed; 3,000 steps):
  SDd_s<s>  dense (every edge open)      SDl_s<s>  learned gates, lam = 0.02      SDr_s<s>  fixed random graph at
  SDl's final mean evaluation density (hrc_sd.random_graph(density, seed = 63_000 + s)); not trained if SDl fails R3.
Stages (dev2 only; confirm2 / confirm3 / Study 1 stay sealed):
  lik     (GPU)  contexts 0..1023: the dense-path video terms of hrc_lik.lik_stats (E2's item_lik keys SEED_POST, 4
                 masks); the GATED bound  rec_full + KL(q1 || p_g(z1 | c)) + KL(q2 || p_g(z2 | c, z1))  on the same
                 posterior draws; the RANDOM-MASK PLAN CONDITIONAL CROSS-ENTROPY (RM-CE) of the posterior-argmax codes z* (8 masks k ~ U{1..24} per
                 context, drawn on the CPU from a generator seeded 62_001 * 10^5 + context id: independent of device, batch and n); leave-one-out CE;
                 binary evaluation gates and P(open); z* on contexts 0..2047 (for `sem`)
  struct  (GPU, fp32)  SDd only, contexts 0..255: I[c, i, j] = KL( p_D(z_j | c, z*_{-j}) || p_D(z_j | c, z*_{-{i,j}}) )
                 exactly over the 256 codes (the information slot i's value adds about slot j; 24 + 276 passes)
  sem     (CPU)  per-slot digit attribution from each arm's own z* (ridge probes, contexts 0..2047), then the open rate
                 of the arm's gates within-digit vs cross-digit (contexts 0..255)
  gen     (GPU)  E2's fwd2 protocol (contexts 0..2047, keys 41_001 / 41_501; COV: contexts 0..255 x 16, keys 41_002 /
                 41_502) for the configurations GEN_CFGS; plan passes measured per context
  score   (CPU)  hrc_eval.score_det (LEGAL, VREF, IDN, DET_px) and s2common.score_chunked(cov=True) (COV / ceiling)
  analyze (CPU)  -> results/hrc/sd_s1/s1.json, with decide() applying §14.4 mechanically
usage: venv python rncm/hrc/hrc_sd_eval.py {lik,struct,gen} --seed 40 [--device cuda]
       venv python rncm/hrc/hrc_sd_eval.py {sem,score} --seed 40
       venv python rncm/hrc/hrc_sd_eval.py analyze"""
import argparse, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
H.set_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
C = H.C
import hrc_model as HM, hrc_sample as HS, hrc_lik as HK, hrc_sd as SD  # noqa: E402
import hrc_eval as HE  # noqa: E402
import s3sampler as SS  # noqa: E402

SEEDS = (40, 41)
KINDS = dict(SDd="dense", SDl="learned", SDr="fixed")
N_LIK, N_STR, N_SEM, N_PM = 1024, 256, 2048, 8
SEED_PM, SEED_RM = 62_001, 63_000
GEN_CFGS = (("SDl", "sd"), ("SDl", "f22"), ("SDd", "f22"), ("SDr", "f22"), ("SDr", "sd"))
COV_CFGS = (("SDl", "sd"), ("SDl", "f22"), ("SDd", "f22"))
GAIN_MIN, GAIN_RATIO, RIDGE_ALPHA = 0.01, 2.0, 1.0
RULE = dict(plan_rmce_L_minus_D_max=0.5, bound_L_minus_D_max=0.5, plan_rmce_Rm_minus_L_min=1.0, density=(0.02, 0.90))
F5_MARGIN = 0.03
S1_LEDGER_LIMIT_H = SD.S1_LEDGER_LIMIT_H   # §14.6; a GPU stage starts only if ledger + its estimate <= this
NBOOT = 2000
MARK = os.path.join(H.RUNS, "SD_S1_APPROVED")
RES = os.path.join(H.RES, "sd_s1")


def arm_name(kind, seed):
    return f"{kind}_s{seed}"


def odir(root, arm):
    d = os.path.join(root, arm)
    os.makedirs(d, exist_ok=True)
    return d


def load_sd(path, dev):
    m = SD.SDGen()
    m.load_state_dict(torch.load(path, map_location="cpu"))       # includes the fixed_graph buffer
    return m.to(dev).eval()


def gpu_guard(what, est_h, total_fn=None):
    """approval markers, then the §14.6 budget condition: current ledger + this job's estimate <= the S1 limit."""
    H.require_gpu_approval(what)
    if not os.path.exists(MARK):
        raise SystemExit(f"refused: {MARK} missing (S1 is not approved; CPU only)")
    ok, msg = SD.s1_budget_check((total_fn or C.ledger.total)(), est_h)
    if not ok:
        raise SystemExit(f"refused: {what}: {msg} (§14.6)")


# ------------------------------------------------------------------------------------------------ likelihood
def pm_masks(n, seed=SEED_PM):
    """(n, N_PM, S) bool any-order plan masks, k ~ U{1..S} hidden slots; indexed by context, device-independent."""
    out = torch.zeros(n, N_PM, SD.S, dtype=torch.bool)
    for c in range(n):                                          # one generator per context: independent of n and batch
        g = torch.Generator().manual_seed(seed * 100_000 + c)
        k = torch.randint(1, SD.S + 1, (N_PM,), generator=g)
        out[c] = torch.rand(N_PM, SD.S, generator=g).argsort(-1).argsort(-1) < k[:, None]
    return out


def kl_rows(lq, lp):
    return (lq.exp() * (lq - lp)).sum(-1)


@torch.no_grad()
def lik_batch(m, mode, ctx, codes, ids, masks):
    """per-context likelihood terms of one batch. masks (B, N_PM, S) bool."""
    B, dev = ctx.shape[0], ctx.device
    r = HK.lik_stats(m, ctx, codes, ids, HE.SEED_POST, n_masks=4)
    z1, z2, lq1, lq2 = HS.posterior_plan(m, ctx, codes, ids, HE.SEED_POST)        # the same keyed draws as lik_stats
    assert np.array_equal(z1.cpu().numpy(), r["z1"]) and np.array_equal(z2.cpu().numpy(), r["z2"])
    g, _ = m.gates(ctx, mode, train=False)
    z = torch.cat([z1, z2], 1)
    allh = torch.ones(B, SD.S, dtype=torch.bool, device=dev)
    fine = allh.clone(); fine[:, :HM.K1] = False
    lpa, lpb = SD.plan_lp(m, ctx, z, allh, g), SD.plan_lp(m, ctx, z, fine, g)
    lq1, lq2 = F.log_softmax(lq1, -1), F.log_softmax(lq2, -1)
    kl1s, kl2s = kl_rows(lq1, lpa[:, :HM.K1]), kl_rows(lq2, lpb[:, HM.K1:])
    with torch.autocast("cuda", enabled=False):
        aq1, aq2, az1 = m.posterior_logits(ctx.float(), codes)
    zs = torch.cat([az1, aq2.argmax(-1)], 1)                                         # posterior-argmax codes z*
    nll = torch.zeros(B, device=dev)
    for k in range(N_PM):
        hid = masks[:, k].to(dev)
        ce = -SD.plan_lp(m, ctx, zs, hid, g).gather(-1, zs[..., None])[..., 0]
        nll += SD.S * (ce * hid).sum(1) / hid.sum(1)
    lpl, npass = SD.loo_conditionals(m, ctx, zs, g)
    out = dict(rec_full=r["rec_full"], bound_dense=r["bound"], kl1g_slot=kl1s.float().cpu().numpy(), kl2g_slot=kl2s.float().cpu().numpy(),
               plan_rmce=(nll / N_PM).cpu().numpy(), loo_ce=(-lpl.gather(-1, zs[..., None])[..., 0]).mean(1).cpu().numpy(),
               colour_passes=npass.cpu().numpy(), zstar=zs.cpu().numpy().astype(np.int16),
               gates=(g > 0).cpu().numpy().astype(np.uint8))
    out["bound_g"] = out["rec_full"] + out["kl1g_slot"].sum(1) + out["kl2g_slot"].sum(1)
    if mode == "learned":
        _, hbar = m.ctx_summary(ctx)
        out["p_open"] = SD.hc_p_open(m.gate(hbar)).float().cpu().numpy().astype(np.float16)
    return out


@torch.no_grad()
def zstar_only(m, ctx, codes):
    with torch.autocast("cuda", enabled=False):
        _, aq2, az1 = m.posterior_logits(ctx.float(), codes)
    return torch.cat([az1, aq2.argmax(-1)], 1).cpu().numpy().astype(np.int16)


def stage_lik(a):
    dev = torch.device(a.device)
    job = None
    if a.device == "cuda":
        gpu_guard(f"SD S1 lik s{a.seed}", a.est_h)
        job = C.ledger.Job(f"HRC SD S1 lik s{a.seed}", mem_gib=C.MEM_EVAL)
    tok = C.load_tok("A_ovr", dev=a.device)
    ev = C.dev2()
    n, ns = a.n_lik, a.n_sem
    codes, ctx = C.encode(tok, ev.frames[:max(n, ns)], bs=64, dev=a.device)
    masks = pm_masks(n)
    for kind, mode in KINDS.items():
        arm = arm_name(kind, a.seed)
        p = os.path.join(a.models, f"gen_{arm}", "gen.pt")
        q = os.path.join(odir(a.root, arm), "lik.npz")
        if os.path.exists(q) or not os.path.exists(p):
            print("skip", arm, "(done)" if os.path.exists(q) else "(no model)", flush=True)
            continue
        m = load_sd(p, dev)
        ids = torch.arange(n, device=dev)
        parts = []
        for i in range(0, n, a.bs):
            j = min(n, i + a.bs)
            parts.append(lik_batch(m, mode, ctx[i:j], codes[i:j], ids[i:j], masks[i:j]))
            if job is not None:
                job.tick(force=True)
        res = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
        res["zstar_sem"] = np.concatenate([zstar_only(m, ctx[i:min(ns, i + a.bs)], codes[i:min(ns, i + a.bs)]) for i in range(0, ns, a.bs)])
        np.savez(q + ".tmp.npz", n=n, n_sem=ns, mode=mode, device=a.device, **res)
        os.replace(q + ".tmp.npz", q)
        print("lik", arm, "plan_rmce", float(res["plan_rmce"].mean()), "bound_g", float(res["bound_g"].mean()),
              "density", float(res["gates"][:, SD.OFFDIAG.numpy()].mean()), flush=True)
    if job is not None:
        job.close()
    if a.device == "cpu":
        assert not torch.cuda.is_initialized()


# ------------------------------------------------------------------------------------------------ structure
@torch.no_grad()
def plan_lp32(m, ctx, z, hid, g):
    with torch.autocast("cuda", enabled=False):
        l1, l2 = m.forward_plan(ctx.float(), m.embed_z(0, z[:, :HM.K1]).float(), hid[:, :HM.K1],
                                m.embed_z(1, z[:, HM.K1:]).float(), hid[:, HM.K1:], g)
    return F.log_softmax(torch.cat([l1, l2], 1).float(), -1)


@torch.no_grad()
def dep_info(m, ctx, z):
    """I (B, S, S): I[b, i, j] = KL(p(z_j | c, z_{-j}) || p(z_j | c, z_{-{i, j}})) under the DENSE plan prior (fp32);
    diagonal nan. 24 single-hidden + 276 pair-hidden passes."""
    B, dev = ctx.shape[0], ctx.device
    g = torch.ones(B, SD.S, SD.S, device=dev)
    single = torch.zeros(B, SD.S, SD.CZ, device=dev)
    for j in range(SD.S):
        hid = torch.zeros(B, SD.S, dtype=torch.bool, device=dev); hid[:, j] = True
        single[:, j] = plan_lp32(m, ctx, z, hid, g)[:, j]
    I = torch.full((B, SD.S, SD.S), float("nan"), device=dev)
    for i in range(SD.S):
        for j in range(i + 1, SD.S):
            hid = torch.zeros(B, SD.S, dtype=torch.bool, device=dev); hid[:, i] = True; hid[:, j] = True
            lp = plan_lp32(m, ctx, z, hid, g)
            I[:, i, j] = kl_rows(single[:, j], lp[:, j]).clamp_min(0)
            I[:, j, i] = kl_rows(single[:, i], lp[:, i]).clamp_min(0)
    return I


def stage_struct(a):
    dev = torch.device(a.device)
    job = None
    if a.device == "cuda":
        gpu_guard(f"SD S1 struct s{a.seed}", a.est_h)
        job = C.ledger.Job(f"HRC SD S1 struct s{a.seed}", mem_gib=C.MEM_EVAL)
    arm = arm_name("SDd", a.seed)
    q = os.path.join(odir(a.root, arm), "struct.npz")
    if not os.path.exists(q):
        tok = C.load_tok("A_ovr", dev=a.device)
        ev = C.dev2()
        n = a.n_str
        _, ctx = C.encode(tok, ev.frames[:n], bs=64, dev=a.device)
        L = np.load(os.path.join(a.root, arm, "lik.npz"))
        z = torch.as_tensor(L["zstar"][:n].astype(np.int64), device=dev)
        m = load_sd(os.path.join(a.models, f"gen_{arm}", "gen.pt"), dev)
        parts = []
        for i in range(0, n, a.bs):
            parts.append(dep_info(m, ctx[i:i + a.bs], z[i:i + a.bs]).cpu().numpy())
            if job is not None:
                job.tick(force=True)
        I = np.concatenate(parts)
        np.savez(q + ".tmp.npz", I=I.astype(np.float32), n=n, device=a.device)
        os.replace(q + ".tmp.npz", q)
        print("struct", arm, "mean I", float(np.nanmean(I)), flush=True)
    if job is not None:
        job.close()
    if a.device == "cpu":
        assert not torch.cuda.is_initialized()


def rankdata(x):
    """average ranks (1-based) with ties, numpy only."""
    _, inv, cnt = np.unique(np.asarray(x, np.float64), return_inverse=True, return_counts=True)
    return (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv.ravel()]


def auroc(score, label):
    """P(score of a random positive > score of a random negative), ties 1/2 (Mann-Whitney). None if one class is empty."""
    score, label = np.asarray(score, np.float64).ravel(), np.asarray(label).astype(bool).ravel()
    n1, n0 = int(label.sum()), int((~label).sum())
    if n1 == 0 or n0 == 0:
        return None
    r = rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def structure_block(I, G, nboot=1000, seed=0):
    """I (n, S, S) dense-model information (diag nan), G (n, S, S) binary gates of the arm on the same contexts."""
    off = SD.OFFDIAG.numpy()
    Iv, Gv = I[:, off], G[:, off].astype(bool)                                      # (n, 552)
    out = dict(pooled=auroc(Iv, Gv), static=auroc(Iv.mean(0), Gv.mean(0) > 0.5))
    per = [auroc(Iv[c], Gv[c]) for c in range(len(Iv))]
    per = [p for p in per if p is not None]
    out["per_context_mean"] = float(np.mean(per)) if per else None
    out["per_context_defined_share"] = len(per) / len(Iv)
    if out["pooled"] is not None:
        rng = np.random.default_rng(seed)
        b = []
        for _ in range(nboot):
            i = rng.integers(0, len(Iv), len(Iv))
            v = auroc(Iv[i], Gv[i])
            if v is not None:
                b.append(v)
        out["pooled_ci95"] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    out["I_open_mean"] = float(Iv[Gv].mean()) if Gv.any() else None
    out["I_closed_mean"] = float(Iv[~Gv].mean()) if (~Gv).any() else None
    out["share_of_I_mass_on_open_edges"] = float(Iv[Gv].sum() / max(Iv.sum(), 1e-12))
    out["open_share"] = float(Gv.mean())
    return out


# ------------------------------------------------------------------------------------------------ semantic attribution
def ridge_pred(X, Y, groups, alpha=RIDGE_ALPHA):
    """primal ridge, 2-fold by context parity -> held-out predictions."""
    pred = np.zeros_like(Y)
    for f in (0, 1):
        tr, te = (groups % 2) != f, (groups % 2) == f
        mx, my = X[tr].mean(0), Y[tr].mean(0)
        Xt = X[tr] - mx
        W = np.linalg.solve(Xt.T @ Xt + alpha * np.eye(X.shape[1]), Xt.T @ (Y[tr] - my))
        pred[te] = (X[te] - mx) @ W + my
    return pred


def r2_fold(Y, P, groups):
    out = []
    for f in (0, 1):
        te = (groups % 2) == f
        mu = Y[(groups % 2) != f].mean(0)
        out.append(1 - ((Y[te] - P[te]) ** 2).sum() / max(((Y[te] - mu) ** 2).sum(), 1e-12))
    return float(np.mean(out))


def slot_attribution(zs, pos, st4):
    """zs (n, S) codes; pos (n, 11, 2, 2) positions at frames 4..14; st4 (n, 2, 4). -> gains (S, 2), attribution (S,)
    in {0, 1, -1}: digit d if gain_d >= GAIN_MIN and gain_d >= GAIN_RATIO * max(gain_other, 0), else -1."""
    n = len(zs)
    g = np.arange(n)
    lin = np.concatenate([st4.reshape(n, -1), pos[:, 0].reshape(n, -1)], 1).astype(np.float64)
    lin = (lin - lin.mean(0)) / (lin.std(0) + 1e-9)
    Y = [pos[:, 1:, d, :].reshape(n, -1).astype(np.float64) for d in (0, 1)]
    Yc = np.concatenate(Y, 1)
    base = ridge_pred(lin, Yc, g)
    r0 = [r2_fold(Y[d], base[:, 20 * d:20 * d + 20], g) for d in (0, 1)]
    gains = np.zeros((SD.S, 2))
    for s in range(SD.S):
        oh = np.zeros((n, SD.CZ)); oh[np.arange(n), zs[:, s]] = 1.0
        p = ridge_pred(np.concatenate([lin, oh], 1), Yc, g)
        gains[s] = [r2_fold(Y[d], p[:, 20 * d:20 * d + 20], g) - r0[d] for d in (0, 1)]
    attr = np.full(SD.S, -1)
    for s in range(SD.S):
        for d in (0, 1):
            if gains[s, d] >= GAIN_MIN and gains[s, d] >= GAIN_RATIO * max(gains[s, 1 - d], 0.0):
                attr[s] = d
    return gains, attr


def semantic_block(G, attr, nboot=NBOOT, seed=0):
    """open rates of the gates (n, S, S) within-digit (both ends attributed to the same digit), cross-digit (both
    attributed, different digits) and other pairs; bootstrap over contexts of cross - within."""
    off = SD.OFFDIAG.numpy()
    a_i, a_j = attr[:, None].repeat(SD.S, 1), attr[None, :].repeat(SD.S, 0)
    within = off & (a_i >= 0) & (a_i == a_j)
    cross = off & (a_i >= 0) & (a_j >= 0) & (a_i != a_j)
    other = off & ~within & ~cross
    Gf = G.astype(np.float64)
    out = dict(n_within_pairs=int(within.sum()), n_cross_pairs=int(cross.sum()), n_other_pairs=int(other.sum()),
               attribution=attr.tolist(), n_attributed=dict(digit0=int((attr == 0).sum()), digit1=int((attr == 1).sum()),
                                                            none=int((attr < 0).sum())))
    if within.any() and cross.any():
        w, c = Gf[:, within].mean(1), Gf[:, cross].mean(1)
        out.update(open_within=float(w.mean()), open_cross=float(c.mean()), open_other=float(Gf[:, other].mean()) if other.any() else None)
        d = c - w
        rng = np.random.default_rng(seed)
        b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(nboot)])
        out["cross_minus_within"] = dict(est=float(d.mean()), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])
    return out


def stage_sem(a):
    torch.set_num_threads(4)
    ev = C.dev2()
    for kind in KINDS:
        arm = arm_name(kind, a.seed)
        p = os.path.join(a.root, arm, "lik.npz")
        q = os.path.join(a.root, arm, "sem.json")
        if not os.path.exists(p) or os.path.exists(q):
            continue
        L = np.load(p)
        zs = L["zstar_sem"].astype(np.int64)
        n = len(zs)
        gains, attr = slot_attribution(zs, ev.pos[:n].numpy(), np.asarray(ev.state4[:n], np.float64))
        G = L["gates"][:a.n_str]
        res = dict(arm=arm, n_probe=n, n_gates=int(len(G)), gains=np.round(gains, 5).tolist(), **semantic_block(G, attr))
        json.dump(res, open(q, "w", newline="\n"), indent=1)
        print("sem", arm, res["n_attributed"], res.get("open_within"), res.get("open_cross"), flush=True)
    assert not torch.cuda.is_initialized()


# ------------------------------------------------------------------------------------------------ generation
@torch.no_grad()
def fixed22(m, ctx, ids, s_seed, g, T=1.0):
    """E2's fixed plan schedule (z1 in 2 passes, then z2 in 2 passes; hrc_sample.prior_plan's keyed orders, tags and
    counts) on the GATED plan prior. -> z (B, S), plan passes (B,) = 4."""
    B, dev = ctx.shape[0], ctx.device
    kd = SS.KeyDraw(ids, s_seed, dev)
    z = torch.zeros(B, SD.S, dtype=torch.long, device=dev)
    hid = torch.ones(B, SD.S, dtype=torch.bool, device=dev)
    for lvl, (K, off, counts, a, tag) in enumerate(((HM.K1, 0, HS.Z1_COUNTS, 11, HS.TAG_Z1), (HM.K2, HM.K1, HS.Z2_COUNTS, 12, HS.TAG_Z2))):
        o = kd.perm(K, a=a)
        done = 0
        for j, c in enumerate(counts):
            pk = torch.zeros(B, SD.S, dtype=torch.bool, device=dev)
            pk[:, off:off + K] = torch.zeros(B, K, dtype=torch.bool, device=dev).scatter_(1, o[:, done:done + c], True)
            lp = SD.plan_lp(m, ctx, z, hid, g)
            draw = torch.zeros_like(z)
            draw[:, off:off + K] = kd.gumbel(lp[:, off:off + K], tag, j + 1, T=T)
            z = torch.where(pk, draw, z); hid = hid & ~pk; done += c
    return z, torch.full((B,), 4, dtype=torch.long, device=dev)


@torch.no_grad()
def gen_batch(m, mode, method, ctx, ids, s_seed, r_seed):
    g, _ = m.gates(ctx, mode, train=False)
    if method == "sd":
        z, _, passes = SD.sd_generate(m, ctx, ids, s_seed, g, P_max=4)
    else:
        assert method == "f22", method
        z, passes = fixed22(m, ctx, ids, s_seed, g)
    v = HS.realize(m, ctx, ids, r_seed, z[:, :HM.K1], z[:, HM.K1:])
    return v, z, passes


@torch.no_grad()
def gen_config(m, mode, method, tok, ctx, n_val, n_cov, k_cov, keep_frames=True, tick=lambda: None, bs=HE.BS):
    dev = ctx.device
    ids = torch.arange(n_val, device=dev)
    v, z, passes = HE.batched(lambda i, j: gen_batch(m, mode, method, ctx[i:j], ids[i:j], HE.SEED_VAL, HE.R_VAL), n_val, bs)
    det, fr = HE.decode_detect(tok, v)
    tick()
    out = dict(det=det.cpu(), codes=v.short().cpu(), z=z.cpu(), passes=passes.cpu(), frames_u8=fr.cpu() if keep_frames else None)
    if n_cov:
        cctx = ctx[:n_cov].repeat_interleave(k_cov, 0)
        cids = torch.arange(n_cov * k_cov, device=dev)
        cv, cz, cp = HE.batched(lambda i, j: gen_batch(m, mode, method, cctx[i:j], cids[i:j], HE.SEED_COV, HE.R_COV), len(cids), bs)
        cdet, _ = HE.decode_detect(tok, cv)
        out.update(cov_det=cdet.cpu().view(n_cov, k_cov, 10, 2, 2), cov_passes=cp.cpu())
        tick()
    return out


def stage_gen(a):
    gpu_guard(f"SD S1 gen s{a.seed}", a.est_h)
    dev = torch.device("cuda")
    job = C.ledger.Job(f"HRC SD S1 gen s{a.seed}", mem_gib=C.MEM_EVAL)
    tick = lambda: job.tick(force=True)
    tok = C.load_tok("A_ovr")
    ev = C.dev2()
    _, ctx = C.encode(tok, ev.frames[:HE.N_VAL])
    for kind, method in GEN_CFGS:
        arm = arm_name(kind, a.seed)
        q = os.path.join(odir(a.root, arm), f"gen_{method}.pt")
        p = os.path.join(a.models, f"gen_{arm}", "gen.pt")
        if os.path.exists(q) or not os.path.exists(p):
            continue
        m = load_sd(p, dev)
        SD.CALLS.plan = 0; HS.CALLS.m = 0
        t0 = time.time()
        rec = gen_config(m, KINDS[kind], method, tok, ctx, HE.N_VAL, HE.N_COV if (kind, method) in COV_CFGS else 0, HE.K_COV, tick=tick)
        rec.update(arm=arm, method=method, plan_calls=SD.CALLS.plan, m_calls=HS.CALLS.m, seconds=round(time.time() - t0),
                   at=time.strftime("%Y-%m-%d %H:%M:%S"))
        torch.save(rec, q + ".tmp"); os.replace(q + ".tmp", q)
        print("gen", arm, method, "passes", float(rec["passes"].float().mean()), round(time.time() - t0), "s", flush=True)
    job.close()


def stage_score(a):
    torch.set_num_threads(4)
    ev = C.dev2()
    for kind, method in GEN_CFGS:
        arm = arm_name(kind, a.seed)
        d = os.path.join(a.root, arm)
        p = os.path.join(d, f"gen_{method}.pt")
        if not os.path.exists(p):
            continue
        r = torch.load(p, weights_only=False)
        HE.score_det(os.path.join(d, f"gen_{method}_pv.npz"), r["det"], ev, np.arange(len(r["det"])), r["frames_u8"])
        if "cov_det" in r:
            q = os.path.join(d, f"gen_{method}_cov.npz")
            if not os.path.exists(q):
                cache = os.path.join(d, "chunks", f"gen_{method}_cov"); os.makedirs(os.path.dirname(cache), exist_ok=True)
                np.savez(q, **C.score_chunked(cache, r["cov_det"], ev, cov=True, chunk=32))
    assert not torch.cuda.is_initialized()


# ------------------------------------------------------------------------------------------------ analysis
def boot(x, seed=0, nboot=NBOOT):
    x = np.asarray(x, np.float64); x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    b = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(nboot)])
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(est=float(x.mean()), ci95=[float(lo), float(hi)], n=int(len(x)))


def lik_summary(L):
    off = SD.OFFDIAG.numpy()
    G = L["gates"][:, off].astype(np.float64)
    dens = G.mean(1)
    kl1, kl2 = L["kl1g_slot"], L["kl2g_slot"]
    out = dict(plan_rmce=float(L["plan_rmce"].mean()), bound_g=float(L["bound_g"].mean()), bound_dense=float(L["bound_dense"].mean()),
               rec_full=float(L["rec_full"].mean()), kl1g=float(kl1.sum(1).mean()), kl2g=float(kl2.sum(1).mean()),
               loo_ce=float(L["loo_ce"].mean()), colour_passes=float(L["colour_passes"].mean()),
               density=float(dens.mean()), density_std_over_contexts=float(dens.std()),
               edges_varying_over_contexts_share=float(((G.min(0) == 0) & (G.max(0) == 1)).mean()),
               active1=int((kl1.mean(0) > 0.1).sum()), active2=int((kl2.mean(0) > 0.1).sum()))
    Gm = L["gates"].astype(bool)
    rev = Gm & Gm.transpose(0, 2, 1) & off
    out["reciprocal_share_of_open_edges"] = float(rev.sum() / max((Gm & off).sum(), 1))
    if "p_open" in L:
        po = L["p_open"].astype(np.float64)[:, off]
        out.update(p_open_mean=float(po.mean()), p_open_std_over_contexts_mean=float(po.std(0).mean()))
    return out


OUTCOMES = {
    1: "learned graph wins: RM-CE close to dense, better than matched random, selective density -> S2 justified",
    2: "sparse but performs like random: sparsity alone is not enough; the model has not learned which dependencies matter -> no S2",
    3: "performs well but (almost) fully connected (density > 0.90): dependencies help, no useful selectivity -> no S2",
    4: "likelihood cost: RM-CE or gated bound more than 0.5 nats worse than dense -> no S2",
    5: "gates collapsed (density < 0.02) -> no S2",
}


def outcome(R1, dens, R2):
    """§14.4 outcome class of one seed, from the rule results (precedence 4, 3, 5, 2, 1)."""
    lo, hi = RULE["density"]
    if not R1:
        return 4
    if dens > hi:
        return 3
    if dens < lo:
        return 5
    return 1 if R2 else 2


def decide(res):
    """§14.4, mechanical. res[seed] needs lik contrasts and SDl's density. -> per-seed rule results, outcome class and
    GO_S2 (unchanged rule: R1a, R1b, R2 and R3 at both seeds)."""
    out = {}
    for s in SEEDS:
        r = res.get(str(s))
        if r is None or "contrasts" not in r:
            out[str(s)] = dict(complete=False)
            continue
        c, dens = r["contrasts"], r["arms"]["SDl"]["density"]
        lo, hi = RULE["density"]
        R3 = bool(lo <= dens <= hi)
        R1a = bool(c["plan_rmce_L_minus_D"]["est"] <= RULE["plan_rmce_L_minus_D_max"])
        R1b = bool(c["bound_g_L_minus_D"]["est"] <= RULE["bound_L_minus_D_max"])
        rm = c.get("plan_rmce_Rm_minus_L")
        R2 = bool(rm is not None and rm["est"] >= RULE["plan_rmce_Rm_minus_L_min"] and rm["ci95"][0] > 0)
        k = outcome(R1a and R1b, dens, R2)
        out[str(s)] = dict(complete=True, R1a_plan_rmce=R1a, R1b_bound=R1b, R2_beats_random=R2, R3_density=R3,
                           Rm_trained=rm is not None, pass_all=R1a and R1b and R2 and R3, outcome=k, outcome_text=OUTCOMES[k])
    out["GO_S2"] = all(out[str(s)].get("pass_all", False) for s in SEEDS)
    assert out["GO_S2"] == all(out[str(s)].get("outcome") == 1 for s in SEEDS)
    return out


def _est_ci(x, est_key):
    """(estimate, ci95) of a readout, or None if either is missing."""
    if not isinstance(x, dict) or x.get(est_key) is None or x.get("pooled_ci95" if est_key == "pooled" else "ci95") is None:
        return None
    return x[est_key], x["pooled_ci95" if est_key == "pooled" else "ci95"]


def labels(r, rules):
    """§14.4a / §14.5: the three structure claims of one seed, kept separate, plus the F4 and F5 labels.
    predictive  = R2 (beats a matched random graph on RM-CE)
    mechanistic = SDl pooled AUROC vs the dense model's measured I >= 0.60 with CI above 0.5, and SDr's CI includes 0.5
    semantic    = SDl's CI of (cross-digit - within-digit open rate) entirely below 0, and SDr's is not
    A claim needs BOTH arms' estimates and CIs: a missing SDl or SDr (comparator) readout gives None, never True."""
    out = dict(predictive=bool(rules.get("R2_beats_random", False)) if rules.get("complete") else None)
    st = r.get("structure", {})
    l, rr = _est_ci(st.get("SDl"), "pooled"), _est_ci(st.get("SDr"), "pooled")
    if l is None or rr is None:
        out["mechanistic"] = None
    else:
        out["mechanistic"] = bool(l[0] >= 0.60 and l[1][0] > 0.5 and rr[1][0] <= 0.5 <= rr[1][1])
    se = r.get("semantic", {})
    ls = _est_ci(se.get("SDl", {}).get("cross_minus_within"), "est")
    rs = _est_ci(se.get("SDr", {}).get("cross_minus_within"), "est")
    if ls is None or rs is None:
        out["semantic"] = None
    else:
        out["semantic"] = bool(ls[1][1] < 0 and not rs[1][1] < 0)
    arm = r.get("arms", {}).get("SDl")
    out["static_graph"] = bool(arm["edges_varying_over_contexts_share"] < 0.01) if arm else None
    out["F5_architecture_confound"] = r.get("generation", {}).get("F5_architecture_confound")
    return out


def gen_block(root, seed):
    import evalmetrics as EM
    out, pv = {}, {}
    for kind, method in GEN_CFGS:
        d = os.path.join(root, arm_name(kind, seed))
        p = os.path.join(d, f"gen_{method}_pv.npz")
        if not os.path.exists(p):
            continue
        v = dict(np.load(p)); pv[f"{kind}.{method}"] = v
        r = torch.load(os.path.join(d, f"gen_{method}.pt"), weights_only=False)
        row = dict(LEGAL=float(1 - v["ill"].mean()), VREF=float(v["vref"].mean()), DET_px=float(np.nanmean(v["det_px"])),
                   IDN=float(np.nanmean(v["idn"])) if "idn" in v else None, plan_passes=float(r["passes"].float().mean()),
                   plan_passes_max=int(r["passes"].max()))
        q = os.path.join(d, f"gen_{method}_cov.npz")
        if os.path.exists(q):
            z = np.load(q)
            row["COV_over_ceiling"] = float(np.nanmean(z["cov"]) / np.nanmean(z["cov_ceiling_ctx"]))
        out[f"{kind}.{method}"] = row
    e2 = os.path.join(H.RUNS, "eval", f"HRCe2_s{seed}", "fwd2_pv.npz")
    if os.path.exists(e2):
        v = dict(np.load(e2)); pv["E2.fwd2"] = v
        out["E2.fwd2"] = dict(LEGAL=float(1 - v["ill"].mean()), VREF=float(v["vref"].mean()), plan_passes=4.0)
    con = {}
    for a_, b_ in (("SDl.sd", "SDl.f22"), ("SDl.f22", "SDd.f22"), ("SDl.sd", "SDd.f22"), ("SDl.sd", "SDr.sd"),
                   ("SDl.f22", "SDr.f22"), ("SDd.f22", "E2.fwd2")):
        if a_ in pv and b_ in pv:
            for met, f in (("LEGAL", lambda v: 1 - v["ill"]), ("VREF", lambda v: v["vref"])):
                con[f"{a_}-{b_}.{met}"] = EM.paired_boot(f(pv[a_]).astype(float), f(pv[b_]).astype(float))
    if "SDd.f22-E2.fwd2.LEGAL" in con:
        out["F5_architecture_confound"] = bool(con["SDd.f22-E2.fwd2.LEGAL"]["est"] < -F5_MARGIN)
    out["contrasts"] = con
    return out


def curves(models, arm):
    p = os.path.join(models, f"gen_{arm}", "log.jsonl")
    if not os.path.exists(p):
        return None
    rows = [json.loads(l)["eval"] for l in open(p) if '"eval"' in l]
    return [{k: r.get(k) for k in ("step", "plan_density", "plan_plan_rmce", "plan_loo_ce_per_slot", "video_rec_full", "video_bound")} for r in rows]


def analyze(root, models, allow_small=False):
    res = {}
    for s in SEEDS:
        L = {}
        for kind in KINDS:
            p = os.path.join(root, arm_name(kind, s), "lik.npz")
            if os.path.exists(p):
                L[kind] = dict(np.load(p))
                if not allow_small:
                    assert int(L[kind]["n"]) == N_LIK and int(L[kind]["n_sem"]) == N_SEM, "not the preregistered sizes"
        if not L:
            continue
        r = dict(arms={k: lik_summary(v) for k, v in L.items()})
        if "SDd" in L:
            for k in L:
                r["arms"][k]["code_agreement_with_SDd"] = float((L[k]["zstar"] == L["SDd"]["zstar"]).mean())
        if "SDl" in L and "SDd" in L:
            c = dict(plan_rmce_L_minus_D=boot(L["SDl"]["plan_rmce"] - L["SDd"]["plan_rmce"]),
                     bound_g_L_minus_D=boot(L["SDl"]["bound_g"] - L["SDd"]["bound_g"]))
            if "SDr" in L:
                c["plan_rmce_Rm_minus_L"] = boot(L["SDr"]["plan_rmce"] - L["SDl"]["plan_rmce"])
                c["bound_g_Rm_minus_L"] = boot(L["SDr"]["bound_g"] - L["SDl"]["bound_g"])
            r["contrasts"] = c
        sp = os.path.join(root, arm_name("SDd", s), "struct.npz")
        if os.path.exists(sp):
            I = np.load(sp)["I"]
            r["structure"] = {k: structure_block(I, L[k]["gates"][:len(I)]) for k in ("SDl", "SDr") if k in L}
            off = SD.OFFDIAG.numpy()
            Im = np.nanmean(I[:, off], 0)
            r["structure"]["SDd_I"] = dict(mean=float(np.nanmean(I)), top10_share=float(np.sort(Im)[::-1][:max(1, len(Im) // 10)].sum() / max(Im.sum(), 1e-12)))
        r["semantic"] = {}
        for k in KINDS:
            q = os.path.join(root, arm_name(k, s), "sem.json")
            if os.path.exists(q):
                r["semantic"][k] = json.load(open(q))
        r["generation"] = gen_block(root, s)
        r["curves"] = {k: curves(models, arm_name(k, s)) for k in KINDS}
        res[str(s)] = r
    res["decision"] = decide(res)
    for s in SEEDS:
        if str(s) in res:
            res[str(s)]["claims"] = labels(res[str(s)], res["decision"][str(s)])
    res["terminology"] = ("plan_rmce = random-mask plan conditional cross-entropy (PROTOCOL_HRC.md §14.3): 24 x mean CE of the "
                          "hidden slots given the visible ones, k ~ U{1..24}, 8 masks, on posterior-argmax codes; not a plan likelihood")
    res["label"] = "EXPLORATORY S1 of SD-HRC; rules preregistered in PROTOCOL_HRC.md §14 before any result"
    res["rule"] = dict(RULE, density=list(RULE["density"]))
    return res


def stage_analyze(a):
    res = analyze(a.root, a.models, a.allow_small)
    os.makedirs(a.res, exist_ok=True)
    json.dump(res, open(os.path.join(a.res, "s1.json"), "w", newline="\n"), indent=1, default=float)
    print(json.dumps(res["decision"], indent=1), flush=True)
    assert not torch.cuda.is_initialized()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("lik", "struct", "sem", "gen", "score", "analyze"))
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--root", default=os.path.join(H.RUNS, "sd_s1"), help="evaluation outputs")
    ap.add_argument("--models", default=H.RUNS, help="directory holding gen_<arm>/gen.pt")
    ap.add_argument("--res", default=RES)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--n_lik", type=int, default=N_LIK)
    ap.add_argument("--n_str", type=int, default=N_STR)
    ap.add_argument("--n_sem", type=int, default=N_SEM)
    ap.add_argument("--allow_small", action="store_true", help="tests only: analyze non-preregistered sizes")
    ap.add_argument("--est_h", type=float, default=None, help="GPU stages: this job's union-hour estimate (default §14.6)")
    a = ap.parse_args(argv)
    if a.stage != "analyze" and a.seed is None:
        raise SystemExit("--seed is required")
    if a.stage in ("sem", "score", "analyze"):
        a.device = "cpu"
    if a.est_h is None:
        a.est_h = dict(lik=SD.S1_EST_H["lik_DL"], struct=SD.S1_EST_H["struct"], gen=SD.S1_EST_H["gen"]).get(a.stage, 0.0)
    {"lik": stage_lik, "struct": stage_struct, "sem": stage_sem, "gen": stage_gen, "score": stage_score,
     "analyze": stage_analyze}[a.stage](a)


if __name__ == "__main__":
    main()
