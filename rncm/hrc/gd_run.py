"""GD Experiments 0-2 runner (GENERATED_DEPENDENCE_REVIEW_AND_PROTOCOL.md §3.1-§3.3, amendments §6).

  python gd_run.py --prep                              CPU: encode the inputs (and the alternative-future inputs)
  python gd_run.py --smoke [--device cpu]              timing / plumbing on 4 contexts (no approval needed; outputs under
                                                       runs/hrc/gd_smoke, never analysed)
  python gd_run.py --seeds 40,41 --device cpu|cuda     full run: REFUSED unless runs/hrc/GD_RUN_APPROVED exists; the GPU
                                                       also needs runs/hrc/GD_GPU_APPROVED (its first token: the TOTAL
                                                       GPU-hour allowance of every GD GPU job, retries included)
Both seeds run in ONE process (one ledger job on the GPU), phase by phase (primary units of both seeds first). Units
are saved as they finish (runs/hrc/gd/s<seed>/<unit>.pt) and skipped if present, so a retry resumes."""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hrc_common as H  # noqa: E402
H.set_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402

import hrc_model as HM, hrc_sd as SD, hrc_sd_d as DD, hrc_sd_eval as SE  # noqa: E402
import cd_common as CC, gd_common as G  # noqa: E402

C = H.C
RUNS = os.path.dirname(DD.ROOT)
LEDGER_MAIN = "I:/tiyavideoproj/vidgeneration/rncm/results/hrc/gpu_ledger.json"
RANK, EVAL = list(range(768, 1024)), list(range(1024, 1280))
KEY_PLAN = 87_001            # + p: partial plans
KEY_COMP = 87_101            # + r: COUPLED completions (draw r shared by every plan of a context); E1-M1 secondary only
KEY_COMP_IND = 87_700        # + 16 p + r: INDEPENDENT completions (E2 completions, E1-M1 primary); p = 8: shuffled
KEY_M3 = 87_201              # the original (coupled) M3 key: tests only
KEY_M3_IND = 87_210          # + p: independent M3 draws per plan; + 9: shuffled values
KEY_PERM, KEY_RAND = 87_400, 87_500
M_REF = 0                    # EvalSet reference future used for the posterior-matched control
GPU_LABEL = "GD E1-2 GPU"    # every GD GPU job's ledger label starts with this (the combined allowance counts them all)
MARGIN_H = 0.005             # stop this far below the allowance (guard granularity: one chunk, seconds)
DS = (1, 2)
FULL = dict(n_rank=256, n_eval=256, P=8, P_rank=4, n_shuf=128, n_s3=128, P3=4, P3_rank=2, n_m=64, Pm=4, Rm=4, R3=8,
            comp_p=2, comp_r=2, comp3_p=2, comp3_r=1, n_e0=2048)
SMOKE = dict(n_rank=4, n_eval=4, P=2, P_rank=2, n_shuf=4, n_s3=4, P3=2, P3_rank=2, n_m=4, Pm=2, Rm=2, R3=2,
             comp_p=2, comp_r=1, comp3_p=1, comp3_r=1, n_e0=64)
POLICIES = ("VIS", "CTX", "PLAN", "PLANSHUF", "CTXSHUF", "RAND1", "RAND2", "RAND3")
M2_POLICIES = ("VIS", "CTX", "PLAN", "PLANSHUF")          # secondary: the removal measure M2 as the selection score


def comp_key(p, r):
    return KEY_COMP_IND + 16 * p + r


class BudgetStop(Exception):
    pass


def derange(n, seed):
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if n < 2 or (p != np.arange(n)).all():
            return torch.as_tensor(p)


def gd_gpu_used(jobs, now=None):
    """GPU hours of every earlier GD GPU job (label prefix GPU_LABEL), retries and smoke runs included. A job not
    marked done counts to its last tick + 60 s (ticks are at most 60 s apart); one that ticked within the last 5 min
    may still be running -> RuntimeError (never run two GD GPU jobs at once)."""
    now = now or time.time()
    tot = 0.0
    for j in jobs:
        if not j.get("label", "").startswith(GPU_LABEL):
            continue
        t1 = j["t1"]
        if not j.get("done", True):
            if now - t1 < 300:
                raise RuntimeError(f"GD GPU job '{j['label']}' may still be running (last tick {now - t1:.0f} s ago)")
            t1 = t1 + 60
        tot += (t1 - j["t0"]) / 3600
    return tot


class Budget:
    """combined allowance: this job stops when prior GD GPU hours + its own elapsed time reach allowance - MARGIN_H."""
    def __init__(self, job, allowance_h, prior_h):
        self.job, self.allow_s = job, (allowance_h - prior_h - MARGIN_H) * 3600
        self.allowance_h, self.prior_h = allowance_h, prior_h
        if self.allow_s <= 0:
            raise BudgetStop(f"no GD GPU allowance left: used {prior_h:.4f} h of {allowance_h} h")

    def check(self):
        self.job.tick()
        el = time.time() - self.job.t0
        if el >= self.allow_s:
            raise BudgetStop(f"combined GD GPU use {self.prior_h + el / 3600:.4f} h reached {self.allowance_h - MARGIN_H:.4f} h")


class Runner:
    def __init__(self, root, seed, budget=None):
        self.dir = os.path.join(root, f"s{seed}")
        self.budget, self.log = budget, []
        os.makedirs(self.dir, exist_ok=True)

    def guard(self):
        if self.budget is not None:
            self.budget.check()

    def has(self, name):
        return os.path.exists(os.path.join(self.dir, f"{name}.pt"))

    def unit(self, name, fn):
        p = os.path.join(self.dir, f"{name}.pt")
        if os.path.exists(p):
            return torch.load(p)
        self.guard()
        t = time.time()
        r = fn()
        r = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in r.items()}
        torch.save(r, p)
        self.log.append(dict(unit=name, s=round(time.time() - t, 2)))
        print(os.path.basename(self.dir), self.log[-1], flush=True)
        return r


def chunks(n, bs):
    return [(a, min(n, a + bs)) for a in range(0, n, bs)]


def cat_apply(fn, n, bs, R):
    outs = []
    for a, b in chunks(n, bs):
        R.guard(); outs.append(fn(a, b))
    if isinstance(outs[0], tuple):
        return tuple(torch.cat([o[k] for o in outs]) for k in range(len(outs[0])))
    return torch.cat(outs)


def prep(root, cfg):
    """CPU: tokenizer codes / context of the ranking and evaluation sets, and of the alternative futures (the same
    contexts with an independently sampled valid future, EvalSet reference M_REF). The context encoding of the
    alternative videos must equal the original's (the context frames are identical)."""
    p, pa = os.path.join(root, "inputs.pt"), os.path.join(root, "inputs_alt.pt")
    ev = C.dev2()
    tok = C.load_tok("A_ovr", dev="cpu")
    nR, nE = cfg["n_rank"], cfg["n_eval"]
    if not os.path.exists(p):
        codes_r, ctx_r = C.encode(tok, ev.frames[RANK[:nR]], bs=64, dev="cpu")
        codes_e, ctx_e = C.encode(tok, ev.frames[EVAL[:nE]], bs=64, dev="cpu")
        os.makedirs(root, exist_ok=True)
        torch.save(dict(ctx_r=ctx_r, ctx_e=ctx_e, codes_e=codes_e), p)
    if not os.path.exists(pa):
        inp = torch.load(p)
        codes_a, ctx_a = C.encode(tok, G.alt_future_frames(ev, EVAL[:nE], M_REF), bs=64, dev="cpu")
        assert torch.equal(ctx_a, inp["ctx_e"]), "alternative-future context encoding differs"
        same = (ev.refs[EVAL[:nE], M_REF] == ev.pos[EVAL[:nE]]).flatten(1).all(1)
        torch.save(dict(codes_alt=codes_a, m_ref=M_REF, same_future=same, codes_equal=(codes_a == inp["codes_e"]).all(1)), pa)
    return torch.load(p), torch.load(pa)


class Seed:
    """one model and its evaluation tensors."""
    def __init__(self, seed, dev, cfg, root, budget):
        self.seed, self.dev, self.cfg = seed, torch.device(dev), cfg
        self.R = Runner(root, seed, budget)
        inp, alt = prep(root, cfg)
        self.m = SE.load_sd(os.path.join(DD.ROOT, f"gen_DENSE_s{seed}", "gen.pt"), str(self.dev))
        self.cr, self.ce = inp["ctx_r"].to(self.dev), inp["ctx_e"].to(self.dev)
        self.ke, self.ka = inp["codes_e"].to(self.dev), alt["codes_alt"].to(self.dev)
        nR, nE = cfg["n_rank"], cfg["n_eval"]
        self.ids_r, self.ids_e = torch.tensor(RANK[:nR]), torch.tensor(EVAL[:nE])
        self.nE = nE


BS = 128


def plans_of(S_, ctx, ids, P, state, w=None):
    R = S_.R
    out = [cat_apply(lambda a, b: G.partial_plan(S_.m, ctx[a:b], ids[a:b], KEY_PLAN + p, state,
                                                 None if w is None else w[a:b]), len(ids), BS, R) for p in range(P)]
    return dict(z=torch.stack([o[0] for o in out]), V=torch.stack([o[1] for o in out]))


def maps_of(S_, ctx, Z, Vs, cand):
    out = [cat_apply(lambda a, b: G.state_maps(S_.m, ctx[a:b], Z[p][a:b].to(S_.dev), Vs[p][a:b].to(S_.dev), cand)[:2],
                     Z.shape[1], 64, S_.R) for p in range(Z.shape[0])]
    return dict(U=torch.stack([o[0] for o in out]), M2=torch.stack([o[1] for o in out]))


def block_state(S_, state):
    """E1-U maps and the E2 evaluations of one state (S2 primary, S3 secondary)."""
    R, m, cfg, dev = S_.R, S_.m, S_.cfg, S_.dev
    ce, cr, ids_e, ids_r = S_.ce, S_.cr, S_.ids_e, S_.ids_r
    nE, nR = S_.nE, cfg["n_rank"]
    nS = nE if state == "S2" else min(nE, cfg["n_s3"])
    P = cfg["P"] if state == "S2" else cfg["P3"]
    Pr = cfg["P_rank"] if state == "S2" else cfg["P3_rank"]
    nRs = nR if state == "S2" else min(nR, cfg["n_s3"])
    cand = list(range(HM.K1)) if state == "S2" else None             # S3: each row's own 13 visible slots
    pe = R.unit(f"plans_{state}_eval", lambda: plans_of(S_, ce[:nS], ids_e[:nS], P, state))
    pr = R.unit(f"plans_{state}_rank", lambda: plans_of(S_, cr[:nRs], ids_r[:nRs], Pr, state))
    me = R.unit(f"maps_{state}_eval", lambda: maps_of(S_, ce[:nS], pe["z"], pe["V"], cand))
    mr = R.unit(f"maps_{state}_rank", lambda: maps_of(S_, cr[:nRs], pr["z"], pr["V"], cand))
    if state == "S2":                                   # shuffled values: context c, z_V of plan p of context pi(c)
        nsh = min(nS, cfg["n_shuf"])
        pi = derange(nsh, KEY_PERM)
        R.unit("maps_S2_shuf", lambda: dict(pi=pi, **maps_of(S_, ce[:nsh], pe["z"][:, :nsh][:, pi], pe["V"][:, :nsh][:, pi], cand)))
    # posterior plans: z* of the recorded future, and z*alt of an independently sampled valid future of the same context
    zs = R.unit("zstar", lambda: dict(z=cat_apply(lambda a, b: CC.zstar(m, ce[a:b], S_.ke[a:b]), nE, BS, R)))["z"][:nS]
    za = R.unit("zstar_alt", lambda: dict(z=cat_apply(lambda a, b: CC.zstar(m, ce[a:b], S_.ka[a:b]), nE, BS, R)))["z"][:nS]
    Vpost = pe["V"][0]
    post_map = lambda zz: dict(zip(("U", "M2"), cat_apply(
        lambda a, b: G.state_maps(m, ce[a:b], zz[a:b].to(dev), Vpost[a:b].to(dev), cand)[:2], nS, 64, R)))
    mp = R.unit(f"maps_{state}_post", lambda: post_map(zs))
    mpa = R.unit(f"maps_{state}_postalt", lambda: post_map(za))
    pic = derange(nS, KEY_PERM + 1)
    if state == "S3":                                   # A4: donor plans drawn at the RECIPIENT's visibility pattern
        w = pe["V"][0].clone(); w[:, :HM.K1] = False
        pd = R.unit("plans_S3_donor", lambda: plans_of(S_, ce[:nS][pic], ids_e[:nS][pic], P - 1, "S3", w=w.to(dev)))
        assert torch.equal(pd["V"][0], pe["V"][0]), "donor visibility differs from the recipient's"
        # the donor context's own maps (context pi(c), its plans, the recipient's V): CTX of another context, same V
        md = R.unit("maps_S3_donor", lambda: maps_of(S_, ce[:nS][pic], pd["z"], pd["V"], cand))
    VIS_RAW = {k: torch.nanmean(mr[k].flatten(0, 1), 0) for k in ("U", "M2")}     # nan: never usable in the ranking set
    VIS = {k: G.fill_undefined(v)[0] for k, v in VIS_RAW.items()}

    def scores_for(p):
        """p = None: posterior state. -> {policy: (nS, S, S) score}"""
        sc = {}
        for key, names in (("U", POLICIES), ("M2", M2_POLICIES)):
            A = me[key]                                                      # (P, nS, S, S)
            if p is None:
                own, others, shuf = mp[key], list(range(1, P)), A[0]
            else:
                own, others, shuf = A[p], [q for q in range(P) if q != p], A[(p + P // 2) % P]
            ctx_mean = torch.nanmean(A[others], 0)
            cshuf = ctx_mean[pic] if state == "S2" else torch.nanmean(md[key], 0)
            base = dict(VIS=VIS[key].expand(nS, SD.S, SD.S), CTX=ctx_mean, PLAN=own, PLANSHUF=shuf, CTXSHUF=cshuf)
            if p is None:
                base["POSTMATCH"] = mpa[key]
            suf = "" if key == "U" else "_M2"
            for n_ in list(names) + (["POSTMATCH"] if p is None else []):
                if n_ in base:
                    sc[n_ + suf] = base[n_]
        for r in (1, 2, 3):
            sc[f"RAND{r}"] = G.rand_scores(ids_e[:nS], KEY_RAND + r, nS, "cpu")
        return sc

    def evaluate(zfull, V, sc):
        out, nonfinite = {}, {}
        for name, score in sc.items():
            nonfinite[name] = G.eligible_nonfinite(score, V)
        if any(nonfinite.values()):
            raise ValueError(f"non-finite eligible scores: { {k: v for k, v in nonfinite.items() if v} }")
        for d in DS:
            for name, score in sc.items():
                Gsel = G.select_degree(score, V, d)
                out[f"{name}_d{d}"] = cat_apply(lambda a, b: G.state_ce(m, ce[a:b], zfull[a:b].to(dev), V[a:b].to(dev), Gsel[a:b].to(dev)), nS, BS, R)
        E = G.usable(V).float()
        out["DENSE"] = cat_apply(lambda a, b: G.state_ce(m, ce[a:b], zfull[a:b].to(dev), V[a:b].to(dev), E[a:b].to(dev)), nS, BS, R)
        out["EMPTY"] = cat_apply(lambda a, b: G.state_ce(m, ce[a:b], zfull[a:b].to(dev), V[a:b].to(dev), torch.zeros_like(E[a:b]).to(dev)), nS, BS, R)
        # eligible entries of the evaluated states whose VIS score had to be filled (no ranking state had the edge usable)
        out["_vis_filled"] = torch.tensor([G.eligible_nonfinite(VIS_RAW[k].expand(nS, SD.S, SD.S), V) for k in ("U", "M2")])
        return out

    R.unit(f"eval_post_{state}", lambda: evaluate(zs, Vpost, scores_for(None)))
    cp, cr_ = (cfg["comp_p"], cfg["comp_r"]) if state == "S2" else (cfg["comp3_p"], cfg["comp3_r"])
    for p in range(cp):
        for r in range(cr_):
            zc = R.unit(f"comp_{state}_p{p}_r{r}", lambda: dict(z=cat_apply(
                lambda a, b: G.complete(m, ce[a:b], pe["z"][p][a:b].to(dev), pe["V"][p][a:b].to(dev), ids_e[a:b], comp_key(p, r)), nS, BS, R)))["z"]
            R.unit(f"eval_comp_{state}_p{p}_r{r}", lambda: evaluate(zc, pe["V"][p], scores_for(p)))


def block_m(S_, coupled=False):
    """E1-M1 (independent completions: primary; coupled: secondary) and E1-M3 (independent draws per plan), state S2."""
    R, m, cfg, dev, ce, ids_e = S_.R, S_.m, S_.cfg, S_.dev, S_.ce, S_.ids_e
    pe = torch.load(os.path.join(R.dir, "plans_S2_eval.pt"))
    nm = min(S_.nE, cfg["n_m"])
    pim = derange(nm, KEY_PERM + 2)
    sets = (("m1c", pe["z"][:cfg["Pm"], :nm], lambda p, r: KEY_COMP + r),) if coupled else (
        ("m1", pe["z"][:cfg["Pm"], :nm], comp_key), ("m1_shuf", pe["z"][:1, :nm][:, pim], lambda p, r: comp_key(8, r)))
    for tag, Zv, kf in sets:
        Vv = pe["V"][:Zv.shape[0], :nm]
        for p in range(Zv.shape[0]):
            for r in range(cfg["Rm"]):
                def f(p=p, r=r, Zv=Zv, Vv=Vv, kf=kf):
                    zc = cat_apply(lambda a, b: G.complete(m, ce[a:b], Zv[p][a:b].to(dev), Vv[p][a:b].to(dev), ids_e[a:b], kf(p, r)), nm, BS, R)
                    I = cat_apply(lambda a, b: CC.fast_dep_info(m, ce[a:b], zc[a:b].to(dev), rows=400), nm, 16, R)
                    return dict(z=zc, I=I, key=kf(p, r))
                R.unit(f"{tag}_p{p}_r{r}", f)
    if coupled:
        return
    for tag, Zv, kf in (("m3", pe["z"][:cfg["Pm"], :nm], lambda p: KEY_M3_IND + p), ("m3_shuf", pe["z"][:1, :nm][:, pim], lambda p: KEY_M3_IND + 9)):
        Vv = pe["V"][:Zv.shape[0], :nm]
        for p in range(Zv.shape[0]):
            R.unit(f"{tag}_p{p}", lambda p=p, Zv=Zv, Vv=Vv, kf=kf: dict(key=kf(p), M3=cat_apply(
                lambda a, b: G.m3_map(m, ce[a:b], Zv[p][a:b].to(dev), Vv[p][a:b].to(dev), ids_e[a:b], kf(p), R=cfg["R3"]), nm, 16, R)))


PHASES = (("A_S2", lambda S_: block_state(S_, "S2")),           # primary (E1-U S2, E2 S2)
          ("B_S3", lambda S_: block_state(S_, "S3")),           # secondary
          ("B_M", lambda S_: block_m(S_)),                      # E1-M1 / E1-M3
          ("C_M1coupled", lambda S_: block_m(S_, coupled=True)))


def run_all(seeds, dev, cfg, root, budget=None):
    logs = {}
    for ph, fn in PHASES:
        for seed in seeds:
            S_ = Seed(seed, dev, cfg, root, budget)
            fn(S_)
            logs.setdefault(seed, []).extend(dict(phase=ph, **x) for x in S_.R.log)
            del S_
    return logs


def e0(seed, cfg, root):
    """Experiment 0 (CPU): slot attribution on the D1 DENSE z* of dev2 0..n_e0-1."""
    p = os.path.join(root, f"s{seed}", "e0.json")
    if os.path.exists(p):
        return json.load(open(p))
    ev = C.dev2()
    n = cfg["n_e0"]
    tok = C.load_tok("A_ovr", dev="cpu")
    m = SE.load_sd(os.path.join(DD.ROOT, f"gen_DENSE_s{seed}", "gen.pt"), "cpu")
    zs = []
    for a in range(0, n, 128):
        codes, ctx = C.encode(tok, ev.frames[a:min(n, a + 128)], bs=64, dev="cpu")
        zs.append(CC.zstar(m, ctx, codes))
    zs = torch.cat(zs).numpy().astype(np.int64)
    pos, st4 = ev.pos[:n].numpy(), np.asarray(ev.state4[:n], np.float64)
    gains, attr = SE.slot_attribution(zs, pos, st4)
    # joint gain: all 24 slots together
    nn_ = len(zs); g = np.arange(nn_)
    lin = np.concatenate([st4.reshape(nn_, -1), pos[:, 0].reshape(nn_, -1)], 1)
    lin = (lin - lin.mean(0)) / (lin.std(0) + 1e-9)
    Y = [pos[:, 1:, d, :].reshape(nn_, -1).astype(np.float64) for d in (0, 1)]
    Yc = np.concatenate(Y, 1)
    base = SE.ridge_pred(lin, Yc, g)
    oh = np.zeros((nn_, SD.S * SD.CZ)); oh[np.arange(nn_)[:, None], np.arange(SD.S)[None] * SD.CZ + zs] = 1.0
    pj = SE.ridge_pred(np.concatenate([lin, oh], 1), Yc, g)
    joint = [SE.r2_fold(Y[d], pj[:, 20 * d:20 * d + 20], g) - SE.r2_fold(Y[d], base[:, 20 * d:20 * d + 20], g) for d in (0, 1)]
    mix = [float(min(max(a, 0), max(b, 0)) / max(a, b)) if max(a, b) > 0 else float("nan") for a, b in gains]   # gains clipped at 0
    out = dict(seed=seed, n=int(nn_), gains=np.round(gains, 5).tolist(), attributed=int((attr >= 0).sum()),
               joint_gain=joint, best_single_gain=[float(gains[:, d].max()) for d in (0, 1)], mixing_index=mix,
               distributed=bool((attr < 0).all() and all(joint[d] >= 3 * max(gains[:, d].max(), 1e-9) for d in (0, 1))))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(out, open(p, "w", encoding="utf-8", newline="\n"), indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="40,41")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--e0", action="store_true")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    cfg = SMOKE if a.smoke else FULL
    root = os.path.join(RUNS, "gd_smoke" if a.smoke else "gd")
    if a.prep:
        assert not a.device.startswith("cuda")
        inp, alt = prep(root, cfg)
        print("prep done; alternative futures identical to the recorded one:", int(alt["same_future"].sum()), "of", len(alt["same_future"]),
              "; codes identical:", int(alt["codes_equal"].sum()))
        return
    if not a.smoke and not os.path.exists(os.path.join(RUNS, "GD_RUN_APPROVED")):
        raise SystemExit("refused: GD full runs are not approved (runs/hrc/GD_RUN_APPROVED missing)")
    job, budget = None, None
    t = time.time()
    if a.device.startswith("cuda"):
        mk = os.path.join(RUNS, "GD_GPU_APPROVED")
        if not os.path.exists(mk):
            raise SystemExit("refused: GD on the GPU is not approved (runs/hrc/GD_GPU_APPROVED missing)")
        allowance = float(open(mk).read().split()[0])
        C.ledger.PATH = LEDGER_MAIN
        prior = gd_gpu_used(C.ledger._load()["jobs"])
        if allowance - prior - MARGIN_H <= 0:
            raise SystemExit(f"refused: GD GPU allowance used ({prior:.4f} of {allowance} h)")
        job = C.ledger.Job(f"{GPU_LABEL} {'smoke' if a.smoke else 'full'} seeds {a.seeds} (allowance {allowance} h total, "
                           f"{prior:.4f} h used before; 8 GiB)", mem_gib=8.0)
        budget = Budget(job, allowance, prior)
    status = "complete"
    logs = {}
    try:
        if a.e0:
            for seed in seeds:
                print(json.dumps({k: v for k, v in e0(seed, cfg, root).items() if k != "gains"}))
            return
        logs = run_all(seeds, a.device, cfg, root, budget)
    except BudgetStop as e:
        status = f"stopped by the budget guard: {e}"
        print(status)
    finally:
        info = dict(status=status, s=round(time.time() - t, 1), device=a.device, seeds=seeds, cfg=cfg, log=logs)
        if job is not None:
            info.update(peak_mem_gib=torch.cuda.max_memory_allocated() / 2 ** 30, job_t0=job.t0,
                        prior_gd_gpu_h=budget.prior_h, allowance_h=budget.allowance_h)
            job.close()
            info["job_h"] = (time.time() - job.t0) / 3600
        if not a.e0:
            os.makedirs(root, exist_ok=True)
            json.dump(info, open(os.path.join(root, f"timing_{a.device.split(':')[0]}_{int(t)}.json"), "w", encoding="utf-8", newline="\n"), indent=1, default=str)
        print("total s", round(time.time() - t, 1), {k: v for k, v in info.items() if k in ("status", "peak_mem_gib", "job_h")})


if __name__ == "__main__":
    main()
