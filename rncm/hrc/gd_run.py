"""GD Experiments 0-2 runner (GENERATED_DEPENDENCE_REVIEW_AND_PROTOCOL.md §3.1-§3.3).

  python gd_run.py --smoke [--device cpu]          timing / plumbing on 4 contexts (no approval needed; outputs under
                                                     runs/hrc/gd_smoke, never analysed)
  python gd_run.py --seed 40 --device cpu|cuda      full run: REFUSED unless runs/hrc/GD_RUN_APPROVED exists; the GPU
                                                     additionally needs runs/hrc/GD_GPU_APPROVED (budget in its text)
Units are saved as they finish (runs/hrc/gd/s<seed>/<unit>.pt) and skipped if present."""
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
KEY_PLAN, KEY_COMP, KEY_M3, KEY_PERM, KEY_RAND = 87_001, 87_101, 87_201, 87_400, 87_500
DS = (1, 2)
FULL = dict(n_rank=256, n_eval=256, P=8, P_rank=4, n_shuf=128, n_s3=128, P3=4, P3_rank=2, n_m=64, Pm=4, Rm=4, R3=8,
            comp_p=2, comp_r=2, comp3_p=2, comp3_r=1, n_e0=2048)
SMOKE = dict(n_rank=4, n_eval=4, P=2, P_rank=2, n_shuf=4, n_s3=4, P3=2, P3_rank=2, n_m=4, Pm=2, Rm=2, R3=2,
             comp_p=2, comp_r=1, comp3_p=1, comp3_r=1, n_e0=64)
POLICIES = ("VIS", "CTX", "PLAN", "PLANSHUF", "CTXSHUF", "RAND1", "RAND2", "RAND3")


class BudgetStop(Exception):
    pass


def derange(n, seed):
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if n < 2 or (p != np.arange(n)).all():
            return torch.as_tensor(p)


class Runner:
    def __init__(self, root, seed, job=None, limit_h=None):
        self.dir = os.path.join(root, f"s{seed}")
        self.job, self.limit_h, self.t0, self.log = job, limit_h, time.time(), []
        os.makedirs(self.dir, exist_ok=True)

    def guard(self):
        if self.job is not None:
            self.job.tick()
            if time.time() - self.job.t0 > self.limit_h * 3600:
                raise BudgetStop(f"{(time.time() - self.job.t0) / 3600:.4f} h >= {self.limit_h} h")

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
        print(self.log[-1], flush=True)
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


def run_seed(seed, dev, cfg, root, job=None, limit_h=None):
    dev = torch.device(dev)
    R = Runner(root, seed, job, limit_h)
    ev = C.dev2()
    tok = C.load_tok("A_ovr", dev="cpu")
    nR, nE = cfg["n_rank"], cfg["n_eval"]
    inp_p = os.path.join(root, "inputs.pt")
    if os.path.exists(inp_p):
        inp = torch.load(inp_p)
    else:
        codes_r, ctx_r = C.encode(tok, ev.frames[RANK[:nR]], bs=64, dev="cpu")
        codes_e, ctx_e = C.encode(tok, ev.frames[EVAL[:nE]], bs=64, dev="cpu")
        inp = dict(ctx_r=ctx_r, ctx_e=ctx_e, codes_e=codes_e)
        torch.save(inp, inp_p)
    m = SE.load_sd(os.path.join(DD.ROOT, f"gen_DENSE_s{seed}", "gen.pt"), str(dev))
    cr, ce, ke = inp["ctx_r"].to(dev), inp["ctx_e"].to(dev), inp["codes_e"].to(dev)
    ids_r, ids_e = torch.tensor(RANK[:nR]), torch.tensor(EVAL[:nE])
    z1 = list(range(HM.K1))
    BS = 128

    def plans(ctx, ids, P, state):
        out = [cat_apply(lambda a, b: G.partial_plan(m, ctx[a:b], ids[a:b], KEY_PLAN + p, state), len(ids), BS, R) for p in range(P)]
        return dict(z=torch.stack([o[0] for o in out]), V=torch.stack([o[1] for o in out]))

    def maps(ctx, Z, Vs, cand):
        out = [cat_apply(lambda a, b: G.state_maps(m, ctx[a:b], Z[p][a:b].to(dev), Vs[p][a:b].to(dev), cand)[:2], Z.shape[1], 64, R)
               for p in range(Z.shape[0])]
        return dict(U=torch.stack([o[0] for o in out]), M2=torch.stack([o[1] for o in out]))

    res = {}
    for state in ("S2", "S3"):
        nS = nE if state == "S2" else min(nE, cfg["n_s3"])
        P = cfg["P"] if state == "S2" else cfg["P3"]
        Pr = cfg["P_rank"] if state == "S2" else cfg["P3_rank"]
        nRs = nR if state == "S2" else min(nR, cfg["n_s3"])
        cand = z1 if state == "S2" else None              # S3: each row's own 13 visible slots
        pe = R.unit(f"plans_{state}_eval", lambda: plans(ce[:nS], ids_e[:nS], P, state))
        pr = R.unit(f"plans_{state}_rank", lambda: plans(cr[:nRs], ids_r[:nRs], Pr, state))
        me = R.unit(f"maps_{state}_eval", lambda: maps(ce[:nS], pe["z"], pe["V"], cand))
        mr = R.unit(f"maps_{state}_rank", lambda: maps(cr[:nRs], pr["z"], pr["V"], cand))
        if state == "S2":                                   # shuffled values: context c, z_V of plan p of context pi(c)
            nsh = min(nS, cfg["n_shuf"])
            pi = derange(nsh, KEY_PERM)
            R.unit("maps_S2_shuf", lambda: dict(pi=pi, **maps(ce[:nsh], pe["z"][:, :nsh][:, pi], pe["V"][:, :nsh][:, pi], cand)))
        # posterior plans: z* from the real future; state (c, z*_V) with the same V as the prior plans of c
        zs = R.unit(f"zstar_{state}", lambda: dict(z=cat_apply(lambda a, b: CC.zstar(m, ce[a:b], ke[a:b]), nS, BS, R)))["z"]
        Vpost = pe["V"][0]
        mp = R.unit(f"maps_{state}_post", lambda: dict(zip(("U", "M2"), cat_apply(
            lambda a, b: G.state_maps(m, ce[a:b], zs[a:b].to(dev), Vpost[a:b].to(dev), cand)[:2], nS, 64, R))))
        vis = torch.nanmean(mr["U"].flatten(0, 1), 0)                              # (S, S): ranking-set mean
        U = me["U"]                                                                  # (P, nS, S, S)
        pic = derange(nS, KEY_PERM + 1)

        def scores_for(p):
            """p = None: posterior state. -> {policy: (nS, S, S) score}"""
            if p is None:
                own, others, shuf = mp["U"], list(range(1, P)), U[0]
            else:
                own, others, shuf = U[p], [q for q in range(P) if q != p], U[(p + P // 2) % P]
            ctx_mean = torch.nanmean(U[others], 0)
            sc = dict(VIS=vis.expand(nS, SD.S, SD.S), CTX=ctx_mean, PLAN=own, PLANSHUF=shuf, CTXSHUF=ctx_mean[pic])
            for r in (1, 2, 3):
                sc[f"RAND{r}"] = G.rand_scores(ids_e[:nS], KEY_RAND + r, nS, "cpu")
            return sc

        def evaluate(zfull, V, sc):
            out = {}
            for d in DS:
                for name in POLICIES:
                    Gsel = G.select_degree(sc[name], V, d)
                    out[f"{name}_d{d}"] = cat_apply(lambda a, b: G.state_ce(m, ce[a:b], zfull[a:b].to(dev), V[a:b].to(dev), Gsel[a:b].to(dev)), nS, BS, R)
            E = G.usable(V).float()
            out["DENSE"] = cat_apply(lambda a, b: G.state_ce(m, ce[a:b], zfull[a:b].to(dev), V[a:b].to(dev), E[a:b].to(dev)), nS, BS, R)
            out["EMPTY"] = cat_apply(lambda a, b: G.state_ce(m, ce[a:b], zfull[a:b].to(dev), V[a:b].to(dev), torch.zeros_like(E[a:b]).to(dev)), nS, BS, R)
            return out

        res[f"eval_post_{state}"] = R.unit(f"eval_post_{state}", lambda: evaluate(zs, Vpost, scores_for(None)))
        cp, cr_ = (cfg["comp_p"], cfg["comp_r"]) if state == "S2" else (cfg["comp3_p"], cfg["comp3_r"])
        for p in range(cp):
            for r in range(cr_):
                zc = R.unit(f"comp_{state}_p{p}_r{r}", lambda: dict(z=cat_apply(
                    lambda a, b: G.complete(m, ce[a:b], pe["z"][p][a:b].to(dev), pe["V"][p][a:b].to(dev), ids_e[a:b], KEY_COMP + r), nS, BS, R)))["z"]
                R.unit(f"eval_comp_{state}_p{p}_r{r}", lambda: evaluate(zc, pe["V"][p], scores_for(p)))

    # ---- E1-M1 (CD0 link) and E1-M3 (future interactions), state S2
    pe = torch.load(os.path.join(R.dir, "plans_S2_eval.pt"))
    nm = min(nE, cfg["n_m"])
    pim = derange(nm, KEY_PERM + 2)
    for tag, Zv in (("m1", pe["z"][:cfg["Pm"], :nm]), ("m1_shuf", pe["z"][:1, :nm][:, pim])):
        Vv = pe["V"][:Zv.shape[0], :nm]
        for p in range(Zv.shape[0]):
            for r in range(cfg["Rm"]):
                def f(p=p, r=r):
                    zc = cat_apply(lambda a, b: G.complete(m, ce[a:b], Zv[p][a:b].to(dev), Vv[p][a:b].to(dev), ids_e[a:b], KEY_COMP + r), nm, BS, R)
                    I = cat_apply(lambda a, b: CC.fast_dep_info(m, ce[a:b], zc[a:b].to(dev), rows=400), nm, 16, R)
                    return dict(z=zc, I=I)
                R.unit(f"{tag}_p{p}_r{r}", f)
    for tag, Zv in (("m3", pe["z"][:cfg["Pm"], :nm]), ("m3_shuf", pe["z"][:1, :nm][:, pim])):
        Vv = pe["V"][:Zv.shape[0], :nm]
        for p in range(Zv.shape[0]):
            R.unit(f"{tag}_p{p}", lambda p=p: dict(M3=cat_apply(
                lambda a, b: G.m3_map(m, ce[a:b], Zv[p][a:b].to(dev), Vv[p][a:b].to(dev), ids_e[a:b], KEY_M3, R=cfg["R3"]), nm, 16, R)))
    return R.log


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
    ap.add_argument("--seed", type=int, default=40)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--e0", action="store_true")
    a = ap.parse_args()
    cfg = SMOKE if a.smoke else FULL
    root = os.path.join(RUNS, "gd_smoke" if a.smoke else "gd")
    if not a.smoke and not os.path.exists(os.path.join(RUNS, "GD_RUN_APPROVED")):
        raise SystemExit("refused: GD full runs are not approved (runs/hrc/GD_RUN_APPROVED missing)")
    job, limit = None, None
    if a.device.startswith("cuda"):
        mk = os.path.join(RUNS, "GD_GPU_APPROVED")
        if not os.path.exists(mk):
            raise SystemExit("refused: GD on the GPU is not approved (runs/hrc/GD_GPU_APPROVED missing)")
        limit = float(open(mk).read().split()[0])
        C.ledger.PATH = LEDGER_MAIN
        job = C.ledger.Job(f"GD Experiments 1-2 s{a.seed} (cap {limit} h)", mem_gib=8.0)
    t = time.time()
    try:
        if a.e0:
            print(json.dumps({k: v for k, v in e0(a.seed, cfg, root).items() if k != "gains"}))
        else:
            log = run_seed(a.seed, a.device, cfg, root, job, limit)
            json.dump(dict(log=log, s=time.time() - t, device=a.device, cfg=cfg),
                      open(os.path.join(root, f"s{a.seed}", "timing.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    except BudgetStop as e:
        print("stopped by the budget guard:", e)
    finally:
        if job is not None:
            job.close()
    print("total s", round(time.time() - t, 1))


if __name__ == "__main__":
    main()
