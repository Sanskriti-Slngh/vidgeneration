"""CD0, the dense-model context-dependence check (CONTEXT_DEPENDENT_EXPERIMENT_MATRIX.md §2, §5.1, §5.2).

ONE GPU job for both seeds (user approval 2027-01-01: <= 0.15 GPU-h, <= 8 GiB, FP32, keyed noise on CPU, graphs and
statistics on CPU). Stage order:
  CPU  encode every context (FP32, CPU), z*-free inputs, masks, clusters (k-means), derangement   -> inputs.pt
  GPU  per seed, GO-critical first: z*, two prior samples and two leak-free maps (ranking + evaluation sets);
       graphs built on CPU (numpy); RM-CE under DENSE, EMPTY, G-global, G-oracle, G-shuf (rho 0.10, 0.20);
       then the secondary units: leaky map, G-leaky / G-count / G-cluster / G-vis / G-vis-eff RM-CE, pre-pass
       states, the counterfactual pairs' samples and maps.
  Every unit is saved the moment it finishes (runs/hrc/cd0/s<seed>/<unit>.pt). At 0.145 h of job wall time the job
  stops, keeps what is complete, and closes its ledger entry. The statistics and the GO decision are in
  cd0_analyze.py (CPU); the CPU re-computation for the hardware amendment is cd0_cpu_verify.py."""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hrc_common as H  # noqa: E402
H.set_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402

import hrc_sd as SD, hrc_sd_d as DD, hrc_sd_eval as SE, hrc_sd_precheck as D0  # noqa: E402
import cd_common as CC, cd0_pairs as CP  # noqa: E402

C = H.C
LEDGER_MAIN = "I:/tiyavideoproj/vidgeneration/rncm/results/hrc/gpu_ledger.json"
C.ledger.PATH = LEDGER_MAIN
OUT = os.path.join(os.path.dirname(DD.ROOT), "cd0")
RES = os.path.join(H.RES, "cd_design")
SEEDS = (40, 41)
RANK, EVAL = list(range(256, 512)), list(range(512, 768))
KEYS = (85_001, 85_002)
RHOS = (0.10, 0.20)
K_OF = {r: int(round(r * SD.S * (SD.S - 1))) for r in RHOS}
LIMIT_H = 0.145
MEM_GIB = 8.0
KCLU, SEED_CLU, SEED_PERM = 4, 85_200, 85_100


class BudgetStop(Exception):
    pass


# ------------------------------------------------------------------------------------------------ CPU stage
def pooled(ctx):
    return ctx.mean((-1, -2)).reshape(len(ctx), -1).numpy().astype(np.float64)


def kmeans(X, K, seed, restarts=10, iters=100):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        cen = X[rng.choice(len(X), K, replace=False)]
        for _ in range(iters):
            lab = ((X[:, None] - cen[None]) ** 2).sum(-1).argmin(1)
            new = np.stack([X[lab == k].mean(0) if (lab == k).any() else cen[k] for k in range(K)])
            if np.allclose(new, cen):
                break
            cen = new
        inertia = ((X - cen[lab]) ** 2).sum()
        if best is None or inertia < best[0]:
            best = (inertia, cen, lab)
    return best[1], best[2]


def derangement(n, seed):
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if (p != np.arange(n)).all():
            return p


def cpu_inputs():
    path = os.path.join(OUT, "inputs.pt")
    if os.path.exists(path):
        return torch.load(path)
    ev = C.dev2()
    tok = C.load_tok("A_ovr", dev="cpu")
    t = time.time()
    codes_r, ctx_r = C.encode(tok, ev.frames[RANK], bs=64, dev="cpu")       # CPU: autocast off, FP32
    codes_e, ctx_e = C.encode(tok, ev.frames[EVAL], bs=64, dev="cpu")
    P = CP.build()
    _, ctx_p = C.encode(tok, torch.from_numpy(P["frames"]), bs=64, dev="cpu")
    t_enc = time.time() - t
    Xr, Xe = pooled(ctx_r), pooled(ctx_e)
    mu, sd = Xr.mean(0), Xr.std(0) + 1e-8
    cen, lab_r = kmeans((Xr - mu) / sd, KCLU, SEED_CLU)
    lab_e = (((Xe - mu) / sd)[:, None] - cen[None]) ** 2
    inp = dict(codes_r=codes_r, ctx_r=ctx_r, codes_e=codes_e, ctx_e=ctx_e, ctx_p=ctx_p,
               masks_e=D0.pm_masks_for(EVAL), clu_r=torch.as_tensor(lab_r), clu_e=torch.as_tensor(lab_e.sum(-1).argmin(1)),
               perm_e=torch.as_tensor(derangement(len(EVAL), SEED_PERM)),
               pairs={k: torch.as_tensor(v) for k, v in P.items() if k != "frames" and k != "U"},
               fb_r=torch.as_tensor(CP.first_bounce(ev.state4[RANK])), fb_e=torch.as_tensor(CP.first_bounce(ev.state4[EVAL])),
               labels_r=ev.labels[RANK], labels_e=ev.labels[EVAL], t_encode_cpu_s=t_enc)
    os.makedirs(OUT, exist_ok=True)
    torch.save(inp, path)
    return inp


# ------------------------------------------------------------------------------------------------ graphs (CPU)
def graphs(seed, d, inp, which):
    """-> {name: (B, S, S) or (B, n_masks, S, S) float tensors} for the requested family."""
    I1r, I2r = d["I1_rank"].numpy(), d["I2_rank"].numpy()
    gscore = np.nanmean(np.concatenate([I1r, I2r]), 0)
    out = {}
    B = d["I1_eval"].shape[0]
    for rho in RHOS:
        k, tag = K_OF[rho], f"{rho:.2f}"
        if which == "primary":
            out[f"global_{tag}"] = np.broadcast_to(CC.topk_graph(gscore[None], k)[0], (B, SD.S, SD.S)).copy()
            orc = CC.topk_graph(d["I1_eval"].numpy(), k)
            out[f"oracle_{tag}"] = orc
            out[f"shuf_{tag}"] = orc[inp["perm_e"].numpy()]
        else:
            orc = CC.topk_graph(d["I1_eval"].numpy(), k)
            out[f"leaky_{tag}"] = CC.topk_graph(d["Il_eval"].numpy(), k)
            out[f"count_{tag}"] = CC.count_graph(gscore, orc.sum(1))
            clu_r, clu_e = inp["clu_r"].numpy(), inp["clu_e"].numpy()
            cg = np.stack([CC.topk_graph(np.nanmean(np.concatenate([I1r[clu_r == c], I2r[clu_r == c]]), 0)[None], k)[0]
                           for c in range(KCLU)])
            out[f"cluster_{tag}"] = cg[clu_e]
            mk = inp["masks_e"].numpy()
            out[f"vis_{tag}"] = CC.vis_graph(gscore, mk, k)
            out[f"viseff_{tag}"] = CC.vis_graph(gscore, mk, k, effective=True)
    if which == "primary":
        out["dense"] = np.broadcast_to(SD.OFFDIAG.numpy().astype(np.float32), (B, SD.S, SD.S)).copy()
        out["empty"] = np.zeros((B, SD.S, SD.S), np.float32)
    return {k: torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float32) for k, v in out.items()}


# ------------------------------------------------------------------------------------------------ GPU job
class Runner:
    def __init__(self, job, t0):
        self.job, self.t0, self.log = job, t0, []

    def guard(self):
        self.job.tick()
        if time.time() - self.t0 > LIMIT_H * 3600:
            raise BudgetStop(f"{(time.time() - self.t0) / 3600:.4f} h >= {LIMIT_H} h")

    def unit(self, seed, name, fn):
        path = os.path.join(OUT, f"s{seed}", f"{name}.pt")
        if os.path.exists(path):
            return torch.load(path)
        self.guard()
        torch.cuda.synchronize(); t = time.time()
        r = fn()
        torch.cuda.synchronize()
        r = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in r.items()}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(r, path)
        self.log.append(dict(seed=seed, unit=name, s=round(time.time() - t, 2), t_job_h=round((time.time() - self.t0) / 3600, 4)))
        print(self.log[-1], flush=True)
        return r


def batched(fn, n, bs, guard):
    outs = []
    for a in range(0, n, bs):
        guard()
        outs.append(fn(a, min(n, a + bs)))
    return torch.cat(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="CPU-only: run the stage order on 8 contexts, no ledger")
    a = ap.parse_args()
    inp = cpu_inputs()
    if a.smoke:
        return smoke(inp)
    assert torch.cuda.is_available() and os.path.samefile(C.ledger.PATH, LEDGER_MAIN)
    dev = torch.device("cuda")
    job = C.ledger.Job("CD0 dense-model context-dependence check (both seeds; cap 0.15 h, 8 GiB)", mem_gib=MEM_GIB)
    t0 = job.t0
    R = Runner(job, t0)
    status = "complete"
    torch.cuda.reset_peak_memory_stats()
    try:
        g = lambda x: x.to(dev)
        ctx_r, ctx_e, ctx_p = g(inp["ctx_r"]), g(inp["ctx_e"]), g(inp["ctx_p"])
        codes_e = g(inp["codes_e"])
        ids_r, ids_e, ids_p = torch.tensor(RANK), torch.tensor(EVAL), inp["pairs"]["key_ids"].long()
        models = {s: SE.load_sd(os.path.join(DD.ROOT, f"gen_DENSE_s{s}", "gen.pt"), "cuda") for s in SEEDS}
        D = {s: {} for s in SEEDS}

        def samples(m, ctx, ids):
            return {f"z{i + 1}": batched(lambda a_, b_: CC.sample_prior(m, ctx[a_:b_], ids[a_:b_], key), len(ids), 256, R.guard)
                    for i, key in enumerate(KEYS)}

        def maps(m, ctx, zz):
            return {f"I{i + 1}": batched(lambda a_, b_: CC.fast_dep_info(m, ctx[a_:b_], zz[f"z{i + 1}"][a_:b_].to(dev), rows=400),
                                         len(ctx), 64, R.guard) for i in range(2)}

        def rmce(m, G, zs):
            mk = g(inp["masks_e"])
            return {n: batched(lambda a_, b_: CC.rmce_rows(m, ctx_e[a_:b_], zs[a_:b_], mk[a_:b_], g(G[n][a_:b_])), len(EVAL), 256, R.guard)
                    for n in G}

        # ---- phase A: GO-critical, both seeds
        for s in SEEDS:
            m, d = models[s], D[s]
            d.update(R.unit(s, "zstar_eval", lambda: dict(zstar=CC.zstar(m, ctx_e, codes_e))))
            zr = R.unit(s, "samples_rank", lambda: samples(m, ctx_r, ids_r))
            ze = R.unit(s, "samples_eval", lambda: samples(m, ctx_e, ids_e))
            ir = R.unit(s, "maps_rank", lambda: maps(m, ctx_r, zr))
            ie = R.unit(s, "maps_eval", lambda: maps(m, ctx_e, ze))
            d.update(I1_rank=ir["I1"], I2_rank=ir["I2"], I1_eval=ie["I1"], I2_eval=ie["I2"])
            G = R.unit(s, "graphs_primary", lambda: graphs(s, d, inp, "primary"))
            R.unit(s, "rmce_primary", lambda: rmce(m, G, g(d["zstar"])))
        # ---- phase B: secondary, both seeds
        for s in SEEDS:
            m, d = models[s], D[s]
            il = R.unit(s, "map_leaky_eval", lambda: dict(I=CC.fast_dep_info(m, ctx_e, g(d["zstar"]), rows=400)))
            d["Il_eval"] = il["I"]
            G2 = R.unit(s, "graphs_secondary", lambda: graphs(s, d, inp, "secondary"))
            R.unit(s, "rmce_secondary", lambda: rmce(m, G2, g(d["zstar"])))
            R.unit(s, "prepass", lambda: dict(rank=batched(lambda a_, b_: CC.prepass_states(m, ctx_r[a_:b_]), len(RANK), 128, R.guard),
                                              eval=batched(lambda a_, b_: CC.prepass_states(m, ctx_e[a_:b_]), len(EVAL), 128, R.guard),
                                              hbar_rank=m.ctx_summary(ctx_r)[1].float(), hbar_eval=m.ctx_summary(ctx_e)[1].float()))
            zp = R.unit(s, "samples_pairs", lambda: samples(m, ctx_p, ids_p))
            R.unit(s, "maps_pairs", lambda: maps(m, ctx_p, zp))
    except BudgetStop as e:
        status = f"stopped by the budget guard: {e}"
        print(status, flush=True)
    finally:
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
        job.close()
    hours = round((time.time() - t0) / 3600, 4)
    rec = dict(status=status, job_hours=hours, limit_h=LIMIT_H, cap_h=0.15, mem_cap_gib=MEM_GIB, peak_mem_gib=round(peak, 3),
               units=R.log, ledger=LEDGER_MAIN, ledger_total_after=C.ledger.total(),
               t_encode_cpu_s=inp["t_encode_cpu_s"], fp32=True, keyed_noise="cpu generators")
    os.makedirs(RES, exist_ok=True)
    json.dump(rec, open(os.path.join(RES, "cd0_gpu_job.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    print(json.dumps({k: v for k, v in rec.items() if k != "units"}, indent=1))


def smoke(inp):
    """CPU dry run of every stage on 8 contexts (no GPU, no ledger, nothing saved under runs/)."""
    m = SE.load_sd(os.path.join(DD.ROOT, "gen_DENSE_s40", "gen.pt"), "cpu")
    n = 8
    ctx, codes = inp["ctx_e"][:n], inp["codes_e"][:n]
    ids = torch.tensor(EVAL[:n])
    zs = CC.zstar(m, ctx, codes)
    z = {f"z{i + 1}": CC.sample_prior(m, ctx, ids, k) for i, k in enumerate(KEYS)}
    I = {f"I{i + 1}": CC.fast_dep_info(m, ctx, z[f"z{i + 1}"]) for i in range(2)}
    d = dict(I1_rank=I["I1"], I2_rank=I["I2"], I1_eval=I["I1"], I2_eval=I["I2"], Il_eval=CC.fast_dep_info(m, ctx, zs))
    sub = dict(inp); sub["perm_e"] = torch.as_tensor(derangement(n, 0)); sub["masks_e"] = inp["masks_e"][:n]; sub["clu_e"] = inp["clu_e"][:n]; sub["clu_r"] = inp["clu_r"][:n]
    G = {**graphs(40, d, sub, "primary"), **graphs(40, d, sub, "secondary")}
    rm = {k: float(CC.rmce_rows(m, ctx, zs, inp["masks_e"][:n], v).mean()) for k, v in G.items()}
    pp = CC.prepass_states(m, ctx)
    print(json.dumps(dict(shapes={k: list(v.shape) for k, v in G.items()}, rmce=rm, prepass=list(pp.shape)), indent=1))


if __name__ == "__main__":
    main()
