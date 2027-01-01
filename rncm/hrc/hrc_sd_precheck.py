"""D0: masked-dense pre-check (PROTOCOL_HRC.md §15; preregistered 2026-12-31 before any D0 result). CPU only; no
training; reads S1 outputs and never writes them. User approval (2026-12-31): "Proceed with: writing the preregistered
addendum; discovery/evaluation context separation; matched-density random controls; the four sparsity levels; CPU
correctness tests. No training, no GPU, no changes to existing S1 results."

Question: is the ~10 nats per context that the dense plan prior gains from its edges (S1 validation: RM-CE 15.5 dense
vs 25.4 empty-graph-trained) concentrated in a few edges, i.e. does a sparse graph of the MEASURED dependencies keep much
more of it than a random graph of the same density?

Model: the S1 dense arm SDd_s<seed> (runs/hrc/gen_SDd_s<seed>/gen.pt), evaluated with fixed binary graphs G (no
fine-tuning). Discovery: the S1 `struct` dependence map I[c, i, j] of SDd_s<seed> on dev2 contexts 0..n_str-1 (0..255).
Graphs from discovery only:
  measured_rho   the k = round(rho * 552) off-diagonal edges with the largest context-mean I (ties: lower flat index)
  random_rho_r   hrc_sd.random_graph(rho, 64_000 + 1000 * seed_index + 100 * level + r), r = 0..2 (same k exactly)
  dense, empty   references
rho in {0.05, 0.10, 0.20, 0.40}. Evaluation: dev2 contexts 256..1279 (disjoint from discovery; enforced): RM-CE of SDd's
posterior-argmax codes z* exactly as S1 (§14.3: 8 masks per context, k ~ U{1..24}, 24 x mean hidden CE; masks from a
CPU generator seeded 62_001 * 10^5 + context id), per context, for every graph.
Readouts per seed and rho (§15.3): retention = (RM-CE_empty - RM-CE_G) / (RM-CE_empty - RM-CE_dense); the paired
difference  Delta = mean_r RM-CE_random_r - RM-CE_measured  (bootstrap over contexts, 2,000 resamples, 95% CI).
-> results/hrc/sd_s1/precheck_D0.json (+ per-context values in runs/hrc/sd_s1/SDd_s<seed>/precheck_D0.npz)
usage: venv python rncm/hrc/hrc_sd_precheck.py --seed 40   (then --analyze)"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
H.set_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402
C = H.C
import hrc_sd as SD  # noqa: E402
import hrc_sd_eval as SE  # noqa: E402   (read-only use: load_sd, zstar_only, boot, N_PM, SEED_PM)

SEEDS = (40, 41)
DENS = (0.05, 0.10, 0.20, 0.40)
N_RAND, SEED_RAND = 3, 64_000
EVAL_START, N_EVAL = 256, 1024
MARGIN = 1.0                                   # nats per context (the S1 R2 margin)
CONC_RHO, CONC_RET = 0.10, 0.50                # "value concentrated": measured_0.10 retains >= half
RES = os.path.join(H.RES, "sd_s1")


def pm_masks_for(ids, seed=SE.SEED_PM):
    """S1's any-order masks (hrc_sd_eval.pm_masks) for arbitrary context ids: one generator per context id."""
    out = torch.zeros(len(ids), SE.N_PM, SD.S, dtype=torch.bool)
    for t, c in enumerate(ids):
        g = torch.Generator().manual_seed(seed * 100_000 + int(c))
        k = torch.randint(1, SD.S + 1, (SE.N_PM,), generator=g)
        out[t] = torch.rand(SE.N_PM, SD.S, generator=g).argsort(-1).argsort(-1) < k[:, None]
    return out


def measured_graph(I, rho):
    """top round(rho * 552) off-diagonal edges by context-mean I (n, S, S); ties -> lower flat index."""
    off = SD.OFFDIAG.numpy()
    score = np.where(off, np.nanmean(np.where(off[None], I, 0.0), 0), -np.inf).ravel()
    k = int(round(float(rho) * SD.S * (SD.S - 1)))
    order = np.lexsort((np.arange(score.size), -score))[:k]
    G = np.zeros(SD.S * SD.S, np.float32); G[order] = 1.0
    return torch.as_tensor(G.reshape(SD.S, SD.S))


def random_graphs(rho, seed, level):
    si = SEEDS.index(seed) if seed in SEEDS else 0
    return [SD.random_graph(rho, SEED_RAND + 1000 * si + 100 * level + r) for r in range(N_RAND)]


def graphs_for(I, seed):
    gs = dict(dense=torch.ones(SD.S, SD.S) * SD.OFFDIAG, empty=torch.zeros(SD.S, SD.S))
    for lv, rho in enumerate(DENS):
        gs[f"measured_{rho:.2f}"] = measured_graph(I, rho)
        for r, g in enumerate(random_graphs(rho, seed, lv)):
            gs[f"random_{rho:.2f}_{r}"] = g
    return gs


@torch.no_grad()
def rmce(m, ctx, zs, masks, G):
    """per-context RM-CE (B,) of codes zs under the fixed graph G (S, S), masks (B, N_PM, S) - S1's estimator."""
    B = ctx.shape[0]
    g = G.to(ctx.device).float().expand(B, SD.S, SD.S).clone()
    g[:, ~SD.OFFDIAG.to(ctx.device)] = 1.0
    nll = torch.zeros(B, device=ctx.device)
    for k in range(masks.shape[1]):
        hid = masks[:, k].to(ctx.device)
        ce = -SD.plan_lp(m, ctx, zs, hid, g).gather(-1, zs[..., None])[..., 0]
        nll += SD.S * (ce * hid).sum(1) / hid.sum(1)
    return (nll / masks.shape[1]).cpu().numpy()


def run_seed(seed, root, models, eval_start=EVAL_START, n_eval=N_EVAL, bs=64):
    assert not torch.cuda.is_initialized()
    arm = f"SDd_s{seed}"
    S = np.load(os.path.join(root, arm, "struct.npz"))
    I, n_disc = S["I"], int(S["n"])
    assert I.shape[0] == n_disc
    disc, ev_ids = set(range(n_disc)), list(range(eval_start, eval_start + n_eval))
    if disc & set(ev_ids):
        raise ValueError(f"evaluation contexts overlap discovery contexts 0..{n_disc - 1} (§15.2)")
    gs = graphs_for(I, seed)
    tok = C.load_tok("A_ovr", dev="cpu")
    ev = C.dev2()
    codes, ctx = C.encode(tok, ev.frames[eval_start:eval_start + n_eval], bs=64, dev="cpu")
    m = SE.load_sd(os.path.join(models, f"gen_{arm}", "gen.pt"), torch.device("cpu"))
    masks = pm_masks_for(ev_ids)
    out = {k: [] for k in gs}
    zs_all = []
    t0 = time.time()
    for i in range(0, n_eval, bs):
        j = min(n_eval, i + bs)
        zs = torch.as_tensor(SE.zstar_only(m, ctx[i:j], codes[i:j]).astype(np.int64))
        zs_all.append(zs.numpy())
        for name, G in gs.items():
            out[name].append(rmce(m, ctx[i:j], zs, masks[i:j], G))
        print("D0", arm, j, "/", n_eval, round(time.time() - t0), "s", flush=True)
    res = {k: np.concatenate(v) for k, v in out.items()}
    q = os.path.join(root, arm, "precheck_D0.npz")
    np.savez(q + ".tmp.npz", eval_ids=np.array(ev_ids), n_disc=n_disc, zstar=np.concatenate(zs_all).astype(np.int16),
             graphs=np.stack([gs[k].numpy() for k in gs]), graph_names=np.array(list(gs)), **{f"rmce_{k}": v for k, v in res.items()})
    os.replace(q + ".tmp.npz", q)
    assert not torch.cuda.is_initialized()
    return q


def analyze_seed(npz):
    Z = np.load(npz)
    R = lambda k: Z[f"rmce_{k}"].astype(np.float64)
    dense, empty = R("dense"), R("empty")
    span = empty.mean() - dense.mean()
    out = dict(n_eval=int(len(dense)), n_disc=int(Z["n_disc"]), rmce_dense=float(dense.mean()), rmce_empty=float(empty.mean()),
               edges_value_total=float(span), levels={})
    for rho in DENS:
        meas = R(f"measured_{rho:.2f}")
        rnd = np.stack([R(f"random_{rho:.2f}_{r}") for r in range(N_RAND)])
        ret = lambda x: float((empty.mean() - x.mean()) / span) if abs(span) > 1e-9 else None
        d = SE.boot(rnd.mean(0) - meas)
        out["levels"][f"{rho:.2f}"] = dict(
            edges=int(round(rho * SD.S * (SD.S - 1))), rmce_measured=float(meas.mean()), rmce_random_mean=float(rnd.mean()),
            rmce_random_each=[float(x.mean()) for x in rnd], retention_measured=ret(meas), retention_random=ret(rnd.mean(0)),
            delta_random_minus_measured=d, beats_random=bool(d["est"] >= MARGIN and d["ci95"][0] > 0))
    return out


def decide(per_seed):
    """§15.3 reading (mechanical). per_seed: {seed: analyze_seed output}."""
    if any(str(s) not in per_seed for s in SEEDS):
        return dict(complete=False, reading=None)
    n_beat = {s: sum(per_seed[str(s)]["levels"][f"{r:.2f}"]["beats_random"] for r in DENS) for s in SEEDS}
    conc = {s: (per_seed[str(s)]["levels"][f"{CONC_RHO:.2f}"]["retention_measured"] or 0.0) >= CONC_RET for s in SEEDS}
    if all(n_beat[s] >= 2 for s in SEEDS):
        reading = "measured structure beats random"
    elif all(n_beat[s] == 0 for s in SEEDS):
        reading = "no usable sparse structure"
    else:
        reading = "mixed"
    return dict(complete=True, reading=reading, levels_beating_random=n_beat, value_concentrated=conc)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, choices=SEEDS)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--root", default=os.path.join(H.RUNS, "sd_s1"))
    ap.add_argument("--models", default=H.RUNS)
    ap.add_argument("--res", default=RES)
    ap.add_argument("--eval_start", type=int, default=EVAL_START)
    ap.add_argument("--n_eval", type=int, default=N_EVAL)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--allow_small", action="store_true", help="tests only")
    a = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get("RNCM_THREADS", "4")))
    if not a.analyze:
        if a.seed is None:
            raise SystemExit("--seed is required")
        if not a.allow_small and (a.eval_start, a.n_eval) != (EVAL_START, N_EVAL):
            raise SystemExit("refused: not the preregistered evaluation contexts (§15.2)")
        return run_seed(a.seed, a.root, a.models, a.eval_start, a.n_eval, a.bs)
    per = {}
    for s in SEEDS:
        q = os.path.join(a.root, f"SDd_s{s}", "precheck_D0.npz")
        if os.path.exists(q):
            per[str(s)] = analyze_seed(q)
            if not a.allow_small:
                assert per[str(s)]["n_eval"] == N_EVAL, "not the preregistered size"
    res = dict(label="EXPLORATORY D0 masked-dense pre-check (PROTOCOL_HRC.md §15); CPU; no training", per_seed=per,
               decision=decide(per), densities=list(DENS), n_random_per_density=N_RAND, margin=MARGIN,
               caveat="SDd was trained with every edge; masking is off-distribution for it (both graph types equally)")
    os.makedirs(a.res, exist_ok=True)
    json.dump(res, open(os.path.join(a.res, "precheck_D0.json"), "w", newline="\n"), indent=1)
    print(json.dumps(res["decision"]), flush=True)
    assert not torch.cuda.is_initialized()
    return res


if __name__ == "__main__":
    main()
