"""GD analysis and the frozen rules (protocol §3.2, §3.3, §3.7). CPU.
  python gd_analyze.py [--smoke]   -> results/hrc/gd/gd_results.json (smoke: runs/hrc/gd_smoke/gd_results_smoke.json)"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hrc_common as H  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import hrc_model as HM, hrc_sd as SD, hrc_sd_d as DD, hrc_sd_eval as SE  # noqa: E402
import gd_common as G, gd_run as GR  # noqa: E402

S, K1 = SD.S, HM.K1
PDI_MIN, E2_BEST, E2_SHUF = 0.2, 0.5, 0.25
N_E1 = 128


def ld(d, n):
    p = os.path.join(d, f"{n}.pt")
    return torch.load(p) if os.path.exists(p) else None


def boot(x, seed=0):
    return SE.boot(np.asarray(x, np.float64), seed=seed)


def corr_dist(a, b):
    f = np.isfinite(a) & np.isfinite(b)
    if f.sum() < 3 or np.std(a[f]) == 0 or np.std(b[f]) == 0:
        return np.nan
    return 1 - np.corrcoef(a[f], b[f])[0, 1]


def vc2_masked(X):
    """X (C, P, E) with nan where an edge is not usable in a context (constant across P): per edge, vc2 over the
    contexts where it is defined (>= 2)."""
    C, P, E = X.shape
    sc, sp = np.zeros(E), np.zeros(E)
    for e in range(E):
        ok = np.isfinite(X[:, :, e]).all(1)
        if ok.sum() >= 2:
            a, b = G.vc2(X[ok][:, :, e:e + 1])
            sc[e], sp[e] = a[0], b[0]
    return sc, sp


def pdi_boot(X, nboot=1000, seed=0, masked=False):
    f = vc2_masked if masked else G.vc2
    sc, sp = f(X)
    est = G.pdi(sc, sp)
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(nboot):
        i = rng.integers(0, X.shape[0], X.shape[0])
        a, b = f(X[i])
        bs.append(G.pdi(a, b))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return dict(est=float(est), ci95=[float(lo), float(hi)], sigma2_ctx=float(max(np.sum(sc), 0)), sigma2_plan=float(np.sum(sp)))


def e1_state(d, state, model, nE1, nboot):
    me = ld(d, f"maps_{state}_eval"); pe = ld(d, f"plans_{state}_eval")
    if me is None:
        return None
    out = {}
    for key in ("U", "M2"):
        M = me[key][:, :nE1].double().numpy()                                  # (P, C, S, S)
        P, Cn = M.shape[:2]
        X = M.transpose(1, 0, 2, 3).reshape(Cn, P, S * S)
        keep = np.isfinite(X).any((0, 1))
        X = X[:, :, keep]
        masked = state != "S2"
        r = dict(pdi=pdi_boot(X, nboot=nboot, masked=masked))
        if state == "S2":
            Dv = X - X.mean(1, keepdims=True)
            zv = pe["z"][:, :nE1, :K1]                                          # (P, C, 8)
            emb = model.z_emb[0].detach()[zv.reshape(-1)].reshape(P, Cn, -1).permute(1, 0, 2).reshape(Cn * P, -1).double().numpy()
            grp = np.repeat(np.arange(Cn), P)
            r["r2_sys"] = G.r2_sys(emb, Dv.reshape(Cn * P, -1), grp, nboot=nboot)
        # distances: same context different plans / different contexts / context mean
        rng = np.random.default_rng(1)
        within = [corr_dist(X[c, p], X[c, q]) for c in range(Cn) for p in range(P) for q in range(p + 1, P)]
        between = [corr_dist(X[c, 0], X[c2, 0]) for c, c2 in rng.integers(0, Cn, (min(2000, Cn * Cn), 2)) if c != c2]
        loo = [corr_dist(X[c, p], np.nanmean(np.delete(X[c], p, 0), 0)) for c in range(Cn) for p in range(P)]
        r["dist_1mr"] = dict(same_context_diff_plans=float(np.nanmean(within)), different_contexts=float(np.nanmean(between)),
                             to_own_context_mean=float(np.nanmean(loo)))
        if state == "S2" and key == "U":
            sh = ld(d, "maps_S2_shuf")
            if sh is not None:
                Ms = sh["U"].double().numpy()
                nsh = Ms.shape[1]
                Xs = Ms.transpose(1, 0, 2, 3).reshape(nsh, P, S * S)[:, :, keep]
                r["dist_1mr"]["real_vs_shuffled_same_context"] = float(np.nanmean([corr_dist(X[c, p], Xs[c, p]) for c in range(min(nsh, Cn)) for p in range(P)]))
                r["dist_1mr"]["shuffled_to_context_mean"] = float(np.nanmean([corr_dist(Xs[c, p], np.nanmean(X[c], 0)) for c in range(min(nsh, Cn)) for p in range(P)]))
                r["pdi_shuffled"] = pdi_boot(Xs, nboot=nboot)
        out[key] = r
    return out


def e1_m1(d, cfg):
    blocks = dict(VxV=(slice(0, K1), slice(0, K1)), VtoH=(slice(0, K1), slice(K1, S)), HtoV=(slice(K1, S), slice(0, K1)), HxH=(slice(K1, S), slice(K1, S)))
    Is = []
    for p in range(cfg["Pm"]):
        row = []
        for r in range(cfg["Rm"]):
            u = ld(d, f"m1_p{p}_r{r}")
            if u is None:
                return None
            row.append(u["I"].double().numpy())
        Is.append(row)
    I = np.array(Is).transpose(2, 0, 1, 3, 4)                                   # (C, P, R, S, S)
    out = {}
    off = SD.OFFDIAG.numpy()
    for name, (a, b) in blocks.items():
        msk = off[a, b]
        X = I[:, :, :, a, b][..., msk]
        sc, sp, sr = G.vc3(X)
        tot = max(sc.sum(), 0) + sp.sum() + sr.sum()
        out[name] = dict(frac_context=float(max(sc.sum(), 0) / tot), frac_partial_plan=float(sp.sum() / tot), frac_completion=float(sr.sum() / tot))
    return out


def e1_m3(d, cfg):
    hs = []
    for p in range(cfg["Pm"]):
        u = ld(d, f"m3_p{p}")
        if u is None:
            return None
        hs.append(u["M3"].double().numpy())                                     # (C, 2, S, S)
    M = np.array(hs).transpose(1, 0, 2, 3, 4)                                   # (C, P, 2, S, S)
    msk = np.isfinite(M[0, 0, 0])
    X = M[..., msk]                                                              # (C, P, 2, E)
    h1, h2 = X[:, :, 0], X[:, :, 1]
    se2 = ((h1 - h2) ** 2).mean((0, 1)) / 2
    mean = (h1 + h2) / 2
    sc, sp = G.vc2(mean)
    sp_corr = sp - se2 / 2
    dev1, dev2 = h1 - h1.mean((0, 1)), h2 - h2.mean((0, 1))
    return dict(split_half_r=float(np.corrcoef(dev1.ravel(), dev2.ravel())[0, 1]),
                pdi_mc_corrected=G.pdi(sc, sp_corr), pdi_uncorrected=G.pdi(sc, sp),
                mc_noise_share_of_plan_variance=float((se2 / 2).sum() / max(sp.sum(), 1e-30)))


def e2_block(d, state, cfg):
    post = ld(d, f"eval_post_{state}")
    if post is None:
        return None
    out = {}
    cp, cr = (cfg["comp_p"], cfg["comp_r"]) if state == "S2" else (cfg["comp3_p"], cfg["comp3_r"])
    comps = [ld(d, f"eval_comp_{state}_p{p}_r{r}") for p in range(cp) for r in range(cr)]
    comp = None if any(c is None for c in comps) else {k: torch.stack([c[k] for c in comps]).double().mean(0) for k in comps[0]}
    for src, ev in (("posterior", post), ("completions", comp)):
        if ev is None:
            continue
        e = {k: v.double().numpy() for k, v in ev.items()}
        r = dict(mean={k: float(v.mean()) for k, v in e.items()})
        for dd in GR.DS:
            vis, ctx = e[f"VIS_d{dd}"], e[f"CTX_d{dd}"]
            best_name = "VIS" if vis.mean() <= ctx.mean() else "CTX"
            best = e[f"{best_name}_d{dd}"]
            pl = e[f"PLAN_d{dd}"]
            r[f"d{dd}"] = dict(best=best_name, best_minus_plan=boot(best - pl), planshuf_minus_plan=boot(e[f"PLANSHUF_d{dd}"] - pl),
                               vis_minus_ctx=boot(vis - ctx), ctxshuf_minus_ctx=boot(e[f"CTXSHUF_d{dd}"] - ctx),
                               rand_minus_plan=boot(np.mean([e[f"RAND{k}_d{dd}"] for k in (1, 2, 3)], 0) - pl),
                               empty_minus_plan=boot(e["EMPTY"] - pl), plan_minus_dense=boot(pl - e["DENSE"]))
        out[src] = r
    return out


def rules(res):
    seeds = [s for s in res if res[s].get("E1_S2") and res[s].get("E2_S2")]
    e1 = {s: dict(pdi=res[s]["E1_S2"]["U"]["pdi"]["est"] >= PDI_MIN, r2_sys=res[s]["E1_S2"]["U"]["r2_sys"]["ci95"][0] > 0) for s in seeds}
    e2 = {}
    for dd in GR.DS:
        ok = {}
        for s in seeds:
            q = res[s]["E2_S2"]["posterior"][f"d{dd}"]
            b, sh = q["best_minus_plan"], q["planshuf_minus_plan"]
            ok[s] = dict(best=b["est"] >= E2_BEST and b["ci95"][0] > 0, shuf=sh["est"] >= E2_SHUF and sh["ci95"][0] > 0)
            c = res[s]["E2_S2"].get("completions", {}).get(f"d{dd}")
            ok[s]["completions_same_sign"] = bool(c and c["best_minus_plan"]["ci95"][0] > 0 and c["planshuf_minus_plan"]["ci95"][0] > 0)
        e2[f"d{dd}"] = dict(per_seed=ok, ok=len(seeds) == 2 and all(v["best"] and v["shuf"] for v in ok.values()))
    e1_ok = len(seeds) == 2 and all(v["pdi"] and v["r2_sys"] for v in e1.values())
    e2_ok = any(v["ok"] for v in e2.values())
    robust = any(v["ok"] and all(x["completions_same_sign"] for x in v["per_seed"].values()) for v in e2.values())
    return dict(E1=dict(per_seed=e1, ok=e1_ok), E2=dict(per_d=e2, ok=e2_ok, robust_to_plan_source=robust),
                H_GD_supported_in_this_representation=bool(e1_ok and e2_ok))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = GR.SMOKE if a.smoke else GR.FULL
    root = os.path.join(GR.RUNS, "gd_smoke" if a.smoke else "gd")
    nE1 = cfg["n_eval"] if a.smoke else N_E1
    nboot = 50 if a.smoke else 1000
    res = {}
    for s in (40, 41):
        d = os.path.join(root, f"s{s}")
        if not os.path.isdir(d):
            continue
        m = SE.load_sd(os.path.join(DD.ROOT, f"gen_DENSE_s{s}", "gen.pt"), "cpu")
        r = dict(E1_S2=e1_state(d, "S2", m, nE1, nboot), E1_S3=e1_state(d, "S3", m, nE1, nboot), E1_M1=e1_m1(d, cfg),
                 E1_M3=e1_m3(d, cfg), E2_S2=e2_block(d, "S2", cfg), E2_S3=e2_block(d, "S3", cfg))
        e0p = os.path.join(d, "e0.json")
        if os.path.exists(e0p):
            r["E0"] = {k: v for k, v in json.load(open(e0p)).items() if k != "gains"}
        res[s] = r
    out = dict(seeds=res, rules=rules(res), smoke=a.smoke,
               thresholds=dict(pdi_min=PDI_MIN, e2_best=E2_BEST, e2_shuf=E2_SHUF))
    fn = os.path.join(root, "gd_results_smoke.json") if a.smoke else os.path.join(H.RES, "gd", "gd_results.json")
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    json.dump(out, open(fn, "w", encoding="utf-8", newline="\n"), indent=1, default=float)
    print("written", fn, "keys", {s: [k for k, v in r.items() if v is not None] for s, r in res.items()})


if __name__ == "__main__":
    main()
