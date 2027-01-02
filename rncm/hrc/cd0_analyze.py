"""CD0 analysis and the fixed GO decision (matrix §1, §2, §5.2). CPU only; reads runs/hrc/cd0/.
-> results/hrc/cd_design/cd0_results.json

Probe targets: the two digits are interchangeable in the frames (no digit identity is visible), so the per-digit
first-bounce times are predicted as the sorted pair (earliest, latest); a per-digit target would be unidentifiable."""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hrc_common as H  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import hrc_sd as SD, hrc_sd_eval as SE  # noqa: E402
import cd_common as CC  # noqa: E402
import cd0_dense_check as CD  # noqa: E402

OFF = SD.OFFDIAG.numpy()
GO_GLOBAL, GO_SHUF, GO_REL = 1.0, 0.5, 0.3


def load(s, n):
    p = os.path.join(CD.OUT, f"s{s}", f"{n}.pt")
    return torch.load(p) if os.path.exists(p) else None


def per_ctx(rm):
    return rm.double().mean(1).numpy()


def delta(a, b):
    return SE.boot(a - b)


def rankdata(x):
    o = np.argsort(x, kind="stable"); r = np.empty(len(x)); r[o] = np.arange(len(x))
    u, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt) - cnt
    return (csum + (cnt - 1) / 2.0)[inv]


def spearman(x, y):
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def boot_stat(fn, n, seed=0, nboot=2000):
    rng = np.random.default_rng(seed)
    b = np.array([fn(rng.integers(0, n, n)) for _ in range(nboot)])
    lo, hi = np.nanpercentile(b, [2.5, 97.5])
    return dict(est=float(fn(np.arange(n))), ci95=[float(lo), float(hi)], n=int(n))


# ------------------------------------------------------------------------------------------------ pieces
def rmce_block(s, rmP, rmS):
    rm = {n: per_ctx(v) for n, v in {**(rmP or {}), **(rmS or {})}.items()}
    out = dict(rmce={n: SE.boot(v) for n, v in rm.items()})
    den = rm["empty"].mean() - rm["dense"].mean()
    out["retention"] = {n: float((rm["empty"].mean() - v.mean()) / den) for n, v in rm.items()}
    c = {}
    for rho in CD.RHOS:
        t = f"{rho:.2f}"
        pairs = [("global", "oracle"), ("shuf", "oracle"), ("count", "oracle"), ("global", "vis"), ("global", "viseff"),
                 ("cluster", "oracle"), ("global", "cluster"), ("leaky", "oracle"), ("global", "leaky"), ("vis", "oracle")]
        for x, y in pairs:
            if f"{x}_{t}" in rm and f"{y}_{t}" in rm:
                c[f"{x}-{y}_{t}"] = delta(rm[f"{x}_{t}"], rm[f"{y}_{t}"])
        c[f"global-dense_{t}"] = delta(rm[f"global_{t}"], rm["dense"])
    out["delta"] = c
    return out, rm


def reliability(I1, I2):
    I1, I2 = I1.double().numpy(), I2.double().numpy()
    mean = np.nanmean(np.concatenate([I1, I2]), 0)
    d1, d2 = (I1 - mean)[:, OFF], (I2 - mean)[:, OFF]
    r = float(np.corrcoef(d1.ravel(), d2.ravel())[0, 1])
    return dict(r=r, spearman=spearman(d1.ravel(), d2.ravel()),
                raw_map_r=float(np.corrcoef(I1[:, OFF].ravel(), I2[:, OFF].ravel())[0, 1]),
                top110_jaccard_s1_s2=float(np.mean([jac(a, b, 110) for a, b in zip(I1, I2)])))


def topset(A, k):
    return CC.topk_graph(A[None], k)[0].ravel() > 0


def jac(A, B, k):
    a, b = topset(A, k), topset(B, k)
    return float((a & b).sum() / (a | b).sum())


def l1n(A, B):
    a, b = np.where(OFF, A, 0), np.where(OFF, B, 0)
    return float(0.5 * np.abs(a / a.sum() - b / b.sum()).sum())


def ridge_cv(Xtr, Ytr, lams=10.0 ** np.arange(-2, 6), folds=5, seed=0):
    rng = np.random.default_rng(seed)
    f = rng.permutation(len(Xtr)) % folds
    best, bl = None, None
    for lam in lams:
        err = 0.0
        for k in range(folds):
            tr, te = f != k, f == k
            w, b = ridge_fit(Xtr[tr], Ytr[tr], lam)
            err += ((Xtr[te] @ w + b - Ytr[te]) ** 2).sum()
        if best is None or err < best:
            best, bl = err, lam
    return bl


def ridge_fit(X, Y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Z = (X - mu) / sd
    ym = Y.mean(0)
    A = Z @ Z.T + lam * np.eye(len(Z))
    alpha = np.linalg.solve(A, Y - ym)
    w = (Z.T @ alpha) / sd[:, None]
    return w, ym - mu @ w


def probe(Xtr, Ytr, Xte, Yte):
    lam = ridge_cv(Xtr, Ytr)
    w, b = ridge_fit(Xtr, Ytr, lam)
    P = Xte @ w + b
    r2 = 1 - ((P - Yte) ** 2).sum(0) / ((Yte - Yte.mean(0)) ** 2).sum(0)
    return dict(r2_earliest=float(r2[0]), r2_latest=float(r2[1]), r2_mean=float(r2.mean()), lam=float(lam), dim=int(Xtr.shape[1]))


def probes(s, inp, pp):
    fr, fe = np.sort(inp["fb_r"].numpy(), 1).astype(float), np.sort(inp["fb_e"].numpy(), 1).astype(float)
    pooled_r, pooled_e = CD.pooled(inp["ctx_r"]), CD.pooled(inp["ctx_e"])
    out = dict(pooled_latents=probe(pooled_r, fr, pooled_e, fe))
    if pp is not None:
        out["hbar"] = probe(pp["hbar_rank"].double().numpy(), fr, pp["hbar_eval"].double().numpy(), fe)
        out["prepass"] = probe(pp["rank"].double().flatten(1).numpy(), fr, pp["eval"].double().flatten(1).numpy(), fe)
    out["target_sd"] = fe.std(0).tolist()
    return out


def pairs(s, inp, mp):
    if mp is None:
        return None
    I1, I2 = mp["I1"].double().numpy(), mp["I2"].double().numpy()
    nb = len(I1) // 4
    I1, I2 = I1.reshape(nb, 4, SD.S, SD.S), I2.reshape(nb, 4, SD.S, SD.S)
    ctx = inp["ctx_p"].double().reshape(nb, 4, -1)
    out = {}
    for dname, dist in (("jaccard110", lambda A, B: 1 - jac(A, B, 110)), ("jaccard55", lambda A, B: 1 - jac(A, B, 55)), ("l1", l1n)):
        E = np.zeros((nb, 4)); cross = np.zeros((nb, 4)); within = np.zeros((nb, 4))
        w0 = np.array([dist(I1[b, 0], I2[b, 0]) for b in range(nb)])
        for v in (1, 2, 3):
            for b in range(nb):
                cross[b, v] = np.mean([dist(X[b, 0], Y[b, v]) for X in (I1, I2) for Y in (I1, I2)])
                within[b, v] = 0.5 * (w0[b] + dist(I1[b, v], I2[b, v]))
            E[:, v] = cross[:, v] - within[:, v]
        o = {}
        for v, name in ((1, "NUIS"), (2, "SAME"), (3, "STRUCT")):
            o[name] = dict(excess=SE.boot(E[:, v]), cross=float(cross[:, v].mean()), within=float(within[:, v].mean()))
        o["STRUCT-SAME"] = SE.boot(E[:, 3] - E[:, 2])
        o["STRUCT-NUIS"] = SE.boot(E[:, 3] - E[:, 1])
        o["SAME-NUIS"] = SE.boot(E[:, 2] - E[:, 1])
        lat = np.stack([((ctx[:, v] - ctx[:, 0]) ** 2).mean(-1) ** 0.5 for v in range(4)], 1)

        def coef(idx):
            y = np.r_[E[idx, 2], E[idx, 3]]
            X = np.c_[np.ones(2 * len(idx)), np.r_[np.zeros(len(idx)), np.ones(len(idx))], np.r_[lat[idx, 2], lat[idx, 3]]]
            return np.linalg.lstsq(X, y, rcond=None)[0][1]
        o["STRUCT_coef_given_latent_distance"] = boot_stat(coef, nb)
        out[dname] = o
    lat = np.stack([((ctx[:, v] - ctx[:, 0]) ** 2).mean(-1) ** 0.5 for v in range(4)], 1)
    out["latent_distance"] = {n: float(lat[:, v].mean()) for v, n in ((1, "NUIS"), (2, "SAME"), (3, "STRUCT"))}
    tot = (np.where(OFF, I1, 0).sum((-1, -2)) + np.where(OFF, I2, 0).sum((-1, -2))) / 2
    out["total_I_change"] = {n: SE.boot(np.abs(tot[:, v] - tot[:, 0]) - np.abs(np.where(OFF, I1[:, 0] - I2[:, 0], 0).sum((-1, -2))))
                             for v, n in ((1, "NUIS"), (2, "SAME"), (3, "STRUCT"))}
    return out


def det_corr(inp, I1, I2):
    fb = inp["fb_e"].numpy()
    det = np.minimum(fb + 1, 11).sum(1).astype(float)
    tot = (np.where(OFF, I1.double().numpy(), 0).sum((-1, -2)) + np.where(OFF, I2.double().numpy(), 0).sum((-1, -2))) / 2
    rho = boot_stat(lambda i: spearman(tot[i], det[i]), len(tot))
    return dict(spearman_total_I_vs_determined_frames=rho)


def go(res, key="delta"):
    per_rho = {}
    for rho in CD.RHOS:
        t = f"{rho:.2f}"
        ok = {}
        for s in CD.SEEDS:
            dg, ds = res[s][key][f"global-oracle_{t}"], res[s][key][f"shuf-oracle_{t}"]
            ok[s] = dict(global_oracle=dg["est"] >= GO_GLOBAL and dg["ci95"][0] > 0, shuf_oracle=ds["est"] >= GO_SHUF and ds["ci95"][0] > 0)
        per_rho[t] = dict(per_seed=ok, ok=all(v["global_oracle"] and v["shuf_oracle"] for v in ok.values()))
    rel = {s: res[s]["reliability_eval"]["r"] >= GO_REL for s in CD.SEEDS}
    g = any(v["ok"] for v in per_rho.values()) and all(rel.values())
    return dict(per_rho=per_rho, reliability_ok=rel, GO=bool(g),
                verdict="GO" if g else "STOP: no exploitable context-dependent structure in this representation")


def main():
    inp = torch.load(os.path.join(CD.OUT, "inputs.pt"))
    res, raw = {}, {}
    for s in CD.SEEDS:
        rmP, rmS = load(s, "rmce_primary"), load(s, "rmce_secondary")
        me, mr = load(s, "maps_eval"), load(s, "maps_rank")
        r, rm = rmce_block(s, rmP, rmS)
        r["reliability_eval"] = reliability(me["I1"], me["I2"])
        r["reliability_rank"] = reliability(mr["I1"], mr["I2"])
        r["probes"] = probes(s, inp, load(s, "prepass"))
        r["pairs"] = pairs(s, inp, load(s, "maps_pairs"))
        r["ground_truth"] = det_corr(inp, me["I1"], me["I2"])
        G = load(s, "graphs_primary")
        r["graph_overlap"] = {f"jaccard_oracle_vs_global_{t}": float(np.mean([
            ((G[f"oracle_{t}"][b] > 0) & (G[f"global_{t}"][b] > 0)).sum().item() / ((G[f"oracle_{t}"][b] > 0) | (G[f"global_{t}"][b] > 0)).sum().item()
            for b in range(len(CD.EVAL))])) for t in ("0.10", "0.20")}
        v = load(s, "cpu_verify")
        if v is not None:
            rmc = {n: per_ctx(x) for n, x in v["rmce_cpu_graphs"].items()}
            r["delta_cpu_graphs"] = {f"{x}-oracle_{t}": delta(rmc[f"{x}_{t}"], rmc[f"oracle_{t}"]) for x in ("global", "shuf") for t in ("0.10", "0.20")}
        res[s] = r
    out = dict(seeds=res, decision=go(res))
    if all("delta_cpu_graphs" in res[s] for s in CD.SEEDS):
        out["decision_cpu_graphs"] = go({s: dict(delta=res[s]["delta_cpu_graphs"], reliability_eval=res[s]["reliability_eval"]) for s in CD.SEEDS})
    out["rules"] = dict(global_minus_oracle_min=GO_GLOBAL, shuf_minus_oracle_min=GO_SHUF, reliability_min=GO_REL,
                        note="point estimate >= threshold and 95% CI lower bound > 0; both seeds; the same rho; r >= 0.3 at both seeds")
    json.dump(out, open(os.path.join(CD.RES, "cd0_results.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    print(json.dumps(out["decision"], indent=1))
    for s in CD.SEEDS:
        print(s, {k: (round(v["est"], 3), [round(x, 3) for x in v["ci95"]]) for k, v in res[s]["delta"].items()})
        print(s, "reliability", res[s]["reliability_eval"], "probes", res[s]["probes"])


if __name__ == "__main__":
    main()
