"""CGC diagnostic, CPU stage (PROTOCOL_CGCDIAG.md §4-7): scoring with the frozen Study-1 metric code, statistics, gate.
usage: python cgc_analyze.py [--profile]     (--profile: debug on runs/s3/cgcdiag/profile; output there, never results/)
"""
import os, sys, json, time, argparse
# CPU only. CUDA_VISIBLE_DEVICES=-1 is NOT set: with it, this torch 2.9.1 build crashed (access violations at random
# points in cdist / numpy, found 2026-12-29); with the GPU visible but never initialized the same code runs cleanly.
# main() asserts at the end that CUDA was never initialized, i.e. no GPU was used.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
HERE = os.path.dirname(os.path.abspath(__file__))
S3 = os.path.dirname(HERE)
RNCM = os.path.dirname(S3)
sys.path.insert(0, S3); sys.path.insert(0, RNCM)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import s3common as C  # noqa: E402
import evalmetrics as EM  # noqa: E402
M = EM.M
torch.set_num_threads(2)

ARMS = [f"{a}_s{s}" for a in ("C0", "SGSS", "LAT40SG") for s in (40, 41)]
SOFT = ("C0", "SGSS")
KP, R_G, N_S, NT = 16, 3, 20, 340
NB = 10_000
ALPHA = 0.5
# predictors, oriented so that higher = predicted better (protocol §5)
PRED = dict(s0_obs=1, lr_path_obs=1, lq_path=1, lp0=1, lq_post=1, push=1, ham=-1, ham_exp=-1, emb=-1, emb_exp=-1, ent=-1)
COMPARATORS = ["ham", "ham_exp", "emb", "emb_exp", "lq_post", "lq_path", "lp0", "ent", "push"]
EXTRA = ["s0_best", "s0_meanexp", "lr_path_obs"]
G1_MARGIN, G3_CREDIT, G3_FRAC = 0.05, 0.1, 0.10


# ------------------------------------------------------------------ helpers
def rankavg(a):
    a = np.asarray(a, float)
    s = np.argsort(a, kind="mergesort")
    sa = a[s]
    new = np.r_[True, sa[1:] != sa[:-1]]
    grp = np.cumsum(new) - 1
    b = np.flatnonzero(np.r_[new, True])
    avg = (b[:-1] + b[1:] - 1) / 2.0
    r = np.empty(len(a)); r[s] = avg[grp]
    return r


def spear(x, y):
    if np.std(x) == 0 or np.std(y) == 0 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        return np.nan
    return float(np.corrcoef(rankavg(x), rankavg(y))[0, 1])


def spear_rows(X, Y):
    return np.array([spear(X[i], Y[i]) for i in range(X.shape[0])])


def boot_mean(v, seed=0):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return dict(est=None, ci95=[None, None], n=0)
    rng = np.random.default_rng(seed)
    reps = v[rng.integers(0, len(v), (NB, len(v)))].mean(1)
    return dict(est=float(v.mean()), ci95=[float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))], n=int(len(v)))


def pdist_traj(A, B):
    d0 = ((A - B) ** 2).sum(-1).mean((-1, -2))
    d1 = ((A - B[..., ::-1, :]) ** 2).sum(-1).mean((-1, -2))
    return np.sqrt(np.minimum(d0, d1))


def per_sample(det, ev, idx, chunk=16):
    """det (n, k, 10, 2, 2) -> precise, legal, traj_obs (n, k) and tracked positions (n, k, 11, 2, 2)."""
    n, k = det.shape[:2]
    P, L, T, TP = [], [], [], []
    for a in range(0, n, chunk):
        d, ii = det[a:a + chunk].float(), idx[a:a + chunk]
        m = d.shape[0]
        raw = EM.with_frame4(d, ev, ii)
        graphs = [ev.graphs[i] for i in ii]
        gk = [g for g in graphs for _ in range(k)]
        start = ev.pos[ii, 0][:, None].expand(-1, k, -1, -1).reshape(-1, 2, 2)
        tpos = M.track_legal(raw.reshape(m * k, 11, 2, 2), start, gk).view(m, k, 11, 2, 2)
        ill, _ = M.illegal_videos(raw.numpy(), graphs, EM.TOL_ILL, unordered=True, w=2)
        refs = ev.refs[ii].numpy().astype(np.float64)
        tp = tpos.numpy().astype(np.float64)
        dist = np.sqrt(((tp[:, :, None] - refs[:, None]) ** 2).sum(-1).mean((-1, -2)))
        P.append(dist.min(2) <= EM.EPS_COV); L.append(~np.asarray(ill, bool))
        T.append(pdist_traj(d.numpy().astype(np.float64), ev.pos[ii][:, None, 1:].numpy().astype(np.float64)))
        TP.append(tpos)
    return np.concatenate(P), np.concatenate(L), np.concatenate(T), torch.cat(TP)


def lse(a, axis):
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis, keepdims=True))).squeeze(axis)


# ------------------------------------------------------------------ part G (+ L)
def gate_arm(g, ev, free):
    nc = g["nc"]
    idx = np.arange(nc)
    det = g["det"].view(nc, KP, R_G, 10, 2, 2).reshape(nc, KP * R_G, 10, 2, 2)
    prec, legal, traj, _ = per_sample(det, ev, idx)
    prec, legal, traj = (a.reshape(nc, KP, R_G) for a in (prec, legal, traj))
    y = prec.mean(-1)
    s0 = g["s0"].detach().double().numpy().reshape(nc, KP, 17)
    X = dict(s0_obs=s0[..., 0], s0_best=s0[..., 1:].max(-1), s0_meanexp=lse(s0[..., 1:], -1) - np.log(16))
    for k in ("lr_path_obs", "lq_path", "lp0", "lq_post", "push", "ham", "ham_exp", "emb", "emb_exp", "ent"):
        X[k] = g[k].detach().double().numpy().reshape(nc, KP)
    orient = dict(PRED, s0_best=1, s0_meanexp=1)
    Xo = {k: orient[k] * v for k, v in X.items()}
    valid = free & (y.std(1) > 0)
    rho = {k: np.where(valid, spear_rows(v, y), np.nan) for k, v in Xo.items()}
    out = dict(n_ctx=int(nc), n_free=int(free.sum()), n_valid=int(valid.sum()), y_mean=float(y[free].mean()),
               legal_mean=float(legal.mean(-1)[free].mean()),
               frac_plans_good=float((y[free] == 1).mean()), frac_plans_bad=float((y[free] == 0).mean()),
               rho={k: boot_mean(v) for k, v in rho.items()})
    out["delta_s0_vs"] = {c: boot_mean(rho["s0_obs"] - rho[c]) for c in COMPARATORS + EXTRA[:2]}
    # noise ceiling: realization 0 vs mean of 1, 2
    a, b = prec[..., 0].astype(float), prec[..., 1:].mean(-1)
    ok = free & (a.std(1) > 0) & (b.std(1) > 0)
    rs = np.where(ok, spear_rows(a, b), np.nan)
    m = np.nanmean(rs) if ok.any() else np.nan
    out["noise_ceiling"] = dict(split_rho=float(m), spearman_brown=float(2 * m / (1 + m)) if np.isfinite(m) else None, n=int(ok.sum()))
    # secondary outcomes
    sec = {}
    for name, yy in (("legal", legal.mean(-1)), ("neg_traj_obs", -traj.mean(-1))):
        v2 = free & (yy.std(1) > 0)
        sec[name] = {k: boot_mean(np.where(v2, spear_rows(v, yy), np.nan)) for k, v in Xo.items()}
    out["secondary"] = sec
    # L: loss audit, good (y = 1) vs bad (y = 0) plans within contexts that have both
    good, bad = (y == 1) & free[:, None], (y == 0) & free[:, None]
    both = good.any(1) & bad.any(1)
    L = dict(n_ctx_both=int(both.sum()))
    for k in ("push", "ham", "ham_exp", "emb", "emb_exp", "lq_post", "s0_obs", "lq_path"):
        v = X[k]
        gm = np.where(good, v, 0).sum(1) / np.maximum(good.sum(1), 1)
        bm = np.where(bad, v, 0).sum(1) / np.maximum(bad.sum(1), 1)
        L[f"{k}_good_minus_bad"] = boot_mean(np.where(both, gm - bm, np.nan))
        L[f"{k}_good_mean"] = float(v[good].mean()) if good.any() else None
        L[f"{k}_bad_mean"] = float(v[bad].mean()) if bad.any() else None
    L["frac_good_push_negative"] = float((X["push"][good] < 0).mean()) if good.any() else None
    L["frac_bad_push_negative"] = float((X["push"][bad] < 0).mean()) if bad.any() else None
    keys = ["ham", "emb", "lq_post", "push", "s0_obs"]
    L["within_ctx_spearman"] = {f"{a}~{b}": float(np.nanmean(np.where(free, spear_rows(X[a], X[b]), np.nan)))
                                for i, a in enumerate(keys) for b in keys[i + 1:]}
    out["loss_audit"] = L
    snap = dict(y=y.astype(np.float32), legal=legal.mean(-1).astype(np.float32), traj=traj.mean(-1).astype(np.float32),
                valid=valid, **{f"X_{k}": v.astype(np.float32) for k, v in X.items()}, **{f"rho_{k}": v.astype(np.float32) for k, v in rho.items()})
    return out, rho, snap


def gate_g1(rho):
    means = {c: np.nanmean(rho[c]) for c in COMPARATORS}
    best = max(means, key=means.get)
    lows = {c: boot_mean(rho["s0_obs"] - rho[c])["ci95"][0] for c in COMPARATORS}
    d_best = float(np.nanmean(rho["s0_obs"] - rho[best]))
    ok = all(v is not None and v > 0 for v in lows.values()) and d_best >= G1_MARGIN
    return dict(pass_=bool(ok), best_comparator=best, delta_best=d_best, ci_low=lows)


# ------------------------------------------------------------------ part U
def usage_arm(U):
    out, g2 = {}, {}
    for f in (0.0, 0.25, 0.5, 0.75):
        c = U[f"correct|{f}"]["mean"].double().numpy()
        out[f"correct|{f}"] = boot_mean(c)
        for v in ("shuffled", "random", "masked"):
            d = U[f"{v}|{f}"]["mean"].double().numpy() - c
            out[f"{v}-correct|{f}"] = boot_mean(d)
            if f == 0.0:
                g2[v] = out[f"{v}-correct|{f}"]["ci95"][0]
    return out, dict(pass_=bool(all(v > 0 for v in g2.values())), ci_low=g2)


# ------------------------------------------------------------------ part W
def weights_arm(W):
    names = ["post1", "post2", "prior0", "prior1"]
    get = lambda k: np.stack([W[n][k].double().numpy() for n in names], 1)          # (nc, 4)
    lq, lqp, lp0, lr, s0 = get("lq"), get("lqpost"), get("lp0"), get("lr_path"), get("s0")
    prop = lambda lprior: np.logaddexp(np.log(ALPHA) + lqp, np.log(1 - ALPHA) + lprior)
    forms = dict(exact=lq + lr - prop(lq), s0_sum=lq + s0 - prop(lq), mean_ce=lq + lr / NT - prop(lq),
                 proposal_52=lp0 + lr / NT - prop(lp0))
    out = {}
    for k, lw in forms.items():
        w = np.exp(lw - lw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
        credit = w[:, 2:].sum(1)
        out[k] = dict(prior_credit_mean=float(credit.mean()), frac_ctx_credit_ge_0p1=float((credit >= G3_CREDIT).mean()),
                      ess_mean=float((1 / (w ** 2).sum(1)).mean()), ess_median=float(np.median(1 / (w ** 2).sum(1))))
    pc = lambda a: dict(median=float(np.median(a)), p10=float(np.percentile(a, 10)), p90=float(np.percentile(a, 90)))
    out["scale"] = dict(lr_post_minus_prior=pc(lr[:, :2].mean(1) - lr[:, 2:].mean(1)),
                        lq_post_minus_prior=pc(lq[:, :2].mean(1) - lq[:, 2:].mean(1)),
                        lqpost_post_minus_prior=pc(lqp[:, :2].mean(1) - lqp[:, 2:].mean(1)),
                        lr_abs=pc(-lr.ravel()), lq_abs=pc(-lq.ravel()), lqpost_post=pc(lqp[:, :2].ravel()))
    g3 = out["exact"]["frac_ctx_credit_ge_0p1"]
    return out, dict(pass_=bool(g3 >= G3_FRAC), frac=g3)


# ------------------------------------------------------------------ part E
def equiv_arm(E, ev, free, nc):
    variants = E["_variants"]
    cb = E["_cb"].float().numpy()
    zref = E["REF|0"]["z"].long().numpy()
    idx = np.arange(nc)
    res, cache = {}, {}
    for e in (0, 1):
        for v in variants + [f"SLOT{j}" for j in range(N_S)]:
            key = f"{v}|{e}"
            if key not in E:
                continue
            r = E[key]
            n = r["det"].shape[0]
            prec, legal, traj, tpos = per_sample(r["det"][:, None], ev, idx[:n])
            fr = r["frames_u8"].float() / 255
            f = M.identity_failures_fit(fr, tpos[:, 0, 1:], ev.glyphs[idx[:n]], EM.ID_SWAP, EM.ID_LOST)
            idn = np.where(f["determinable"].numpy(), f["fail"].numpy().astype(float), np.nan)
            cache[key] = dict(prec=prec[:, 0], legal=legal[:, 0], traj=traj[:, 0], idn=idn, det=r["det"].numpy().astype(np.float64),
                              l1=r["l1"].double().numpy(), z=r["z"].long().numpy(), fr=fr)
    for e in (0, 1):
        ref = cache[f"REF|{e}"]
        for key in [k for k in cache if k.endswith(f"|{e}")]:
            c = cache[key]
            n = len(c["traj"])
            c["traj_ref"] = pdist_traj(c["det"], ref["det"][:n])
    nf = pdist_traj(cache["REF|1"]["det"], cache["REF|0"]["det"])
    l1_nf = (cache["REF|1"]["fr"] - cache["REF|0"]["fr"]).abs().mean((1, 2, 3)).numpy()
    res["noise_floor"] = dict(traj_ref=boot_mean(nf), l1=boot_mean(l1_nf))
    for v in variants:
        rows = {}
        for m in ("traj", "traj_ref", "l1", "legal", "prec", "idn"):
            a = np.nanmean(np.stack([cache[f"{v}|{e}"][m].astype(float) for e in (0, 1)]), 0)
            if m == "prec":
                a = np.where(free, a, np.nan)
            rows[m] = boot_mean(a)
        z = cache[f"{v}|0"]["z"]
        rows["ham_to_ref"] = float((z != zref).mean())
        rows["emb_to_ref"] = float((1 - (cb[z] * cb[zref]).sum(-1)).mean())
        rows["traj_ref_minus_noise"] = boot_mean(np.nanmean(np.stack([cache[f"{v}|{e}"]["traj_ref"] for e in (0, 1)]), 0) - nf)
        res[v] = rows
    # single-slot ablation
    ns = len(cache.get("SLOT0|0", {}).get("traj", []))
    if ns:
        eff = np.stack([np.mean([cache[f"SLOT{j}|{e}"]["traj_ref"] for e in (0, 1)], 0) for j in range(N_S)], 1)   # (ns, 20)
        nfs = nf[:ns]
        tot = eff.sum(1, keepdims=True)
        top3 = np.sort(eff, 1)[:, ::-1][:, :3].sum(1) / np.maximum(tot[:, 0], 1e-9)
        rand20 = np.mean([cache[f"RAND20|{e}"]["traj_ref"][:ns] for e in (0, 1)], 0)
        res["slot_ablation"] = dict(n_ctx=int(ns), effect_per_slot=[float(x) for x in eff.mean(0)],
                                    frac_slot_effect_le_noise=float((eff <= nfs[:, None]).mean()),
                                    top3_share_mean=float(top3.mean()), sum_single_effects=boot_mean(eff.sum(1)),
                                    rand20_effect=boot_mean(rand20), noise=boot_mean(nfs))
    return res


# ------------------------------------------------------------------ main
def main(profile):
    base = os.path.join(C.RUNS3, "cgcdiag", "profile" if profile else "full")
    out_dir = base if profile else os.path.join(C.RES3, "cgcdiag")
    snap_dir = os.path.join(out_dir, "data_snapshot"); os.makedirs(snap_dir, exist_ok=True)
    ev = C.dev2()
    res = dict(protocol="study3/cgcdiag/PROTOCOL_CGCDIAG.md", profile=profile, arms={})
    rhos = {}
    for arm in ARMS:
        d = os.path.join(base, arm)
        if not os.path.exists(os.path.join(d, "DONE.json")):
            res["arms"][arm] = "missing"; continue
        t = time.time()
        g = torch.load(os.path.join(d, "gate.pt"), weights_only=False)
        nc = g["nc"]
        free = ~ev.det[:nc].all((1, 2)).numpy()
        A = {}
        A["G"], rho, snap = gate_arm(g, ev, free)
        rhos[arm] = rho
        A["G1"] = gate_g1(rho)
        A["U"], A["G2"] = usage_arm(torch.load(os.path.join(d, "usage.pt"), weights_only=False))
        if arm.split("_")[0] in SOFT:
            A["W"], A["G3"] = weights_arm(torch.load(os.path.join(d, "weights.pt"), weights_only=False))
        A["E"] = equiv_arm(torch.load(os.path.join(d, "equiv.pt"), weights_only=False), ev, free, nc)
        np.savez_compressed(os.path.join(snap_dir, f"{arm}_gate.npz"), **snap)
        res["arms"][arm] = A
        print(arm, "analyzed", round(time.time() - t, 1), "s", flush=True)
    # pooled over seeds (contexts paired; nanmean over seeds)
    res["pooled"] = {}
    for a in ("C0", "SGSS", "LAT40SG"):
        if f"{a}_s40" in rhos and f"{a}_s41" in rhos:
            r0, r1 = rhos[f"{a}_s40"], rhos[f"{a}_s41"]
            n = min(len(r0["s0_obs"]), len(r1["s0_obs"]))
            res["pooled"][a] = {c: boot_mean(np.nanmean(np.stack([r0["s0_obs"][:n] - r0[c][:n], r1["s0_obs"][:n] - r1[c][:n]]), 0))
                                for c in COMPARATORS}
    # verdict (protocol §6)
    cases = [f"{a}_s{s}" for a in SOFT for s in (40, 41)]
    gates = {}
    for c in cases:
        A = res["arms"].get(c)
        if not isinstance(A, dict):
            gates[c] = None; continue
        gates[c] = dict(G1=A["G1"]["pass_"], G2=A["G2"]["pass_"], G3=A["G3"]["pass_"])
    complete = all(gates[c] is not None for c in cases)
    if not complete:
        verdict = "INCOMPLETE"
    else:
        pats = {tuple(sorted(v.items())) for v in gates.values()}
        if len(pats) > 1:
            verdict = "MIXED: not reliable"
        else:
            v = gates[cases[0]]
            verdict = ("V-A: reliable learning signal" if v["G1"] and v["G2"] and v["G3"] else
                       "V-B: information exists, exact estimator degenerates; not justified as CGC" if v["G1"] and v["G2"] else
                       "V-D: realizer ignores the plan" if not v["G2"] else
                       "V-C: plan is used, but consequence score does not beat baselines; no reliable signal")
    res["gates"], res["verdict"] = gates, verdict
    assert not torch.cuda.is_initialized(), "the CPU stage must not use the GPU"
    res["gpu_used_by_cpu_stage"] = False
    json.dump(res, open(os.path.join(out_dir, "cgcdiag_analysis.json"), "w"), indent=1)
    print("VERDICT:", verdict, json.dumps(gates), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    main(ap.parse_args().profile)
