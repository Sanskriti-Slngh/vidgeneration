"""Combine the review analyses (items 1-3) into results/s3/cgcdiag/review/review_analysis.json. CPU / numpy only.
Exploratory follow-up of a closed preregistered diagnostic: nothing here changes the V-C verdict.

Definitions used throughout (fixed here, before reading the r1 / r3 outputs):
  useful_P   all 3 realizations precise (the preregistered "good")       not_P   none precise
  useful_PL  all 3 realizations precise AND legal                         not_PL  none both precise and legal
  y_P / y_PL the share of the 3 realizations that are precise / precise-and-legal
Bootstrap: 10,000 resamples of contexts, seed 0, percentile 95% CI.
"""
import os, sys, json
import numpy as np

RNCM = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
D = os.path.join(RNCM, "results", "s3", "cgcdiag")
RV = os.path.join(D, "review")
ARMS6 = [f"{a}_s{s}" for a in ("C0", "SGSS", "LAT40SG") for s in (40, 41)]
ARMS3 = ["C0_s40", "SGSS_s40", "LAT40SG_s40"]
NB = 10_000
TOL = 4.361


def boot(v, seed=0):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    if len(v) == 0:
        return dict(est=None, ci95=[None, None], n=0)
    r = v[np.random.default_rng(seed).integers(0, len(v), (NB, len(v)))].mean(1)
    return dict(est=float(v.mean()), ci95=[float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))], n=int(len(v)))


def rank(a):
    a = np.asarray(a, float); s = np.argsort(a, kind="mergesort"); sa = a[s]
    new = np.r_[True, sa[1:] != sa[:-1]]; grp = np.cumsum(new) - 1; b = np.flatnonzero(np.r_[new, True])
    r = np.empty(len(a)); r[s] = ((b[:-1] + b[1:] - 1) / 2.0)[grp]
    return r


def spear(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def good_bad_diff(v, good, bad):
    """per context: mean v over good minus mean over bad (contexts with both); v, good, bad (n, 16)."""
    both = good.any(1) & bad.any(1)
    gm = np.where(good, v, 0).sum(1) / np.maximum(good.sum(1), 1)
    bm = np.where(bad, v, 0).sum(1) / np.maximum(bad.sum(1), 1)
    return np.where(both, gm - bm, np.nan)


def labels(arm):
    s = np.load(os.path.join(D, "data_snapshot", f"{arm}_gate.npz"))
    r2 = np.load(os.path.join(RV, f"r2_{arm}.npz"))
    P, L = r2["precise"].astype(bool), r2["legal"].astype(bool)
    return s, r2, P, L


# ------------------------------------------------------------------ item 2
def item2():
    out = {}
    for arm in ARMS6:
        if not os.path.exists(os.path.join(RV, f"r2_{arm}.npz")):
            out[arm] = "missing"; continue
        s, r2, P, L = labels(arm)
        val = s["valid"]
        y_P, y_PL, y_L = P.mean(-1), (P & L).mean(-1), L.mean(-1)
        assert np.allclose(y_P, s["y"]), "r2 precision differs from the preregistered analysis"
        g = (y_P == 1) & val[:, None]
        o = dict(n_good=int(g.sum()), good_illegal_all3=float((y_L[g] == 0).mean()), good_legal_all3=float((y_L[g] == 1).mean()),
                 share_useful_P=float((y_P[val] == 1).mean()), share_useful_PL=float((y_PL[val] == 1).mean()))
        # per-realization categories within valid contexts
        vv = np.broadcast_to(val[:, None, None], P.shape)
        PL, PI = P & L & vv, P & ~L & vv
        def prof(m):
            return dict(n=int(m.sum()), rmse_med=float(np.median(r2["rmse"][m])), worst_med=float(np.median(r2["worst"][m])),
                        maxerr_med=float(np.median(r2["maxerr"][m])), n_over_mean=float(r2["n_over"][m].mean()),
                        share_one_frame_over=float((r2["n_over"][m] == 1).mean()), share_no_frame_over=float((r2["n_over"][m] == 0).mean()),
                        share_min_sep_lt8=float((r2["min_sep"][m] < 8).mean()),
                        argmax_frame_hist={int(f): float((r2["argmax_frame"][m] == f).mean()) for f in range(5, 15)})
        o["precise_legal"], o["precise_illegal"] = prof(PL), prof(PI)
        o["share_of_precise_that_are_illegal"] = float(PI.sum() / max((P & vv).sum(), 1))
        o["ref_illegal_rate"] = float(r2["ref_illegal_rate"])
        # G1 under both definitions (exploratory)
        X = {k[2:]: s[k] for k in s.files if k.startswith("X_")}
        orient = dict(s0_obs=1, s0_best=1, s0_meanexp=1, lr_path_obs=1, lq_path=1, lp0=1, lq_post=1, push=1, ham=-1, ham_exp=-1, emb=-1, emb_exp=-1, ent=-1)
        g1 = {}
        for name, y in (("P", y_P), ("PL", y_PL), ("L", y_L)):
            ok = val & (y.std(1) > 0)
            rho = {k: np.array([spear(orient[k] * X[k][i], y[i]) if ok[i] else np.nan for i in range(len(y))]) for k in X}
            comps = ["ham", "ham_exp", "emb", "emb_exp", "lq_post", "lq_path", "lp0", "ent", "push"]
            best = max(comps, key=lambda c: np.nanmean(rho[c]))
            g1[name] = dict(n_ctx=int(ok.sum()), rho={k: float(np.nanmean(v)) for k, v in rho.items()}, best_comparator=best,
                            delta_s0obs_vs_best=boot(rho["s0_obs"] - rho[best]), delta_s0best_vs_best=boot(rho["s0_best"] - rho[best]))
        o["G1_by_definition"] = g1
        # loss audit (local push) under both definitions
        la = {}
        for name, y in (("P", y_P), ("PL", y_PL)):
            good, bad = (y == 1) & val[:, None], (y == 0) & val[:, None]
            la[name] = dict(n_good=int(good.sum()), frac_good_push_neg=float((X["push"][good] < 0).mean()) if good.any() else None,
                            frac_bad_push_neg=float((X["push"][bad] < 0).mean()) if bad.any() else None,
                            push_good_minus_bad=boot(good_bad_diff(X["push"], good, bad)),
                            lq_post_good_minus_bad=boot(good_bad_diff(X["lq_post"], good, bad)),
                            emb_good_minus_bad=boot(good_bad_diff(X["emb"], good, bad)))
        o["loss_audit_by_definition"] = la
        out[arm] = o
    return out


# ------------------------------------------------------------------ item 1
def item1():
    out = {}
    for arm in ARMS3:
        p = os.path.join(RV, f"r1_{arm}.npz")
        if not os.path.exists(p):
            out[arm] = "missing"; continue
        r = np.load(p)
        s, r2, P, L = labels(arm)
        cx = r["ctx"]
        yP, yPL = P[cx].mean(-1), (P & L)[cx].mean(-1)
        dl, nrm = r["dlq"], r["norms"]                                      # (n, 4, 16) derivative along unit -g; (n, 4)
        eff = dl * nrm[:, :, None]                                          # per unit learning rate (SGD)
        dirs = list(r["dirs"])
        E = {d: eff[:, k] for k, d in enumerate(dirs)}
        E["T_obs"] = E["P_obs"] + E["R_obs"]                                # the step: loss_r + loss_s
        E["T_exp"] = E["P_exp"] + E["R_exp"]
        U = {d: eff[:, k] / nrm[:, k:k + 1] for k, d in enumerate(dirs)}    # unit-norm directions (direction only)
        E["real"] = r["lq"] - r["lq_mid"]                                   # realized update, step 3750 -> 7500
        o = dict(n_ctx=int(len(cx)), grad_cos=dict(zip(["P_obs~P_exp", "R_obs~R_exp", "P_obs~R_obs", "P_exp~R_exp"],
                                                       [boot(r["cos"][:, k]) for k in range(4)])))
        for name, y in (("P", yP), ("PL", yPL)):
            good, bad = y == 1, y == 0
            d = {}
            for k, v in E.items():
                cen = v - v.mean(1, keepdims=True)                          # relative to the context's sampled plans
                d[k] = dict(mean_effect=boot(v.mean(1)), good_minus_bad=boot(good_bad_diff(v, good, bad)),
                            frac_good_decreased=float((v[good] < 0).mean()) if good.any() else None,
                            frac_good_below_context_mean=float((cen[good] < 0).mean()) if good.any() else None,
                            frac_bad_below_context_mean=float((cen[bad] < 0).mean()) if bad.any() else None,
                            spearman_with_y=boot([spear(v[i], y[i]) if np.std(y[i]) > 0 else np.nan for i in range(len(y))]))
            d["obs_vs_exp_within_ctx_spearman"] = dict(T=boot([spear(E["T_obs"][i], E["T_exp"][i]) for i in range(len(y))]),
                                                       P=boot([spear(E["P_obs"][i], E["P_exp"][i]) for i in range(len(y))]),
                                                       R=boot([spear(E["R_obs"][i], E["R_exp"][i]) for i in range(len(y))]))
            o[f"def_{name}"] = dict(n_good=int(good.sum()), n_bad=int(bad.sum()), effects=d)
        o["norms_median"] = dict(zip(dirs, np.median(nrm, 0).tolist()))
        # the preregistered local push proxy vs the measured effect of the actual step, same 16 plans per context
        push = s["X_push"][cx]
        o["proxy_vs_actual"] = dict(
            spearman_push_vs_Tobs=boot([spear(push[i], E["T_obs"][i]) for i in range(len(cx))]),
            spearman_push_vs_Pobs=boot([spear(push[i], E["P_obs"][i]) for i in range(len(cx))]),
            sign_agreement_push_vs_Tobs=float(((push < 0) == (E["T_obs"] < 0)).mean()),
            frac_push_neg=float((push < 0).mean()), frac_Tobs_neg=float((E["T_obs"] < 0).mean()))
        out[arm] = o
    return out


# ------------------------------------------------------------------ item 3
def partA(a):
    tp = a["tpos"].astype(np.float64)                                   # (n, nvar, K, 10, 2, 2)
    names = list(a["variants"])
    n, nv, K = tp.shape[:3]
    disp = (tp - tp[:, :1]).reshape(n, nv, K, -1)                       # signed displacement vs REF, same key
    Dm = disp.mean(2)                                                   # expected displacement over matched keys
    idx = {v: i for i, v in enumerate(names)}
    res = {}
    for kind in ("NN", "RAND"):
        singles = [idx[f"{kind}{t}"] for t in range(4)]
        pairs = [(t, u) for t in range(4) for u in range(t + 1, 4)]
        rows = dict(cos_pair=[], ratio_pair=[], resid_pair=[], cos_joint=[], ratio_joint=[], resid_joint=[], cancel_singles=[],
                    cos_pair_perkey=[], reliab_single=[], mag_single=[], mag_joint=[], mag_sum=[], sum_of_mags=[])
        for c in range(n):
            for (t, u) in pairs:
                s_ = Dm[c, singles[t]] + Dm[c, singles[u]]; j = Dm[c, idx[f"{kind}{t}{u}"]]
                if np.linalg.norm(s_) > 0 and np.linalg.norm(j) > 0:
                    rows["cos_pair"].append(float(s_ @ j / np.linalg.norm(s_) / np.linalg.norm(j)))
                    rows["ratio_pair"].append(float(np.linalg.norm(j) / np.linalg.norm(s_)))
                    rows["resid_pair"].append(float(np.linalg.norm(j - s_) / np.linalg.norm(s_)))
                for e in range(K):                                      # matched randomness, before averaging
                    s2 = disp[c, singles[t], e] + disp[c, singles[u], e]; j2 = disp[c, idx[f"{kind}{t}{u}"], e]
                    if np.linalg.norm(s2) > 0 and np.linalg.norm(j2) > 0:
                        rows["cos_pair_perkey"].append(float(s2 @ j2 / np.linalg.norm(s2) / np.linalg.norm(j2)))
            S = Dm[c, singles].sum(0); J = Dm[c, idx[f"{kind}0123"]]
            mags = np.linalg.norm(Dm[c, singles], axis=-1)
            if np.linalg.norm(S) > 0 and np.linalg.norm(J) > 0:
                rows["cos_joint"].append(float(S @ J / np.linalg.norm(S) / np.linalg.norm(J)))
                rows["ratio_joint"].append(float(np.linalg.norm(J) / np.linalg.norm(S)))
                rows["resid_joint"].append(float(np.linalg.norm(J - S) / np.linalg.norm(S)))
                rows["cancel_singles"].append(float(np.linalg.norm(S) / max(mags.sum(), 1e-12)))
            rows["mag_single"].append(float(mags.mean() / np.sqrt(20))); rows["mag_joint"].append(float(np.linalg.norm(J) / np.sqrt(20)))
            rows["mag_sum"].append(float(np.linalg.norm(S) / np.sqrt(20))); rows["sum_of_mags"].append(float(mags.sum() / np.sqrt(20)))
            for t in singles:                                           # split-half reliability of the expected displacement
                h1, h2 = disp[c, t, :K // 2].mean(0), disp[c, t, K // 2:].mean(0)
                if np.linalg.norm(h1) > 0 and np.linalg.norm(h2) > 0:
                    rows["reliab_single"].append(float(h1 @ h2 / np.linalg.norm(h1) / np.linalg.norm(h2)))
        # split-half unbiased estimates (keys 0-1 vs 2-3, matched across variants): for independent halves a, b of a
        # mean-zero-noise estimate, a.b is unbiased for |E|^2. Non-additivity = |E[J - S]| / |E[S]|; cancellation =
        # |E[sum D_j]| / sum |E[D_j]|; signal share of each single displacement = |E D|^2 / E|D|^2 (noise vs signal).
        h1, h2 = disp[:, :, :K // 2].mean(2), disp[:, :, K // 2:].mean(2)           # (n, nv, 40)
        def sq(a, b):
            return float((a * b).sum())
        nadd_pair, nadd_joint, canc, sig_share, emag = [], [], [], [], []
        for c in range(n):
            for (t, u) in pairs:
                jt = idx[f"{kind}{t}{u}"]
                r1 = h1[c, jt] - h1[c, singles[t]] - h1[c, singles[u]]; r2 = h2[c, jt] - h2[c, singles[t]] - h2[c, singles[u]]
                s1 = h1[c, singles[t]] + h1[c, singles[u]]; s2 = h2[c, singles[t]] + h2[c, singles[u]]
                nadd_pair.append((sq(r1, r2), sq(s1, s2)))
            jt = idx[f"{kind}0123"]
            r1 = h1[c, jt] - h1[c, singles].sum(0); r2 = h2[c, jt] - h2[c, singles].sum(0)
            s1, s2 = h1[c, singles].sum(0), h2[c, singles].sum(0)
            nadd_joint.append((sq(r1, r2), sq(s1, s2)))
            m = [sq(h1[c, t], h2[c, t]) for t in singles]
            canc.append((sq(s1, s2), float(sum(np.sqrt(max(x, 0)) for x in m)) ** 2))
            for t in singles:
                tot = float(np.mean([(disp[c, t, e] ** 2).sum() for e in range(K)]))
                sig_share.append(sq(h1[c, t], h2[c, t]) / max(tot, 1e-12))
                emag.append(np.sqrt(max(sq(h1[c, t], h2[c, t]), 0) / 20))
        def ratio(pairs_):                                                           # ratio of pooled sums (stable)
            a = np.array(pairs_)
            r = np.random.default_rng(0).integers(0, n, (NB, n))
            per = a.reshape(n, -1, 2).sum(1)                                         # per context
            est = np.sqrt(max(per[:, 0].sum(), 0) / per[:, 1].sum())
            bs = [np.sqrt(max(per[i, 0].sum(), 0) / max(per[i, 1].sum(), 1e-12)) for i in r]
            return dict(est=float(est), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n=int(n))
        def ptratio(pairs_):                                                         # point estimate only: the
            a = np.array(pairs_)                                                     # bootstrap of a ratio with a
            return float(np.sqrt(max(a[:, 0].sum(), 0) / max(a[:, 1].sum(), 1e-12)))  # near-zero denominator is unstable
        # stable statistics: unbiased signal power (px^2 per tracked position, 40 dims / 20 positions) with CIs
        rows2 = dict(nonadd_pair_ratio_point=ptratio(nadd_pair), nonadd_joint_ratio_point=ptratio(nadd_joint),
                     cancel_ratio_point=ptratio(canc),
                     resid_pow_pair=boot([a / 20 for a, b in nadd_pair]), sum_pow_pair=boot([b / 20 for a, b in nadd_pair]),
                     resid_pow_joint=boot([a / 20 for a, b in nadd_joint]), sum_pow_joint=boot([b / 20 for a, b in nadd_joint]))
        res[kind] = {k: boot(v) for k, v in rows.items()}
        res[kind].update(rows2)
        res[kind]["signal_share_single"] = boot(sig_share)
        res[kind]["expected_disp_px_single"] = boot(emag)
    # chaotic-divergence floor: displacement of REF vs REF is 0 by construction; key-to-key spread of the REF trajectory
    ref = tp[:, 0].reshape(n, K, -1)
    res["ref_key_spread_px"] = float(np.mean([np.linalg.norm(ref[c, e] - ref[c, f]) / np.sqrt(20) for c in range(n) for e in range(K) for f in range(e + 1, K)]))
    return res


def item3():
    out = {}
    for arm in ARMS3:
        pb, pa = os.path.join(RV, f"r3B_{arm}.npz"), os.path.join(RV, f"r3A_{arm}.npz")
        if not (os.path.exists(pb) and os.path.exists(pa)):
            out[arm] = "missing"; continue
        b, a = np.load(pb), np.load(pa)
        kl, emb, qp = b["kl"], b["emb"], b["qprob"]                         # (n, 20, 5): NN, QA1, QA2, RA, RB
        kinds = list(b["subs_kind"])
        o = dict(B={}, A={})
        o["B"]["kl_by_kind"] = {k: dict(median=float(np.median(kl[..., j])), mean=float(kl[..., j].mean()),
                                        emb_median=float(np.median(emb[..., j]))) for j, k in enumerate(kinds)}
        o["B"]["whole_plan_kl"] = {k[6:]: float(np.median(b[k])) for k in b.files if k.startswith("whole_")}
        rnd = kl[..., 3:5].mean(-1)                                         # random-substitution sensitivity per (ctx, slot)
        nn = kl[..., 0]
        o["B"]["random_vs_nn_ratio_median"] = float(np.median(rnd / np.maximum(nn, 1e-12)))
        # ignored information: slots whose random substitution changes the realizer less than its NN substitution's 95th pct
        thr = float(np.percentile(nn, 95))
        o["B"]["thr_nn95"] = thr
        o["B"]["share_random_subs_below_nn95"] = float((kl[..., 3:5] <= thr).mean())
        per_slot = rnd.mean(0)
        o["B"]["per_slot_random_kl"] = per_slot.tolist()
        o["B"]["slot_sensitivity_cv"] = float(per_slot.std() / per_slot.mean())
        o["B"]["share_slots_below_10pct_of_median"] = float((per_slot < 0.1 * np.median(per_slot)).mean())
        # embedding similarity vs effect: within-kind and pooled Spearman, and a cross-validated fit log KL ~ log emb
        X = np.log(np.maximum(emb.reshape(len(kl), -1), 1e-6)); Y = np.log(np.maximum(kl.reshape(len(kl), -1), 1e-12))
        Qf = np.log(np.maximum(qp.reshape(len(kl), -1), 1e-12))
        o["B"]["spearman_emb_kl_pooled"] = spear(X.ravel(), Y.ravel())
        def cv_r2(feats):
            folds = np.arange(len(Y)) % 4
            pred = np.zeros_like(Y)
            for f in range(4):
                tr, te = folds != f, folds == f
                if te.sum() == 0 or tr.sum() == 0:
                    return None
                A_ = np.column_stack([np.ones(tr.sum() * Y.shape[1])] + [F[tr].ravel() for F in feats])
                w = np.linalg.lstsq(A_, Y[tr].ravel(), rcond=None)[0]
                At = np.column_stack([np.ones(te.sum() * Y.shape[1])] + [F[te].ravel() for F in feats])
                pred[te] = (At @ w).reshape(te.sum(), -1)
            return float(1 - ((Y - pred) ** 2).sum() / ((Y - Y.mean()) ** 2).sum())
        o["B"]["cv_r2_logkl"] = dict(emb=cv_r2([X]), emb_q=cv_r2([X, Qf]))   # 4-fold CV over contexts
        # genuinely interchangeable: far in embedding (> median of RA emb) but effect below the NN 95th percentile
        far = emb > np.median(emb[..., 3])
        o["B"]["share_far_subs_with_nn_level_effect"] = float((kl[far] <= thr).mean())
        o["B"]["posterior_alternatives"] = dict(kl_median=float(np.median(kl[..., 1:3])), emb_median=float(np.median(emb[..., 1:3])),
                                                share_below_nn95=float((kl[..., 1:3] <= thr).mean()))
        # ---------------- part A: additivity on signed vectors (K = 4 keys; and K = 16 rerun if present)
        o["A"] = partA(a)
        p16 = os.path.join(RV, f"r3A_{arm}_K16.npz")
        if os.path.exists(p16):
            o["A_K16"] = partA(np.load(p16))
        out[arm] = o
    return out


if __name__ == "__main__":
    res = dict(note="exploratory review of the closed CGC diagnostic; V-C verdict unchanged", item2=item2())
    res["item1"] = item1()
    res["item3"] = item3()
    json.dump(res, open(os.path.join(RV, "review_analysis.json"), "w"), indent=1)
    print("written")
