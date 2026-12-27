"""Study 3 follow-up F2 analysis (exploratory; PROTOCOL_F2.md). CPU only. Writes results/s3/f2/f2_analysis.json.

  phase2   2 x 3 (plan schedule x temperature) per seed: quality, latent statistics, cost; contrasts vs (par4, T 1.0)
           paired over contexts (10,000 bootstrap resamples); gap recovered; collapse checks (protocol §2.2)
  phase3   plan sets VALID / OTHER / PRIOR / SEQ / RECOMB on the 256 COV contexts: matched-reference latent statistics,
           decoded quality, discriminator and quality prediction on held-out (odd) contexts (protocol §3)
  probe    realization-only variations (protocol §4)
  readings protocol §2.2, §3.6, §4, §5
usage: venv python rncm/study3/f2/f2_analyze.py
"""
import os, sys
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    os.environ.pop("CUDA_VISIBLE_DEVICES")                     # VM pickle crash (eval3.py header); CUDA is never used
import json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402
torch.cuda.is_available = lambda: False
import f2common as F  # noqa: E402
C = F.C

OUT = os.path.join(F.RES, "f2_analysis.json")
NB = 10_000
MARGIN = 0.05
TEMPS = (1.0, 0.85, 0.7)
CONDS = [(s, t) for s in ("par4", "seq20") for t in TEMPS]
BASE = ("par4", 1.0)
NS, V = 20, 1024


def tag(sc, T):
    return f"{sc}_T{T:.2f}"


def cdir(seed, sc, T):
    return os.path.join(F.RUNS, f"GLAT_s{seed}_{sc}_T{T:.2f}")


def load_std(seed, sc, T):
    """-> (npz arrays, fwd2.pt dict, plans dict) or None. (par4, 1.0) = the existing evaluation + F1 plans."""
    if (sc, T) == BASE:
        z = os.path.join(F.REF_EVAL(seed), "fwd2.npz"); p = os.path.join(F.REF_EVAL(seed), "fwd2.pt")
        pl = torch.load(os.path.join(F.F1, f"GLAT_s{seed}_repro", "S_c1.pt"), weights_only=False)
    else:
        d = cdir(seed, sc, T)
        z, p = os.path.join(d, "fwd2.npz"), os.path.join(d, "fwd2.pt")
        q = os.path.join(d, "plans.pt")
        if not (os.path.exists(z) and os.path.exists(q)):
            return None
        pl = torch.load(q, weights_only=False)
    return dict(np.load(z)), torch.load(p, weights_only=False), pl


def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


# ------------------------------------------------------------------------------------------------ quality
def frame_arrays(r, ev):
    n = r["frames_u8"].shape[0]
    fr = r["frames_u8"].float() / 255
    tru = ev.frames[:n, 5:].float()
    psnr = (10 * torch.log10(1 / (fr - tru).pow(2).flatten(1).mean(1).clamp_min(1e-10))).numpy()
    det, pos = r["det"].float(), ev.pos[:n, 1:].float()
    e = torch.minimum((det - pos).norm(dim=-1).mean(-1), (det - pos.flip(2)).norm(dim=-1).mean(-1)).mean(1).numpy()
    return dict(psnr=psnr, pos_err=e)


VAL_M = {"precision": lambda z, f: 1 - z["val_ill"].astype(float), "det_px": lambda z, f: z["val_det_px"],
         "idn_failure": lambda z, f: z["val_idn"], "pos_err_true_px": lambda z, f: f["pos_err"], "psnr_true": lambda z, f: f["psnr"]}
COV_M = {"cov_over_ceiling": ("cov_cov", "cov_cov_ceiling_ctx"), "spread_ratio": ("cov_spread_model", "cov_spread_sim")}


def quality_block(arms, rng_seed):
    """arms: name -> (npz, frame arrays). Returns metric -> {per_arm, contrast vs BASE name}."""
    out = {}
    names = list(arms)
    base = tag(*BASE)
    for m, fn in VAL_M.items():
        X = {a: np.asarray(fn(z, f), float) for a, (z, f) in arms.items()}
        ok = np.all([np.isfinite(x) for x in X.values()], 0)
        n = int(ok.sum()); I = np.random.default_rng(rng_seed + len(m)).integers(0, n, (NB, n))
        S = {a: (float(x[ok].mean()), x[ok][I].mean(1)) for a, x in X.items()}
        out[m] = dict(n=n, per_arm={a: dict(est=S[a][0], ci95=ci(S[a][1])) for a in names},
                      vs_base={a: dict(est=S[a][0] - S[base][0], ci95=ci(S[a][1] - S[base][1])) for a in names if a != base and base in S})
        out[m]["_samples"] = S
    for m, (num, den) in COV_M.items():
        X = {a: (np.asarray(z[num], float), np.asarray(z[den], float)) for a, (z, f) in arms.items()}
        ok = np.all([np.isfinite(x) & np.isfinite(y) for x, y in X.values()], 0)
        n = int(ok.sum()); I = np.random.default_rng(rng_seed + 99 + len(m)).integers(0, n, (NB, n))
        S = {a: (float(x[ok].mean() / y[ok].mean()), x[ok][I].mean(1) / y[ok][I].mean(1)) for a, (x, y) in X.items()}
        out[m] = dict(n=n, per_arm={a: dict(est=S[a][0], ci95=ci(S[a][1])) for a in names},
                      vs_base={a: dict(est=S[a][0] - S[base][0], ci95=ci(S[a][1] - S[base][1])) for a in names if a != base and base in S})
        out[m]["_samples"] = S
    return out


# ------------------------------------------------------------------------------------------------ latent statistics
def ent_live(x):
    c = np.bincount(x.ravel(), minlength=V).astype(float); p = c / c.sum()
    return dict(entropy_nats=float(-(p[p > 0] * np.log(p[p > 0])).sum()), live_codes=int((c > 0).sum()))


def tv_pos(X, Y):
    return float(np.mean([0.5 * np.abs(np.bincount(X[:, j], minlength=V) / len(X) - np.bincount(Y[:, j], minlength=V) / len(Y)).sum()
                          for j in range(X.shape[1])]))


def nn_ham(A, B, exclude_same=False):
    out = np.empty(len(A))
    for i in range(0, len(A), 256):
        d = (A[i:i + 256, None, :] != B[None]).sum(-1).astype(float)
        if exclude_same:
            idx = np.arange(i, min(i + 256, len(A)))
            d[np.arange(len(idx)), idx] = np.inf
        out[i:i + 256] = d.min(1)
    return out


def pairwise_within(P):
    """P (n, k, 20) -> (n,) mean pairwise Hamming among each context's k plans."""
    k = P.shape[1]
    i, j = np.triu_indices(k, 1)
    return (P[:, i] != P[:, j]).sum(-1).mean(1)


def latent_block(S_val, S_cov, post):
    """protocol §2.1: S_val (2048, 20) plans, S_cov (256, 16, 20), post (2048, 20) true-future posterior plans."""
    h = len(post) // 2
    return dict(pooled=ent_live(S_val), posterior_pooled=ent_live(post),
                tv_full_2048_vs_2048_not_floor_matched=tv_pos(S_val, post), tv_floor_posterior_halves=tv_pos(post[:h], post[h:]),
                tv_plan_half_vs_posterior_half=tv_pos(S_val[:h], post[h:]),
                nn_hamming_to_posterior_set=float(nn_ham(S_val, post).mean()),
                nn_hamming_posterior_loo=float(nn_ham(post, post, exclude_same=True).mean()),
                same_context_hamming=float((S_val != post).sum(1).mean()),
                other_posterior_same_context_hamming=float((np.roll(post, -1, 0) != post).sum(1).mean()),
                within_context_diversity=float(pairwise_within(S_cov).mean()))


# ------------------------------------------------------------------------------------------------ Phase 2
def phase2(ev):
    res = {}
    for seed in F.SEEDS:
        loaded = {tag(*c): load_std(seed, *c) for c in CONDS}
        have = {k: v for k, v in loaded.items() if v is not None}
        orz = dict(np.load(os.path.join(F.F1, f"GLAT_s{seed}_ORACLE", "fwd2.npz")))
        orr = torch.load(os.path.join(F.F1, f"GLAT_s{seed}_ORACLE", "fwd2.pt"), weights_only=False)
        post = orr["latent"].long().numpy()
        arms = {k: (z, frame_arrays(r, ev)) for k, (z, r, _) in have.items()}
        arms["ORACLE"] = (orz, frame_arrays(orr, ev))
        q = quality_block(arms, 1000 + seed)
        # gap recovered (precision): (cond - base) / (ORACLE - base), bootstrap
        P = q["precision"]["_samples"]
        b = tag(*BASE)
        gap = {}
        for k in have:
            if k == b:
                continue
            gap[k] = dict(est=(P[k][0] - P[b][0]) / (P["ORACLE"][0] - P[b][0]), ci95=ci((P[k][1] - P[b][1]) / (P["ORACLE"][1] - P[b][1])))
        lat = {}
        for k, (z, r, pl) in have.items():
            S_val = pl["S_val"].long().numpy()
            S_cov = pl["S_cov"].long().numpy().reshape(256, 16, NS)
            lat[k] = latent_block(S_val, S_cov, post)
        cost = {}
        prof = json.load(open(os.path.join(F.RUNS, f"profile_s{seed}", "profile.json"), encoding="utf-8"))["sec_per_batch_256"]
        for k, (z, r, pl) in have.items():
            if k == b:
                cost[k] = dict(generator_calls_per_sample=8, plan_calls=4, realization_calls=4,
                               sec_plan_per_batch_256_profile=prof["S_par4"]["median"], sec_realization_per_batch_256_profile=prof["R_C1"]["median"],
                               note="existing evaluation; seconds from this seed's profile job (same GPU state as F2)")
            else:
                cost[k] = dict(generator_calls_per_sample=int(pl["generator_calls_per_batch"][0]), plan_calls=len(pl["counts"]), realization_calls=4,
                               sec_plan_per_batch_256_median=float(np.median(pl["sec_S_per_batch"])),
                               sec_realization_per_batch_256_median=float(np.median(pl["sec_R_per_batch"])),
                               all_batches_same_calls=bool(len(set(pl["generator_calls_per_batch"])) == 1))
            cost[k]["relative_calls_vs_existing"] = cost[k]["generator_calls_per_sample"] / 8
        # collapse checks (protocol §2.2)
        bl = lat[b]
        col = {}
        for k in have:
            if k == b:
                continue
            col[k] = dict(cov_ok=q["cov_over_ceiling"]["per_arm"][k]["est"] >= q["cov_over_ceiling"]["per_arm"][b]["est"] - MARGIN,
                          spread_ok=q["spread_ratio"]["per_arm"][k]["est"] >= 0.8 * q["spread_ratio"]["per_arm"][b]["est"],
                          diversity_ok=lat[k]["within_context_diversity"] >= 0.5 * bl["within_context_diversity"])
            col[k]["no_collapse"] = all(col[k].values())
        for m in q:
            q[m].pop("_samples")
        res[f"s{seed}"] = dict(conditions_present=sorted(have), conditions_missing=sorted(set(tag(*c) for c in CONDS) - set(have)),
                               skipped_budget=[tag(*c) for c in CONDS if os.path.exists(os.path.join(cdir(seed, *c), "SKIPPED_budget"))],
                               quality=q, gap_recovered_precision=gap, latent=lat, cost=cost, collapse_checks=col)
    return res


# ------------------------------------------------------------------------------------------------ Phase 3
def recombine_rows(P, rng):
    """P (n, k, 20): per context and position, permute the k plans' tokens (a set's own recombination)."""
    out = P.copy()
    n, k, m = P.shape
    for j in range(m):
        perm = np.argsort(rng.random((n, k)), 1)
        out[:, :, j] = np.take_along_axis(P[:, :, j], perm, 1)
    return out


def nn_to_refs(Q, R):
    """Q (n, q, 20), R (n, r, 20) -> (n, q) min Hamming of each query to its context's references."""
    return (Q[:, :, None, :] != R[:, None, :, :]).sum(-1).min(-1).astype(float)


def hit_rate(Q, R):
    """(n, q) share of positions whose token occurs at that position among the context's references."""
    return (Q[:, :, None, :] == R[:, None, :, :]).any(2).mean(-1)


def auc(score, label):
    score, label = np.asarray(score, float), np.asarray(label, bool)
    ok = np.isfinite(score)
    score, label = score[ok], label[ok]
    if label.all() or (~label).all():
        return float("nan")
    order = score.argsort(kind="mergesort")
    rk = np.empty(len(score)); rk[order] = np.arange(1, len(score) + 1)
    s_sorted = score[order]                                          # average ranks for ties
    uniq, inv, cnt = np.unique(s_sorted, return_inverse=True, return_counts=True)
    cum = np.cumsum(cnt); avg = cum - (cnt - 1) / 2.0
    rk[order] = avg[inv]
    n1 = label.sum(); n0 = len(label) - n1
    return float((rk[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def logreg(X, y, iters=500, l2=1e-3):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[(X - mu) / sd, np.ones(len(X))]
    w = np.zeros(Z.shape[1])
    for _ in range(iters):                                           # Newton steps (small, well-conditioned)
        p = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (p - y) / len(y) + l2 * w
        H = (Z * (p * (1 - p))[:, None]).T @ Z / len(y) + l2 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return lambda Xn: 1 / (1 + np.exp(-(np.c_[(Xn - mu) / sd, np.ones(len(Xn))] @ w)))


def phase3():
    res = {}
    for seed in F.SEEDS:
        d = F.rdir(f"P3_s{seed}")
        pp = os.path.join(d, "plans.pt")
        if not os.path.exists(pp):
            res[f"s{seed}"] = "not run"; continue
        pl = torch.load(pp, weights_only=False)
        VALID = pl["VALID"].long().numpy()                            # 256, 16, 20
        RECOMB = pl["RECOMB"].long().numpy()
        n = VALID.shape[0]
        sets = dict(VALID=VALID[:, :8], OTHER=np.roll(VALID, -1, 0)[:, :8], RECOMB=RECOMB[:, :8],
                    PRIOR=torch.load(os.path.join(F.F1, f"GLAT_s{seed}_repro", "S_c1.pt"), weights_only=False)["S_cov"].long().numpy().reshape(n, 16, NS)[:, :8])
        for T in TEMPS:
            q = os.path.join(cdir(seed, "seq20", T), "plans.pt")
            if os.path.exists(q):
                sets[f"SEQ_T{T:.2f}"] = torch.load(q, weights_only=False)["S_cov"].long().numpy().reshape(n, 16, NS)[:, :8]
        R_same = VALID[:, 8:]
        R_other = np.roll(VALID, -2, 0)[:, 8:]
        rng = np.random.default_rng(11 + seed)
        lat, per = {}, {}
        I = rng.integers(0, n, (NB, n))
        for k, Q in sets.items():
            ns = nn_to_refs(Q, R_same); no = nn_to_refs(Q, R_other); hr = hit_rate(Q, R_same)
            Dg = np.mean([nn_to_refs(recombine_rows(Q, np.random.default_rng(100 + r)), R_same) for r in range(5)], 0) - ns
            per[k] = dict(ns=ns, no=no, hr=hr, D=Dg)
            c = lambda a: a.mean(1)                                   # per-context means
            lat[k] = {nm: dict(est=float(c(a).mean()), ci95=ci(c(a)[I].mean(1))) for nm, a in
                      (("nn_same", ns), ("nn_other", no), ("conditioning_gap", no - ns), ("hit_rate", hr), ("dependency_gain_D", Dg))}
            flat = Q.reshape(-1, NS)
            lat[k]["pooled"] = dict(**ent_live(flat), tv_vs_valid_halfB=tv_pos(flat, R_same.reshape(-1, NS)))
        lat["_floor_tv_valid_halfA_vs_halfB"] = tv_pos(VALID[:, :8].reshape(-1, NS), R_same.reshape(-1, NS))
        # ratios vs VALID with bootstrap over contexts
        gv = (per["VALID"]["no"] - per["VALID"]["ns"]).mean(1); hv = per["VALID"]["hr"].mean(1); dv = per["VALID"]["D"].mean(1)
        ratios = {}
        for k in sets:
            if k == "VALID":
                continue
            g = (per[k]["no"] - per[k]["ns"]).mean(1); h = per[k]["hr"].mean(1); Dk = per[k]["D"].mean(1)
            ratios[k] = dict(r_ctx=dict(est=float(g.mean() / gv.mean()), ci95=ci(g[I].mean(1) / gv[I].mean(1))),
                             hit_rate_ratio=dict(est=float(h.mean() / hv.mean()), ci95=ci(h[I].mean(1) / hv[I].mean(1))),
                             D_ratio=dict(est=float(Dk.mean() / dv.mean()) if dv.mean() != 0 else None, ci95=ci(Dk[I].mean(1) / dv[I].mean(1))))
        # decoded quality (COV items, 256 contexts x 16)
        dec = {}
        srcs = dict(VALID="VALID", OTHER="OTHER", RECOMB="RECOMB", PRIOR="PRIOR_par4_T1")
        for T in TEMPS:
            srcs[f"SEQ_T{T:.2f}"] = f"PRIOR_seq20_T{T:.2f}"
            if T != 1.0:
                srcs[f"PAR4_T{T:.2f}"] = f"PRIOR_par4_T{T:.2f}"
        Z = {}
        for k, f in srcs.items():
            q = os.path.join(d, f"score_{f}.npz")
            if os.path.exists(q):
                Z[k] = dict(np.load(q))
        orz = dict(np.load(os.path.join(F.F1, f"GLAT_s{seed}_ORACLE", "fwd2.npz")))
        ghz = dict(np.load(os.path.join(C.RUNS3, "eval", f"GHIER_s{seed}", "fwd2.npz")))
        Z["ORACLE_cov_item"] = {kk: v for kk, v in orz.items() if kk.startswith("cov_")}
        Z["GHIER_cov_item"] = {kk: v for kk, v in ghz.items() if kk.startswith("cov_")}
        I2 = np.random.default_rng(21 + seed).integers(0, n, (NB, n))
        ps = {}
        for k, z in Z.items():
            pr = 1 - z["cov_ill"].astype(float)
            ok_c = np.isfinite(z["cov_cov"]) & np.isfinite(z["cov_cov_ceiling_ctx"])
            ps[k] = pr
            dec[k] = dict(precision=dict(est=float(pr.mean()), ci95=ci(pr[I2].mean(1))),
                          cov_over_ceiling=float(z["cov_cov"][ok_c].mean() / z["cov_cov_ceiling_ctx"][ok_c].mean()),
                          spread_ratio=float(np.nanmean(z["cov_spread_model"]) / np.nanmean(z["cov_spread_sim"])),
                          det_px=float(np.nanmean(z["cov_det_px"])))
        contr = {}
        for a, bb in (("VALID", "RECOMB"), ("VALID", "PRIOR"), ("VALID", "OTHER"), ("ORACLE_cov_item", "VALID"), ("GHIER_cov_item", "VALID"),
                      ("RECOMB", "PRIOR"), ("SEQ_T1.00", "PRIOR"), ("PRIOR", "OTHER")):
            if a in ps and bb in ps:
                dd = ps[a] - ps[bb]
                contr[f"{a}-{bb}"] = dict(est=float(dd.mean()), ci95=ci(dd[I2].mean(1)))
        # discriminator: PRIOR plans 0..7 (label 0) vs VALID half A (label 1); train even contexts, test odd
        disc = {}
        V_tr = VALID[0::2, 8:].reshape(-1, NS)                         # pooled log-frequency from training contexts' half B
        cnt = np.stack([np.bincount(V_tr[:, j], minlength=V) for j in range(NS)])
        logf = np.log((cnt + 0.5) / (cnt.sum(1, keepdims=True) + 0.5 * V))

        def feats(k):
            Q = sets[k]
            lf = logf[np.arange(NS)[None, None], Q].mean(-1)                      # mean per-position log-frequency
            return np.stack([per[k]["ns"], per[k]["no"], per[k]["hr"], lf], -1)    # n, 8, 4
        fv, fp = feats("VALID"), feats("PRIOR")
        tr, te = np.arange(0, n, 2), np.arange(1, n, 2)
        Xtr = np.r_[fv[tr].reshape(-1, 4), fp[tr].reshape(-1, 4)]; ytr = np.r_[np.ones(len(tr) * 8), np.zeros(len(tr) * 8)]
        Xte = np.r_[fv[te].reshape(-1, 4), fp[te].reshape(-1, 4)]; yte = np.r_[np.ones(len(te) * 8), np.zeros(len(te) * 8)]
        model = logreg(Xtr, ytr)
        disc["auc_prior_vs_valid_heldout_all_features"] = auc(model(Xte), yte)
        disc["auc_hit_rate_alone"] = auc(Xte[:, 2], yte)
        disc["auc_neg_nn_same_alone"] = auc(-Xte[:, 0], yte)
        disc["auc_pooled_logfreq_alone_context_free"] = auc(Xte[:, 3], yte)
        for k in [s for s in sets if s.startswith("SEQ")]:
            fs = feats(k)
            disc[f"auc_{k}_vs_valid_heldout"] = auc(model(np.r_[fv[te].reshape(-1, 4), fs[te].reshape(-1, 4)]), yte)
        if "PRIOR" in Z and "sample_ill" in Z["PRIOR"]:
            legal = ~Z["PRIOR"]["sample_ill"][:, :8].astype(bool)           # (256, 8): PRIOR plans 0..7 are COV samples 0..7
            pv = model(fp[te].reshape(-1, 4))
            disc["auc_P_valid_predicts_prior_sample_legality_heldout"] = auc(pv, legal[te].ravel())
            disc["auc_neg_nn_same_predicts_prior_legality_heldout"] = auc(-fp[te, :, 0].ravel(), legal[te].ravel())
            disc["auc_hit_rate_predicts_prior_legality_heldout"] = auc(fp[te, :, 2].ravel(), legal[te].ravel())
            disc["prior_legal_rate_heldout"] = float(legal[te].mean())
            q5 = np.quantile(pv, [0.2, 0.4, 0.6, 0.8])
            b_ = np.digitize(pv, q5)
            disc["prior_legal_rate_by_P_valid_quintile_heldout"] = [float(legal[te].ravel()[b_ == i].mean()) for i in range(5)]
        if "VALID" in Z and "sample_ill" in Z["VALID"]:
            lv = ~Z["VALID"]["sample_ill"][:, :8].astype(bool)
            disc["auc_P_valid_predicts_VALID_sample_legality_heldout"] = auc(model(fv[te].reshape(-1, 4)), lv[te].ravel())
        res[f"s{seed}"] = dict(latent=lat, ratios_vs_VALID=ratios, decoded=dec, decoded_contrasts=contr, discriminator=disc)
    return res


# ------------------------------------------------------------------------------------------------ Phase 4E probe
def probe(ev):
    res = {}
    for seed in F.SEEDS:
        blk = {}
        for arm, base in (("GHIER", os.path.join(C.RUNS3, "eval", f"GHIER_s{seed}")), ("GLAT", os.path.join(F.F1, f"GLAT_s{seed}_ORACLE"))):
            arms = {}
            for t in ("R16", "RT07"):
                d = os.path.join(F.RUNS, f"probe_{arm}_s{seed}_{t}")
                if os.path.exists(os.path.join(d, "fwd2.npz")):
                    arms[t] = (dict(np.load(os.path.join(d, "fwd2.npz"))), frame_arrays(torch.load(os.path.join(d, "fwd2.pt"), weights_only=False), ev))
            if not arms:
                blk[arm] = "not run"; continue
            arms["baseline"] = (dict(np.load(os.path.join(base, "fwd2.npz"))), frame_arrays(torch.load(os.path.join(base, "fwd2.pt"), weights_only=False), ev))
            out = {}
            for m, fn in VAL_M.items():
                X = {a: np.asarray(fn(z, f), float) for a, (z, f) in arms.items()}
                ok = np.all([np.isfinite(x) for x in X.values()], 0)
                nn = int(ok.sum()); I = np.random.default_rng(31 + seed).integers(0, nn, (NB, nn))
                out[m] = {a: dict(est=float(x[ok].mean()), minus_baseline=dict(est=float((x[ok] - X["baseline"][ok]).mean()),
                                                                                   ci95=ci((x[ok] - X["baseline"][ok])[I].mean(1))))
                          for a, x in X.items()}
            if arm == "GHIER":
                for m, (num, den) in COV_M.items():
                    out[m] = {a: float(np.nanmean(z[num]) / np.nanmean(z[den])) for a, (z, f) in arms.items() if num in z}
            blk[arm] = out
        res[f"s{seed}"] = blk
    return res


# ------------------------------------------------------------------------------------------------ readings
def readings(p2, p3, pr):
    R = {}
    both = lambda f: all(f(s) for s in F.SEEDS)
    b = tag(*BASE)
    try:
        rec = {}
        for c in [tag(*c) for c in CONDS if tag(*c) != b]:
            if all(c in p2[f"s{s}"]["gap_recovered_precision"] for s in F.SEEDS):
                g = [p2[f"s{s}"]["gap_recovered_precision"][c]["est"] for s in F.SEEDS]
                nc = [p2[f"s{s}"]["collapse_checks"][c]["no_collapse"] for s in F.SEEDS]
                gain = [p2[f"s{s}"]["quality"]["precision"]["vs_base"][c] for s in F.SEEDS]
                rec[c] = dict(gap_recovered=g, no_collapse=nc, precision_gain=[x["est"] for x in gain],
                              gain_ge_margin_LB_pos_both=all(x["est"] >= MARGIN and x["ci95"][0] > 0 for x in gain),
                              accepted_gain=all(x["est"] >= MARGIN and x["ci95"][0] > 0 for x in gain) and all(nc))
        R["phase2"] = rec
        seq = {c: v for c, v in rec.items() if c.startswith("seq20")}
        R["R1_sequential_recovers_ge_50pct_no_collapse"] = any(min(v["gap_recovered"]) >= 0.5 and all(v["no_collapse"]) for v in seq.values())
        R["sequential_recovers_lt_25pct_all"] = all(max(v["gap_recovered"]) < 0.25 for v in seq.values()) if seq else None
    except (KeyError, TypeError) as e:
        R["phase2"] = f"incomplete ({e})"
    try:
        g = lambda s, k: p3[f"s{s}"]["ratios_vs_VALID"]["PRIOR"][k]["est"]
        dec = lambda s, k: p3[f"s{s}"]["decoded"][k]["precision"]["est"]
        con = lambda s, k: p3[f"s{s}"]["decoded_contrasts"][k]
        R["valid_plans_good"] = both(lambda s: dec(s, "VALID") >= dec(s, "ORACLE_cov_item") - MARGIN)
        R["valid_plans_poor"] = both(lambda s: dec(s, "VALID") < dec(s, "GHIER_cov_item") - 0.10)
        R["dependencies_matter_for_realization"] = both(lambda s: con(s, "VALID-RECOMB")["est"] >= MARGIN and con(s, "VALID-RECOMB")["ci95"][0] > 0)
        R["dependencies_do_not_matter"] = both(lambda s: abs(con(s, "VALID-RECOMB")["est"]) < MARGIN)
        R["conditioning_mismatch_substantial"] = both(lambda s: g(s, "r_ctx") < 0.5)
        R["conditioning_mismatch_small"] = both(lambda s: g(s, "r_ctx") >= 0.8)
        R["marginal_mismatch_substantial"] = both(lambda s: g(s, "hit_rate_ratio") < 0.5)
        R["marginal_mismatch_small"] = both(lambda s: g(s, "hit_rate_ratio") >= 0.8)
        Dv = lambda s: p3[f"s{s}"]["latent"]["VALID"]["dependency_gain_D"]["est"]
        Dp = lambda s: p3[f"s{s}"]["latent"]["PRIOR"]["dependency_gain_D"]["est"]
        R["prior_dependency_mismatch"] = both(lambda s: Dv(s) >= 0.5 and Dp(s) < 0.5 * Dv(s))
    except (KeyError, TypeError) as e:
        R["phase3"] = f"incomplete ({e})"
    try:
        for arm in ("GHIER", "GLAT"):
            for t, nm in (("R16", "parallel_realization_contributes"), ("RT07", "per_token_sampling_contributes")):
                mb = lambda s: pr[f"s{s}"][arm]["precision"][t]["minus_baseline"]
                ok = both(lambda s: mb(s)["est"] >= MARGIN and (t == "RT07" or mb(s)["ci95"][0] > 0))
                if t == "RT07" and arm == "GHIER":
                    ok = ok and both(lambda s: pr[f"s{s}"]["GHIER"]["cov_over_ceiling"]["RT07"] >= pr[f"s{s}"]["GHIER"]["cov_over_ceiling"]["baseline"] - MARGIN)
                R[f"probe_{arm}_{nm}"] = ok
    except (KeyError, TypeError) as e:
        R["probe"] = f"incomplete ({e})"
    rr = []
    if R.get("valid_plans_poor"):
        rr.append("R3")
    if R.get("R1_sequential_recovers_ge_50pct_no_collapse"):
        rr.append("R1")
    if R.get("sequential_recovers_lt_25pct_all") and (R.get("conditioning_mismatch_substantial") or R.get("marginal_mismatch_substantial")):
        rr.append("R2")
    R["recommendation_rules_holding"] = rr or ["R4"]
    return R


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def main():
    t0 = time.time()
    ev = C.dev2()
    out = dict(status="F2 exploratory analysis (PROTOCOL_F2.md); not preregistered confirmatory evidence", written=time.strftime("%Y-%m-%d %H:%M:%S"))
    out["phase2"] = phase2(ev)
    out["phase3"] = phase3()
    out["probe_4E"] = probe(ev)
    out["readings"] = readings(out["phase2"], out["phase3"], out["probe_4E"])
    led = json.load(open(F.LEDGER_F2, encoding="utf-8"))
    out["ledger_f2_union_h"] = led["total_h"]
    out["sec"] = round(time.time() - t0, 1)
    json.dump(clean(out), open(OUT + ".tmp", "w", encoding="utf-8"), indent=1, allow_nan=False)
    os.replace(OUT + ".tmp", OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
