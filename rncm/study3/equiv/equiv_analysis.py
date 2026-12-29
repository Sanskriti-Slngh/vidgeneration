"""Representation-equivalence analysis (EXPLORATORY, CPU only, existing outputs only; 2026-12-29).

Question (user, 2026-12-29): if different plans produce equivalent futures, is teaching the prior to reproduce
posterior codes the wrong objective?  Uses only files already on disk (no training, no GPU, no sealed pool):

  plans    PRIOR  (256, 16, 20)  plans_std.pt S_cov of the std COV samples (dev2 COV contexts)
           VALID  (256, 16, 20)  posterior plans of F2's 16 simulated valid futures of each context
           RECOMB (256, 16, 20)  VALID recombined per position within half-sets (F2's construction)
           OTHER  = VALID rolled by one context
  outcome  sample_ill (256, 16)  per-sample law violation (cond/score_<SET>.npz; the precision readout)
           cov_det (256, 16, 10, 2, 2) detected positions of the 2 objects in the 10 generated frames
  truth    futures_codes.pt pos (4096, 11, 2, 2): the 16 simulated valid futures (frame 4 + 10 future frames)

Measures, per arm and seed (contexts are the unit; bootstrap 1000 over contexts, seed 7):
  code error of a plan x in context i: h(x) = min_k Hamming(x, VALID_ik) / 20   (nearest valid posterior plan)
                                     g(x) = min_k mean-slot codebook distance to VALID_ik (arm's geometry:
                                            L2 for VQ arms, cosine for categorical arms)
  generation error of a sample:     ill (binary);  e = min_k RMSE(det, true future k)  (grid px 0-31; min over the
                                    2-object order, since detector and simulator order objects differently)
Q1 does code error track generation error?  within-context AUC of h (and g) for ill; within-context Spearman h~e.
Q2 do different plans give equivalent futures?  (a) VALID pairs: plan Hamming vs true-future distance;
   (b) generated lawful pairs with near-identical trajectories (RMSE < tau): their plan Hamming.
Q3 does the code objective penalize valid alternatives?  among PRIOR samples that are lawful and as close to a valid
   future as the arm's own VALID realizations (e <= median e of VALID), the share whose plan differs from EVERY
   valid posterior plan in >= 10 of 20 slots; h of good vs bad samples.
Writes results/s3/equiv/equiv_analysis.json.
"""
import os, sys, json, time
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import torch

RNCM = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R3 = os.path.join(RNCM, "runs", "s3")
OUT = os.path.join(RNCM, "results", "s3", "equiv", "equiv_analysis.json")
N, K, S = 256, 16, 20
NB = 1000
CAT = {"C0", "CA", "CB", "CAB", "C0ST"}

# arm -> (eval dir with cond/, dev3t dir prefix with PRIOR fwd2.pt, checkpoint)
def paths(arm, seed):
    a = f"{arm}_s{seed}"
    if arm in ("AS", "SH", "SS"):
        e = os.path.join(R3, "ppl4", "eval", f"SG{arm}_s{seed}")
        return e, os.path.join(R3, "eval", f"P4_SG{arm}_s{seed}__dev3t"), os.path.join(R3, "ppl4", f"gen_SG{arm}_s{seed}", "gen.pt")
    if arm in ("LAT40SG", "C0ST"):
        return os.path.join(R3, "ppl3", "eval", a), os.path.join(R3, "eval", f"P3_{a}__dev3t"), os.path.join(R3, "ppl3", f"gen_{a}", "gen.pt")
    return os.path.join(R3, "ppl2", "eval", a), os.path.join(R3, "eval", f"P2_{a}__dev3t"), os.path.join(R3, "ppl2", f"gen_{a}", "gen.pt")

ARMS = ["LAT40", "LAT40SG", "AS", "SH", "SS", "C0ST", "C0", "CA", "CB", "CAB"]   # VQ open, VQ blocked, PPL-4, categorical


def ham_min(X, V):
    """X (N, m, S), V (N, K, S) -> min over K of Hamming / S: (N, m); also argmin."""
    d = (X[:, :, None, :] != V[:, None, :, :]).mean(-1)
    return d.min(-1), d.argmin(-1)


def emb_min(X, V, cb, cat):
    E = cb / np.linalg.norm(cb, axis=1, keepdims=True) if cat else cb
    ex, ev = E[X], E[V]                                    # (N, m, S, D), (N, K, S, D)
    out = np.empty(X.shape[:2])
    for i in range(X.shape[0]):
        d = ((ex[i][:, None] - ev[i][None]) ** 2).sum(-1)  # (m, K, S)
        d = (1 - (ex[i][:, None] * ev[i][None]).sum(-1)) if cat else np.sqrt(d)
        out[i] = d.mean(-1).min(-1)
    return out


def pdist_traj(A, B):
    """RMSE between trajectories, invariant to the order of the 2 objects (detector and simulator order differ).
    A (..., 10, 2, 2), B broadcastable -> (...)."""
    d0 = ((A - B) ** 2).sum(-1).mean((-1, -2))
    d1 = ((A - B[..., ::-1, :]) ** 2).sum(-1).mean((-1, -2))
    return np.sqrt(np.minimum(d0, d1))


def traj_err(det, F):
    """det (N, m, 10, 2, 2), F (N, K, 10, 2, 2) -> min_k RMSE (N, m) and argmin."""
    d = pdist_traj(det[:, :, None], F[:, None])                                     # (N, m, K)
    return d.min(-1), d.argmin(-1)


def auc_within(score, bad):
    """P(score_bad > score_good) over within-context pairs (ties 1/2); per-context values (nan if undefined)."""
    out = np.full(score.shape[0], np.nan)
    for i in range(score.shape[0]):
        b, g = score[i][bad[i]], score[i][~bad[i]]
        if len(b) and len(g):
            out[i] = ((b[:, None] > g[None]).mean() + 0.5 * (b[:, None] == g[None]).mean())
    return out


def spearman_within(x, y):
    from numpy import argsort
    out = np.full(x.shape[0], np.nan)
    for i in range(x.shape[0]):
        a, b = x[i], y[i]
        if np.std(a) > 0 and np.std(b) > 0:
            ra, rb = argsort(argsort(a)), argsort(argsort(b))
            out[i] = np.corrcoef(ra, rb)[0, 1]
    return out


BI = np.random.default_rng(7).integers(0, N, (NB, N))
def boot(v):
    v = np.asarray(v, float)
    m = np.nanmean(v)
    reps = np.nanmean(v[BI], 1)
    return dict(est=float(m), ci95=[float(np.nanpercentile(reps, 2.5)), float(np.nanpercentile(reps, 97.5))])


def load_set(edir, tag):
    z = np.load(os.path.join(edir, "cond", f"score_{tag}.npz"))
    return z["sample_ill"].astype(bool)


def analyze(arm, seed, F):
    edir, d3, ck = paths(arm, seed)
    pl = torch.load(os.path.join(edir, "cond", "plans.pt"), weights_only=False)
    V, RC = pl["VALID"].long().numpy(), pl["RECOMB"].long().numpy()
    P = torch.load(os.path.join(edir, "plans_std.pt"), weights_only=False)["S_cov"].long().numpy().reshape(N, K, S)
    O = np.roll(V, -1, 0)
    det = {t: torch.load(os.path.join(edir, "cond", f"{t}.pt"), weights_only=False)["cov_det"].float().numpy() for t in ("VALID", "RECOMB", "OTHER")}
    det["PRIOR"] = torch.load(os.path.join(d3, "fwd2.pt"), weights_only=False)["cov_det"].float().numpy()
    ill = {t: load_set(edir, t) for t in ("VALID", "RECOMB", "OTHER", "PRIOR")}
    cb = torch.load(ck, map_location="cpu", weights_only=False)["post.vq.cb"].float().numpy()
    cat = arm in CAT
    plans = dict(PRIOR=P, VALID=V, RECOMB=RC, OTHER=O)
    r = dict(kind="categorical" if cat else "VQ")
    H, G, E = {}, {}, {}
    for t, X in plans.items():
        if t == "VALID":                                   # leave-one-out: nearest OTHER valid plan of the context
            d = (X[:, :, None, :] != V[:, None, :, :]).mean(-1)
            d[:, np.arange(K), np.arange(K)] = np.inf
            H[t] = d.min(-1)
        else:
            H[t] = ham_min(X, V)[0]
        G[t] = emb_min(X, V, cb, cat) if t != "VALID" else None
        E[t] = traj_err(det[t], F)[0]
    # sanity: a VALID realization is closest to its own future
    _, kk = traj_err(det["VALID"], F)
    r["sanity_valid_realization_nearest_own_future"] = float((kk == np.arange(K)[None]).mean())
    r["rates"] = {t: dict(ill=float(ill[t].mean()), h_mean=float(H[t].mean()), e_median_px=float(np.median(E[t]))) for t in plans}
    # ---------------- Q1
    q1 = {}
    for t in ("PRIOR", "RECOMB"):
        q1[f"{t}_auc_hamming_for_ill"] = boot(auc_within(H[t], ill[t]))
        q1[f"{t}_auc_embed_for_ill"] = boot(auc_within(G[t], ill[t]))
        q1[f"{t}_spearman_hamming_vs_traj_err"] = boot(spearman_within(H[t], E[t]))
        q1[f"{t}_spearman_embed_vs_traj_err"] = boot(spearman_within(G[t], E[t]))
        q1[f"{t}_auc_traj_err_for_ill"] = boot(auc_within(E[t], ill[t]))           # reference: a future-space error
    allH = np.concatenate([H[t] for t in ("PRIOR", "RECOMB", "OTHER")], 1)
    allI = np.concatenate([ill[t] for t in ("PRIOR", "RECOMB", "OTHER")], 1)
    q1["pooled_PRIOR_RECOMB_OTHER_auc_hamming_for_ill"] = boot(auc_within(allH, allI))
    r["Q1"] = q1
    # ---------------- Q2
    q2 = {}
    Fd = pdist_traj(F[:, :, None], F[:, None])                                         # (N, K, K) true-future RMSE
    Pd = (V[:, :, None, :] != V[:, None, :, :]).mean(-1)
    iu = np.triu_indices(K, 1)
    fd, pd = Fd[:, iu[0], iu[1]], Pd[:, iu[0], iu[1]]                                   # (N, 120)
    q2["VALID_pairs_spearman_plan_vs_future_dist"] = boot(spearman_within(fd, pd))
    lo = fd <= np.quantile(fd, 0.1)
    hi = fd >= np.quantile(fd, 0.9)
    q2["VALID_pairs_future_rmse_decile_px"] = [float(np.quantile(fd, 0.1)), float(np.quantile(fd, 0.9))]
    q2["VALID_pairs_plan_hamming_nearest_futures_decile"] = float(pd[lo].mean())
    q2["VALID_pairs_plan_hamming_farthest_futures_decile"] = float(pd[hi].mean())
    for tau in (1.0, 2.0):
        m = fd < tau
        q2[f"VALID_pairs_future_rmse_lt_{tau}px"] = dict(n_pairs=int(m.sum()), plan_hamming_mean=float(pd[m].mean()) if m.any() else None,
                                                       share_ge_half_slots_differ=float((pd[m] >= 0.5).mean()) if m.any() else None)
    # generated lawful samples (PRIOR + VALID + RECOMB) with near-identical trajectories
    X = np.concatenate([P, V, RC], 1); D = np.concatenate([det["PRIOR"], det["VALID"], det["RECOMB"]], 1)
    L = ~np.concatenate([ill["PRIOR"], ill["VALID"], ill["RECOMB"]], 1)
    for tau in (1.0, 2.0):
        hs, n = [], 0
        for i in range(N):
            idx = np.where(L[i])[0]
            if len(idx) < 2:
                continue
            dd = pdist_traj(D[i, idx][:, None], D[i, idx][None])
            ph = (X[i, idx][:, None] != X[i, idx][None]).mean(-1)
            a, b = np.triu_indices(len(idx), 1)
            m = dd[a, b] < tau
            hs.append(ph[a, b][m]); n += int(m.sum())
        hs = np.concatenate(hs) if hs else np.array([])
        q2[f"generated_lawful_pairs_traj_rmse_lt_{tau}px"] = dict(n_pairs=n, plan_hamming_mean=float(hs.mean()) if n else None,
                                                                share_ge_half_slots_differ=float((hs >= 0.5).mean()) if n else None)
    r["Q2"] = q2
    # ---------------- Q3
    q3 = {}
    tau_g = float(np.median(E["VALID"]))
    for t in ("PRIOR", "RECOMB"):
        good = (~ill[t]) & (E[t] <= tau_g)
        bad = ill[t]
        q3[t] = dict(good_share=float(good.mean()),
                     good_share_plan_far_from_every_valid_plan=float((H[t][good] >= 0.5).mean()) if good.any() else None,
                     h_good_mean=float(H[t][good].mean()) if good.any() else None,
                     h_bad_mean=float(H[t][bad].mean()) if bad.any() else None,
                     h_good_minus_bad=boot(np.array([H[t][i][good[i]].mean() - H[t][i][bad[i]].mean() if good[i].any() and bad[i].any() else np.nan for i in range(N)])))
    # matched comparison: the posterior plan of the specific valid future k* that the sample realizes
    for t in ("PRIOR", "RECOMB", "VALID"):
        e, ks = traj_err(det[t], F)
        good = (~ill[t]) & (e <= tau_g)
        if t == "VALID":
            good = good & (ks != np.arange(K)[None])          # realized a DIFFERENT valid future than its own plan's
        hm = (plans[t] != V[np.arange(N)[:, None], ks]).mean(-1)
        q3[f"{t}_matched"] = dict(n=int(good.sum()), share=float(good.mean()),
                                  hamming_to_realized_futures_plan=float(hm[good].mean()) if good.any() else None,
                                  share_ge_half_slots_differ=float((hm[good] >= 0.5).mean()) if good.any() else None)
    q3["tau_good_px_median_VALID_traj_err"] = tau_g
    q3["VALID_leave_one_out_h_mean"] = float(H["VALID"].mean())
    r["Q3"] = q3
    return r


def main():
    t0 = time.time()
    fu = torch.load(os.path.join(R3, "f2", "futures", "futures_codes.pt"), weights_only=False)
    F = fu["pos"].float().numpy()[:, 1:].reshape(N, K, 10, 2, 2)
    out = dict(note="exploratory, post hoc, CPU only, existing outputs; no preregistered rule reads this file",
               arms=ARMS, per_seed={})
    for seed in (40, 41):
        out["per_seed"][f"s{seed}"] = {}
        for arm in ARMS:
            try:
                out["per_seed"][f"s{seed}"][arm] = analyze(arm, seed, F)
                print(arm, seed, "ok", round(time.time() - t0), flush=True)
            except FileNotFoundError as e:
                out["per_seed"][f"s{seed}"][arm] = f"missing: {e}"
                print(arm, seed, "missing", e, flush=True)
    out["sec"] = time.time() - t0
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w", newline="\n"), indent=1)
    print("written", OUT)


if __name__ == "__main__":
    main()
