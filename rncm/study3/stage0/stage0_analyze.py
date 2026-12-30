"""Stage 0 CPU analysis (PROTOCOL_STAGE0.md §3, §4, §6). CPU only: the GPU stays visible but is never initialized
(asserted); CUDA_VISIBLE_DEVICES=-1 is not set (this torch build crashes with it; REPORT_CGCDIAG.md §3.1).
Reads runs/s3/stage0/GFLAT_s{40,41}[_profile]/, writes results/s3/stage0/stage0_analysis[_profile].json.
usage: python stage0_analyze.py [--profile]
"""
import os, sys, json, argparse, ctypes
THREADS = int(os.environ.get("RNCM_STAGE0_THREADS", "4"))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = str(THREADS)
try:
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)   # own process only
except Exception:
    pass
HERE = os.path.dirname(os.path.abspath(__file__))
S3 = os.path.dirname(HERE)
sys.path.insert(0, S3)
import s3common as C  # noqa: E402   (no ledger is written by this script)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import evalmetrics as EM  # noqa: E402
torch.set_num_threads(THREADS)
M = EM.M
RES = os.path.join(C.RES3, "stage0")
RUNS = os.path.join(C.RUNS3, "stage0")
NB, TOL = 10_000, EM.TOL_ILL
ARMS = ("BASE", "BoN2", "BoN3", "BoN4", "REVG1", "REVG2", "REVR1", "REVR2")


def per_video(det, ev, cidx, chunk=64):
    """det (n, k, 10, 2, 2) raw detections of contexts cidx (n,) -> worst, ill, vref (n, k)."""
    n, k = det.shape[:2]
    W, I, V = np.zeros((n, k)), np.zeros((n, k), bool), np.zeros((n, k))
    for a in range(0, n, chunk):
        ii = np.arange(a, min(n, a + chunk)); ci = np.asarray(cidx)[ii]; m = len(ii)
        raw = EM.with_frame4(torch.as_tensor(det[ii]).float(), ev, ci)
        graphs = [ev.graphs[i] for i in ci]
        gk = [g for g in graphs for _ in range(k)]
        start = ev.pos[ci, 0][:, None].expand(-1, k, -1, -1).reshape(-1, 2, 2)
        tp = M.track_legal(raw.reshape(m * k, 11, 2, 2), start, gk).view(m, k, 11, 2, 2).numpy().astype(np.float64)
        ill, worst = M.illegal_videos(raw.numpy(), graphs, TOL, unordered=True, w=2)
        refs = ev.refs[ci].numpy().astype(np.float64)
        dist = np.sqrt(((tp[:, :, None] - refs[:, None]) ** 2).sum(-1).mean((-1, -2)))
        W[ii], I[ii], V[ii] = worst, np.asarray(ill, bool), dist.min(2)
    return W, I, V


def auc_weighted(score, label, groups, n_boot=NB, seed=0, batch=500):
    """AUROC (P(score_pos > score_neg), ties 1/2) and a percentile CI from resampling groups (contexts)."""
    score, label, groups = np.asarray(score, float), np.asarray(label, bool), np.asarray(groups)
    o = np.argsort(score, kind="mergesort"); s, y, g = score[o], label[o], groups[o]
    ug, gi = np.unique(g, return_inverse=True)
    newv = np.r_[True, s[1:] != s[:-1]]; tie_id = np.cumsum(newv) - 1

    def auc(w):                                              # w (R, n) weights per pair
        wp, wn = w * y, w * ~y
        cn = np.cumsum(wn, 1) - wn                           # negatives strictly before (by position)
        # ties: negatives in the same tie group count 1/2; compute per tie group totals
        T = tie_id.max() + 1
        tot_n = np.zeros((w.shape[0], T)); np.add.at(tot_n.T, tie_id, wn.T)
        first = np.r_[0, np.flatnonzero(newv[1:]) + 1]
        before_group = (np.cumsum(wn, 1) - wn)[:, first]     # negatives before each tie group
        below = before_group[:, tie_id] + 0.5 * tot_n[:, tie_id]
        num = (wp * below).sum(1); den = wp.sum(1) * wn.sum(1)
        return num / np.maximum(den, 1e-12)
    est = float(auc(np.ones((1, len(s))))[0])
    rng = np.random.default_rng(seed)
    bs = []
    for a in range(0, n_boot, batch):
        R = min(batch, n_boot - a)
        cnt = np.zeros((R, len(ug)))
        draw = rng.integers(0, len(ug), (R, len(ug)))
        for r in range(R):
            cnt[r] = np.bincount(draw[r], minlength=len(ug))
        bs.append(auc(cnt[:, gi]))
    bs = np.concatenate(bs)
    return dict(est=est, ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n=int(len(s)),
                n_pos=int(y.sum()), n_groups=int(len(ug)))


def rank(a):
    a = np.asarray(a, float); o = np.argsort(a, kind="mergesort"); sa = a[o]
    nv = np.r_[True, sa[1:] != sa[:-1]]; grp = np.cumsum(nv) - 1; b = np.flatnonzero(np.r_[nv, True])
    r = np.empty(len(a)); r[o] = ((b[:-1] + b[1:] - 1) / 2.0)[grp]
    return r


def spear(x, y):
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def part_T(d, ev):
    s, sctx = d["s"], d["sample_ctx"]                         # (n, 20), (n,)
    di, dc, sub = d["det_int"], d["det_ctrl"], d["sub"].astype(bool)   # (n, 20, K, 10, 2, 2), (n, K, ...), (n, 20)
    n, K = dc.shape[:2]
    Wi, Ii, Vi = per_video(di.reshape(n, 20 * K, 10, 2, 2), ev, sctx)
    Wc, Ic, Vc = per_video(dc, ev, sctx)
    Wi, Vi, Ii = Wi.reshape(n, 20, K), Vi.reshape(n, 20, K), Ii.reshape(n, 20, K)
    dW = (Wi - Wc[:, None]).mean(-1); dV = (Vi - Vc[:, None]).mean(-1)          # (n, 20)
    dL = ((~Ii).astype(float) - (~Ic).astype(float)[:, None]).mean(-1)          # change in legal share
    hL, hV = dW < -1.0, dV < -1.0
    ctx_pair = np.broadcast_to(sctx[:, None], s.shape)
    out = dict(n_samples=int(n), keys=int(K), share_positions_substituted=float(sub.mean()),
               base_rate_harmful_L=float(hL[sub].mean()), base_rate_harmful_V=float(hV[sub].mean()),
               base_rate_harmful_both=float((hL & hV)[sub].mean()), base_rate_helpful_L=float((dW > 1.0)[sub].mean()),
               base_rate_helpful_V=float((dV > 1.0)[sub].mean()),
               mean_dworst=float(dW[sub].mean()), mean_dvref=float(dV[sub].mean()), mean_dlegal_share=float(dL[sub].mean()),
               control_legal=float((~Ic).mean()), control_vref=float((Vc <= TOL).mean()))
    for half, keep in (("heldout_odd", (sctx % 2 == 1)), ("replication_even", (sctx % 2 == 0)), ("all", np.ones(n, bool))):
        m = sub & keep[:, None]
        out[half] = dict(
            auroc_L=auc_weighted(-s[m], hL[m], ctx_pair[m]), auroc_V=auc_weighted(-s[m], hV[m], ctx_pair[m]),
            spearman_negs_vs_neg_dworst=spear(-s[m], -dW[m]), spearman_negs_vs_neg_dvref=spear(-s[m], -dV[m]))
    # by group: G0 (positions 0..3) vs G1 (4..19)
    for gname, sl in (("G0", slice(0, 4)), ("G1", slice(4, 20))):
        m = np.zeros_like(sub); m[:, sl] = True; m &= sub
        out[f"by_group_{gname}"] = dict(n=int(m.sum()), harmful_L=float(hL[m].mean()), harmful_V=float(hV[m].mean()),
                                        auroc_L=auc_weighted(-s[m], hL[m], ctx_pair[m], n_boot=2000)["est"],
                                        auroc_V=auc_weighted(-s[m], hV[m], ctx_pair[m], n_boot=2000)["est"])
    arrays = dict(dW=dW, dV=dV, dL=dL, sub=sub)
    return out, arrays


def part_R(d, fr0, ev, meta):
    det, S, nr = d["det"], d["S"], len(d["ctx"])               # det (8, nr, 4, 10, 2, 2)
    cidx = np.arange(nr)
    per = {}
    for a, arm in enumerate(ARMS):
        W, I, V = per_video(det[a], ev, cidx)
        sc = {}
        for i in range(0, nr, 128):
            idx = np.arange(i, min(nr, i + 128))
            q = EM.score(torch.as_tensor(det[a][idx]).float(), ev, idx, frames=torch.as_tensor(fr0[a][idx]).float() / 255, cov=True)
            for k_, v in q.items():
                sc.setdefault(k_, []).append(v)
        sc = {k_: np.concatenate(v) for k_, v in sc.items()}
        per[arm] = dict(legal=(~I).mean(1), vref=(V <= TOL).mean(1), worst=W.mean(1), vref_px=V.mean(1),
                        cov=sc["cov"], cov_ceiling_ctx=sc["cov_ceiling_ctx"], prec_free=sc["prec"], idn=sc["idn"], det_px=sc["det_px"])
    levels = {arm: dict(LEGAL=float(per[arm]["legal"].mean()), VREF=float(per[arm]["vref"].mean()),
                        PREC_free_ctx=float(np.nanmean(per[arm]["prec_free"])),
                        COV_over_ceiling=float(np.nanmean(per[arm]["cov"]) / np.nanmean(per[arm]["cov_ceiling_ctx"])),
                        IDN_failure=float(np.nanmean(per[arm]["idn"])), DET_px=float(np.nanmean(per[arm]["det_px"])),
                        worst_px=float(per[arm]["worst"].mean())) for arm in ARMS}
    pairs = [("REVG1", "BoN2"), ("REVG1", "REVR1"), ("REVR1", "BoN2"), ("REVG2", "BoN3"), ("REVG2", "REVR2"),
             ("REVR2", "BoN3"), ("REVG1", "BASE"), ("BoN2", "BASE"), ("REVG2", "BASE"), ("BoN3", "BASE"), ("BoN4", "BASE"),
             ("REVG2", "BoN4"), ("REVG1", "BoN3")]
    diffs = {}
    for x, y in pairs:
        diffs[f"{x}-{y}"] = dict(
            LEGAL=EM.paired_boot(per[x]["legal"], per[y]["legal"]), VREF=EM.paired_boot(per[x]["vref"], per[y]["vref"]),
            COV_over_ceiling=EM.paired_boot(per[x]["cov"], per[y]["cov"], ratio_den=per[x]["cov_ceiling_ctx"]),
            IDN_failure=EM.paired_boot(per[x]["idn"], per[y]["idn"]))
    acc = dict(REVG_sweep1=float(d["acc_g"][:, 0].mean()), REVG_sweep2=float(d["acc_g"][:, 1].mean()),
               REVR_sweep1=float(d["acc_r"][:, 0].mean()), REVR_sweep2=float(d["acc_r"][:, 1].mean()))
    # sample-level AUROC of the coarse PLL S (base sample) for its own LEGAL / VREF
    S0 = S[:, :, 0]
    Wb, Ib, Vb = per_video(det[0], ev, cidx)
    grp = np.broadcast_to(cidx[:, None], S0.shape)
    samp = dict(auroc_S_legal=auc_weighted(S0.ravel(), (~Ib).ravel(), grp.ravel(), n_boot=2000),
                auroc_S_vref=auc_weighted(S0.ravel(), (Vb <= TOL).ravel(), grp.ravel(), n_boot=2000))
    # compute accounting
    pr = meta["per_row_ms"]
    t_cand = pr["sample"] + pr["score"]
    t_sweep = pr["resample"] + pr["refit"] + pr["score"]
    lat = dict(BASE=pr["sample"], BoN2=2 * t_cand, BoN3=3 * t_cand, BoN4=4 * t_cand, REVG1=t_cand + t_sweep,
               REVG2=t_cand + 2 * t_sweep, REVR1=t_cand + t_sweep, REVR2=t_cand + 2 * t_sweep)
    P = meta["passes"]
    compute = {arm: dict(passes=P[arm], gflops=P[arm] * meta["flops_per_pass"] / 1e9, latency_ms_per_sample=lat[arm]) for arm in ARMS}
    compute["decode_detect_ms_per_sample (all arms, excluded)"] = pr["decode_detect"]
    matched = {}
    for rev, bon in (("REVG1", "BoN2"), ("REVR1", "BoN2"), ("REVG2", "BoN3"), ("REVR2", "BoN3")):
        ok = all(compute[bon][m] >= compute[rev][m] for m in ("passes", "gflops", "latency_ms_per_sample"))
        matched[f"{rev}_vs_{bon}"] = dict(bon_ge_rev_on_all_three=bool(ok))
    return dict(n_ctx=int(nr), levels=levels, diffs=diffs, acceptance=acc, sample_level=samp, compute=compute,
                matching=matched)


def decide(seeds):
    """protocol §6, per seed and combined."""
    per = {}
    for sd, r in seeds.items():
        T, Rr = r["partT"]["heldout_odd"], r["partR"]["diffs"]
        a = T["auroc_L"]["est"] >= 0.70 and T["auroc_V"]["est"] >= 0.70
        pas = lambda dd: dd["est"] >= 0.03 and dd["ci95"][0] > 0
        b = pas(Rr["REVG1-BoN2"]["LEGAL"]) and pas(Rr["REVG1-BoN2"]["VREF"])
        ctrl = pas(Rr["REVG1-REVR1"]["LEGAL"]) and pas(Rr["REVG1-REVR1"]["VREF"])
        lat_ok = r["partR"]["matching"]["REVG1_vs_BoN2"]["bon_ge_rev_on_all_three"]
        per[sd] = dict(a_detection=bool(a), b_revision_vs_bon=bool(b), control_guided_vs_random=bool(ctrl), compute_matched=bool(lat_ok))
    A = all(v["a_detection"] for v in per.values()); Bb = all(v["b_revision_vs_bon"] for v in per.values())
    Ct = all(v["control_guided_vs_random"] for v in per.values())
    if not A:
        label = "NO-GO for revision"
    elif A and Bb and Ct:
        label = "GO"
    elif A and Bb and not Ct:
        label = "PARTIAL-SAMPLING"
    else:
        label = "PARTIAL"
    return dict(per_seed=per, outcome=label,
                scope="a failure is evidence against training-free self-consistency revision on G-FLAT, not against learned hierarchical revision in general (protocol §6)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()
    ev = C.dev2()
    seeds = {}
    for seed in (40, 41):
        tag = f"GFLAT_s{seed}" + ("_profile" if a.profile else "")
        dd = os.path.join(RUNS, tag)
        meta = json.load(open(os.path.join(dd, "meta.json")))
        T, Tarr = part_T(np.load(os.path.join(dd, "partT.npz")), ev)
        np.savez_compressed(os.path.join(dd, "partT_effects.npz"), **Tarr)
        Rr = part_R(np.load(os.path.join(dd, "partR.npz")), np.load(os.path.join(dd, "partR_frames0.npy"), mmap_mode="r"), ev, meta)
        seeds[seed] = dict(partT=T, partR=Rr, meta=dict(nt=meta["nt"], nr=meta["nr"], kt=meta["kt"], gpu_sec=meta["gpu_sec_total"],
                                                         flops_per_pass=meta["flops_per_pass"], per_row_ms=meta["per_row_ms"]))
        print(seed, "done", flush=True)
    assert not torch.cuda.is_initialized(), "analysis must not use the GPU"
    out = dict(protocol="study3/stage0/PROTOCOL_STAGE0.md", profile=a.profile, seeds=seeds, decision=decide(seeds))
    name = "stage0_analysis_profile.json" if a.profile else "stage0_analysis.json"
    json.dump(out, open(os.path.join(RES, name), "w"), indent=1)
    print(json.dumps(out["decision"], indent=1))


if __name__ == "__main__":
    main()
