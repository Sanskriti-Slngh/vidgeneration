"""HRC Phase B analysis (CPU only; PROTOCOL_HRC.md §4, §7). -> results/hrc/hrc_analysis.json (and _mid.json for --mid).

Four verdicts are kept SEPARATE (user requirement 2026-12-30):
  1. representation emergence   T1 (collapse), T3 (z1 carries the plan), T4 (coarse level not nominal; split-half),
                                 bypass, direct vs indirect influence of z1, fix-coarse / resample-fine consistency,
                                 what each level encodes (probes: motion, spatial, identity, uncertainty)
  2. predictability              rates, prior hit / CE, PRIOR vs ORACLE gap, T6 shortcut, T7 sampling vs bound prior
  3. realization quality         T2: ORACLE LEGAL / VREF, posterior gain G
  4. generation superiority      PRIMARY (preregistered, unchanged): HRC PRIOR - G-HIER >= 0.03 with the 95% CI above 0 in
                                 LEGAL and in VREF, at both seeds (matched training DATA: the existing 240k checkpoints).
                                 Reported separately: vs G-FLAT; vs compute-matched baselines when they exist.
A mechanism diagnosis states which of these failed; no verdict implies anything about learned hierarchies or revision in
general. Revision follow-up eligibility (PROTOCOL_HRC.md §8) = emergence passes, independent of superiority.
Exploratory continuation (--prefix HRCv2x; PROTOCOL_HRC.md §11): the same blocks on the continued HRCv2 runs, every
output labelled EXPLORATORY / post-hoc, the original HRCv2 midpoint analysis and its T2 failure embedded unchanged, plus
the four questions A-D (representation, predictability, realization, architecture), learning curves at every preserved
checkpoint, the step-3,750 comparison with the baselines' own step-3,750 checkpoints and the 4 vs 8 realization-pass
diagnostic. Thresholds unchanged (THR).
usage: venv python rncm/hrc/hrc_analyze.py [--mid] [--prefix HRC|HRCv2|HRCv2x]"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

THR = dict(margin=0.03, t1_active_share=0.25, t1_level_kl=2.0, t2_oracle_mid=0.55, t2_oracle_end=0.60, t3_ratio=0.5,
           t4_min_px=1.0, t4_ratio=0.25, t5_dup=0.9, t6_excess=1.0, bypass_tol=0.02, ridge_alpha=1.0)
SS_P4 = None


# ------------------------------------------------------------------------------------------------ displacement measures
def raw_disp(a, b):
    """mean per-tracked-position distance (px) over generated frames (index 1..10) and both digits."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.linalg.norm(a[:, 1:] - b[:, 1:], axis=-1).mean())


def split_half_disp(fa, xa, fb, xb):
    """systematic displacement (px, RMS per tracked position) of condition x vs full f, with realization noise removed:
    the effect under key set a and under key set b are independent given the plan change, so the mean of their dot
    product estimates the squared systematic shift (review item 3 method)."""
    da = np.asarray(xa, float)[:, 1:] - np.asarray(fa, float)[:, 1:]
    db = np.asarray(xb, float)[:, 1:] - np.asarray(fb, float)[:, 1:]
    return float(np.sqrt(max(0.0, (da * db).sum(-1).mean())))


# ------------------------------------------------------------------------------------------------ helpers
def boot(a, b, seed=0):
    import evalmetrics as EM
    return EM.paired_boot(a, b, seed=seed)


def ridge_cv(X, Y, groups, alpha=THR["ridge_alpha"]):
    """dual ridge, 2-fold by context parity; -> held-out predictions (n, k)."""
    X = np.asarray(X, np.float64); Y = np.asarray(Y, np.float64)
    pred = np.zeros_like(Y)
    for f in (0, 1):
        tr, te = (groups % 2) != f, (groups % 2) == f
        mu_x, mu_y = X[tr].mean(0), Y[tr].mean(0)
        Xt, Yt = X[tr] - mu_x, Y[tr] - mu_y
        K = Xt @ Xt.T
        a = np.linalg.solve(K + alpha * np.eye(len(K)), Yt)
        pred[te] = (X[te] - mu_x) @ (Xt.T @ a) + mu_y
    return pred


def r2(Y, P, groups):
    Y = np.asarray(Y, float)
    out = []
    for f in (0, 1):
        te = (groups % 2) == f
        mu = Y[(groups % 2) != f].mean(0)
        out.append(1 - ((Y[te] - P[te]) ** 2).sum() / ((Y[te] - mu) ** 2).sum())
    return float(np.mean(out))


def props(tp):
    """per-video properties from tracked positions (n, 11, 2, 2): mean velocity and final position."""
    tp = np.asarray(tp, float)
    return dict(motion=(tp[:, -1] - tp[:, 0]) / 10, spatial=tp[:, -1])


def property_influence(cd, tp):
    """effect of changing z1 on each property: DIRECT (z1 swapped, z2 held: SWAPZ1 vs FULL), TOTAL (z1 swapped and z2
    regenerated given it: SWAPZ1_REGEN vs REGEN), and the realization-key noise floor (FULL vs FULL_K2); identity as the
    IDN failure rate of each condition; randomized levels (RANDZ1 / RANDZ2 vs FULL) for comparison."""
    P = {k: props(v) for k, v in tp.items()}
    d = lambda a, b, q: float(np.linalg.norm(P[a][q] - P[b][q], axis=-1).mean())
    out = {}
    for q in ("motion", "spatial"):
        out[q] = dict(key_noise=d("FULL", "FULL_K2", q), direct_z1=d("FULL", "SWAPZ1", q), total_z1=d("REGEN", "SWAPZ1_REGEN", q),
                      random_z1=d("FULL", "RANDZ1", q), random_z2=d("FULL", "RANDZ2", q))
        out[q]["indirect_share_of_total"] = (out[q]["total_z1"] - out[q]["direct_z1"]) / max(out[q]["total_z1"], 1e-9)
    out["identity_idn_failure"] = {k: float(np.nanmean(v["idn"])) for k, v in cd.items() if "idn" in v}
    return out


def curve_block(d):
    import glob
    rows = []
    for p in sorted(glob.glob(os.path.join(d, "curve_*_prior_pv.npz"))):
        step = int(os.path.basename(p).split("_")[1])
        pr, orc = load_pv(p), load_pv(p.replace("_prior_", "_oracle_"))
        rows.append(dict(step=step, PRIOR=lev(pr), ORACLE=lev(orc), gap_LEGAL=lev(orc)["LEGAL"] - lev(pr)["LEGAL"],
                         gap_VREF=lev(orc)["VREF"] - lev(pr)["VREF"]))
    return rows


def optimization_block(arm):
    """training curves (log.jsonl): finite losses, loss decrease, the realizer terms, rates and validation trends."""
    p = os.path.join(H.run_dir(arm), "log.jsonl")
    if not os.path.exists(p):
        return None
    tr, va = [], []
    for line in open(p):
        j = json.loads(line)
        (va if "eval" in j else tr).append(j.get("eval", j))
    first, last = tr[:5], tr[-5:]
    m = lambda rows, k: float(np.nanmean([r[k] for r in rows if k in r]))
    out = dict(steps_logged=len(tr), loss_first=m(first, "loss"), loss_last=m(last, "loss"),
               rec_R_first=m(first, "rec_R"), rec_R_last=m(last, "rec_R"), rec_R0_last=m(last, "rec_R0"),
               gnorm_last=m(last, "gnorm"), all_finite=bool(all(np.isfinite(r["loss"]) for r in tr)),
               val=[{k: v[k] for k in ("step", "rec_full", "rec_none", "gain", "kl1_level", "kl2_level", "active1", "active2",
                                        "hit1", "hit2") if k in v} for v in va])
    out["loss_decreased"] = out["loss_last"] < out["loss_first"]
    return out


# ------------------------------------------------------------------------------------------------ blocks
def load_pv(p):
    return dict(np.load(p)) if os.path.exists(p) else None


def lev(pv):
    return dict(LEGAL=float(1 - pv["ill"].mean()), VREF=float(pv["vref"].mean()),
                IDN=float(np.nanmean(pv["idn"])) if "idn" in pv else None, DET_px=float(np.nanmean(pv["det_px"])))


def probes(post, ev):
    """what each level encodes (posterior of the TRUE future, dev2 2,048; F2 valid futures 256 x 16)."""
    q1 = post["q1"].float().numpy().reshape(len(post["q1"]), -1)
    q2 = post["q2"].float().numpy().reshape(len(post["q2"]), -1)
    n = len(q1)
    g = np.arange(n)
    pos = ev.pos[:n].numpy().astype(np.float64)                         # (n, 11, 2, 2) true positions, frame 4 first
    ctx = np.concatenate([np.asarray(ev.state4[:n], np.float64).reshape(n, -1), pos[:, 0].reshape(n, -1)], 1)
    tg = dict(motion=((pos[:, -1] - pos[:, 0]) / 10).reshape(n, -1), spatial=pos[:, -1].reshape(n, -1))
    feats = dict(z1=q1, z2=q2, both=np.concatenate([q1, q2], 1))
    out = {}
    for t, Y in tg.items():
        base = r2(Y, ridge_cv(ctx, Y, g), g)
        out[t] = dict(context_only=base)
        for f, X in feats.items():
            out[t][f] = r2(Y, ridge_cv(X, Y, g), g)
            out[t][f"context+{f}"] = r2(Y, ridge_cv(np.concatenate([ctx, X], 1), Y, g), g)
            out[t][f"gain_over_context_{f}"] = out[t][f"context+{f}"] - base
    lab = ev.labels[:n].numpy()
    Yid = np.concatenate([np.eye(10)[lab[:, 0]], np.eye(10)[lab[:, 1]]], 1)
    out["identity"] = {}
    for f, X in feats.items():
        P = ridge_cv(X, Yid, g)
        out["identity"][f] = float(((P[:, :10].argmax(1) == lab[:, 0]).mean() + (P[:, 10:].argmax(1) == lab[:, 1]).mean()) / 2)
    out["identity"]["chance_majority"] = float(max(np.bincount(lab[:, 0]).max(), np.bincount(lab[:, 1]).max()) / n)
    # uncertainty: within-context deviation of the F2 valid futures from their context mean
    fq1 = post["f_q1"].float().numpy().reshape(len(post["f_q1"]), -1)
    fq2 = post["f_q2"].float().numpy().reshape(len(post["f_q2"]), -1)
    fp = post["f_pos"].numpy().astype(np.float64)
    nf = len(fp); fg = np.arange(nf) // 16
    dev = (fp - fp.reshape(-1, 16, *fp.shape[1:]).mean(1).repeat(16, 0))[:, 1:].reshape(nf, -1)
    out["uncertainty"] = {f: r2(dev, ridge_cv(X, dev, fg), fg) for f, X in
                          dict(z1=fq1, z2=fq2, both=np.concatenate([fq1, fq2], 1)).items()}
    # T5 duplication: z1 argmax predicted from z2
    z1 = post["z1"].numpy()
    Yz = np.concatenate([np.eye(256)[z1[:, k]] for k in range(z1.shape[1])], 1)
    P = ridge_cv(q2, Yz, g).reshape(n, z1.shape[1], 256)
    maj = np.mean([np.bincount(z1[:, k], minlength=256).max() / n for k in range(z1.shape[1])])
    out["t5_z1_from_z2_acc"] = float((P.argmax(-1) == z1).mean()); out["t5_z1_majority"] = float(maj)
    return out


def fixc_block(d):
    fx = load_pv(os.path.join(d, "fixc_det_fixed_pv.npz")); ix = load_pv(os.path.join(d, "fixc_det_indep_pv.npz"))
    if fx is None or ix is None:
        return None
    K = 8
    res = {}
    for nm, pv in (("fixed_z1", fx), ("independent", ix)):
        tp = pv["tracked"].astype(np.float64).reshape(-1, K, 11, 2, 2)
        fin, vel = tp[:, :, -1], (tp[:, :, -1] - tp[:, :, 0]) / 10
        i, j = np.triu_indices(K, 1)
        res[nm] = dict(var_final=float(fin.var(1).sum((-1, -2)).mean()), var_velocity=float(vel.var(1).sum((-1, -2)).mean()),
                       pair_traj_dist=float(np.linalg.norm(tp[:, i, 1:] - tp[:, j, 1:], axis=-1).mean()),
                       LEGAL=float(1 - pv["ill"].mean()), VREF=float(pv["vref"].mean()))
    res["ratio_var_final"] = res["fixed_z1"]["var_final"] / res["independent"]["var_final"]
    res["ratio_var_velocity"] = res["fixed_z1"]["var_velocity"] / res["independent"]["var_velocity"]
    res["ratio_pair_traj_dist"] = res["fixed_z1"]["pair_traj_dist"] / res["independent"]["pair_traj_dist"]
    return res


def ss_shortcut(seed):
    p = os.path.join(H.RNCM, "results", "s3", "ppl4", "p4_analysis.json")
    t = json.load(open(p))["per_seed"][f"s{seed}"]["utilization"]["SS"]["ctxuse"]["table"]
    return t["random_m0"]["ce_correct"] - t["random_m1"]["ce_correct"]


def analyze_seed(seed, ev, mid=False, prefix="HRC", suffix=""):
    """suffix: an intermediate-checkpoint evaluation of the same run (e.g. '_at7059', PROTOCOL_HRC.md §12.5)."""
    import torch
    arm = f"{prefix}_s{seed}{suffix}"
    d = os.path.join(H.RUNS, "eval", arm + ("_mid" if mid else ""))
    out = dict(arm=arm)
    if mid:
        full, nop = load_pv(os.path.join(d, "mid_FULL_pv.npz")), load_pv(os.path.join(d, "mid_NOPLAN_pv.npz"))
        lk = torch.load(os.path.join(d, "lik_mid.pt"), weights_only=False)["summary"]
        t1 = (lk["active1_share"] < THR["t1_active_share"] or lk["active2_share"] < THR["t1_active_share"]
              or lk["kl1_level"] < THR["t1_level_kl"] or lk["kl2_level"] < THR["t1_level_kl"])
        ol = lev(full)["LEGAL"]
        t2 = ol < THR["t2_oracle_mid"] or lk["gain"] <= 0
        return dict(arm=arm, oracle=lev(full), noplan=lev(nop), lik=lk, T1_flag=bool(t1), T2_flag=bool(t2), flagged=bool(t1 or t2))
    lk = torch.load(os.path.join(d, "lik.pt"), weights_only=False)["summary"]
    prior = load_pv(os.path.join(d, "fwd2_pv.npz")); orc = load_pv(os.path.join(d, "oracle_pv.npz"))
    z = np.load(os.path.join(d, "fwd2.npz"))
    # ---------------- 4. superiority (primary)
    sup = dict(levels=dict(HRC_PRIOR=lev(prior), COV_over_ceiling=float(np.nanmean(z["cov_cov"]) / np.nanmean(z["cov_cov_ceiling_ctx"]))))
    comp = {}
    for b in ("GHIER", "GFLAT"):
        bp = load_pv(os.path.join(H.RUNS, "baselines", f"{b}_s{seed}_fwd2_pv.npz"))
        sup["levels"][b] = lev(bp)
        comp[b] = dict(LEGAL=boot(1 - prior["ill"], 1 - bp["ill"]), VREF=boot(prior["vref"], bp["vref"]))
    for b in ("GFLATCM", "GHIERCM"):
        p = os.path.join(H.RUNS, "eval", f"{b}_s{seed}", "fwd2_pv.npz")
        if os.path.exists(p):
            bp = load_pv(p)
            comp[b + "_compute_matched"] = dict(LEGAL=boot(1 - prior["ill"], 1 - bp["ill"]), VREF=boot(prior["vref"], bp["vref"]))
    passes = lambda c: c["est"] >= THR["margin"] and c["ci95"][0] > 0
    sup["diffs"] = comp
    sup["primary_pass_vs_GHIER"] = bool(passes(comp["GHIER"]["LEGAL"]) and passes(comp["GHIER"]["VREF"]))
    sup["same_rule_vs_GFLAT"] = bool(passes(comp["GFLAT"]["LEGAL"]) and passes(comp["GFLAT"]["VREF"]))
    out["superiority"] = sup
    # ---------------- 3. realization
    out["realization"] = dict(ORACLE=lev(orc), gain_nats=lk["gain"], bound_nats=lk["bound"],
                              T2_flag=bool(lev(orc)["LEGAL"] < THR["t2_oracle_end"] or lk["gain"] <= 0))
    lres = torch.load(os.path.join(d, "lik.pt"), weights_only=False)["res"]
    if "rec_shuf_full" in lres:                     # descriptive (v2 approval): true vs shuffled vs no concepts, matched
        out["realization"]["true_shuffled_none"] = dict(                   # randomness; nats per video, paired bootstrap
            both_true_vs_shuffled=boot(lres["rec_shuf_full"], lres["rec_full"]), both_true_vs_none=boot(lres["rec_none"], lres["rec_full"]),
            z1_true_vs_shuffled=boot(lres["rec_z1_shuf"], lres["rec_z1"]), z1_true_vs_none=boot(lres["rec_none"], lres["rec_z1"]),
            z2_true_vs_shuffled=boot(lres["rec_z2_shuf"], lres["rec_z2"]), z2_true_vs_none=boot(lres["rec_none"], lres["rec_z2"]),
            z2_given_z1=boot(lres["rec_z1"], lres["rec_full"]))
    # ---------------- 1. emergence
    cd = {k: load_pv(os.path.join(d, f"cond_{k}_pv.npz")) for k in
          ("FULL", "COARSE", "FINE", "NOPLAN", "RANDZ1", "RANDZ2", "FULL_K2", "RANDZ1_K2", "RANDZ2_K2", "SWAPZ1", "REGEN", "SWAPZ1_REGEN")}
    L = {k: lev(v) for k, v in cd.items()}
    tp = {k: v["tracked"] for k, v in cd.items()}
    t1 = (lk["active1_share"] < THR["t1_active_share"] or lk["active2_share"] < THR["t1_active_share"]
          or lk["kl1_level"] < THR["t1_level_kl"] or lk["kl2_level"] < THR["t1_level_kl"])
    full, coarse, nop = L["FULL"]["LEGAL"], L["COARSE"]["LEGAL"], L["NOPLAN"]["LEGAL"]
    t3_flag = (coarse - nop) < THR["t3_ratio"] * (full - nop)
    D1 = split_half_disp(tp["FULL"], tp["RANDZ1"], tp["FULL_K2"], tp["RANDZ1_K2"])
    D2 = split_half_disp(tp["FULL"], tp["RANDZ2"], tp["FULL_K2"], tp["RANDZ2_K2"])
    t4_flag = D1 < THR["t4_min_px"] or D1 < THR["t4_ratio"] * D2
    cond = torch.load(os.path.join(d, "cond.pt"), weights_only=False)
    post = torch.load(os.path.join(d, "post.pt"), weights_only=False)
    infl = dict(key_noise_px=raw_disp(tp["FULL"], tp["FULL_K2"]),
                direct_z1_swap_px=raw_disp(tp["FULL"], tp["SWAPZ1"]),
                total_z1_swap_with_regen_px=raw_disp(tp["REGEN"], tp["SWAPZ1_REGEN"]),
                z2_regen_code_agreement_under_z1_swap=cond["regen_code_agreement"],
                kl_p_z2_swap_z1_nats_per_slot=float(post["kl_z2_swapz1"].mean()),
                kl_p_z2_given_z1_vs_hidden_nats_per_slot=float(post["kl_z2_vs_hidden_z1"].mean()))
    bypass = dict(FINE_minus_FULL_LEGAL=L["FINE"]["LEGAL"] - full, FINE_minus_FULL_VREF=L["FINE"]["VREF"] - L["FULL"]["VREF"],
                  disp_FINE_vs_FULL_px=raw_disp(tp["FULL"], tp["FINE"]))
    bypass["flag"] = bool(bypass["FINE_minus_FULL_LEGAL"] >= -THR["bypass_tol"] and t4_flag)
    pr = probes(post, ev)
    emer = dict(conditions=L, T1_flag=bool(t1), T1=dict(active1_share=lk["active1_share"], active2_share=lk["active2_share"],
                                                       kl1_level=lk["kl1_level"], kl2_level=lk["kl2_level"]),
                T3_flag=bool(t3_flag), T3=dict(coarse_gain=coarse - nop, full_gain=full - nop),
                T4_flag=bool(t4_flag), T4=dict(D1_px=D1, D2_px=D2, raw_D1_px=raw_disp(tp["FULL"], tp["RANDZ1"]),
                                               raw_D2_px=raw_disp(tp["FULL"], tp["RANDZ2"])),
                bypass=bypass, influence=infl, influence_by_property=property_influence(cd, tp), fix_coarse=fixc_block(d), probes=pr,
                T5_flag_descriptive=bool(pr["t5_z1_from_z2_acc"] > THR["t5_dup"]),
                rate_reduction_z2_by_z1=lk["rate_reduction_z2_by_z1"])
    emer["pass"] = not (emer["T1_flag"] or emer["T3_flag"] or emer["T4_flag"])
    out["emergence"] = emer
    # ---------------- 2. predictability
    sc = torch.load(os.path.join(d, "lik.pt"), weights_only=False)["res"]
    drop = {f"l{lv}": float(np.mean(sc[f"ce_m0_l{lv}"]) - np.mean(sc[f"ce_m1_l{lv}"])) for lv in (1, 2)}
    ss = ss_shortcut(seed)
    out["predictability"] = dict(
        PRIOR_LEGAL=lev(prior)["LEGAL"], ORACLE_LEGAL=lev(orc)["LEGAL"], prior_oracle_gap=lev(orc)["LEGAL"] - lev(prior)["LEGAL"],
        rates_nats=dict(kl1=lk["kl1_level"], kl2=lk["kl2_level"]), hit=dict(z1=lk["hit1"], z2=lk["hit2"]),
        T7=dict(ce_fac1=lk["ce_fac1"], ce_mask1=lk["ce_mask1"], ce_fac2=lk["ce_fac2"], ce_mask2=lk["ce_mask2"]),
        T6=dict(ce_drop_m0_m1=drop, SS_reference=ss, flag=bool(max(drop.values()) > ss + THR["t6_excess"])))
    out["predictability"]["curve"] = curve_block(d)
    out["optimization"] = optimization_block(f"{prefix}_s{seed}")
    # ---------------- mechanism diagnosis (categories: optimization, posterior collapse, predictability, conceptual
    # organization, realization)
    diag = []
    opt = out["optimization"]
    if opt is not None and (not opt["all_finite"] or not opt["loss_decreased"]):
        diag.append("optimization (non-finite or non-decreasing training loss)")
    if emer["T1_flag"]:
        diag.append("posterior collapse (T1)")
    if out["realization"]["T2_flag"]:
        diag.append("realization: concepts not informative enough, or the realizer does not use them (T2)")
    if not out["realization"]["T2_flag"] and not sup["primary_pass_vs_GHIER"] and out["predictability"]["prior_oracle_gap"] > THR["margin"]:
        diag.append("predictability: posterior plans realize well, sampled plans do not (prior bottleneck)")
    if emer["T3_flag"] or emer["T4_flag"]:
        diag.append("conceptual organization: no emergent non-nominal coarse level (T3/T4)" + (" with fine-level bypass" if bypass["flag"] else ""))
    if out["predictability"]["T6"]["flag"]:
        diag.append("predictability: within-level shortcut returned (T6)")
    out["diagnosis"] = diag or ["no mechanism failure flagged"]
    out["revision_followup_eligible"] = bool(emer["pass"])
    if H.continuation_of(arm) is not None:
        out["exploratory"] = continuation_blocks(arm, seed, d, ev, out, cd, prior, orc, lres)
    return out


# ------------------------------------------------------------------------------------------------ continuation (§11)
def ci_pos(b):
    return bool(b["ci95"][0] > 0)


def lev_full(pv, npz=None, pre="val_"):
    """lev() plus identity failure from the eval3-compatible npz when the per-video file has no IDN."""
    r = lev(pv)
    if r["IDN"] is None and npz is not None and f"{pre}idn" in npz:
        r["IDN"] = float(np.nanmean(npz[f"{pre}idn"]))
    return r


def val_rows(arm):
    """validation rows of the training log (every 500 steps and the extra steps)."""
    p = os.path.join(H.run_dir(arm), "log.jsonl")
    rows = {}
    for line in open(p):
        j = json.loads(line)
        if "eval" in j:
            e = j["eval"]
            rows[e["step"]] = {k: e.get(k) for k in ("gain", "gain1", "gain2", "gain2_given_1", "gain_shuf", "gain1_shuf", "gain2_shuf",
                                                     "kl1_level", "kl2_level", "active1", "active2", "active1_share", "active2_share",
                                                     "hit1", "hit2", "Hq1", "Hq2", "distinct_z1_codes", "distinct_z2_codes")}
    return rows


def curve2_block(arm, d):
    """learning curves at every preserved checkpoint: LEGAL / VREF / position error (DET_px) / identity failure (IDN)
    with posterior (ORACLE), independently predicted (PRIOR) and no concepts (NOPLAN) on contexts 0..255; COV / ceiling
    of 64 x 16 PRIOR draws; the training-validation representation measures (256 dev2 contexts) at the same steps."""
    import glob
    vr = val_rows(arm)
    rows = []
    for p in sorted(glob.glob(os.path.join(d, "curve2_*_prior_pv.npz"))):
        step = int(os.path.basename(p).split("_")[1])
        r = dict(step=step)
        for k in ("prior", "oracle", "noplan"):
            pv = load_pv(os.path.join(d, f"curve2_{step:05d}_{k}_pv.npz"))
            if pv is not None:
                r[k.upper() if k != "noplan" else "NOPLAN"] = lev(pv)
        cv = load_pv(os.path.join(d, f"curve2_{step:05d}_cov.npz"))
        if cv is not None:
            r["PRIOR_COV_over_ceiling"] = float(np.nanmean(cv["cov"]) / np.nanmean(cv["cov_ceiling_ctx"]))
            r["PRIOR_COV"] = float(np.nanmean(cv["cov"]))
        r["representation"] = vr.get(step)
        rows.append(r)
    return rows


def passes_block(d, prior, orc):
    """DIAGNOSTIC: 8 vs 4 realization passes, concept draws held fixed (paired over the same 2,048 contexts)."""
    p8, o8 = load_pv(os.path.join(d, "passes8_prior8_pv.npz")), load_pv(os.path.join(d, "passes8_oracle8_pv.npz"))
    if p8 is None or o8 is None:
        return None
    return dict(label="DIAGNOSTIC: 8 vs 4 video-realization passes, concept draw fixed; NOT a compute-matched comparison "
                      "(8 realization passes = 12 generator passes per sample vs G-FLAT's 8)",
                PRIOR4=lev(prior), PRIOR8=lev(p8), ORACLE4=lev(orc), ORACLE8=lev(o8),
                PRIOR8_minus_PRIOR4=dict(LEGAL=boot(1 - p8["ill"], 1 - prior["ill"]), VREF=boot(p8["vref"], prior["vref"])),
                ORACLE8_minus_ORACLE4=dict(LEGAL=boot(1 - o8["ill"], 1 - orc["ill"]), VREF=boot(o8["vref"], orc["vref"])))


def at3750_block(seed):
    """HRC at step 3,750 (PRIOR = fwd2 protocol, ORACLE) vs G-FLAT / G-HIER at their own step-3,750 checkpoints, same
    contexts, keys and sample counts; and the final-checkpoint levels for reference."""
    E = os.path.join(H.RUNS, "eval")
    hp = load_pv(os.path.join(E, f"HRCv2x_s{seed}_at3750", "fwd2_pv.npz"))
    ho = load_pv(os.path.join(E, f"HRCv2x_s{seed}_at3750", "oracle_pv.npz"))
    out = dict(levels={}, diffs={})
    if hp is not None:
        hz = dict(np.load(os.path.join(E, f"HRCv2x_s{seed}_at3750", "fwd2.npz")))
        out["levels"]["HRC_PRIOR_3750"] = lev_full(hp, hz)
        out["levels"]["HRC_PRIOR_3750"]["COV_over_ceiling"] = float(np.nanmean(hz["cov_cov"]) / np.nanmean(hz["cov_cov_ceiling_ctx"]))
    if ho is not None:
        out["levels"]["HRC_ORACLE_3750"] = lev(ho)
    for b in ("GFLAT", "GHIER"):
        bp = load_pv(os.path.join(E, f"{b}_s{seed}_at3750", "fwd2_pv.npz"))
        if bp is None:
            continue
        bz = dict(np.load(os.path.join(E, f"{b}_s{seed}_at3750", "fwd2.npz")))
        out["levels"][f"{b}_3750"] = lev_full(bp, bz)
        out["levels"][f"{b}_3750"]["COV_over_ceiling"] = float(np.nanmean(bz["cov_cov"]) / np.nanmean(bz["cov_cov_ceiling_ctx"]))
        fin = load_pv(os.path.join(H.RUNS, "baselines", f"{b}_s{seed}_fwd2_pv.npz"))
        out["levels"][f"{b}_final"] = lev(fin)
        if hp is not None:
            out["diffs"][f"HRC_PRIOR_3750_minus_{b}_3750"] = dict(LEGAL=boot(1 - hp["ill"], 1 - bp["ill"]), VREF=boot(hp["vref"], bp["vref"]))
        if ho is not None:
            out["diffs"][f"HRC_ORACLE_3750_minus_{b}_3750"] = dict(LEGAL=boot(1 - ho["ill"], 1 - bp["ill"]), VREF=boot(ho["vref"], bp["vref"]))
    out["note"] = ("the preregistered T2 midpoint threshold (ORACLE LEGAL 0.55) is compared here, descriptively only, with what "
                   "the baselines reach at the same step; the threshold and the T2 failure are unchanged")
    return out


def continuation_blocks(arm, seed, d, ev, out, cd, prior, orc, lres):
    """questions A-D (user amendment 2026-12-30), each answered separately with its evidence."""
    n = len(cd["FULL"]["ill"])                                        # cond contexts 0..511
    P = {k: v[:n] for k, v in prior.items() if hasattr(v, "__len__") and len(v) == len(prior["ill"])}
    tsn = out["realization"].get("true_shuffled_none", {})
    emer, pred, real, sup = out["emergence"], out["predictability"], out["realization"], out["superiority"]
    L = emer["conditions"]
    # A. representation
    useful1 = bool(tsn and ci_pos(tsn["z1_true_vs_none"]) and ci_pos(tsn["z1_true_vs_shuffled"]))
    useful2 = bool(tsn and ci_pos(tsn["z2_true_vs_none"]) and ci_pos(tsn["z2_true_vs_shuffled"]))
    adds = bool(tsn and ci_pos(tsn["z2_given_z1"]))
    distinct = bool(not emer["T3_flag"] and not emer["T4_flag"] and not emer["T5_flag_descriptive"] and not emer["bypass"]["flag"])
    A = dict(question="Did the model discover two genuinely useful and distinct concept levels?",
             answer_yes=bool(not emer["T1_flag"] and useful1 and useful2 and adds and distinct),
             useful_z1_alone=useful1, useful_z2_alone=useful2, z2_adds_beyond_z1=adds,
             distinct_levels=distinct, preregistered_emergence_pass=bool(emer["pass"]),
             flags=dict(T1=emer["T1_flag"], T3=emer["T3_flag"], T4=emer["T4_flag"], T5_descriptive=emer["T5_flag_descriptive"],
                        bypass=emer["bypass"]["flag"]),
             evidence=dict(true_shuffled_none=tsn, T3=emer["T3"], T4=emer["T4"], probes=emer["probes"], fix_coarse=emer["fix_coarse"],
                           influence=emer["influence"]))
    # B. predictability: independently predicted concepts vs none (contexts 0..511, same realization keys R_VAL)
    nop = cd["NOPLAN"]
    B = dict(question="Can the prior independently generate useful concepts from the observed context?",
             PRIOR_minus_NOPLAN=dict(LEGAL=boot(1 - P["ill"], 1 - nop["ill"]), VREF=boot(P["vref"], nop["vref"]), n=n),
             ORACLE_minus_PRIOR=dict(LEGAL=boot(1 - orc["ill"], 1 - prior["ill"]), VREF=boot(orc["vref"], prior["vref"])),
             PRIOR=lev(prior), ORACLE=lev(orc), hit=pred["hit"], T6=pred["T6"], T7=pred["T7"])
    B["answer_yes"] = bool(ci_pos(B["PRIOR_minus_NOPLAN"]["LEGAL"]) or ci_pos(B["PRIOR_minus_NOPLAN"]["VREF"]))
    B["share_of_oracle_benefit_LEGAL"] = float((B["PRIOR_minus_NOPLAN"]["LEGAL"]["est"]) /
                                               max(1e-9, L["FULL"]["LEGAL"] - L["NOPLAN"]["LEGAL"]))
    # C. realization
    full = cd["FULL"]
    C_ = dict(question="Can the generator translate informative concepts into physically valid videos?",
              ORACLE=lev(orc), NOPLAN_0_511=L["NOPLAN"], FULL_0_511=L["FULL"],
              ORACLE_minus_NOPLAN=dict(LEGAL=boot(1 - full["ill"], 1 - nop["ill"]), VREF=boot(full["vref"], nop["vref"]), n=n),
              T2_end_flag=real["T2_flag"], T2_end_threshold=THR["t2_oracle_end"], gain_nats=real["gain_nats"],
              passes_diagnostic=passes_block(d, prior, orc),
              caveat=("HRC trains its realizer with no concepts on only the R0 share of rows (0.05, weight 0.10) and generates video in 4 "
                      "passes (G-FLAT: 8); poor no-concept HRC performance is therefore NOT evidence of a realization failure"))
    C_["concepts_help_realization"] = bool(ci_pos(C_["ORACLE_minus_NOPLAN"]["LEGAL"]))
    C_["answer_yes_T2_end"] = bool(not real["T2_flag"])
    # D. architecture
    D = dict(question="Does ordinary HRC generation outperform G-FLAT and G-HIER under matched inference compute?",
             answer_yes_vs_GHIER_primary=sup["primary_pass_vs_GHIER"], answer_yes_vs_GFLAT=sup["same_rule_vs_GFLAT"],
             levels=sup["levels"], diffs=sup["diffs"],
             compute=dict(passes_per_sample=dict(HRC=8, GFLAT=8, GHIER=8), inference_GFLOPs_per_sample=dict(HRC=147.8, GFLAT=141.4),
                          note="matched in generator passes (8 each); HRC uses 4.5% more FLOPs per sample (684 vs 660 tokens)"),
             compute_matched_training_controls="not trained (approval required): G-FLAT with HRC's ARDM objective and masking; "
                                               "G-FLAT / G-HIER for 7,924 steps (training-FLOP match)")
    return dict(label=H.continuation_of(arm)["label"], A_representation=A, B_predictability=B, C_realization=C_,
                D_architecture=D, curves=curve2_block(arm, d), at_step_3750=at3750_block(seed))


def analysis_name(prefix, mid):
    """results file: hrc_analysis[_mid].json for HRC (v1), hrc_analysis_<prefix>[_mid].json otherwise."""
    return "hrc_analysis" + ("" if prefix == "HRC" else f"_{prefix}") + ("_mid" if mid else "") + ".json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mid", action="store_true")
    ap.add_argument("--seeds", default="40,41")
    ap.add_argument("--prefix", default="HRC", help="arm prefix: HRC (recipe v1) or HRCv2 (approved corrected rerun)")
    a = ap.parse_args()
    global H
    import hrc_common as H
    import torch
    ev = H.C.dev2()
    seeds = [int(s) for s in a.seeds.split(",")]
    mp = os.path.join(H.RES, analysis_name(a.prefix, True))
    cont = H.CONTINUATIONS.get(a.prefix)
    if cont is not None:
        if a.mid:
            raise SystemExit("an exploratory continuation has no midpoint analysis of its own (the original one stands)")
        H.require_continuation_approval(f"{a.prefix}_s{seeds[0]}")
        omp = os.path.join(H.RES, analysis_name(cont["run_prefix"], True))
        res = dict(EXPLORATORY=True, label=cont["label"], protocol=cont["protocol"], thresholds=THR, prefix=a.prefix,
                   original_preregistered_midpoint=dict(file=os.path.basename(omp), analysis=json.load(open(omp))),
                   per_seed={f"s{s}": analyze_seed(s, ev, False, a.prefix) for s in seeds})
        ps = res["per_seed"]
        al = lambda f: all(f(v) for v in ps.values())
        res["answers_exploratory"] = dict(
            A_representation_two_useful_distinct_levels=al(lambda v: v["exploratory"]["A_representation"]["answer_yes"]),
            B_prior_concepts_useful_vs_none=al(lambda v: v["exploratory"]["B_predictability"]["answer_yes"]),
            C_concepts_help_realization=al(lambda v: v["exploratory"]["C_realization"]["concepts_help_realization"]),
            C_T2_end_ok=al(lambda v: v["exploratory"]["C_realization"]["answer_yes_T2_end"]),
            D_superiority_vs_GHIER_primary_rule=al(lambda v: v["superiority"]["primary_pass_vs_GHIER"]),
            D_superiority_vs_GFLAT_same_rule=al(lambda v: v["superiority"]["same_rule_vs_GFLAT"]),
            preregistered_status="HRCv2 stopped by the preregistered midpoint rule (T2, both seeds); these answers are post hoc")
        json.dump(res, open(os.path.join(H.RES, analysis_name(a.prefix, False)), "w"), indent=1, default=float)
        print(json.dumps(res["answers_exploratory"], indent=1))
        assert not torch.cuda.is_initialized()
        return
    if not a.mid and os.path.exists(mp) and json.load(open(mp)).get("midpoint_stop"):
        res = dict(thresholds=THR, prefix=a.prefix, midpoint_analysis=json.load(open(mp)),
                   verdicts=dict(stopped_by_midpoint_rule=True, note="T1 or T2 flagged at both seeds at the midpoint; "
                                 "no final evaluation (PROTOCOL_HRC.md §4). See the midpoint analysis and results/hrc/diag."))
        json.dump(res, open(os.path.join(H.RES, analysis_name(a.prefix, False)), "w"), indent=1, default=float)
        print(json.dumps(res["verdicts"], indent=1))
        return
    res = dict(thresholds=THR, prefix=a.prefix, per_seed={f"s{s}": analyze_seed(s, ev, a.mid, a.prefix) for s in seeds})
    ps = res["per_seed"]
    if a.mid:
        res["midpoint_stop"] = all(v["flagged"] for v in ps.values())
    else:
        res["verdicts"] = dict(
            generation_superiority_GO=all(v["superiority"]["primary_pass_vs_GHIER"] for v in ps.values()),
            representation_emergence=all(v["emergence"]["pass"] for v in ps.values()),
            realization_T2_ok=all(not v["realization"]["T2_flag"] for v in ps.values()),
            split_seeds=len({v["superiority"]["primary_pass_vs_GHIER"] for v in ps.values()}) > 1,
            revision_followup_eligible=all(v["revision_followup_eligible"] for v in ps.values()))
    json.dump(res, open(os.path.join(H.RES, analysis_name(a.prefix, a.mid)), "w"), indent=1, default=float)
    print(json.dumps(res.get("verdicts", res.get("midpoint_stop")), indent=1))
    assert not torch.cuda.is_initialized()


if __name__ == "__main__":
    main()
