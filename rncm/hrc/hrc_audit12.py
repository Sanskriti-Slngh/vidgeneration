"""Post-hoc audit of the §12 results (user review of commit 5769a9f, 2026-12-31). EXPLORATORY; CPU only; reads saved
evaluation files (and, when present, hrc_audit_lik.py's runs/hrc/audit12/<arm>_lik.npz). It does NOT modify
results/hrc/exp12_analysis.json or any preregistered verdict; everything here is reported alongside them
(PROTOCOL_HRC.md §12.11).

Sections
  spearman    Part 1.1: average-rank Spearman (ties handled) for Q2 / Q3, same bootstrap / permutation draws as the
              original, side by side with the original argsort(argsort) values and the tie counts.
  schedule    Part 1.3: the §12.7 A schedule-effect numbers, restated with each CI's relation to 0.
  vocabulary  Part 1.4: T1 at s40 and the shrinking code vocabulary (diag trajectory, lik per-slot statistics, free
              bits, tuple counts, slot ablation, level-1 information vs prior mismatch).
  q2_shuffle  Part 1.2: Q2's protocol text vs its implementation, and the z2-shuffle-with-z1-fixed likelihood control.
  regen       Part 2: paired CIs among REGEN / NOPLAN / COARSE / SWAPZ1_REGEN / PRIOR / FULL (LEGAL, VREF, IDN,
              determined-frame trajectory error, distance to the nearest valid future, privileged true-future error),
              recovery ratios, plan-space evidence, diversity evidence, and the likelihood mechanism factorial.
  uncertainty Part 3: KL = CE - H decomposition against U on the true videos, and the information / prior-mismatch
              decomposition over the 16 F2 valid futures of contexts 0..255.
  revision    Direction B1: oracle single-slot coarse edits, and M's (untrained) coarse-given-fine conditional.
-> results/hrc/audit12/audit12.json"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import hrc_common as H  # noqa: E402
import hrc_analyze as A  # noqa: E402
A.H = H
import hrc_analyze_exp12 as X  # noqa: E402

EV = os.path.join(H.RUNS, "eval")
OUT_DIR = os.path.join(H.RES, "audit12")
NBOOT, NPERM = 2000, 1000
SEEDS = (40, 41)
LAMBDA_FB = 0.5


# ------------------------------------------------------------------------------------------------ statistics
def avg_rank(x):
    """average ranks (ties get the mean of their ranks), 0-based; scipy.stats.rankdata(method='average') - 1."""
    x = np.asarray(x, float)
    n = len(x)
    sorter = np.argsort(x, kind="mergesort")
    inv = np.empty(n, int); inv[sorter] = np.arange(n)
    xs = x[sorter]
    obs = np.r_[True, xs[1:] != xs[:-1]]
    dense = obs.cumsum()[inv]
    count = np.r_[np.nonzero(obs)[0], n]
    return 0.5 * (count[dense] + count[dense - 1] + 1) - 1


def spearman_avg(a, b):
    ra, rb = avg_rank(a), avg_rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def rho_test(u, x, seed=0, fn=spearman_avg):
    """identical draws to hrc_analyze_exp12.rho_test (same rng, same order), with the given Spearman."""
    rng = np.random.default_rng(seed)
    r = fn(u, x)
    bs = [fn(u[i], x[i]) for i in (rng.integers(0, len(u), len(u)) for _ in range(NBOOT))]
    null = np.array([fn(rng.permutation(u), x) for _ in range(NPERM)])
    bs = np.asarray(bs)
    return dict(rho=r, ci95=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                p_perm=float((1 + (null >= r).sum()) / (1 + NPERM)))


def ties(x):
    x = np.asarray(x, float)
    _, c = np.unique(x, return_counts=True)
    return dict(n=int(len(x)), distinct=int(len(c)), share_in_tied_groups=float(c[c > 1].sum() / len(x)))


def boot_diff(a, b, seed=0):
    """paired difference of means a - b over rows where both are finite; 95% bootstrap CI over contexts."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    k = np.isfinite(a) & np.isfinite(b)
    d = a[k] - b[k]
    if len(d) == 0:
        return dict(est=None, n=0)
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (NBOOT, len(d)))].mean(1)
    return dict(est=float(d.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n=int(len(d)),
                excludes_0=bool(np.percentile(bs, 2.5) > 0 or np.percentile(bs, 97.5) < 0))


def boot_mean(x, seed=0):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (NBOOT, len(x)))].mean(1)
    return dict(est=float(x.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], n=int(len(x)))


def boot_ratio(num, den, seed=0):
    """ratio of paired means sum(num)/sum(den), bootstrap over contexts."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), (NBOOT, len(num)))
    bs = num[idx].mean(1) / den[idx].mean(1)
    return dict(est=float(num.mean() / den.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def lik_npz(arm):
    p = os.path.join(H.RUNS, "audit12", f"{arm}_lik.npz")
    return dict(np.load(p)) if os.path.exists(p) else None


# ------------------------------------------------------------------------------------------------ Part 1.1
def section_spearman(ev):
    old = json.load(open(X.OUT))["per_seed"]
    out = {}
    for s in SEEDS:
        for arm in (f"HRCv2x_s{s}", f"HRCe2_s{s}_at7059", f"HRCe2_s{s}"):
            res = torch.load(os.path.join(EV, arm, "lik.pt"), weights_only=False)["res"]
            n = len(res["gain"])
            U = X.uncertainty(ev, n)
            g21 = np.asarray(res["gain2_given_1"], float)
            kl2 = np.asarray(res["kl2_slot"], float); kl1 = np.asarray(res["kl1_slot"], float)
            vars_ = dict(rho_U_gain2_given_1=g21, rho_U_kl_fine=kl2.sum(1), rho_U_active_fine_slots=(kl2 > 0.1).sum(1).astype(float),
                         rho_U_kl_coarse=kl1.sum(1))
            o = old[f"s{s}"]["organization"][arm]
            rec = dict(ties_U=ties(U))
            for k, v in vars_.items():
                orig = o["Q2"][k] if k == "rho_U_gain2_given_1" else o["Q3"][k]
                rec[k] = dict(original_argsort=orig, corrected_average_rank=rho_test(U, v), ties=ties(v))
            q2 = rec["rho_U_gain2_given_1"]["corrected_average_rank"]
            q3 = rec["rho_U_kl_fine"]["corrected_average_rank"]
            rec["Q2_rule_corrected"] = bool(q2["rho"] > 0 and q2["ci95"][0] > 0)
            rec["Q3_rule_corrected"] = bool(q3["rho"] > 0 and q3["ci95"][0] > 0)
            out[arm] = rec
    for tag in ("HRCv2x", "HRCe2_at7059", "HRCe2"):
        arms = [f"{tag.split('_')[0]}_s{s}" + ("_at7059" if tag.endswith("7059") else "") for s in SEEDS]
        out[f"answers_{tag}"] = dict(Q2="yes" if all(out[a]["Q2_rule_corrected"] for a in arms) else "no",
                                     Q3="yes" if all(out[a]["Q3_rule_corrected"] for a in arms) else "no")
    return out


# ------------------------------------------------------------------------------------------------ Part 1.3
def section_schedule():
    per = json.load(open(X.OUT))["per_seed"]
    out = {}
    for s in SEEDS:
        se = per[f"s{s}"]["A"]["schedule_effect_at_7500_256ctx"]
        out[f"s{s}"] = {cond: {m: dict(est=v["diff"][m]["est"], ci95=v["diff"][m]["ci95"],
                                       excludes_0=bool(v["diff"][m]["ci95"][1] < 0 or v["diff"][m]["ci95"][0] > 0))
                               for m in ("LEGAL", "VREF")} for cond, v in se.items()}
    out["erratum"] = ("§12.10 said the step-7,500 schedule-effect CIs 'include or touch 0'. That is wrong for s41 PRIOR VREF "
                      "(-0.070, CI [-0.137, -0.004], excludes 0) and s41 ORACLE VREF at 90% only; s41 PRIOR LEGAL's CI "
                      "upper bound is 0.000. E2 at step 7,500 (mid-schedule) is worse than HRCv2x at 7,500 in PRIOR VREF at s41.")
    return out


# ------------------------------------------------------------------------------------------------ Part 1.4
def section_vocabulary():
    out = {}
    for s in SEEDS:
        d = json.load(open(os.path.join(H.RES, "diag", f"HRCe2_s{s}_diag.json")))
        traj = {}
        for st in ("1500", "3750", "7059", "7500", "10000", "12500", "14118"):
            x = d[st]; cu = x["code_usage"]; v = x["validation"]; l1 = x["levels"]["level1"]; l2 = x["levels"]["level2"]
            traj[st] = dict(distinct_z1_codes=cu["distinct_z1_codes"], distinct_z1_tuples=cu.get("distinct_z1_tuples"),
                            usage_perplexity_z1=cu["usage_perplexity_z1"], Hq1=cu["Hq1"], kl1_level=v.get("kl1_level"),
                            kl1_per_slot=None if v.get("kl1_level") is None else v["kl1_level"] / 8, hit1=v.get("hit1"),
                            gain1=v.get("gain1"), gain1_true_vs_shuffled=v.get("gain1_shuf"),
                            distinct_z2_codes=cu["distinct_z2_codes"], usage_perplexity_z2=cu["usage_perplexity_z2"],
                            Hq2=cu["Hq2"], kl2_level=v.get("kl2_level"), hit2=v.get("hit2"),
                            gain2_true_vs_shuffled=v.get("gain2_shuf"), z1_video_dependence_tv=l1["video_dependence_tv"],
                            recon_grad_E_level1=l1["recon_grad_E"], rate_grad_E_level1=x["gradient_flow"]["per_loss_group"]["rate_A"]["E_level1"],
                            recon_grad_E_level2=l2["recon_grad_E"], rate_grad_E_level2=x["gradient_flow"]["per_loss_group"]["rate_B"]["E_level2"])
        rec = dict(diag_trajectory=traj)
        for arm in (f"HRCe2_s{s}_at7059", f"HRCe2_s{s}"):
            lk = torch.load(os.path.join(EV, arm, "lik.pt"), weights_only=False)
            r, sm = lk["res"], lk["summary"]
            ps1 = np.asarray(r["kl1_slot"], float).mean(0)
            z1 = np.asarray(r["z1"])
            slot_use = []
            for k in range(z1.shape[1]):
                _, c = np.unique(z1[:, k], return_counts=True); p = c / c.sum()
                slot_use.append(dict(distinct=int(len(c)), perplexity=float(np.exp(-(p * np.log(p)).sum())), top_share=float(p.max())))
            rec[arm] = dict(T1_flag=bool(sm["kl1_level"] < 2.0 or sm["active1_share"] < 0.25), kl1_level=sm["kl1_level"],
                            kl1_per_slot=ps1.tolist(), slots_below_free_bits=int((ps1 < LAMBDA_FB).sum()),
                            distinct_z1_tuples_1024=sm["distinct_z1_tuples"], distinct_z1_codes=sm["distinct_z1_codes"],
                            slot_usage=slot_use, Hq1=sm["Hq1"], hit1=sm["hit1"], ce_fac1=sm["ce_fac1"], gain1=sm["gain1"],
                            gain1_shuf=sm["gain1_shuf"],
                            info_per_nat_rate=float(sm["gain1_shuf"] / sm["kl1_level"]))
        L = lik_npz(f"HRCe2_s{s}")
        if L is not None:
            base = L["L_Z1_m2"]
            uniq = {k: boot_mean(L[f"L_ABL_{k}"] - base) for k in range(8)}
            u = np.array([uniq[k]["est"] for k in range(8)])
            rec["slot_ablation_final"] = dict(
                note="L(z1* with slot k hidden, z2 hidden) - L(z1*, z2 hidden), nats/video, 256 contexts, masks 0..1: "
                     "the unique contribution of slot k (> 0: the slot helps)", per_slot=uniq,
                share_of_largest=float(u.max() / max(1e-9, u.clip(min=0).sum())),
                slots_with_ci_above_0=int(sum(uniq[k]["ci95"][0] > 0 for k in range(8))))
        out[f"s{s}"] = rec
    return out


# ------------------------------------------------------------------------------------------------ Part 1.2
def section_q2(ev):
    out = dict(discrepancy=("PROTOCOL_HRC.md §12.9 Q2 says 'gain2_given_1 compared against its shuffled control'. "
                            "hrc_analyze_exp12.organization implements share_fine_adds_nothing = mean(gain2_given_1 <= 0), "
                            "i.e. against HIDING z2, and the yes-rule uses rho(U, gain2_given_1). hrc_lik never computes "
                            "(true z1, shuffled z2): its shuffles are (z1 shuffled, z2 hidden), (z1 hidden, z2 shuffled) and "
                            "both shuffled. The discrepancy is confirmed; the original Q2 answer stands as computed."))
    for s in SEEDS:
        L = lik_npz(f"HRCe2_s{s}")
        if L is None:
            out[f"s{s}"] = "lik audit missing"; continue
        U = X.uncertainty(ev, 512)
        full, z1, don, strat, rnd = (L[f"L_{k}"] for k in ("FULL", "Z1", "Z1_Z2DONOR", "Z1_Z2STRAT", "Z1_Z2RAND"))
        hide_gain = z1 - full                                    # = gain2_given_1 (hiding z2)
        shuf_gain = don - full                                   # true z2 vs another context's z2, z1 fixed
        strat_gain = strat - full                                # true z2 vs a matched-z1-tuple donor's z2
        k = np.isfinite(strat_gain)
        out[f"s{s}"] = dict(
            n=512, strat_donor_share=float(k.mean()),
            gain2_given_1_hide=boot_mean(hide_gain), gain2_vs_donor_z2=boot_mean(shuf_gain),
            gain2_vs_matched_z1_donor_z2=boot_mean(strat_gain), donor_minus_hidden=boot_diff(don, z1),
            random_minus_hidden=boot_diff(rnd, z1),
            share_fine_adds_nothing_hide=float((hide_gain <= 0).mean()),
            share_fine_adds_nothing_vs_donor=float((shuf_gain <= 0).mean()),
            share_fine_adds_nothing_vs_matched_donor=float((strat_gain[k] <= 0).mean()),
            rho_U_gain_vs_donor=rho_test(U, shuf_gain), rho_U_gain_hide=rho_test(U, hide_gain),
            rho_U_gain_vs_matched_donor=rho_test(U[k], strat_gain[k]),
            verification=dict(mean_abs_diff_vs_lik={nm: float(np.abs(L[f"ver_{nm}"] - L[f"ver_lik_{nm.lower()}"]).mean())
                                                    for nm in ("FULL", "Z1", "NONE")},
                              z1_codes_equal_share=float(L["ver_lik_z1codes_equal"].mean())))
    return out


# ------------------------------------------------------------------------------------------------ Part 2
def section_regen(ev):
    out = {}
    pos = ev.pos.numpy().astype(np.float64)
    for s in SEEDS:
        d = os.path.join(EV, f"HRCe2_s{s}")
        c = {k: np.load(os.path.join(d, f"cond_{k}_pv.npz")) for k in ("NOPLAN", "COARSE", "FINE", "REGEN", "SWAPZ1_REGEN", "FULL",
                                                                          "SWAPZ1", "RANDZ1", "RANDZ2")}
        f2 = np.load(os.path.join(d, "fwd2_pv.npz")); f2s = np.load(os.path.join(d, "fwd2.npz"))
        n = 512
        prior = dict(ill=f2["ill"][:n], vref=f2["vref"][:n], idn=f2s["val_idn"][:n], det_px=f2["det_px"][:n],
                     vref_dist=f2["vref_dist"][:n], tracked=f2["tracked"][:n])
        P = dict(c, PRIOR=prior)

        def metrics(p):
            tr = np.asarray(p["tracked"], np.float64)
            free = ~ev.det[:n].numpy()                            # (n, 11, 2) undetermined frames per digit
            e = np.sqrt(((tr[:, 1:] - pos[:n, 1:]) ** 2).sum(-1))  # (n, 10, 2) error vs the TRUE future
            fm = free[:, 1:]
            true_err_free = np.where(fm.sum((1, 2)) > 0, (e * fm).sum((1, 2)) / np.maximum(1, fm.sum((1, 2))), np.nan)
            return dict(LEGAL=1 - np.asarray(p["ill"], float), VREF=np.asarray(p["vref"], float), IDN=np.asarray(p["idn"], float),
                        DET_px=np.asarray(p["det_px"], float), VREF_dist=np.asarray(p["vref_dist"], float),
                        TRUE_err_undetermined_px=true_err_free)
        M = {k: metrics(v) for k, v in P.items()}
        levels = {k: {m: float(np.nanmean(v[m])) for m in v} for k, v in M.items()}
        pairs = [("REGEN", "NOPLAN"), ("REGEN", "COARSE"), ("REGEN", "SWAPZ1_REGEN"), ("REGEN", "PRIOR"), ("FULL", "REGEN"),
                 ("COARSE", "NOPLAN"), ("FULL", "COARSE"), ("PRIOR", "NOPLAN"), ("SWAPZ1_REGEN", "NOPLAN")]
        diffs = {f"{a}-{b}": {m: boot_diff(M[a][m], M[b][m]) for m in M[a]} for a, b in pairs}
        rec = {}
        for m in ("LEGAL", "VREF"):
            den = M["FULL"][m] - M["NOPLAN"][m]
            rec[m] = {x: boot_ratio(M[x][m] - M["NOPLAN"][m], den) for x in ("COARSE", "REGEN", "PRIOR", "SWAPZ1_REGEN", "FINE")}
        cond = torch.load(os.path.join(d, "cond.pt"), weights_only=False)
        post = torch.load(os.path.join(d, "post.pt"), weights_only=False)
        z2r, z2rs, z2p = cond["z2_regen"].numpy(), cond["z2_swap_regen"].numpy(), cond["z2"].numpy()
        z1, z1s = cond["z1"].numpy(), cond["z1_swap"].numpy()
        z1_changed = (z1 != z1s).any(1)
        fx = np.load(os.path.join(d, "fixc_det_fixed_pv.npz")) if os.path.exists(os.path.join(d, "fixc_det_fixed_pv.npz")) else None
        plan = dict(regen_z2_equal_under_z1_swap=float((z2r == z2rs).mean()),
                    regen_z2_equal_under_z1_swap_when_z1_differs=float((z2r[z1_changed] == z2rs[z1_changed]).mean()),
                    share_contexts_z1_swap_changes_z1=float(z1_changed.mean()),
                    regen_z2_equal_posterior_z2=float((z2r == z2p).mean()),
                    kl_p_z2_swapz1_nats_per_slot=float(post["kl_z2_swapz1"].float().mean()),
                    kl_p_z2_vs_hidden_z1_nats_per_slot=float(post["kl_z2_vs_hidden_z1"].float().mean()))
        div = dict(available="REGEN has one sample per context: within-context diversity of REGEN is NOT measurable from "
                             "saved results. Available: fixc (prior z1 fixed, z2 resampled 8x vs 8 independent prior "
                             "samples, 256 contexts) in hrc_analyze's realization block; the prior's COV (fwd2).")
        ea = json.load(open(X.OUT))["per_seed"][f"s{s}"]["E2_final_analysis"]
        div["fixc"] = ea.get("emergence", {}).get("fix_coarse")
        rec_out = dict(levels=levels, diffs=diffs, recovery_of_FULL_minus_NOPLAN=rec, plan_space=plan, diversity=div)
        L = lik_npz(f"HRCe2_s{s}")
        if L is not None:
            g = {k: L[f"L_{k}"] for k in ("FULL", "Z1", "NONE", "Z1_Z2REGEN", "Z1_Z2PRIOR", "Z1_Z2RAND", "Z1_Z2DONOR",
                                           "H_Z2REGEN", "H_Z2PRIOR", "PRIOR", "PRIOR_H2")}
            rec_out["likelihood_factorial"] = dict(
                note="nats per video of the TRUE future (ARDM estimate; lower = better), 512 contexts, lik's keyed masks; "
                     "a - b < 0 means a explains the true future better",
                means={k: float(v.mean()) for k, v in g.items()},
                coarse_to_fine_info=dict(desc="H_Z2REGEN - H_Z2PRIOR: z1* reaching the decoder ONLY through generated z2",
                                         **boot_diff(g["H_Z2REGEN"], g["H_Z2PRIOR"])),
                informed_z2_given_z1=dict(desc="Z1_Z2REGEN - Z1_Z2PRIOR: z2 generated from z1* vs a plausible z2 not informed "
                                               "by z1*, z1* visible in both", **boot_diff(g["Z1_Z2REGEN"], g["Z1_Z2PRIOR"])),
                fill_effect_plausible=dict(desc="Z1_Z2PRIOR - Z1: adding a plausible but uninformed z2 vs hiding z2",
                                           **boot_diff(g["Z1_Z2PRIOR"], g["Z1"])),
                fill_effect_random=dict(desc="Z1_Z2RAND - Z1: uniform random z2 vs hidden", **boot_diff(g["Z1_Z2RAND"], g["Z1"])),
                direct_z1_given_regen_z2=dict(desc="Z1_Z2REGEN - H_Z2REGEN: making z1* visible on top of REGEN z2",
                                              **boot_diff(g["Z1_Z2REGEN"], g["H_Z2REGEN"])),
                regen_vs_coarse=dict(desc="Z1_Z2REGEN - Z1", **boot_diff(g["Z1_Z2REGEN"], g["Z1"])),
                full_vs_regen=dict(desc="FULL - Z1_Z2REGEN", **boot_diff(g["FULL"], g["Z1_Z2REGEN"])),
                regen_vs_prior=dict(desc="Z1_Z2REGEN - PRIOR", **boot_diff(g["Z1_Z2REGEN"], g["PRIOR"])))
        out[f"s{s}"] = rec_out
    return out


# ------------------------------------------------------------------------------------------------ Part 3
def kl_cat(q, logq, logp):
    return (q * (logq - logp)).sum(-1)


def norm_log(p, eps=1e-8):
    p = np.asarray(p, np.float64) + eps
    p = p / p.sum(-1, keepdims=True)
    return p, np.log(p)


def mi_bracket(logq, rng, S=256):
    """logq (K, slots, C) per-future factorized posteriors of one context (or stratum). Joint I(z; v) over the empirical
    future distribution: InfoNCE lower bound (<= log K) and leave-one-out upper bound (Poole et al. 2019)."""
    K, Sl, C = logq.shape
    q = np.exp(logq)
    lo, hi = [], []
    for k in range(K):
        cdf = q[k].cumsum(-1)
        u = rng.random((S, Sl, 1))
        z = (u > cdf[None]).sum(-1).clip(0, C - 1)               # (S, slots)
        lqz = logq[:, np.arange(Sl)[None], z].sum(-1).T          # (S, K): log q_j(z_s)
        own = lqz[:, k]
        lo.append((own - (np.logaddexp.reduce(lqz, 1) - np.log(K))).mean())
        if K > 1:
            oth = np.delete(lqz, k, 1)
            hi.append((own - (np.logaddexp.reduce(oth, 1) - np.log(K - 1))).mean())
    return float(np.mean(lo)), (float(np.mean(hi)) if hi else float("nan"))


def section_uncertainty(ev):
    out = dict(assumptions=[
        "q is the amortized posterior encoder E (an approximation of the true posterior); p is p_fac, the factorized prior "
        "used in the logged KL (not the sampling prior p_mask).",
        "The 16 F2 futures per context are simulator draws from the context's valid-future distribution; the empirical "
        "distribution over them stands in for p(v | c). Every information estimate is therefore capped at log 16 = 2.77 nats.",
        "Per-slot decomposition (exact identity): mean_k KL(q_k || p) = sum_slots [I_slot + KL(qbar_slot || p_slot)], "
        "qbar = mean_k q_k. Because q factorizes over slots given v, sum_slots I_slot >= I_joint and sum_slots mismatch "
        "<= joint mismatch.",
        "Joint information is bracketed by InfoNCE (lower, <= log K) and leave-one-out (upper) estimators with the exact "
        "per-future posteriors (Poole et al. 2019), Monte Carlo over z only.",
        "Level 2 is conditional on z1. Each future's q2 conditions on its own sampled z1 (post.pt), so the level-2 "
        "decomposition is computed within strata of futures sharing the identical z1 tuple (same prior p_fac(z2 | c, z1)); "
        "singleton strata carry no information estimate and are reported separately."])
    for s in SEEDS:
        arm = f"HRCe2_s{s}"
        res = torch.load(os.path.join(EV, arm, "lik.pt"), weights_only=False)["res"]
        n = len(res["gain"])
        U = X.uncertainty(ev, n)
        kl2 = np.asarray(res["kl2_slot"], float).sum(1)
        Hq2 = np.asarray(res["Hq2"], float) * 16
        ce2 = np.asarray(res["ce_fac2"], float) * 16
        true_vid = dict(
            note="true videos 0..1023. KL2 = CE(q2, p2) - H(q2) per video; ce_fac2 is the sampled-code CE (a 1-sample "
                 "estimate of CE(q2, p2)). rho with average ranks.",
            rho_U_kl2=rho_test(U, kl2), rho_U_Hq2=rho_test(U, Hq2), rho_U_ce_fac2_sampled=rho_test(U, ce2),
            rho_U_hit2=rho_test(U, np.asarray(res["hit2"], float)),
            rho_U_gain2_given_1=rho_test(U, np.asarray(res["gain2_given_1"], float)),
            rho_U_gain2_true_vs_shuffled=rho_test(U, np.asarray(res["gain2_shuf"], float)),
            rho_kl2_gain2_given_1=rho_test(kl2, np.asarray(res["gain2_given_1"], float)))
        rec = dict(true_videos=true_vid)
        L = lik_npz(arm)
        if L is not None:
            post = torch.load(os.path.join(EV, arm, "post.pt"), weights_only=False)
            fq1, fq2 = post["f_q1"].float().numpy(), post["f_q2"].float().numpy()
            fz1 = post["f_z1"].numpy()
            nc = fq1.shape[0] // 16
            Uc = X.uncertainty(ev, nc)
            lp1 = L["p3_lp1_fac"].astype(np.float64)[:nc]
            lp2 = L["p3_lp2_fac_given_fz1"].astype(np.float64)
            rng = np.random.default_rng(0)
            r1 = dict(KL=[], I_slot=[], M_slot=[], I_lo=[], I_hi=[])
            r2 = dict(KL=[], I_slot=[], M_slot=[], I_lo=[], I_hi=[], n_in_strata=[], KL_singleton=[])
            for c in range(nc):
                sl = slice(16 * c, 16 * c + 16)
                q, lq = norm_log(fq1[sl])
                lp = lp1[c] - np.logaddexp.reduce(lp1[c], -1, keepdims=True)
                KLk = kl_cat(q, lq, lp[None]).sum(-1)
                qb, lqb = norm_log(q.mean(0))
                I_s = kl_cat(q, lq, lqb[None]).mean(0).sum(); M_s = kl_cat(qb, lqb, lp).sum()
                lo, hi = mi_bracket(lq, rng)
                for k_, v_ in (("KL", KLk.mean()), ("I_slot", I_s), ("M_slot", M_s), ("I_lo", lo), ("I_hi", hi)):
                    r1[k_].append(v_)
                # level 2 within strata of identical sampled z1
                tl = [tuple(t) for t in fz1[sl]]
                groups = {}
                for i, t in enumerate(tl):
                    groups.setdefault(t, []).append(i)
                KLs, Is, Ms, los, his, nin, kls1 = [], [], [], [], [], 0, []
                for t, gi in groups.items():
                    gi = np.array(gi) + 16 * c
                    q2, lq2 = norm_log(fq2[gi])
                    lpp = lp2[gi].mean(0); lpp = lpp - np.logaddexp.reduce(lpp, -1, keepdims=True)
                    KLg = kl_cat(q2, lq2, lpp[None]).sum(-1)
                    if len(gi) < 2:
                        kls1.append(KLg.mean()); continue
                    nin += len(gi)
                    qb2, lqb2 = norm_log(q2.mean(0))
                    KLs.append(KLg.mean() * len(gi)); Is.append(kl_cat(q2, lq2, lqb2[None]).mean(0).sum() * len(gi))
                    Ms.append(kl_cat(qb2, lqb2, lpp).sum() * len(gi))
                    lo2, hi2 = mi_bracket(lq2, rng, S=128); los.append(lo2 * len(gi)); his.append(hi2 * len(gi))
                r2["n_in_strata"].append(nin)
                r2["KL_singleton"].append(float(np.mean(kls1)) if kls1 else np.nan)
                for k_, v_ in (("KL", KLs), ("I_slot", Is), ("M_slot", Ms), ("I_lo", los), ("I_hi", his)):
                    r2[k_].append(float(np.sum(v_) / nin) if nin else np.nan)
            r1 = {k: np.asarray(v, float) for k, v in r1.items()}
            r2 = {k: np.asarray(v, float) for k, v in r2.items()}
            ok2 = np.isfinite(r2["KL"])
            lvl = lambda r, k_: dict(**{k: float(np.nanmean(v)) for k, v in r.items() if k in ("KL", "I_slot", "M_slot", "I_lo", "I_hi")},
                                     mismatch_joint_bracket=[float(np.nanmean(r["KL"] - r["I_hi"])), float(np.nanmean(r["KL"] - r["I_lo"]))],
                                     rho_U_KL=rho_test(Uc[k_], r["KL"][k_]), rho_U_I_slot=rho_test(Uc[k_], r["I_slot"][k_]),
                                     rho_U_M_slot=rho_test(Uc[k_], r["M_slot"][k_]), rho_U_I_lo=rho_test(Uc[k_], r["I_lo"][k_]),
                                     rho_U_I_hi=rho_test(Uc[k_], r["I_hi"][k_]))
            rec["valid_futures"] = dict(
                n_contexts=nc, level1=lvl(r1, np.ones(nc, bool)),
                level2_within_z1_strata=dict(**lvl(r2, ok2), contexts_with_strata=int(ok2.sum()),
                                             share_futures_in_strata=float(np.sum(r2["n_in_strata"]) / (16 * nc)),
                                             KL_singleton_mean=float(np.nanmean(r2["KL_singleton"]))),
                log16=float(np.log(16)))
        out[f"s{s}"] = rec
    return out


# ------------------------------------------------------------------------------------------------ B1
def section_revision():
    out = dict(note="privileged ORACLE evidence: every edit uses the posterior z1* of the TRUE future and is scored by the "
                    "likelihood of that one future; it shows that an opportunity exists, not that it can be found at inference.")
    for s in SEEDS:
        L = lik_npz(f"HRCe2_s{s}")
        if L is None:
            out[f"s{s}"] = "lik audit missing"; continue
        base = L["L_PRIOR_H2_m2"]; dif = L["edit_differs"]                  # (256, 8)
        deltas = np.stack([L[f"L_EDIT_{k}"] - base for k in range(8)], 1)     # (256, 8)
        dv = deltas[dif]
        allv = L["L_Z1_m2"] - base
        best = np.where(dif, deltas, np.inf).min(1)
        has = dif.any(1)
        out[f"s{s}"] = dict(
            share_slots_prior_differs=float(dif.mean()), contexts_with_any_difference=float(has.mean()),
            single_edit_delta=boot_mean(dv), share_single_edits_improving=float((dv < 0).mean()),
            share_single_edits_harmful=float((dv > 0).mean()),
            best_single_edit_delta=boot_mean(best[has]), all_slots_to_posterior_delta=boot_mean(allv[has]),
            sum_of_single_edits_vs_all=boot_diff(np.where(dif, deltas, 0).sum(1)[has], allv[has]),
            coarse_given_fine=dict(
                note="M's p(z1 | c, z2) was never trained (role V share 0); NLL of z1* (nats per slot) and argmax hit rate",
                **{k: float(L[f"cf_nll_z1post_{k}"].mean()) for k in ("fac", "given_z2post", "given_z2regen", "given_z2prior")},
                hit={k: float(L[f"cf_argmax_hit_{k}"].mean()) for k in ("fac", "given_z2post", "given_z2regen", "given_z2prior")},
                z2post_minus_fac=boot_diff(L["cf_nll_z1post_given_z2post"].mean(1), L["cf_nll_z1post_fac"].mean(1)),
                prior_z1_nll_given_prior_z2_minus_fac=boot_diff(L["cf_nll_z1prior_given_z2prior"].mean(1), L["cf_nll_z1prior_fac"].mean(1))))
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    ev = H.C.dev2()
    out = dict(label="EXPLORATORY post-hoc audit (user review of 5769a9f); PROTOCOL_HRC.md §12.11. No preregistered verdict "
                     "is changed; results/hrc/exp12_analysis.json is preserved unmodified.")
    for nm, fn in (("spearman", lambda: section_spearman(ev)), ("schedule", section_schedule), ("vocabulary", section_vocabulary),
                   ("q2_shuffle", lambda: section_q2(ev)), ("regen", lambda: section_regen(ev)),
                   ("uncertainty", lambda: section_uncertainty(ev)), ("revision", section_revision)):
        out[nm] = X.guarded(fn)()
        print(nm, "done", json.dumps(out[nm], default=str)[:300], flush=True)
    assert not torch.cuda.is_initialized()
    json.dump(out, open(os.path.join(OUT_DIR, "audit12.json"), "w", newline="\n"), indent=1, default=float)
    print("wrote", os.path.join(OUT_DIR, "audit12.json"))


if __name__ == "__main__":
    main()
