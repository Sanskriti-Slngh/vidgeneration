"""Amendment S3-A analysis (study3/AMENDMENT_S3A.md §4), applied mechanically. REVISION 2 (2026-12-26, after the
independent review; committed before any dev3t output exists).

Reads runs/s3/eval/<arm>__dev3t/{nested,coupled}.pt (Phase 3 on the fresh pool dev3t); dev2 metrics through
s3_analyze.std_arrays (which resolves <arm> and <arm>__dev3t). Constant-velocity tracker primary, legal graph as a
sensitivity check. Every statistic is computed on three context sets:
  all        the 256 dev3t contexts (PRIMARY; every sample, including "unmeasured" ones)
  separated  the context-only separated subset (traj3.separated_context_only; supporting)
and, for coordination, with and without the samples whose pre-contact deviation exceeds 6 px ("measured only",
unbalanced estimator traj3.nested_stats_masked; supporting), with the missingness and its selection effects reported.

  H3-T1 (G-HIER, absolute, both seeds): kappa_T 95% LB >= 0.25, D_T 95% LB >= 0.30, coupled dS 95% LB > dR 95% UB
         (cv tracker, all contexts, all samples). Seed 41 alone is reported as the fully prospective verdict.
  H3-T3 (confirmatory; per seed a Holm family of 2: kappa_T(G-HIER) - kappa_T(G-LAT), kappa_T(G-HIER) - kappa_T(G-NOISE);
         paired context bootstrap (shared indices), MES 0.10, s3_analyze.classify, min over seeds).
  Design check: S must be identical across the completions that share an S key (actual batch layout, stored S_state);
         an arm that fails has its tests reported as "invalid: shared-S check failed".
Undefined quantities are JSON null with a reason; NaN / inf never reach the output (json allow_nan=False).
--check NAME: the per-arm summary on runs/s3/eval/NAME (dev3ev pool; exploratory, already observed outputs only).
--selftest: the full path (both seeds, missing arms, paired tests, Holm, serialization) on synthetic arms; no files read.
-> results/s3/s3a_analysis.json
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s3common as C  # noqa: E402
import traj3 as T  # noqa: E402

NB = 10_000
KAPPA_LB, DIV_LB, MES_KT = 0.25, 0.30, 0.10          # unchanged
UNMEASURED_PX = 6.0                                   # AMENDMENT §6.1 (unchanged)
LEGAL_CUT = 2.5                                       # descriptive pre-contact legality cut (unchanged)
ARMS = dict(GHIER=("GHIER_s40", "GHIER_s41"), GLAT=("GLAT_s40", "GLAT_s41"), GNOISE=("GNOISE_s40", "GNOISE_s41"))
EXPL = ("GNAIVE_s40", "GMASK_s40", "GFLAT_s40")
SEEDS = (40, 41)
STATUS = dict(GHIER_s40="new dev3t contexts, but the amendment was designed after its dev3ev outputs had been seen "
                        "(exploratory there); reported separately",
              GHIER_s41="fully prospective seed")


# ------------------------------------------------------------------------------------------------------------ helpers
def undefined(reason):
    return dict(est=None, ci95=None, reason=reason)


def q95(x):
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


def ratio(num, den, I=None, keep_samples=False):
    """ratio of sums over contexts, context bootstrap with index matrix I (shared across arms -> paired)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if len(num) == 0:
        return undefined("empty context set"), None
    if not (np.isfinite(num).all() and np.isfinite(den).all()):
        return undefined("non-finite input"), None
    D = den.sum()
    if D <= 0:
        return undefined("zero denominator (no variation)"), None
    out = dict(est=float(num.sum() / D), n_ctx=int(len(num)))
    if I is None or len(num) < 2:
        out.update(ci95=None, reason="fewer than 2 contexts: no interval" if len(num) < 2 else None)
        return out, None
    nb, db = num[I].sum(1), den[I].sum(1)
    ok = db > 0
    if not ok.all():
        return dict(out, ci95=None, reason="a bootstrap draw had zero denominator"), None
    s = nb / db
    out["ci95"] = q95(s)
    return out, (s if keep_samples else None)


def mean_stat(x, I=None):
    x = np.asarray(x, float)
    if len(x) == 0:
        return undefined("empty context set")
    if not np.isfinite(x).all():
        return undefined("non-finite input")
    out = dict(est=float(x.mean()), n_ctx=int(len(x)))
    out["ci95"] = q95(x[I].mean(1)) if I is not None and len(x) >= 2 else None
    return out


def boot_I(n, seed):
    return np.random.default_rng(seed).integers(0, n, size=(NB, n)) if n >= 1 else None


def clean(o):
    """JSON-safe: numpy -> python; NaN / inf are a bug here (undefined values are explicit nulls) -> raise."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if not np.isfinite(f):
            raise ValueError("non-finite value reached the output")
        return f
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# ------------------------------------------------------------------------------------------------------------ loading
def load_arm(edir, pool, cache):
    """-> features of one evaluated arm (or None if not scored): per item (nested / coupled) and tracker (cv / legal):
    v, broad, pre_dev, pre_dev_mean, tau_err; appearance; strict v2.1 validity; the shared-S design check."""
    import torch
    import simevents as SE
    import amend_audit as AU
    if not os.path.exists(os.path.join(edir, "DONE_score")):
        return None
    os.makedirs(cache, exist_ok=True)
    rho = SE.load_calibration_fit()
    F = {}
    for item in ("nested", "coupled"):
        r = torch.load(os.path.join(edir, f"{item}.pt"), weights_only=False)
        n = r["det"].shape[0]
        for tr in ("cv", "legal"):
            def mk(r=r, tr=tr):
                tracked = np.asarray(r["tracked"]) if tr == "legal" else AU.alt_tracks(pool, r["det"], "cv")
                return AU.feats(pool, AU.target_paths(pool, tracked))
            name = f"{item}_feat_{tr}.npz"
            F[(item, tr)] = AU.cached(os.path.join(cache, name), mk)
        app = r["app"].float().numpy()                                      # n, k, 2, 64
        tgt = np.asarray(pool.target[:n]).astype(int)
        F[(item, "app_target")] = app[np.arange(n), :, tgt]
        F[(item, "app_other")] = app[np.arange(n), :, 1 - tgt]
        if item == "nested":
            F["strict_valid"] = ((np.asarray(r["ev_reason"]) == 0) & (np.asarray(r["ev_presence"]) >= rho))
        F[(item, "s_check")] = s_identity(r)
    return F


def s_identity(r):
    """the shared early variable: every row sharing an S key must carry the identical S (stored S_state, else codes_S)."""
    S = r.get("S_state")
    if S is None:
        S = r.get("codes_S")
    if S is None:
        return dict(status="not stored", pass_=None)
    S = np.asarray(S).astype(np.int64)
    s_slot = np.array([x[0] for x in r["slots"]])
    groups = np.unique(s_slot)
    same = np.stack([(S[:, s_slot == g] == S[:, s_slot == g][:, :1]).all(-1).all(-1) for g in groups], 1)   # n, G
    first = np.stack([S[:, np.where(s_slot == g)[0][0]] for g in groups], 1)                              # n, G, d
    distinct = np.mean([len({tuple(row) for row in first[i]}) == len(groups) for i in range(len(first))])
    return dict(status="checked", groups_identical=float(same.mean()), n_groups=int(same.size),
                contexts_with_all_S_distinct=float(distinct), pass_=bool(same.all()))


# ------------------------------------------------------------------------------------------------------------ summaries
def coordination(fn, fc, lawv, I, keep_n=None, keep_c=None):
    """kappa_T, D_T, shares, absolute components, coupled dS / dR; with keep_*: the unbalanced measured-only version."""
    if keep_n is None:
        s = T.nested_stats(fn["v"]); c = T.coupled_stats(fc["v"])
        dn = np.ones(len(lawv), bool); dc = dn
    else:
        s = T.nested_stats_masked(fn["v"], keep_n); c = T.coupled_stats_masked(fc["v"], keep_c)
        dn, dc = s["defined"], c["defined"]
    out = {}
    if keep_n is not None:
        out["contexts_defined_nested"] = int(dn.sum()); out["contexts_defined_coupled"] = int(dc.sum())
        In = boot_I(int(dn.sum()), 31); Ic = boot_I(int(dc.sum()), 32)
    else:
        In = Ic = I
    b, w, tot, lv = s["between"][dn], s["within"][dn], s["total"][dn], lawv[dn]
    out["kappa_T"], kt = ratio(b, lv, In, keep_samples=True)
    out["D_T"], _ = ratio(tot, lv, In)
    out["between_share"], _ = ratio(b, tot, In)
    out["within_over_law"], _ = ratio(w, lv, In)
    out["abs_px2_per_frame2"] = dict(between=mean_stat(b, In), within=mean_stat(w, In), total=mean_stat(tot, In),
                                     law=mean_stat(lv, In))
    dS, dR, lc = c["dS"][dc], c["dR"][dc], lawv[dc]
    out["dS_over_2law"], _ = ratio(dS, 2 * lc, Ic)
    out["dR_over_2law"], _ = ratio(dR, 2 * lc, Ic)
    out["dS_abs"], out["dR_abs"] = mean_stat(dS, Ic), mean_stat(dR, Ic)
    return out, kt


def supporting(fn, fc, an_t, an_o, ac_t, ac_o, strict, I):
    """item 1 table + coupled changes + legality preservation + recovery descriptives (one context set)."""
    out = {}
    pre = fn["pre_dev_mean"]
    out["pre_contact_abs_error_px"] = dict(mean=mean_stat(pre.mean(1), I), median_of_max=float(np.median(fn["pre_dev"])) if fn["pre_dev"].size else None)
    se = T.nested_stats(pre[..., None])
    out["pre_contact_error_between_S_share"], _ = ratio(se["between"], se["total"], I)
    if fn["broad"].size:
        bc = np.bincount(fn["broad"].ravel(), minlength=6) / fn["broad"].size
        out["broad_class_excess_tv_vs_law"] = float(0.5 * np.abs(bc - 1 / 6).sum())
        cb = T.coupled_stats(np.eye(6)[fc["broad"]])
        out["broad_class_change"] = dict(S_only=mean_stat(cb["dS"] / 2, I), R_only=mean_stat(cb["dR"] / 2, I),
                                         law_independent_draws=1 - 1 / 6)
    else:
        out["broad_class_excess_tv_vs_law"] = None; out["broad_class_change"] = undefined("empty context set")
    # physically valid: legality preservation under S changes (descriptive cut), strict v2.1 validity
    lg = fc["pre_dev"] <= LEGAL_CUT
    a, b = T.coupled_flags(lg)
    out["pre_contact_legal_2.5px"] = dict(rate=float(lg.mean()) if lg.size else None,
                                          legal_after_S_change_given_legal=float((a & b).sum() / a.sum()) if a.sum() else None,
                                          reason=None if a.sum() else "no legal first member")
    out["strict_v21_valid_rate"] = float(strict.mean()) if strict.size else None
    # recovery from early errors (descriptive, exploratory): P(sibling under the same S is legal | one is not)
    ln = (fn["pre_dev"] <= LEGAL_CUT).reshape(len(pre), 16, 8)
    n_bad = (~ln).sum(2)
    num, den = (ln.sum(2) * n_bad).sum(), (7 * n_bad).sum()
    out["recovery_sibling_legal_given_one_illegal"] = dict(est=float(num / den) if den else None, marginal=float(ln.mean()) if ln.size else None,
                                                         reason=None if den else "no illegal sample")
    out["timing_error_dist"] = {str(x): float((fn["tau_err"] == x).mean()) if fn["tau_err"].size else None for x in range(-2, 3)}
    # appearance: nested between-S share, coupled changes
    app = {}
    for tag, xn, xc in (("target", an_t, ac_t), ("other", an_o, ac_o)):
        s = T.nested_stats(xn); c = T.coupled_stats(xc)
        sh, _ = ratio(s["between"], s["total"], I)
        ds, _ = ratio(c["dS"], c["dS"] + c["dR"], I)
        app[tag] = dict(nested_between_S_share=sh, total_abs=mean_stat(s["total"], I), coupled_dS_share=ds,
                        coupled_dS=mean_stat(c["dS"], I), coupled_dR=mean_stat(c["dR"], I))
    out["appearance"] = app
    return out


def missingness(fn, fc, lawv, I, kt_all):
    u = fn["pre_dev"] > UNMEASURED_PX
    uc = fc["pre_dev"] > UNMEASURED_PX
    per = u.mean(1)
    out = dict(threshold_px=UNMEASURED_PX, unmeasured_rate_nested=float(u.mean()), unmeasured_rate_coupled=float(uc.mean()),
               contexts_any_unmeasured=float((per > 0).mean()), contexts_majority_unmeasured=float((per > 0.5).mean()))
    s = T.nested_stats(u[..., None].astype(float))
    out["missingness_between_S_share"], _ = ratio(s["between"], s["total"], I)
    # selection effects: are the contexts / samples that go missing different?
    hi = per > np.median(per)
    out["law_variance_high_vs_low_missingness"] = dict(high=float(lawv[hi].mean()) if hi.any() else None,
                                                       low=float(lawv[~hi].mean()) if (~hi).any() else None)
    sb = T.nested_stats(fn["v"])
    for tag, m in (("complete_contexts", per == 0), ("contexts_with_missing", per > 0)):
        r, _ = ratio(sb["between"][m], lawv[m], boot_I(int(m.sum()), 41))
        out[f"kappa_T_all_samples_on_{tag}"] = r
    return out


def arm_summary(F, lawv, sets):
    """sets: name -> (context mask, index matrix shared across arms)."""
    out = {}
    for tr in ("cv", "legal"):
        fn, fc = F[("nested", tr)], F[("coupled", tr)]
        blk = {}
        for sub, (m, I) in sets.items():
            if m.sum() == 0:
                blk[sub] = dict(n_ctx=0, reason="empty context set"); continue
            sel = lambda f: {k: v[m] for k, v in f.items()}      # noqa: E731
            fns, fcs = sel(fn), sel(fc)
            co, kt = coordination(fns, fcs, lawv[m], I)
            keep_n = fns["pre_dev"] <= UNMEASURED_PX; keep_c = fcs["pre_dev"] <= UNMEASURED_PX
            com, _ = coordination(fns, fcs, lawv[m], I, keep_n, keep_c)
            blk[sub] = dict(n_ctx=int(m.sum()), coordination_all_samples=co, coordination_measured_only=com,
                            missingness=missingness(fns, fcs, lawv[m], I, kt),
                            supporting=supporting(fns, fcs, F[("nested", "app_target")][m], F[("nested", "app_other")][m],
                                                  F[("coupled", "app_target")][m], F[("coupled", "app_other")][m],
                                                  F["strict_valid"][m], I))
            if sub == "all":
                blk["_kt"] = kt
        out[tr] = blk
    out["design_check_shared_S"] = dict(nested=F[("nested", "s_check")], coupled=F[("coupled", "s_check")])
    return out


def design_ok(x):
    c = x["design_check_shared_S"]
    return all(v.get("pass_") is not False for v in c.values())


# ------------------------------------------------------------------------------------------------------------ rules
def _ci_lo(st):
    return None if st.get("ci95") is None else st["ci95"][0]


def h3_t1(S):
    def crit(x):
        if not design_ok(x):
            return dict(invalid="shared-S check failed")
        a = x["cv"]["all"]["coordination_all_samples"]
        kl, dl, sl, rh = _ci_lo(a["kappa_T"]), _ci_lo(a["D_T"]), _ci_lo(a["dS_over_2law"]), (a["dR_over_2law"].get("ci95") or [None, None])[1]
        c = dict(kappa=None if kl is None else kl >= KAPPA_LB, diversity=None if dl is None else dl >= DIV_LB,
                 s_over_r=None if (sl is None or rh is None) else sl > rh)
        c["all"] = all(v is True for v in c.values())
        c["undefined"] = [k for k, v in c.items() if v is None]
        return c
    res = {name: ("incomplete" if S.get(name) is None else crit(S[name])) for name in ARMS["GHIER"]}

    def verdict(vals):
        if any(v == "incomplete" for v in vals):
            return "incomplete"
        if any("invalid" in v for v in vals):
            return "invalid: shared-S check failed"
        return "supported" if all(v["all"] for v in vals) else "not supported"
    return dict(per_seed=res, seed_status=STATUS, verdict_both_seeds=verdict(list(res.values())),
                verdict_seed41_prospective=verdict([res["GHIER_s41"]]),
                verdict_seed40_dev3t=verdict([res["GHIER_s40"]]),
                thresholds=dict(kappa_T_LB=KAPPA_LB, D_T_LB=DIV_LB, dS_LB_gt_dR_UB=True))


def h3_t3(S, classify, min_over_seeds):
    per_seed = {}
    for k, sd in enumerate(SEEDS):
        x = S.get(ARMS["GHIER"][k])
        ys = {comp: S.get(ARMS[comp][k]) for comp in ("GLAT", "GNOISE")}
        if x is None or any(y is None for y in ys.values()):
            per_seed[sd] = dict(status="incomplete", missing=[n for n, v in [(ARMS["GHIER"][k], x)] + [(ARMS[c][k], y) for c, y in ys.items()] if v is None])
            continue
        if not design_ok(x) or not all(design_ok(y) for y in ys.values()):
            per_seed[sd] = dict(status="invalid: shared-S check failed"); continue
        tests = []
        for comp, y in ys.items():
            a, b = x["cv"]["_kt"], y["cv"]["_kt"]
            ka, kb = x["cv"]["all"]["coordination_all_samples"]["kappa_T"]["est"], y["cv"]["all"]["coordination_all_samples"]["kappa_T"]["est"]
            if a is None or b is None or ka is None or kb is None:
                tests = None; break
            tests.append(dict(name=f"GHIER-{comp}", metric="kappa_T", est=float(ka - kb), s=a - b, mes=MES_KT, n=int(len(a))))
        per_seed[sd] = dict(status="undefined: kappa_T undefined for an arm") if tests is None else dict(status="done", tests=classify(tests))
    out = dict(per_seed=per_seed, family="per seed Holm over {GHIER-GLAT, GHIER-GNOISE} on kappa_T; MES 0.10; min over seeds")
    if all(v.get("status") == "done" for v in per_seed.values()):
        names = [t["name"] for t in per_seed[SEEDS[0]]["tests"]]
        cls = {nm: min_over_seeds([next(t["class"] for t in per_seed[sd]["tests"] if t["name"] == nm) for sd in SEEDS]) for nm in names}
        words = dict(supported="hierarchy coordinates more", equivalent="the comparator coordinates as well",
                     harmful="the comparator coordinates more", inconclusive="inconclusive")
        out["min_over_seeds"] = cls
        out["verdicts"] = {nm: words[c] for nm, c in cls.items()}
    else:
        out["verdicts"] = "incomplete"
    return out


def comparison_table(S, std):
    """question 2 alongside question 1: coordination next to precision, diversity, coverage, appearance (per arm)."""
    rows = {}
    for name, x in S.items():
        d = std.get(name)
        row = dict(dev2=d if d is not None else "incomplete")
        if x is not None:
            a = x["cv"]["all"]
            co, sp = a["coordination_all_samples"], a["supporting"]
            row.update(kappa_T=co["kappa_T"], D_T=co["D_T"], kappa_T_measured_only=a["coordination_measured_only"]["kappa_T"],
                       pre_contact_abs_error_px=sp["pre_contact_abs_error_px"]["mean"], strict_v21_valid_rate=sp["strict_v21_valid_rate"],
                       unmeasured_rate=a["missingness"]["unmeasured_rate_nested"], broad_excess_tv=sp["broad_class_excess_tv_vs_law"],
                       appearance_target_between_S_share=sp["appearance"]["target"]["nested_between_S_share"],
                       legal_after_S_change=sp["pre_contact_legal_2.5px"]["legal_after_S_change_given_legal"])
        else:
            row["phase3"] = "incomplete"
        rows[name] = row
    return rows


def paired_descriptive(S, I):
    """G-HIER minus each comparator at each seed, paired over the same contexts (descriptive; no family)."""
    out = {}
    for k, sd in enumerate(SEEDS):
        x = S.get(ARMS["GHIER"][k])
        for comp in ("GLAT", "GNOISE"):
            y = S.get(ARMS[comp][k])
            key = f"GHIER_s{sd} - {comp}_s{sd}"
            if x is None or y is None:
                out[key] = "incomplete"; continue
            r = {}
            for tag, path in DESCRIPTIVE_DIFFS.items():
                fx, fy = _get(x, path), _get(y, path)
                r[tag] = (fx - fy) if (fx is not None and fy is not None) else None
            out[key] = r
    return out


DESCRIPTIVE_DIFFS = {
    "kappa_T (point; the test is H3-T3)": ("cv", "all", "coordination_all_samples", "kappa_T", "est"),
    "D_T diversity": ("cv", "all", "coordination_all_samples", "D_T", "est"),
    "kappa_T measured only": ("cv", "all", "coordination_measured_only", "kappa_T", "est"),
    "kappa_T separated subset": ("cv", "separated", "coordination_all_samples", "kappa_T", "est"),
    "pre-contact abs error px (lower is better)": ("cv", "all", "supporting", "pre_contact_abs_error_px", "mean", "est"),
    "unmeasured rate": ("cv", "all", "missingness", "unmeasured_rate_nested"),
    "strict v2.1 valid rate": ("cv", "all", "supporting", "strict_v21_valid_rate"),
    "broad excess TV (lower is better)": ("cv", "all", "supporting", "broad_class_excess_tv_vs_law"),
    "appearance target between-S share": ("cv", "all", "supporting", "appearance", "target", "nested_between_S_share", "est"),
    "legal after S change": ("cv", "all", "supporting", "pre_contact_legal_2.5px", "legal_after_S_change_given_legal"),
}


def _get(x, path):
    for p in path:
        if not isinstance(x, dict) or p not in x:
            return None
        x = x[p]
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def compute_report():
    """actual training GPU-hours per generator (ledger wall time; jobs shared the GPU, so these are upper bounds on
    compute) and the preregistered nominal ratio."""
    def hours(path, name):
        if not os.path.exists(path):
            return None
        d = json.load(open(path, encoding="utf-8"))
        h = [j["hours"] for j in d["jobs"] if j["label"] == f"S3 generator {name}"]
        return float(sum(h)) if h else None
    led = os.path.join(C.RES3, "gpu_ledger.json")
    out = {n: hours(led, n) for n in ("GHIER_s41", "GNOISE_s40", "GNOISE_s41", "GLAT_s40", "GLAT_s41")}
    out["GHIER_s40"] = "trained in Study 2 (runs/s2/gen_A_ovr; Study 2 ledger)"
    out["nominal"] = ("PREREG.md: G-NOISE at 240k videos uses 2.33x G-HIER's training compute (it chooses nu with extra "
                      "forwards); every G-HIER vs G-NOISE claim is an equal-STEP claim")
    out["note"] = "wall-hours with up to 3 jobs sharing one GPU; not a FLOP count"
    return out


# ------------------------------------------------------------------------------------------------------------ main
def build_sets(pool, n=256):
    sep, why = T.separated_context_only(pool.state4[:n], pool.target[:n], pool.t_star[:n])
    sets = dict(all=(np.ones(n, bool), boot_I(n, 12345)), separated=(sep, None))
    sets["separated"] = (sep, boot_I(int(sep.sum()), 23456))
    info = dict(separated_contexts=int(sep.sum()), reasons={T.SEP_REASONS[k]: int((why == k).sum()) for k in range(3)})
    return sets, info


def analyse(S, std, sets_info):
    import s3_analyze as A3
    return dict(H3_T1=h3_t1(S), H3_T3=h3_t3(S, A3.classify, A3.min_over_seeds), comparison_table=comparison_table(S, std),
                paired_descriptive=paired_descriptive(S, None), separated=sets_info)


def strip(S):
    for v in S.values():
        if isinstance(v, dict):
            for tr in ("cv", "legal"):
                v.get(tr, {}).pop("_kt", None)
    return S


def write(out, p):
    out = clean(out)
    json.dump(out, open(p + ".tmp", "w", encoding="utf-8"), indent=1, allow_nan=False)
    os.replace(p + ".tmp", p)
    print("written", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", default="")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit("run study3/tests/test_s3a_analyze.py")
    import simevents as SE
    import s3_analyze as A3
    pool = SE.p3_pool("dev3ev" if a.check else "dev3t")
    lawv = np.array([T.law(pool, i)["v"].var(0).sum() for i in range(256)])
    sets, info = build_sets(pool)
    if a.check:
        F = load_arm(os.path.join(C.RUNS3, "eval", a.check), pool, os.path.join(C.RUNS3, "amend_cache", a.check))
        S = {a.check: arm_summary(F, lawv, sets)}
        out = dict(status=f"CODE CHECK on {a.check} (dev3ev; exploratory, already observed); revision 2 estimators",
                   separated=info, summary=strip(S))
        write(out, os.path.join(C.RES3, "amend", f"s3a_check_{a.check}.json"))
        return
    S = {}
    for name in sum(ARMS.values(), ()) + EXPL:
        d = os.path.join(C.RUNS3, "eval", f"{name}__dev3t")
        F = load_arm(d, pool, os.path.join(C.RUNS3, "amend_cache", f"{name}__dev3t"))
        S[name] = arm_summary(F, lawv, sets) if F is not None else None
    A3.SMOKE = False
    std = {n: A3._std_summary(n) for n in S}
    std = {n: (v if isinstance(v, dict) else None) for n, v in std.items()}
    out = dict(status="S3-A mechanical analysis (revision 2)", pool="dev3t", law_var_mean=float(lawv.mean()),
               **analyse(S, std, info), compute=compute_report(), summary=strip(S))
    write(out, os.path.join(C.RES3, "s3a_analysis.json"))


if __name__ == "__main__":
    main()
