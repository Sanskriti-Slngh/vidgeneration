"""PPL-2 Stage II / III / IV analysis (PROTOCOL_PPL2.md §1.2, §4, §6.2), applied mechanically. CPU only.
Written and committed before any Stage II evaluation output existed (dry-run on the SMOKE_C0 implementation outputs).
-> results/s3/ppl2/p2_analysis.json      usage: venv python rncm/study3/ppl2/p2_analyze.py
Missing items are reported as "not run" (never imputed)."""
import json, os, sys, time
import numpy as np
import torch

import p2_analyze as A
P, C = A.P, A.C
ci, boot_idx, boot_mean, boot_ratio, p_greater, holm = A.ci, A.boot_idx, A.boot_mean, A.boot_ratio, A.p_greater, A.holm
NS = A.NS
EDIR = lambda a: A.EDIR(a)                                         # noqa: E731  (looked up at call time: dry-run hook)
E3D = lambda d: os.path.join(A.EVAL3, d)                           # noqa: E731
E3NAME = lambda a, s: f"P2_{a}_s{s}__dev3t"                        # noqa: E731  (eval3 dir of a PPL-2 arm; dry-run hook)
CAT = ("C0", "CA", "CB", "CAB")
PLAN_ARMS = CAT + ("LAT40", "DP")
MARGIN = 0.05
OUT = os.path.join(P.RES, "p2_analysis.json")
DRY_RUN = None                   # set only by the implementation dry run (stand-in files); None in the real analysis


def src(arm):
    return arm


def est(v):
    return dict(est=v[0], ci95=ci(v[1]))


def diff(a, b):
    return (a[0] - b[0], a[1] - b[1])


# ------------------------------------------------------------------------------------------------ quality
def quality(seed, ev):
    """arm -> metric -> (estimate, bootstrap replicates); shared index matrices (val 2,048; COV 256) per seed."""
    Iv, Ic = boot_idx(2048, 1000 + seed), boot_idx(256, 2000 + seed)
    names = ["GLAT", "GLAT_ORACLE", "GLAT_SHUF", "GHIER", "GFLAT"] + list(PLAN_ARMS)
    names += [f"{a}_ORACLE" for a in CAT + ("LAT40",)] + [f"{a}_SHUF" for a in CAT + ("LAT40",)]
    names += [f"{a}_slot" for a in CAT] + [f"{a}_T07" for a in CAT + ("LAT40", "DP")]
    Q = {}
    for n in names:
        x = A.load_std(n, seed, ev, need_frames=(n != "GHIER"))           # GFLAT s41: runs/s3/eval/P2_GFLAT_s41__dev3t
        if x is None:
            continue
        q = {m: boot_mean(v, Iv) for m, v in A.val_arrays(x).items()}
        ca = A.cov_arrays(x)
        if ca:
            q["cov_over_ceiling"] = boot_ratio(*ca["cov"], Ic)
            q["spread_ratio"] = boot_ratio(*ca["spread"], Ic)
        Q[n] = q
    return Q


def primary_family(Q):
    """P1..P6 (protocol §1.2) for one seed -> list of tests (est, p, ci)."""
    T = []
    have = lambda *a: all(x in Q for x in a)                                          # noqa: E731
    pr = lambda a: Q[a]["precision"]                                                  # noqa: E731
    cv = lambda a: Q[a]["cov_over_ceiling"]                                           # noqa: E731
    if have(*CAT):
        Am = (0.5 * (pr("CA")[0] - pr("C0")[0] + pr("CAB")[0] - pr("CB")[0]), 0.5 * (pr("CA")[1] - pr("C0")[1] + pr("CAB")[1] - pr("CB")[1]))
        Bm = (0.5 * (pr("CB")[0] - pr("C0")[0] + pr("CAB")[0] - pr("CA")[0]), 0.5 * (pr("CB")[1] - pr("C0")[1] + pr("CAB")[1] - pr("CA")[1]))
        T.append(dict(name="P1 A main effect (precision)", est=Am[0], ci95=ci(Am[1]), null=0.0, p=p_greater(Am[1], 0.0), effect=True))
        T.append(dict(name="P2 B main effect (precision)", est=Bm[0], ci95=ci(Bm[1]), null=0.0, p=p_greater(Bm[1], 0.0), effect=True))
    for base in ("GFLAT", "GHIER"):
        for m, f in (("precision", pr), ("cov_over_ceiling", cv)):
            if have("CAB", base) and m in Q[base]:
                d = diff(f("CAB"), f(base))
                T.append(dict(name=f"CAB - {base} ({m}) non-inferiority", est=d[0], ci95=ci(d[1]), null=-MARGIN, p=p_greater(d[1], -MARGIN), effect=False))
    if T:
        rej = holm(np.array([t["p"] for t in T]))
        for t, r in zip(T, rej):
            t["holm_rejected"] = bool(r)
    return T


def secondary(Q):
    S = {}
    pr = lambda a: Q[a]["precision"]                                                  # noqa: E731
    if all(a in Q for a in CAT):
        for m in ("precision", "cov_over_ceiling", "idn_failure", "pos_err_true_px"):
            if all(m in Q[a] for a in CAT):
                g = lambda a: Q[a][m]                                                  # noqa: E731
                inter = ((g("CAB")[0] - g("CB")[0]) - (g("CA")[0] - g("C0")[0]), (g("CAB")[1] - g("CB")[1]) - (g("CA")[1] - g("C0")[1]))
                Am = (0.5 * (g("CA")[0] - g("C0")[0] + g("CAB")[0] - g("CB")[0]), 0.5 * (g("CA")[1] - g("C0")[1] + g("CAB")[1] - g("CB")[1]))
                Bm = (0.5 * (g("CB")[0] - g("C0")[0] + g("CAB")[0] - g("CA")[0]), 0.5 * (g("CB")[1] - g("C0")[1] + g("CAB")[1] - g("CA")[1]))
                S[f"A_main_{m}"], S[f"B_main_{m}"], S[f"interaction_{m}"] = est(Am), est(Bm), est(inter)
    for nm, a, b in (("recipe LAT40-GLAT", "LAT40", "GLAT"), ("posterior type C0-LAT40", "C0", "LAT40"), ("CA-GFLAT", "CA", "GFLAT"),
                     ("CA-GHIER", "CA", "GHIER"), ("CAB-CA", "CAB", "CA"), ("DP-GLAT", "DP", "GLAT"), ("CAB-DP", "CAB", "DP"), ("CA-DP", "CA", "DP"),
                     ("GFLAT-GHIER", "GFLAT", "GHIER")):
        if a in Q and b in Q:
            for m in ("precision", "cov_over_ceiling"):
                if m in Q[a] and m in Q[b]:
                    S[f"{nm} ({m})"] = est(diff(Q[a][m], Q[b][m]))
    return S


def gaps(Q, seed):
    out = {}
    if "GLAT" not in Q or "GLAT_ORACLE" not in Q:
        return "G-LAT references missing"
    P0, O0 = Q["GLAT"]["precision"], Q["GLAT_ORACLE"]["precision"]
    for a in PLAN_ARMS:
        if a not in Q:
            continue
        X = Q[a]["precision"]
        r = dict(prior_precision=est(X), reference_gap_closure=dict(est=(X[0] - P0[0]) / (O0[0] - P0[0]), ci95=ci((X[1] - P0[1]) / (O0[1] - P0[1]))))
        oa = f"{a}_ORACLE" if a != "DP" else "GLAT_ORACLE"
        if oa in Q:
            O = Q[oa]["precision"]
            r["oracle_precision"] = est(O)
            r["within_model_gap"] = est(diff(O, X))
            r["within_model_gap_ratio_to_glat"] = (O[0] - X[0]) / (O0[0] - P0[0])
            r["oracle_minus_glat_oracle"] = est(diff(O, O0))
        out[a] = r
    out["_reference"] = dict(glat_prior=est(P0), glat_oracle=est(O0))
    return out


# ------------------------------------------------------------------------------------------------ conditional diagnostic
def cond(seed):
    out = {}
    for a in PLAN_ARMS + ("GLAT",):
        s = src(a)
        try:
            VALID = A.valid_plans(s, seed)
            pc, _ = A.plans_cov(s, seed)
        except FileNotFoundError:
            out[a] = "not run"; continue
        blk = dict(plan_stats=A.plan_stats(pc[:, :8], VALID, seed), within_context_diversity=float(A.pairwise_within(pc).mean()),
                   pooled_prior=A.ent_live(pc), pooled_valid=A.ent_live(VALID))
        # decoded sets (COV contexts x 16)
        if s in ("GLAT", "DP"):
            d = os.path.join(P.F2RUNS, f"P3_s{seed}")
            files = dict(VALID=os.path.join(d, "score_VALID.npz"), OTHER=os.path.join(d, "score_OTHER.npz"), RECOMB=os.path.join(d, "score_RECOMB.npz"),
                         PRIOR=os.path.join(d, "score_PRIOR_par4_T1.npz") if s == "GLAT" else os.path.join(EDIR(f"DP_s{seed}"), "cond", "score_PRIOR.npz"))
            # (the realizer and posterior of DP are G-LAT's: VALID / OTHER / RECOMB decoded sets are F2's; PRIOR is DP's own)
        else:
            d = os.path.join(EDIR(f"{s}_s{seed}"), "cond")
            files = {t: os.path.join(d, f"score_{t}.npz") for t in ("VALID", "OTHER", "RECOMB", "PRIOR")}
        I = boot_idx(256, 21 + seed)
        dec, ps = {}, {}
        for t, f in files.items():
            if not os.path.exists(f):
                continue
            z = dict(np.load(f))
            p = 1 - z["cov_ill"].astype(float)
            ok = np.isfinite(z["cov_cov"]) & np.isfinite(z["cov_cov_ceiling_ctx"])
            ps[t] = p
            dec[t] = dict(precision=dict(est=float(p.mean()), ci95=ci(p[I].mean(1))), cov_over_ceiling=float(z["cov_cov"][ok].mean() / z["cov_cov_ceiling_ctx"][ok].mean()),
                          spread_ratio=float(np.nanmean(z["cov_spread_model"]) / np.nanmean(z["cov_spread_sim"])))
        con = {}
        for x, y in (("VALID", "RECOMB"), ("VALID", "PRIOR"), ("VALID", "OTHER"), ("RECOMB", "PRIOR"), ("PRIOR", "OTHER")):
            if x in ps and y in ps:
                dd = ps[x] - ps[y]
                con[f"{x}-{y}"] = dict(est=float(dd.mean()), ci95=ci(dd[I].mean(1)))
        if "VALID" in ps and "RECOMB" in ps and "PRIOR" in ps:
            g = ps["VALID"].mean() - ps["PRIOR"].mean()
            con["RECOMB_share_of_prior_gap_recovered"] = float((ps["RECOMB"].mean() - ps["PRIOR"].mean()) / g) if g != 0 else None
        blk.update(decoded=dec, decoded_contrasts=con)
        # per-slot (realizer-free): distinct codes across the 16 valid futures of a context
        blk["per_slot_distinct_codes_across_16_futures"] = [float(np.mean([len(np.unique(VALID[i, :, j])) for i in range(256)])) for j in range(NS)]
        out[a] = blk
    return out


# ------------------------------------------------------------------------------------------------ context use, info, kappa_T
def ctxuse(seed):
    out = {}
    for a in PLAN_ARMS + ("GLAT",):
        p = os.path.join(EDIR(f"{src(a)}_s{seed}"), "ctxuse.json")
        if not os.path.exists(p):
            out[a] = "not run"; continue
        r = json.load(open(p, encoding="utf-8"))
        vt = r["valid_tokens"]
        m0 = vt["random_m0"]
        ignores = abs(m0["delta_ce"]) < 0.05 and m0["kl"] < 0.05
        out[a] = dict(table={k: {kk: v[kk] for kk in ("ce_correct", "ce_shuffled", "delta_ce", "kl", "tv")} for k, v in vt.items()},
                      per_slot_delta_ce_m0_random=list(np.array(vt["random_m0"]["per_slot"]["ce_shuffled"]) - np.array(vt["random_m0"]["per_slot"]["ce_correct"])),
                      per_slot_delta_ce_m0_slot=list(np.array(vt["slot_m0"]["per_slot"]["ce_shuffled"]) - np.array(vt["slot_m0"]["per_slot"]["ce_correct"])),
                      plan_agreement={o: {kk: v[kk] for kk in v if not kk.startswith("per_slot")} for o, v in r["plan_agreement"].items()},
                      context_only_rate_nats=r.get("context_only_rate_nats"), posterior_entropy_nats=r.get("posterior_entropy_nats"),
                      posterior_maxp=r.get("posterior_maxp"), kappa=r.get("kappa"),
                      reading_m0="ignores the context (|dCE| < 0.05 nats and KL < 0.05 at m = 0)" if ignores else
                      ("uses the context incorrectly (dCE <= 0)" if m0["delta_ce"] <= 0 else "uses the context (dCE > 0 at m = 0)"),
                      reliance_on_plan_tokens=dict(ce_m0=m0["ce_correct"], ce_m8=vt["random_m8"]["ce_correct"], delta_ce_m0=m0["delta_ce"], delta_ce_m8=vt["random_m8"]["delta_ce"]))
    return out


def pathway(arm, seed):
    """posterior gain (PROTOCOL_PPL2.md §4.1; eval_p2.posterior_gain, dev2 val 1,024 contexts). DP shares G-LAT's."""
    p = os.path.join(EDIR(f"{'GLAT' if arm == 'DP' else arm}_s{seed}"), "pgain.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def coordination_all(seed):
    """kappa_T via s3a_analyze (cv tracker, all contexts, all samples); paired differences vs G-LAT on the shared index."""
    try:
        import simevents as SE
        import s3a_analyze as SA
    except Exception as e:                                           # pragma: no cover
        return dict(status=f"not computed: {e}")
    pool = SE.p3_pool("dev3t")
    E = A.EVAL3
    lawv = np.array([SA.T.law(pool, i)["v"].var(0).sum() for i in range(256)])
    sets, _ = SA.build_sets(pool)
    sets = dict(all=sets["all"])
    dirs = dict(GLAT=f"GLAT_s{seed}__dev3t", GHIER=f"GHIER_s{seed}__dev3t", GFLAT=f"P2_GFLAT_s{seed}__dev3t")
    for a in CAT + ("LAT40", "DP"):
        dirs[a] = E3NAME(a, seed)
    S, KT = {}, {}
    for a, dn in dirs.items():
        ed = os.path.join(E, dn)
        cache = os.path.join(C.RUNS3, "amend_cache", dn) if a in ("GLAT", "GHIER") else os.path.join(P.RUNS, "amend_cache", dn)
        try:
            F = SA.load_arm(ed, pool, cache)
        except FileNotFoundError:
            F = None
        if F is None:
            S[a] = "not run"; continue
        try:
            s = SA.arm_summary(F, lawv, sets)
        except Exception as e:                                     # malformed item: reported, never imputed
            S[a] = f"error: {type(e).__name__}: {e}"; continue
        co = s["cv"]["all"]["coordination_all_samples"]
        S[a] = dict(kappa_T=co["kappa_T"], D_T=co["D_T"], between_share=co["between_share"], design_check_shared_S=s["design_check_shared_S"])
        KT[a] = s["cv"]["_kt"]
    con = {}
    for a in KT:
        if a != "GLAT" and "GLAT" in KT and KT[a] is not None and KT["GLAT"] is not None:
            d = KT[a] - KT["GLAT"]
            con[f"{a}-GLAT"] = dict(est=S[a]["kappa_T"]["est"] - S["GLAT"]["kappa_T"]["est"], ci95=ci(d))
    return dict(per_arm=S, vs_glat=con)


# ------------------------------------------------------------------------------------------------ ordering / prefixes
def ordering(seed, Q):
    out = {}
    for a in CAT:
        r = {}
        if a in Q and f"{a}_slot" in Q:
            r["slot_minus_random_inference_precision"] = est(diff(Q[f"{a}_slot"]["precision"], Q[a]["precision"]))
            r["slot_minus_random_inference_cov"] = est(diff(Q[f"{a}_slot"]["cov_over_ceiling"], Q[a]["cov_over_ceiling"]))
        d = os.path.join(EDIR(f"{src(a)}_s{seed}"), "prefix")
        if os.path.exists(os.path.join(d, "ce.json")):
            r["realization_ce_gain"] = json.load(open(os.path.join(d, "ce.json")))["gain_vs_m0"]
        dec = {}
        for kind in ("ORACLE_first", "ORACLE_rand", "PRIOR_slot", "PRIOR_random"):
            for m in (1, 2, 4, 8):
                z = os.path.join(d, f"{kind}{m}", "fwd2.npz")
                if os.path.exists(z):
                    dec[f"{kind}{m}"] = 1 - dict(np.load(z))["val_ill"].astype(float)
        I = boot_idx(min([len(v) for v in dec.values()] or [1]), 3000 + seed)
        r["prefix_precision"] = {k: dict(est=float(v.mean()), ci95=ci(v[I].mean(1))) for k, v in dec.items()}
        for m in (1, 2, 4, 8):
            for x, y, nm in ((f"ORACLE_first{m}", f"ORACLE_rand{m}", f"oracle_first_minus_rand_m{m}"), (f"PRIOR_slot{m}", f"PRIOR_random{m}", f"prior_slot_minus_random_m{m}")):
                if x in dec and y in dec:
                    dd = dec[x] - dec[y]
                    r[nm] = dict(est=float(dd.mean()), ci95=ci(dd[I].mean(1)))
        out[a] = r
    # in-distribution comparison: B arms' first-m vs the non-B partners' first-m (CB vs C0, CAB vs CA)
    for b, nb in (("CB", "C0"), ("CAB", "CA")):
        for m in (1, 2, 4, 8):
            for kind in ("ORACLE_first", "PRIOR_slot"):
                fb = os.path.join(EDIR(f"{src(b)}_s{seed}"), "prefix", f"{kind}{m}", "fwd2.npz")
                fn = os.path.join(EDIR(f"{src(nb)}_s{seed}"), "prefix", f"{kind}{m}", "fwd2.npz")
                if os.path.exists(fb) and os.path.exists(fn):
                    xb, xn = 1 - dict(np.load(fb))["val_ill"].astype(float), 1 - dict(np.load(fn))["val_ill"].astype(float)
                    I = boot_idx(len(xb), 3100 + seed)
                    out[f"{b}-{nb} {kind}{m}"] = dict(est=float((xb - xn).mean()), ci95=ci((xb - xn)[I].mean(1)))
    for a in ("GLAT", "LAT40"):
        p = os.path.join(EDIR(f"{src(a)}_s{seed}"), "prefix", "ce.json")
        if os.path.exists(p):
            out[f"{a}_realization_ce_gain"] = json.load(open(p))["gain_vs_m0"]
    return out


# ------------------------------------------------------------------------------------------------ cost
def cost(seed):
    out = {}
    led = json.load(open(P.LEDGER_P2, encoding="utf-8"))["jobs"]
    for a in PLAN_ARMS + ("GFLAT",):
        nm = f"{a}_s{seed}"
        logp = os.path.join(P.RUNS, f"gen_{nm}", "log.jsonl") if a != "GFLAT" else os.path.join(C.RUNS3, f"gen_GFLAT_s{seed}", "log.jsonl")
        r = {}
        if os.path.exists(logp):
            rows = [json.loads(l) for l in open(logp) if l.strip()]
            tr = [x for x in rows if "step" in x]
            if tr:
                r.update(final_step=tr[-1]["step"], wall_sec=tr[-1]["sec"], compute_units=tr[-1]["units"])
                last = tr[-10:]
                for k in ("rate_nats", "rate_fb_share", "q_entropy", "kappa", "mi_batch", "live_latent", "loss_prior", "loss_s"):
                    vals = [x[k] for x in last if k in x]
                    if vals:
                        r[f"train_last10_{k}"] = float(np.mean(vals))
        r["ledger_job_hours"] = float(sum(j["hours"] for j in led if j["label"] == f"PPL2 train {nm}"))
        lat = os.path.join(EDIR(f"{src(a)}_s{seed}"), "latency.json")
        if os.path.exists(lat):
            r["latency_sec_per_batch_256"] = {k: v["median"] for k, v in json.load(open(lat))["sec_per_batch_256"].items()}
        out[a] = r
    return out


# ------------------------------------------------------------------------------------------------ readings (§6.2)
def readings(per_seed):
    fam = {s: {t["name"]: t for t in per_seed[s]["primary_family"]} for s in per_seed if isinstance(per_seed[s], dict)}
    if len(fam) < 2:
        return "incomplete: both seeds required"
    def found(name, effect):
        ok = all(name in fam[s] and fam[s][name]["holm_rejected"] for s in fam)
        if effect:
            ok = ok and all(fam[s][name]["est"] >= MARGIN for s in fam)
        return ok
    P1, P2 = found("P1 A main effect (precision)", True), found("P2 B main effect (precision)", True)
    ni = [n for n in next(iter(fam.values())) if "non-inferiority" in n]
    P36 = bool(ni) and len(ni) == 4 and all(found(n, False) for n in ni)
    out = dict(P1_found=P1, P2_found=P2, P3_P6_all_hold=P36, P3_P6_each={n: found(n, False) for n in ni})
    if P1 and P36:
        out["reading_A"] = "the architectural claim holds"
    elif P1:
        out["reading_A"] = "partial: A improves PRIOR precision but CAB does not reach both baselines (gap closed and rate reported)"
    else:
        closes = []
        for s, x in per_seed.items():
            g = x.get("gaps", {})
            for a in ("C0", "LAT40"):
                if isinstance(g, dict) and a in g and g[a]["reference_gap_closure"]["est"] >= 0.5:
                    closes.append(f"{a} {s}")
        out["reading_A"] = ("recipe or posterior type, not encoder-side predictability (" + ", ".join(closes) + ")") if closes else \
            "the rate objective is not sufficient; compared with DP (Stage I)"
    out["reading_B"] = "inspect the ordering block for a learned order" if P2 else "ordering adds nothing at the level of precision; the ordering block is still reported"
    return out


def flags(per_seed):
    out = {}
    for s, x in per_seed.items():
        if not isinstance(x, dict):
            continue
        f = {}
        pg_glat = (x.get("pathway", {}).get("GLAT") or {}).get("posterior_gain")
        kt = x.get("coordination", {}).get("per_arm", {})
        kt_glat = kt.get("GLAT", {}).get("kappa_T", {}).get("est") if isinstance(kt.get("GLAT"), dict) else None
        for a in PLAN_ARMS:
            g = x.get("gaps", {}).get(a) if isinstance(x.get("gaps"), dict) else None
            pw = x.get("pathway", {}).get(a) or {}
            cd = x.get("cond", {}).get(a) if isinstance(x.get("cond", {}).get(a), dict) else {}
            cg = x.get("cond", {}).get("GLAT") if isinstance(x.get("cond", {}).get("GLAT"), dict) else {}
            r = {}
            if g and "oracle_precision" in g:
                r["oracle_below_glat_oracle_minus_0_05"] = g["oracle_precision"]["est"] < x["gaps"]["_reference"]["glat_oracle"]["est"] - MARGIN
            try:
                r["valid_cov_below_glat_valid_minus_0_05"] = cd["decoded"]["VALID"]["cov_over_ceiling"] < cg["decoded"]["VALID"]["cov_over_ceiling"] - MARGIN
            except (KeyError, TypeError):
                pass
            if pw.get("posterior_gain") is not None:
                r["collapse_posterior_gain_lt_0_05"] = pw["posterior_gain"] < 0.05
                if pg_glat:
                    r["posterior_gain_below_half_glat"] = pw["posterior_gain"] < 0.5 * pg_glat
            if isinstance(kt.get(a), dict) and kt_glat is not None:
                r["collapse_kappa_T_below_glat_minus_0_05"] = kt[a]["kappa_T"]["est"] < kt_glat - MARGIN
            for nm, keys in (("information_discard_flag", ("oracle_below_glat_oracle_minus_0_05", "valid_cov_below_glat_valid_minus_0_05", "posterior_gain_below_half_glat")),
                             ("collapse_rule", ("collapse_posterior_gain_lt_0_05", "collapse_kappa_T_below_glat_minus_0_05"))):
                got = [k for k in keys if k in r]
                if any(r[k] for k in got):
                    r[nm] = True
                elif len(got) == len(keys):
                    r[nm] = False
                else:
                    r[nm] = None
                    r[nm + "_missing_inputs"] = [k for k in keys if k not in r]
            f[a] = r
        out[s] = f
    return out


def main():
    ev = C.dev2()
    per = {}
    for seed in P.SEEDS:
        t = time.time()
        Q = quality(seed, ev)
        pw = {a: pathway(a, seed) for a in PLAN_ARMS + ("GLAT",)}
        per[f"s{seed}"] = dict(quality={a: {m: est(v) for m, v in q.items()} for a, q in Q.items()}, primary_family=primary_family(Q),
                               secondary=secondary(Q), gaps=gaps(Q, seed), cond=cond(seed), context_use=ctxuse(seed),
                               pathway=pw,
                               coordination=coordination_all(seed), ordering=ordering(seed, Q), cost=cost(seed),
                               missing=[a for a in ["GLAT", "GLAT_ORACLE", "GHIER", "GFLAT"] + list(PLAN_ARMS) if a not in Q], sec=None)
        per[f"s{seed}"]["sec"] = time.time() - t
    out = dict(per_seed=per, readings=readings(per), flags=flags(per), protocol="PROTOCOL_PPL2.md", dry_run=DRY_RUN,
               beta_selection=json.load(open(os.path.join(P.RES, "beta_selection.json"))) if os.path.exists(os.path.join(P.RES, "beta_selection.json")) else None,
               stage1=json.load(open(os.path.join(P.RES, "stage1_readout.json"))).get("reading") if os.path.exists(os.path.join(P.RES, "stage1_readout.json")) else None,
               ledger_total_h=C.ledger.total(), at=time.strftime("%Y-%m-%d %H:%M:%S"))
    A.write(out, OUT)
    return out
