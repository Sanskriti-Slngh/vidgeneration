"""Analysis of the §12 experiments (PROTOCOL_HRC.md §12.7 A-D, §12.9 two dimensions and organization Q1-Q3).
EXPLORATORY; CPU only. Decision rules are applied exactly as preregistered in §12.7 / §12.9; nothing here changes a §4 /
§11 threshold or verdict. Inputs: runs/hrc/eval/{HRCe2_s*, HRCe2_s*_at7059, GFLATardm_s*, GFLATardm_s*_at3750, HRCv2x_s*,
GFLAT/GHIER_s*_at3750}, the frozen baselines' per-video files, results/hrc/diag, results/hrc/probes.
-> results/hrc/exp12_analysis.json"""
import json, os, sys, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import hrc_common as H  # noqa: E402
import hrc_analyze as A  # noqa: E402
A.H = H                                                     # hrc_analyze binds H in its main()

OUT = os.path.join(H.RES, "exp12_analysis.json")
EV = os.path.join(H.RUNS, "eval")
MARGIN = 0.03
GFLOPS_ROW = dict(HRC=56.00534528, FLAT=53.008384)          # results/hrc/cost_cpu.json (training GFLOPs per row-step)
VIDEO_ROWS = dict(HRC=17, FLAT=32)                          # direct video-reconstruction rows per step (§12.2)
NBOOT, NPERM = 2000, 1000


def pv(path):
    return A.load_pv(path)


def legal_vref(p):
    return dict(LEGAL=float(1 - p["ill"].mean()), VREF=float(p["vref"].mean()))


def diff(a, b):
    return dict(LEGAL=A.boot(1 - a["ill"], 1 - b["ill"]), VREF=A.boot(a["vref"], b["vref"]))


def base_final(b, s):
    return pv(os.path.join(H.RUNS, "baselines", f"{b}_s{s}_fwd2_pv.npz"))


def guarded(fn):
    def w(*a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:                                   # noqa: BLE001
            return dict(error=repr(e), tb=traceback.format_exc()[-1200:])
    return w


# ------------------------------------------------------------------------------------------------ A
@guarded
def question_A(seed, ev, e2):
    sup = e2["superiority"]["diffs"]
    v2x = json.load(open(os.path.join(H.RES, "hrc_analysis_HRCv2x.json")))["per_seed"][f"s{seed}"]["superiority"]["diffs"]
    est = lambda d, b, m: d[b][m]["est"]
    closed = all(est(sup, b, m) >= -MARGIN for b in ("GFLAT", "GHIER") for m in ("LEGAL", "VREF"))
    superior = bool(e2["superiority"]["primary_pass_vs_GHIER"])
    narrowed = all(est(sup, "GHIER", m) >= 0.5 * est(v2x, "GHIER", m) for m in ("LEGAL", "VREF"))
    out = dict(levels=e2["superiority"]["levels"], diffs=sup, HRCv2x_diffs_at_7500=v2x,
               gap_shrink_vs_GHIER={m: 1 - est(sup, "GHIER", m) / est(v2x, "GHIER", m) for m in ("LEGAL", "VREF")},
               closed=closed, superior=superior, narrowed=bool(narrowed and not closed))
    # secondary: 120k direct video rows each (E2 @ 7,059 vs baselines @ 3,750)
    e7 = pv(os.path.join(EV, f"HRCe2_s{seed}_at7059", "fwd2_pv.npz"))
    if e7 is not None:
        out["exposure_120k"] = dict(HRCe2_7059=legal_vref(e7))
        for b in ("GFLAT", "GHIER"):
            bp = pv(os.path.join(EV, f"{b}_s{seed}_at3750", "fwd2_pv.npz"))
            out["exposure_120k"][f"{b}_3750"] = legal_vref(bp)
            out["exposure_120k"][f"HRCe2_7059_minus_{b}_3750"] = diff(e7, bp)
    # schedule effect: E2 @ 7,500 vs HRCv2x @ 7,500 (same exposure, different LR phase), curve2 contexts 0..255
    c = {}
    for k in ("prior", "oracle"):
        a = pv(os.path.join(EV, f"HRCe2_s{seed}", f"curve2_07500_{k}_pv.npz"))
        b = pv(os.path.join(EV, f"HRCv2x_s{seed}", f"curve2_07500_{k}_pv.npz"))
        if a is not None and b is not None:
            c[k.upper()] = dict(HRCe2=legal_vref(a), HRCv2x=legal_vref(b), diff=diff(a, b))
    out["schedule_effect_at_7500_256ctx"] = c
    out["verdict"] = "superior" if (closed and superior) else "closed" if closed else "narrowed" if narrowed else "not closed"
    return out


# ------------------------------------------------------------------------------------------------ B
@guarded
def question_B(seed):
    e1 = pv(os.path.join(EV, f"GFLATardm_s{seed}", "fwd2_pv.npz"))
    gf = base_final("GFLAT", seed)
    v2x = pv(os.path.join(EV, f"HRCv2x_s{seed}", "fwd2_pv.npz"))
    d = diff(e1, gf)
    hurt = {m: d[m]["est"] <= -MARGIN and d[m]["ci95"][1] < 0 for m in ("LEGAL", "VREF")}
    helps = {m: d[m]["est"] >= MARGIN and d[m]["ci95"][0] > 0 for m in ("LEGAL", "VREF")}
    small = {m: abs(d[m]["est"]) < MARGIN for m in ("LEGAL", "VREF")}
    L = dict(E1=legal_vref(e1), GFLAT=legal_vref(gf), HRCv2x_PRIOR=legal_vref(v2x))
    share = {m: (L["GFLAT"][m] - L["E1"][m]) / (L["GFLAT"][m] - L["HRCv2x_PRIOR"][m]) for m in ("LEGAL", "VREF")}
    out = dict(levels=L, E1_minus_GFLAT=d, hurts=hurt, helps=helps, small=small, share_of_HRCv2x_gap_to_GFLAT=share)
    npz = os.path.join(EV, f"GFLATardm_s{seed}", "fwd2.npz")
    if os.path.exists(npz):
        z = dict(np.load(npz))
        out["E1_extra"] = dict(IDN=float(np.nanmean(z["val_idn"])) if "val_idn" in z else None,
                               COV_over_ceiling=float(np.nanmean(z["cov_cov"]) / np.nanmean(z["cov_cov_ceiling_ctx"])))
    e13 = pv(os.path.join(EV, f"GFLATardm_s{seed}_at3750", "fwd2_pv.npz"))
    if e13 is not None:
        b3 = pv(os.path.join(EV, f"GFLAT_s{seed}_at3750", "fwd2_pv.npz"))
        out["at_3750"] = dict(E1=legal_vref(e13), GFLAT=legal_vref(b3), E1_minus_GFLAT=diff(e13, b3))
    return out


def B_verdict(per):
    try:
        hurts = any(all(per[s]["hurts"][m] for s in per) and
                    len({np.sign(per[s]["E1_minus_GFLAT"][m]["est"]) for s in per}) == 1 for m in ("LEGAL", "VREF"))
        helps = all(per[s]["helps"][m] for s in per for m in ("LEGAL", "VREF"))
        small = all(per[s]["small"][m] for s in per for m in ("LEGAL", "VREF"))
    except Exception as e:                                       # noqa: BLE001
        return f"unavailable ({e!r})"
    return "objective hurts" if hurts else "objective helps" if helps else "not responsible" if small else "inconclusive"


# ------------------------------------------------------------------------------------------------ C
def c_quant(a):
    t = a["realization"]["true_shuffled_none"]
    return dict(z1_true_vs_shuffled=t["z1_true_vs_shuffled"]["est"], z2_true_vs_shuffled=t["z2_true_vs_shuffled"]["est"],
                z2_given_z1=t["z2_given_z1"]["est"], T3_pass=not a["emergence"]["T3_flag"], T4_pass=not a["emergence"]["T4_flag"],
                T3=a["emergence"]["T3"], T4=a["emergence"]["T4"])


@guarded
def question_C(seed, e2, e2m):
    q0, q1 = c_quant(e2m), c_quant(e2)
    keys = ("z1_true_vs_shuffled", "z2_true_vs_shuffled", "z2_given_z1")
    rel = {k: (q1[k] - q0[k]) / abs(q0[k]) for k in keys}
    lost = any(q0[t] and not q1[t] for t in ("T3_pass", "T4_pass"))
    strengthens = all(rel[k] >= -0.05 for k in keys) and any(rel[k] >= 0.10 for k in keys) and not lost
    weakens = any(rel[k] < -0.20 for k in keys) or lost
    diag = os.path.join(H.RES, "diag", f"HRCe2_s{seed}_diag.json")
    usage = {}
    if os.path.exists(diag):
        dj = json.load(open(diag))
        for st, r in dj.items():
            if isinstance(r, dict) and "levels" in r:
                usage[st] = {lv: {k: r["levels"][lv].get(k) for k in ("collapse_type", "distinct_codes", "usage_perplexity",
                                                                       "video_dependence_tv", "active_slots", "kl")
                                  if k in r["levels"][lv]} for lv in r["levels"]}
    return dict(step_7059=q0, step_14118=q1, relative_change=rel, T_lost=lost, diag_levels=usage,
                verdict="strengthens" if strengthens else "weakens" if weakens else "stable / mixed")


# ------------------------------------------------------------------------------------------------ D
@guarded
def question_D(seed):
    out = {}
    for tag in ("_at3750", "_at7059", "_final"):
        p = os.path.join(H.RES, "probes", f"HRCe2_s{seed}{tag}.json")
        if not os.path.exists(p):
            out[tag] = dict(missing=p); continue
        j = json.load(open(p))
        fs = j["future_specific"]["deterministic/onehot_both"]
        ib = j["identity_beyond_context"]
        fut_sig = all(fs[t]["p_perm"] < 0.01 for t in ("motion", "final_position"))
        dup = any(ib[f"pooled_context/{sc}"]["p_perm"] < 0.01 for sc in ("ordered", "unordered"))
        out[tag] = dict(future_specific={t: {k: fs[t][k] for k in ("gain", "ci95", "p_perm")} for t in fs},
                        future_specific_soft={t: {k: v for k, v in r.items() if k in ("gain", "ci95", "p_perm")}
                                              for t, r in j["future_specific"]["deterministic/soft_both"].items()},
                        identity_beyond_context={k: {q: v[q] for q in ("gain", "ci95", "p_perm")} for k, v in ib.items()},
                        identity_from_z={k: j["identity"][k] for k in ("deterministic/onehot_both", "deterministic/soft_both")},
                        answer="yes" if (fut_sig and not dup) else "no, future information missing" if not fut_sig
                        else "no, observed information duplicated")
    return out


# ------------------------------------------------------------------------------------------------ organization (§12.9)
def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float); rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def rho_test(u, x, seed=0):
    rng = np.random.default_rng(seed)
    r = spearman(u, x)
    bs = [spearman(u[i], x[i]) for i in (rng.integers(0, len(u), len(u)) for _ in range(NBOOT))]
    null = np.array([spearman(rng.permutation(u), x) for _ in range(NPERM)])
    return dict(rho=r, ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                p_perm=float((1 + (null >= r).sum()) / (1 + NPERM)))


def uncertainty(ev, n):
    sim = ev.sim_samples[:n].numpy().astype(np.float64)                  # (n, 16, 11, 2, 2)
    i, j = np.triu_indices(sim.shape[1], 1)
    return np.sqrt(((sim[:, i] - sim[:, j]) ** 2).sum(-1)).mean((1, 2, 3))


@guarded
def organization(arm, ev, seed=0):
    import torch
    import hrc_probe_v2 as P
    res = torch.load(os.path.join(EV, arm, "lik.pt"), weights_only=False)["res"]
    n = len(res["gain"])
    U = uncertainty(ev, n)
    ndet = ev.det[:n].numpy().sum((1, 2)).astype(float)
    pos = ev.pos[:n].numpy().astype(np.float64)
    X = np.concatenate([U[:, None], ndet[:, None], np.asarray(ev.state4[:n], np.float64).reshape(n, -1), pos[:, 0].reshape(n, -1)], 1)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    g1, g21 = np.asarray(res["gain1"], float), np.asarray(res["gain2_given_1"], float)
    keep = np.asarray(res["gain"], float) > 0
    s = g1[keep] / (g1[keep] + g21[keep])
    gk = np.arange(keep.sum())
    R = P.Ridge(P.kern(X[keep]), gk)
    pred = R.predict(s[:, None])
    r2 = A.r2(s[:, None], pred, gk)
    rng = np.random.default_rng(seed)
    null = np.array([A.r2(sp[:, None], R.predict(sp[:, None]), gk) for sp in (rng.permutation(s) for _ in range(NPERM))])
    q1 = dict(n_videos=int(keep.sum()), coarse_share_quantiles={q: float(np.percentile(s, q)) for q in (10, 25, 50, 75, 90)},
              r2_from_video_properties=float(r2), null_95=float(np.percentile(null, 95)),
              p_perm=float((1 + (null >= r2).sum()) / (1 + NPERM)))
    q1["answer"] = "yes" if (r2 > 0 and q1["p_perm"] < 0.01) else "no"
    q2 = dict(share_fine_adds_nothing=float((g21 <= 0).mean()), rho_U_gain2_given_1=rho_test(U, g21, seed))
    kl2 = np.asarray(res["kl2_slot"], float)
    q3 = dict(rho_U_kl_fine=rho_test(U, kl2.sum(1), seed), rho_U_active_fine_slots=rho_test(U, (kl2 > 0.1).sum(1).astype(float), seed),
              rho_U_kl_coarse=rho_test(U, np.asarray(res["kl1_slot"], float).sum(1), seed))
    return dict(arm=arm, n=n, U_quantiles={q: float(np.percentile(U, q)) for q in (10, 50, 90)}, Q1=q1, Q2=q2, Q3=q3)


# ------------------------------------------------------------------------------------------------ curves (§12.6)
def gpu_sec(arm_dir):
    p = os.path.join(arm_dir, "log.jsonl")
    if not os.path.exists(p):
        return {}
    out = {}
    for line in open(p):
        j = json.loads(line)
        if "step" in j and "sec" in j:
            out[j["step"]] = j["sec"]
    return out


def axes(step, kind, secs):
    near = max([s for s in secs if s <= step], default=None)
    return dict(step=step, direct_video_rows=VIDEO_ROWS[kind] * step, train_PFLOPs=GFLOPS_ROW[kind] * 32 * step / 1e6,
                gpu_sec=secs.get(near) if near is not None else None)


@guarded
def curves(seed):
    out = {}
    for arm, kind in ((f"HRCe2_s{seed}", "HRC"), (f"HRCv2x_s{seed}", "HRC"), (f"GFLATardm_s{seed}", "FLAT")):
        d = os.path.join(EV, arm)
        if not os.path.isdir(d):
            continue
        secs = gpu_sec(H.run_dir(arm))
        rows = A.curve2_block(arm, d)
        for r in rows:
            r.update(axes(r["step"], kind, secs))
        out[arm] = rows
    # baselines: steps 3,750 and 7,500 on the same contexts (0..255) and COV contexts (0..63)
    for b in ("GFLAT", "GHIER"):
        rows = []
        bsecs = gpu_sec(os.path.dirname(H.GFLAT_GEN(seed) if b == "GFLAT" else H.GHIER_GEN[seed]))
        for step, pvp, npz in ((3750, os.path.join(EV, f"{b}_s{seed}_at3750", "fwd2_pv.npz"), os.path.join(EV, f"{b}_s{seed}_at3750", "fwd2.npz")),
                               (7500, os.path.join(H.RUNS, "baselines", f"{b}_s{seed}_fwd2_pv.npz"), os.path.join(H.BASE_FWD2[(b, seed)], "fwd2.npz"))):
            p = pv(pvp)
            if p is None:
                continue
            sub = {k: v[:256] for k, v in p.items()}
            r = dict(PRIOR=A.lev(sub))
            if os.path.exists(npz):
                z = dict(np.load(npz))
                if "val_idn" in z:
                    r["PRIOR"]["IDN"] = float(np.nanmean(z["val_idn"][:256]))
                r["PRIOR_COV_over_ceiling"] = float(np.nanmean(z["cov_cov"][:64]) / np.nanmean(z["cov_cov_ceiling_ctx"][:64]))
            r.update(axes(step, "FLAT", bsecs))
            rows.append(r)
        out[f"{b}_s{seed}"] = rows
    out["note"] = ("contexts 0..255 (LEGAL / VREF / IDN / DET_px) and COV 64 x 16 at every checkpoint; baselines on the same "
                   "context subsets of their 2,048-context fwd2 files; GPU seconds = training-log wall time on a shared GPU")
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    ev = H.C.dev2()
    res = dict(label="EXPLORATORY follow-up experiments (PROTOCOL_HRC.md §12); post hoc with respect to Phase B; the "
                     "preregistered T2 midpoint failure of HRCv2 and every §11 result stand", per_seed={})
    for s in H.SEEDS:
        r = dict(seed=s)
        e2 = guarded(A.analyze_seed)(s, ev, prefix="HRCe2")
        e2m = guarded(A.analyze_seed)(s, ev, prefix="HRCe2", suffix="_at7059")
        r["E2_final_analysis"], r["E2_7059_analysis"] = e2, e2m
        r["A"] = question_A(s, ev, e2) if "error" not in e2 else dict(error=e2["error"])
        r["B"] = question_B(s)
        r["C"] = question_C(s, e2, e2m) if "error" not in e2 and "error" not in e2m else dict(error="analysis unavailable")
        r["D"] = question_D(s)
        r["organization"] = {a: organization(a, ev) for a in (f"HRCv2x_s{s}", f"HRCe2_s{s}_at7059", f"HRCe2_s{s}")}
        r["curves"] = curves(s)
        # §12.9 two dimensions
        try:
            gen_match = all(e2["superiority"]["diffs"]["GFLAT"][m]["est"] >= -MARGIN for m in ("LEGAL", "VREF"))
            t = e2["realization"]["true_shuffled_none"]
            rep = dict(levels_informative=A.ci_pos(t["z1_true_vs_shuffled"]) and A.ci_pos(t["z2_true_vs_shuffled"]),
                       z2_adds=A.ci_pos(t["z2_given_z1"]), distinct_T3_T4=(not e2["emergence"]["T3_flag"]) and (not e2["emergence"]["T4_flag"]),
                       D_yes=r["D"].get("_final", {}).get("answer") == "yes")
            r["two_dimensions"] = dict(generation_matches_GFLAT=bool(gen_match), representation=rep,
                                       representation_learned_hierarchy=bool(all(rep.values())))
        except Exception as e:                                   # noqa: BLE001
            r["two_dimensions"] = dict(error=repr(e))
        res["per_seed"][f"s{s}"] = r
    P_ = res["per_seed"]

    def gs(f):
        out = []
        for sd in H.SEEDS:
            try:
                out.append(f(P_[f"s{sd}"]))
            except Exception:                                    # noqa: BLE001
                out.append(None)
        return out
    try:
        b = B_verdict({sd: P_[f"s{sd}"]["B"] for sd in H.SEEDS}) if all("error" not in P_[f"s{sd}"]["B"] for sd in H.SEEDS) else "unavailable"
    except Exception:                                            # noqa: BLE001
        b = "unavailable"
    res["answers"] = dict(
        A=gs(lambda r: r["A"]["verdict"]), B=b, C=gs(lambda r: r["C"]["verdict"]), D=gs(lambda r: r["D"]["_final"]["answer"]),
        generation_matches_GFLAT=gs(lambda r: r["two_dimensions"]["generation_matches_GFLAT"]),
        representation_learned_hierarchy=gs(lambda r: r["two_dimensions"]["representation_learned_hierarchy"]),
        organization_E2_final={q: gs(lambda r, q=q: r["organization"][f"HRCe2_s{r['seed']}"][q]) for q in ("Q1",)},
    )
    json.dump(res, open(OUT, "w", newline="\n"), indent=1, default=float)
    print("wrote", OUT, json.dumps(res["answers"]), flush=True)


if __name__ == "__main__":
    main()
