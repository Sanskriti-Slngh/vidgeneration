"""Study 3 follow-up F1 analysis (exploratory; PROTOCOL_F1.md). CPU only. Writes results/s3/followup/f1_analysis.json and,
the first time all Phase 2 std items are scored, the Phase 3 branch marker (runs/s3/followup/f1/BRANCH_A or BRANCH_B;
never rewritten afterwards).

Per seed (40, 41), paired over the same dev2 contexts (the same S draw per context in every condition):
  conditions C1..C4 (lat_order.COND); C1 = the existing G-LAT evaluation (runs/s3/eval/GLAT_s4x__dev3t)
  metrics   precision = 1 - ILL (2,048 val contexts), COV / ceiling (256 COV contexts), DET px, IDN failure rate,
            spread ratio (model / simulator, COV contexts); dev3t (64 contexts, when run): kappa_T, D_T, unmeasured
            (> 6 px) rate, pre-contact error
  contrasts C2-C1, C3-C1, C4-C1, order main effect ((C2-C1)+(C4-C3))/2, schedule main effect ((C3-C1)+(C4-C2))/2,
            interaction (C4-C3)-(C2-C1); 95% percentile intervals, 10,000 paired bootstrap resamples over contexts
  reference G-HIER (same contexts and keys; a different model: NOT a controlled comparison)
Branch rule (protocol §5) and Phase 3 diagnostic summaries (protocol §6).
usage: venv python rncm/study3/followup/lat_factorial_analyze.py
"""
import os, sys
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    os.environ.pop("CUDA_VISIBLE_DEVICES")                     # VM pickle crash (eval3.py header); CUDA is never used
import json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402
torch.cuda.is_available = lambda: False
import s3common as C  # noqa: E402
import lat_order as L  # noqa: E402

FU = os.path.join(C.RUNS3, "followup", "f1")
OUT = os.path.join(C.RES3, "followup", "f1_analysis.json")
SEEDS = (40, 41)
NB = 10_000
MARGIN = 0.05
CONTRASTS = {"C2-C1": {2: 1, 1: -1}, "C3-C1": {3: 1, 1: -1}, "C4-C1": {4: 1, 1: -1},
             "order_main": {2: .5, 1: -.5, 4: .5, 3: -.5}, "schedule_main": {3: .5, 1: -.5, 4: .5, 2: -.5},
             "interaction": {4: 1, 3: -1, 2: -1, 1: 1}}


def cdir(seed, tag):
    return os.path.join(FU, f"GLAT_s{seed}_{tag}")


def std_npz(seed, tag):
    if tag == "C1":
        p = os.path.join(C.RUNS3, "eval", f"GLAT_s{seed}__dev3t", "fwd2.npz")
    elif tag == "GHIER":
        p = os.path.join(C.RUNS3, "eval", f"GHIER_s{seed}", "fwd2.npz")
    else:
        p = os.path.join(cdir(seed, tag), "fwd2.npz")
    return dict(np.load(p)) if os.path.exists(p) else None


def std_pt(seed, tag):
    if tag == "C1":
        p = os.path.join(C.RUNS3, "eval", f"GLAT_s{seed}__dev3t", "fwd2.pt")
    elif tag == "GHIER":
        p = os.path.join(C.RUNS3, "eval", f"GHIER_s{seed}", "fwd2.pt")
    else:
        p = os.path.join(cdir(seed, tag), "fwd2.pt")
    return torch.load(p, weights_only=False) if os.path.exists(p) else None


# ------------------------------------------------------------------------------------------------ metrics
METRICS = {   # name -> (kind, numerator key, denominator key or None, direction)
    "precision": ("val", "prec", None, "+"),
    "cov_over_ceiling": ("cov", "cov_cov", "cov_cov_ceiling_ctx", "+"),
    "det_px": ("val", "val_det_px", None, "-"),
    "idn_failure": ("val", "val_idn", None, "-"),
    "spread_ratio": ("cov", "cov_spread_model", "cov_spread_sim", "~1"),
}


def arrays(z):
    z = dict(z)
    z["prec"] = 1 - z["val_ill"].astype(float)
    return z


def stat_samples(zs, key, den, I):
    """zs: tag -> arrays; returns tag -> (point, bootstrap samples) of mean(key) or mean(key)/mean(den)."""
    out = {}
    for t, z in zs.items():
        x = z[key].astype(float)
        if den is None:
            out[t] = (float(x.mean()), x[I].mean(1))
        else:
            d = z[den].astype(float)
            out[t] = (float(x.mean() / d.mean()), x[I].mean(1) / d[I].mean(1))
    return out


def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def compare(zs, tags_for_contrasts=(1, 2, 3, 4), seed=0):
    """zs: tag ("C1".."C4", "GHIER", "ORACLE", "SHUF") -> std arrays. Paired over contexts where every arm is defined."""
    res = {}
    for m, (kind, key, den, direction) in METRICS.items():
        cols = [key] + ([den] if den else [])
        n = len(next(iter(zs.values()))[key])
        ok = np.ones(n, bool)
        for z in zs.values():
            for c in cols:
                ok &= np.isfinite(z[c].astype(float))
        sub = {t: {c: z[c][ok] for c in cols} for t, z in zs.items()}
        rng = np.random.default_rng(1000 + seed + len(m))
        I = rng.integers(0, int(ok.sum()), size=(NB, int(ok.sum())))
        st = stat_samples(sub, key, den, I)
        blk = dict(direction=direction, n_contexts=int(ok.sum()),
                   per_arm={t: dict(est=p, ci95=ci(s)) for t, (p, s) in st.items()})
        con = {}
        for cn, w in CONTRASTS.items():
            if all(f"C{c}" in st for c in w):
                est = sum(wt * st[f"C{c}"][0] for c, wt in w.items())
                smp = sum(wt * st[f"C{c}"][1] for c, wt in w.items())
                con[cn] = dict(est=float(est), ci95=ci(smp))
        for ref in ("GHIER", "ORACLE", "SHUF"):
            if ref in st:
                for c in ("C1", "C4"):
                    if c in st:
                        con[f"{ref}-{c}"] = dict(est=st[ref][0] - st[c][0], ci95=ci(st[ref][1] - st[c][1]))
        if "ORACLE" in st and "SHUF" in st:
            con["ORACLE-SHUF"] = dict(est=st["ORACLE"][0] - st["SHUF"][0], ci95=ci(st["ORACLE"][1] - st["SHUF"][1]))
        blk["contrasts"] = con
        res[m] = blk
    return res


def discordance(zs):
    """same latent draw per context: P(C4 legal & C1 illegal), P(C1 legal & C4 illegal) (and C2 vs C1)."""
    out = {}
    for c in ("C2", "C3", "C4"):
        if c in zs and "C1" in zs:
            a, b = zs[c]["prec"] > 0.5, zs["C1"]["prec"] > 0.5
            out[f"{c}_vs_C1"] = dict(only_variant_legal=float((a & ~b).mean()), only_C1_legal=float((~a & b).mean()),
                                    both_legal=float((a & b).mean()), neither=float((~a & ~b).mean()))
    return out


# ------------------------------------------------------------------------------------------------ design checks
def s_identity(seed):
    rp = os.path.join(cdir(seed, "repro"), "S_c1.pt")
    if not os.path.exists(rp):
        return dict(status="repro not run")
    ref = torch.load(rp, weights_only=False)
    out = {}
    for c in (2, 3, 4):
        p = os.path.join(cdir(seed, f"C{c}"), "sampler_log.pt")
        if not os.path.exists(p):
            out[f"C{c}"] = "not run"; continue
        lg = torch.load(p, weights_only=False)
        S, ss = lg["S"], lg["s_seed"]
        sv = torch.cat([S[i * 256:(i + 1) * 256] for i, s in enumerate(ss) if s == 41_001])
        sc = torch.cat([S[i * 256:(i + 1) * 256] for i, s in enumerate(ss) if s == 41_002])
        out[f"C{c}"] = dict(val_identical_to_C1=bool(torch.equal(sv, ref["S_val"])), cov_identical_to_C1=bool(torch.equal(sc, ref["S_cov"])),
                            calls_per_batch=sorted(set(lg["calls_per_batch"])), commits_exactly_once=bool(lg["commits_exactly_once"]))
    return out


def p3_summary(seed, pool, lawv, sets):
    import s3a_analyze as SA
    out, F, kt = {}, {}, {}
    for c in (1, 2, 3, 4):
        d = cdir(seed, f"C{c}")
        if not os.path.exists(os.path.join(d, "DONE_score")) or not os.path.exists(os.path.join(d, "nested.pt")):
            out[f"C{c}"] = "not run"; continue
        F[c] = SA.load_arm(d, pool, os.path.join(C.RUNS3, "followup", "f1_cache", f"s{seed}_C{c}"))
        s = SA.arm_summary(F[c], lawv, sets)
        cv = s["cv"]["all"]
        kt[c] = s["cv"].pop("_kt", None)
        out[f"C{c}"] = dict(kappa_T=cv["coordination_all_samples"]["kappa_T"], D_T=cv["coordination_all_samples"]["D_T"],
                            kappa_T_measured_only=cv["coordination_measured_only"]["kappa_T"],
                            unmeasured_rate_nested=cv["missingness"]["unmeasured_rate_nested"],
                            pre_contact_abs_error_px=cv["supporting"]["pre_contact_abs_error_px"]["mean"],
                            design_check_shared_S=s["design_check_shared_S"])
        q = os.path.join(d, "p3_context_check.json")              # addendum A1: C1 rerun on contexts 0..1 in this job
        if os.path.exists(q):
            out[f"C{c}"]["context_check_A1"] = json.load(open(q, encoding="utf-8"))
    if 1 in F and len(F) > 1:
        I = sets["all"][1]
        per = {c: dict(unmeasured=(F[c][("nested", "cv")]["pre_dev"] > SA.UNMEASURED_PX).mean(1).astype(float),
                       pre_err=F[c][("nested", "cv")]["pre_dev_mean"].mean(1).astype(float)) for c in F}
        con = {}
        for cn, w in CONTRASTS.items():
            if not all(c in F for c in w):
                continue
            blk = {}
            for m in ("unmeasured", "pre_err"):
                est = sum(wt * per[c][m].mean() for c, wt in w.items())
                smp = sum(wt * per[c][m][I].mean(1) for c, wt in w.items())
                blk[m] = dict(est=float(est), ci95=ci(smp))
            if all(kt.get(c) is not None for c in w):
                est = sum(wt * out[f"C{c}"]["kappa_T"]["est"] for c, wt in w.items())
                smp = sum(wt * np.asarray(kt[c]) for c, wt in w.items())
                blk["kappa_T"] = dict(est=float(est), ci95=ci(smp))
            con[cn] = blk
        out["contrasts"] = con
    return out


# ------------------------------------------------------------------------------------------------ branch rule
def branch_rule(R):
    """protocol §5: branch A iff, for X in (C4-C1, C2-C1) and metric m in (precision, cov_over_ceiling): at BOTH seeds
    est >= +0.05 and the 95% lower bound > 0, and on the other metric est > -0.05 at both seeds. Otherwise B."""
    trig = []
    for X in ("C4-C1", "C2-C1"):
        for m, o in (("precision", "cov_over_ceiling"), ("cov_over_ceiling", "precision")):
            ok = all(R[s][m]["contrasts"][X]["est"] >= MARGIN and R[s][m]["contrasts"][X]["ci95"][0] > 0 and
                     R[s][o]["contrasts"][X]["est"] > -MARGIN for s in SEEDS)
            if ok:
                trig.append(dict(contrast=X, metric=m))
    return ("A" if trig else "B"), trig


# ------------------------------------------------------------------------------------------------ phase 3 (B)
def frame_metrics(seed, tag, ev):
    r = std_pt(seed, tag)
    if r is None:
        return None
    n = r["frames_u8"].shape[0]
    fr = r["frames_u8"].float() / 255
    tru = ev.frames[:n, 5:].float()
    psnr = (10 * torch.log10(1 / (fr - tru).pow(2).flatten(1).mean(1).clamp_min(1e-10))).numpy()
    det = r["det"].float()                                          # n, 10, 2, 2
    pos = ev.pos[:n, 1:].float()                                    # n, 10, 2, 2 (true future positions)
    e1 = (det - pos).norm(dim=-1).mean(-1)
    e2 = (det - pos.flip(2)).norm(dim=-1).mean(-1)
    err = torch.minimum(e1, e2).mean(1).numpy()                     # unordered digits, mean over the 10 frames
    return dict(psnr_vs_true_future=psnr, pos_err_vs_true_future_px=err, sharp=r["sharp"].float().numpy())


def phase3(ev):
    out = {}
    for seed in SEEDS:
        tags = {t: std_npz(seed, t) for t in ("C1", "ORACLE", "SHUF", "GHIER")}
        if tags["ORACLE"] is None or tags["SHUF"] is None:
            out[f"s{seed}"] = "not run"; continue
        zs = {t: arrays(z) for t, z in tags.items() if z is not None}
        blk = dict(std=compare(zs, seed=seed))
        fm = {t: frame_metrics(seed, t, ev) for t in zs}
        extra = {}
        for m in ("psnr_vs_true_future", "pos_err_vs_true_future_px", "sharp"):
            rng = np.random.default_rng(7 + seed)
            n = len(fm["C1"][m]); I = rng.integers(0, n, size=(NB, n))
            e = {t: (float(np.nanmean(v[m])), v[m][I].mean(1)) for t, v in fm.items() if v is not None}
            extra[m] = dict(per_arm={t: dict(est=p, ci95=ci(s)) for t, (p, s) in e.items()},
                            ORACLE_minus_PRIOR=dict(est=e["ORACLE"][0] - e["C1"][0], ci95=ci(e["ORACLE"][1] - e["C1"][1])),
                            SHUF_minus_PRIOR=dict(est=e["SHUF"][0] - e["C1"][0], ci95=ci(e["SHUF"][1] - e["C1"][1])))
        blk["diagnostic_frame_metrics"] = extra
        out[f"s{seed}"] = blk
    if all(isinstance(out.get(f"s{s}"), dict) for s in SEEDS):
        pr = {s: out[f"s{s}"]["std"]["precision"] for s in SEEDS}
        gain = all(pr[s]["contrasts"]["ORACLE-C1"]["est"] >= MARGIN and pr[s]["contrasts"]["ORACLE-C1"]["ci95"][0] > 0 for s in SEEDS)
        near_hier = all(pr[s]["per_arm"]["ORACLE"]["est"] >= pr[s]["per_arm"]["GHIER"]["est"] - MARGIN for s in SEEDS)
        if gain and near_hier:
            v = "oracle strong, prior weak: prioritize latent prediction / prior-posterior mismatch"
        elif gain:
            v = "oracle helps but stays below G-HIER: prior mismatch AND representation / realization limits"
        else:
            v = "oracle does not clearly help: prioritize the representation and realization architecture"
        out["interpretation_rule_protocol_6"] = dict(oracle_gain_both_seeds=gain, oracle_within_margin_of_GHIER_both_seeds=near_hier, reading=v)
    return out


def main():
    import simevents as SE
    t0 = time.time()
    out = dict(status="F1 exploratory analysis (PROTOCOL_F1.md); not preregistered confirmatory evidence",
               written=time.strftime("%Y-%m-%d %H:%M:%S"))
    out["mask_support"] = L.support_report(n_mc=20000)
    R, std_complete = {}, True
    for seed in SEEDS:
        zs = {}
        for t in ("C1", "C2", "C3", "C4"):
            z = std_npz(seed, t)
            if z is None or (t != "C1" and not os.path.exists(os.path.join(cdir(seed, t), "DONE_score_std"))):
                std_complete = False; continue
            zs[t] = arrays(z)
        g = std_npz(seed, "GHIER")
        if g is not None:
            zs["GHIER"] = arrays(g)
        R[seed] = compare(zs, seed=seed) if zs else {}
        R[seed]["same_latent_discordance"] = discordance(zs)
        rp = os.path.join(cdir(seed, "repro"), "repro.json")
        R[seed]["reproduction_and_latency"] = json.load(open(rp, encoding="utf-8")) if os.path.exists(rp) else "not run"
        R[seed]["S_identity_and_calls"] = s_identity(seed)
    out["phase2_std"] = {f"s{s}": R[s] for s in SEEDS}
    if std_complete:
        b, trig = branch_rule(R)
        mk = os.path.join(FU, f"BRANCH_{b}")
        other = os.path.join(FU, f"BRANCH_{'B' if b == 'A' else 'A'}")
        if not os.path.exists(other) and not os.path.exists(mk):
            open(mk, "w").write(json.dumps(dict(branch=b, triggers=trig, decided=time.strftime("%Y-%m-%d %H:%M:%S"))))
        first = json.loads(open(mk if os.path.exists(mk) else other).read())
        out["phase3_branch"] = dict(rule="protocol §5", computed_now=b, recorded_first=first)
    else:
        out["phase3_branch"] = "Phase 2 std items incomplete"
    pool = SE.p3_pool("dev3t")
    import s3a_analyze as SA
    import traj3 as T
    n = 64
    lawv = np.array([T.law(pool, i)["v"].var(0).sum() for i in range(n)])
    sets, info = SA.build_sets(pool, n=n)
    out["phase2_trajectory_dev3t_64"] = {f"s{s}": p3_summary(s, pool, lawv, sets) for s in SEEDS}
    out["phase2_trajectory_dev3t_64"]["separated_info"] = info
    out["phase3_branch_B_diagnostic"] = phase3(C.dev2())
    out["sec"] = round(time.time() - t0, 1)
    out = SA.clean(out)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT + ".tmp", "w", encoding="utf-8"), indent=1, allow_nan=False)
    os.replace(OUT + ".tmp", OUT)
    print("wrote", OUT)
    if len(sys.argv) > 2 and sys.argv[1] == "--mark":              # scheduler completion marker
        open(sys.argv[2], "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
