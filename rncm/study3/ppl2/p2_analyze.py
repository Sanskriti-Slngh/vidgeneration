"""PPL-2 analysis (PROTOCOL_PPL2.md). CPU only; never opens a GPU ledger job.

  --pilot    §3.4: collapse checks and the deterministic beta selection -> results/s3/ppl2/beta_selection.json
  --stage1   §6.1: Stage I readout (dedicated prior vs the frozen G-LAT) -> results/s3/ppl2/stage1_readout.json
  (default)  Stage II / III / IV analysis -> results/s3/ppl2/p2_analysis.json   (p2_analyze_s2.py; written before any
             Stage II evaluation output exists)
Bootstrap: 10,000 resamples of contexts, one index matrix per seed and context set, shared by every arm (paired).
usage: venv python rncm/study3/ppl2/p2_analyze.py --pilot | --stage1
"""
import os, sys
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    os.environ.pop("CUDA_VISIBLE_DEVICES")                     # VM pickle crash (eval3.py header); CUDA is never used
import argparse, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402
torch.cuda.is_available = lambda: False
import p2common as P  # noqa: E402
C = P.C

NB = 10_000
MARGIN = 0.05
NS, V = 20, 1024
EVAL3 = os.path.join(C.RUNS3, "eval")
EDIR = lambda a: os.path.join(P.RUNS, "eval", a)


# ------------------------------------------------------------------------------------------------ helpers (F2's)
def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def p_greater(boot, null):
    """one-sided bootstrap p-value for H1: statistic > null (minimum 1 / NB)."""
    return float(max((np.asarray(boot) <= null).mean(), 1.0 / NB))


def holm(ps, alpha=0.05):
    order = np.argsort(ps)
    rej = np.zeros(len(ps), bool)
    for r, i in enumerate(order):
        if ps[i] <= alpha / (len(ps) - r):
            rej[i] = True
        else:
            break
    return rej


def boot_idx(n, seed):
    return np.random.default_rng(seed).integers(0, n, (NB, n))


def ent_live(x):
    c = np.bincount(np.asarray(x).ravel(), minlength=V).astype(float); p = c / c.sum()
    return dict(entropy_nats=float(-(p[p > 0] * np.log(p[p > 0])).sum()), live_codes=int((c > 0).sum()))


def pairwise_within(Pl):
    k = Pl.shape[1]
    i, j = np.triu_indices(k, 1)
    return (Pl[:, i] != Pl[:, j]).sum(-1).mean(1)


def nn_to_refs(Q, R):
    return (Q[:, :, None, :] != R[:, None, :, :]).sum(-1).min(-1).astype(float)


def hit_rate(Q, R):
    return (Q[:, :, None, :] == R[:, None, :, :]).any(2).mean(-1)


def recombine_rows(Pl, rng):
    out = Pl.copy()
    n, k, m = Pl.shape
    for j in range(m):
        perm = np.argsort(rng.random((n, k)), 1)
        out[:, :, j] = np.take_along_axis(Pl[:, :, j], perm, 1)
    return out


def frame_arrays(r, ev):
    n = r["frames_u8"].shape[0]
    fr = r["frames_u8"].float() / 255
    tru = ev.frames[:n, 5:].float()
    psnr = (10 * torch.log10(1 / (fr - tru).pow(2).flatten(1).mean(1).clamp_min(1e-10))).numpy()
    det, pos = r["det"].float(), ev.pos[:n, 1:].float()
    e = torch.minimum((det - pos).norm(dim=-1).mean(-1), (det - pos.flip(2)).norm(dim=-1).mean(-1)).mean(1).numpy()
    return dict(psnr=psnr, pos_err=e)


# ------------------------------------------------------------------------------------------------ loading
def std_paths(arm, seed):
    """(npz, pt) of an arm's main dev2 std item."""
    if arm == "GLAT":
        d = os.path.join(EVAL3, f"GLAT_s{seed}__dev3t")
    elif arm == "GLAT_ORACLE":
        d = os.path.join(P.F1, f"GLAT_s{seed}_ORACLE")
    elif arm == "GLAT_SHUF":
        d = os.path.join(P.F1, f"GLAT_s{seed}_SHUF")
    elif arm == "GHIER":
        d = os.path.join(EVAL3, f"GHIER_s{seed}")
    elif arm == "GFLAT" and seed == 40:
        d = os.path.join(EVAL3, "GFLAT_s40__dev3t")
    elif arm.endswith("_ORACLE") or arm.endswith("_SHUF"):
        base, tag = arm.rsplit("_", 1)
        d = os.path.join(EDIR(f"{base}_s{seed}"), tag)
    elif arm.endswith("_slot") or arm.endswith("_T07"):
        base, tag = arm.rsplit("_", 1)
        d = os.path.join(EDIR(f"{base}_s{seed}"), "std_slot" if tag == "slot" else "std_T0.70")
    else:
        d = os.path.join(EVAL3, f"P2_{arm}_s{seed}__dev3t")
    return os.path.join(d, "fwd2.npz"), os.path.join(d, "fwd2.pt")


def load_std(arm, seed, ev, need_frames=True):
    z, p = std_paths(arm, seed)
    if not os.path.exists(z):
        return None
    out = dict(z=dict(np.load(z)))
    if need_frames and os.path.exists(p):
        out["f"] = frame_arrays(torch.load(p, weights_only=False), ev)
    return out


def val_arrays(x):
    z, f = x["z"], x.get("f", {})
    a = dict(precision=1 - z["val_ill"].astype(float), idn_failure=np.asarray(z["val_idn"], float), det_px=np.asarray(z["val_det_px"], float))
    if f:
        a.update(pos_err_true_px=f["pos_err"], psnr_true=f["psnr"])
    return a


def cov_arrays(x):
    z = x["z"]
    if "cov_cov" not in z:
        return None
    return dict(cov=(np.asarray(z["cov_cov"], float), np.asarray(z["cov_cov_ceiling_ctx"], float)),
                spread=(np.asarray(z["cov_spread_model"], float), np.asarray(z["cov_spread_sim"], float)))


def boot_mean(arr, I):
    """mean and bootstrap replicates over contexts (NaNs excluded per replicate, as F2 restricted to finite rows)."""
    a = np.where(np.isfinite(arr), arr, np.nan)
    return float(np.nanmean(a)), np.nanmean(a[I], 1)


def boot_ratio(num, den, I):
    ok = np.isfinite(num) & np.isfinite(den)
    n_, d_ = np.where(ok, num, 0.0), np.where(ok, den, 0.0)
    return float(n_.sum() / d_.sum()), n_[I].sum(1) / d_[I].sum(1)


def plans_cov(arm, seed):
    """(256, 16, 20) PRIOR plans of the std COV samples."""
    if arm == "GLAT":
        r = torch.load(os.path.join(P.F1, f"GLAT_s{seed}_repro", "S_c1.pt"), weights_only=False)
    else:
        r = torch.load(os.path.join(EDIR(f"{arm}_s{seed}"), "plans_std.pt"), weights_only=False)
    return r["S_cov"].long().numpy().reshape(256, 16, NS), r["S_val"].long().numpy()


def valid_plans(arm, seed):
    """(256, 16, 20) VALID plans of the arm's posterior (DP / G-LAT: the frozen G-LAT posterior, F2's)."""
    if arm in ("GLAT", "DP"):
        r = torch.load(os.path.join(P.F2RUNS, f"P3_s{seed}", "plans.pt"), weights_only=False)
    else:
        r = torch.load(os.path.join(EDIR(f"{arm}_s{seed}"), "cond", "plans.pt"), weights_only=False)
    return r["VALID"].long().numpy()


def plan_stats(Q8, VALID, seed):
    """F2 Phase 3 latent statistics of an 8-plan set Q8 (256, 8, 20) against VALID half B; ratios vs VALID half A."""
    R_same, R_other = VALID[:, 8:], np.roll(VALID, -2, 0)[:, 8:]
    I = boot_idx(256, 11 + seed)

    def blk(Q):
        ns, no, hr = nn_to_refs(Q, R_same), nn_to_refs(Q, R_other), hit_rate(Q, R_same)
        Dg = np.mean([nn_to_refs(recombine_rows(Q, np.random.default_rng(100 + r)), R_same) for r in range(5)], 0) - ns
        return dict(gap=(no - ns).mean(1), hr=hr.mean(1), D=Dg.mean(1), ns=ns.mean(1))
    q, v = blk(Q8), blk(VALID[:, :8])
    out = {k: dict(est=float(q[k].mean()), ci95=ci(q[k][I].mean(1))) for k in q}
    out["r_ctx"] = dict(est=float(q["gap"].mean() / v["gap"].mean()), ci95=ci(q["gap"][I].mean(1) / v["gap"][I].mean(1)))
    out["hit_rate_ratio"] = dict(est=float(q["hr"].mean() / v["hr"].mean()), ci95=ci(q["hr"][I].mean(1) / v["hr"][I].mean(1)))
    out["D_ratio"] = dict(est=float(q["D"].mean() / v["D"].mean()) if v["D"].mean() != 0 else None)
    out["VALID_reference"] = {k: float(v[k].mean()) for k in v}
    return out


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


def write(obj, path):
    json.dump(clean(obj), open(path + ".tmp", "w", encoding="utf-8"), indent=1)
    os.replace(path + ".tmp", path)
    print("written", path, flush=True)


# ------------------------------------------------------------------------------------------------ pilot (§3.4)
BETAS = ("0", "0.1", "0.3", "1")


def pilot():
    rows = {}
    for b in BETAS:
        d = os.path.join(EDIR(f"PIL_b{b}"), "pilot")
        st = json.load(open(os.path.join(d, "pilot_stats.json"), encoding="utf-8"))
        z = dict(np.load(os.path.join(d, "fwd2.npz")))
        prec = 1 - z["val_ill"].astype(float)
        I = boot_idx(len(prec), 39)
        rows[b] = dict(precision=float(prec.mean()), precision_ci95=ci(prec[I].mean(1)), **st)
    b0 = rows["0"]
    functional = b0["posterior_gain"] >= 0.05
    checks = {}
    for b in BETAS[1:]:
        r = rows[b]
        checks[b] = dict(posterior_gain_ok=r["posterior_gain"] >= max(0.5 * b0["posterior_gain"], 0.05),
                         oracle_ce_ok=r["ce_oracle"] <= b0["ce_oracle"] + 0.05,
                         live_codes_ok=r["live_codes_aggregate"] >= 0.5 * b0["live_codes_aggregate"])
        checks[b]["passes"] = all(checks[b].values())
    passing = [b for b in BETAS[1:] if checks[b]["passes"]]
    if passing:
        best = max(passing, key=lambda b: rows[b]["precision"])
        close = [b for b in passing if rows[best]["precision"] - rows[b]["precision"] <= 0.02]
        star = max(close, key=lambda b: rows[b]["posterior_gain"])
        label = "selected by the rule (highest pilot PRIOR precision among passing; ties within 0.02 -> larger posterior gain)"
    else:
        star, label = "0.1", "no beta passed the collapse checks: beta* = 0.1, CA / CAB labelled 'collapse at pilot'"
    out = dict(beta_star=float(star), categorical_functional=bool(functional), label=label if functional else
               "the beta = 0 pilot has posterior gain < 0.05: categorical posterior non-functional; C0 / CB / CA / CAB not trained",
               pilot=rows, collapse_checks=checks, passing=passing, rule="PROTOCOL_PPL2.md §3.4",
               pool="pilot2 (p2splits, 1,024 contexts); seed 39; first 120k videos of the 240k schedule", at=time.strftime("%Y-%m-%d %H:%M:%S"))
    write(out, os.path.join(P.RES, "beta_selection.json"))


# ------------------------------------------------------------------------------------------------ Stage I (§6.1)
def stage1():
    ev = C.dev2()
    res = {}
    for seed in P.SEEDS:
        Iv, Ic = boot_idx(2048, 1000 + seed), boot_idx(256, 2000 + seed)
        X = {a: load_std(a, seed, ev, need_frames=(a != "GHIER")) for a in ("GLAT", "GLAT_ORACLE", "DP", "GHIER", "GFLAT")}
        if X["DP"] is None:
            res[f"s{seed}"] = "DP std not scored"; continue
        q = {}
        for a, x in X.items():
            if x is None:
                continue
            va = val_arrays(x)
            q[a] = {m: boot_mean(v, Iv) for m, v in va.items()}
            ca = cov_arrays(x)
            if ca:
                q[a]["cov_over_ceiling"] = boot_ratio(*ca["cov"], Ic)
                q[a]["spread_ratio"] = boot_ratio(*ca["spread"], Ic)
        P_, O_, D_ = q["GLAT"]["precision"], q["GLAT_ORACLE"]["precision"], q["DP"]["precision"]
        g = dict(est=(D_[0] - P_[0]) / (O_[0] - P_[0]), ci95=ci((D_[1] - P_[1]) / (O_[1] - P_[1])))
        dp_cov, dp_val = plans_cov("DP", seed)
        gl_cov, gl_val = plans_cov("GLAT", seed)
        VALID = valid_plans("DP", seed)
        ps = dict(DP=plan_stats(dp_cov[:, :8], VALID, seed), GLAT=plan_stats(gl_cov[:, :8], VALID, seed))
        div = dict(DP=float(pairwise_within(dp_cov).mean()), GLAT=float(pairwise_within(gl_cov).mean()))
        cov_dp, cov_gl = q["DP"]["cov_over_ceiling"][0], q["GLAT"]["cov_over_ceiling"][0]
        spr_dp, spr_gl = q["DP"]["spread_ratio"][0], q["GLAT"]["spread_ratio"][0]
        collapse = dict(cov_ok=cov_dp >= cov_gl - MARGIN, spread_ok=spr_dp >= 0.8 * spr_gl, diversity_ok=div["DP"] >= 0.5 * div["GLAT"])
        collapse["no_collapse"] = all(collapse.values())
        rctx = ps["DP"]["r_ctx"]["est"]
        crit1 = dict(gap_recovery_ge_0_5=g["est"] >= 0.5, r_ctx_ge_0_5=rctx >= 0.5, no_collapse=collapse["no_collapse"])
        crit1["all"] = all(crit1.values())
        match = {}
        for base in ("GHIER", "GFLAT"):
            if base not in q or "cov_over_ceiling" not in q[base]:
                match[base] = "pending (baseline not available)"; continue
            match[base] = dict(precision_within_0_05=abs(D_[0] - q[base]["precision"][0]) <= MARGIN,
                               cov_within_0_05=abs(cov_dp - q[base]["cov_over_ceiling"][0]) <= MARGIN,
                               dp_minus_base_precision=dict(est=D_[0] - q[base]["precision"][0], ci95=ci(D_[1] - q[base]["precision"][1])),
                               dp_minus_base_cov=dict(est=cov_dp - q[base]["cov_over_ceiling"][0],
                                                      ci95=ci(q["DP"]["cov_over_ceiling"][1] - q[base]["cov_over_ceiling"][1])))
        cu = {}
        for a in ("GLAT", "DP"):
            p = os.path.join(EDIR(f"{a}_s{seed}"), "ctxuse.json")
            if os.path.exists(p):
                r = json.load(open(p, encoding="utf-8"))
                cu[a] = dict(valid_tokens={k: {kk: v[kk] for kk in ("ce_correct", "ce_shuffled", "delta_ce", "kl", "tv")} for k, v in r["valid_tokens"].items()},
                             plan_agreement={o: {kk: v[kk] for kk in v if not kk.startswith("per_slot")} for o, v in r["plan_agreement"].items()})
        res[f"s{seed}"] = dict(quality={a: {m: dict(est=v[0], ci95=ci(v[1])) for m, v in d.items()} for a, d in q.items()},
                               dp_minus_glat_precision=dict(est=D_[0] - P_[0], ci95=ci(D_[1] - P_[1])),
                               gap_recovery=g, plan_stats=ps, within_context_diversity=div, collapse_checks=collapse,
                               criteria=crit1, baseline_match=match, context_use=cu)
    per = [res.get(f"s{s}") for s in P.SEEDS]
    ok = all(isinstance(r, dict) for r in per)
    reading = None
    if ok:
        if all(r["criteria"]["all"] for r in per):
            reading = "improved prior training is sufficient to explain a substantial part of the original failure"
            full = all(isinstance(r["baseline_match"].get(b), dict) and r["baseline_match"][b]["precision_within_0_05"] and r["baseline_match"][b]["cov_within_0_05"]
                       for r in per for b in ("GHIER", "GFLAT"))
            if full:
                reading += "; DP also matches G-HIER and G-FLAT within 0.05: the priority becomes whether representation learning adds a benefit"
        else:
            reading = ("a dedicated prior on this representation does not recover the gap (criteria not met at both seeds); not taken as "
                       "proof that the representation is intrinsically unpredictable (one prior architecture, one training length)")
    out = dict(per_seed=res, reading=reading, stage2="proceeds in every case (PROTOCOL_PPL2.md §3.1)", rule="PROTOCOL_PPL2.md §6.1",
               references="G-LAT PRIOR: runs/s3/eval/GLAT_s*__dev3t; ORACLE: F1; VALID plans: F2 P3 (frozen posterior)",
               at=time.strftime("%Y-%m-%d %H:%M:%S"))
    write(out, os.path.join(P.RES, "stage1_readout.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--stage1", action="store_true")
    a = ap.parse_args()
    if a.pilot:
        return pilot()
    if a.stage1:
        return stage1()
    import p2_analyze_s2
    return p2_analyze_s2.main()


if __name__ == "__main__":
    main()
