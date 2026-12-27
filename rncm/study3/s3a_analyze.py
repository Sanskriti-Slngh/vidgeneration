"""Amendment S3-A analysis (study3/AMENDMENT_S3A.md §4), applied mechanically. Reads runs/s3/eval/<arm>__dev3t/
{nested,coupled}.pt (constant-velocity tracker from the stored detections; legal-graph tracking as sensitivity).

  H3-T1 (G-HIER, absolute, both seeds): kappa_T 95% LB >= 0.25, D_T 95% LB >= 0.30, coupled dS 95% LB > dR 95% UB.
         Also reported for seed 41 alone (fully prospective).
  H3-T3 (confirmatory, per seed Holm over {G-HIER - G-LAT, G-HIER - G-NOISE} on kappa_T, MES 0.10, Study 2 classify,
         min over seeds).
  Supporting: every quantity of the audit, the strict v2.1 valid rate, and all statistics on the separated-digit subset.
--check NAME: run the per-arm summary on runs/s3/eval/NAME (dev3ev pool) to test the code (exploratory outputs only).
-> results/s3/s3a_analysis.json
"""
import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s3common as C  # noqa: E402
import simevents as SE  # noqa: E402
import traj3 as T  # noqa: E402
import amend_audit as AU  # noqa: E402
import s3_analyze as A3  # noqa: E402

NB = 10_000
KAPPA_LB, DIV_LB, MES_KT = 0.25, 0.30, 0.10
SEP_PX = 16.0     # half a glyph; fixed from the calibration pool's context geometry only (mcal3 1024..1279: 42% pass)


def separated(pool, n=256):
    """context-only subset: the two digits' centres are >= SEP_PX apart in every one of frames t*-2..t* (the
    deterministic pre-contact part, identical for every outcome). (A first rule over all 36 outcome paths in
    t*-1..t*+3 at 20 px selected no context and was replaced before any S3-A output.)"""
    ok = np.zeros(n, bool)
    for i in range(n):
        t = int(pool.t_star[i]); p = pool.pos[i].numpy().astype(float)
        fr = np.arange(t - 2, t + 1) - 4
        ok[i] = np.linalg.norm(p[fr, 0] - p[fr, 1], axis=-1).min() >= SEP_PX
    return ok


def per_context(pool, r, tracker, n=256):
    det = r["det"]
    tr = np.asarray(r["tracked"]) if tracker == "legal" else AU.alt_tracks(pool, det, "cv")
    tp = AU.target_paths(pool, tr)
    f = AU.feats(pool, tp)
    return tr, tp, f


def ratio_boot(num, den, I):
    return num[I].sum(1) / den[I].sum(1)


def arm_summary(edir, pool, lawv, sep, I):
    out = {}
    rn = torch.load(os.path.join(edir, "nested.pt"), weights_only=False)
    rc = torch.load(os.path.join(edir, "coupled.pt"), weights_only=False)
    rho = SE.load_calibration_fit()
    out["strict_v21_valid_rate"] = float(((rn["ev_reason"] == 0) & (rn["ev_presence"] >= rho)).mean())
    for tracker in ("cv", "legal"):
        _, tpn, fn = per_context(pool, rn, tracker)
        _, tpc, fc = per_context(pool, rc, tracker)
        s = T.nested_stats(fn["v"]); c = T.coupled_stats(fc["v"])
        blk = {}
        for sub, m in (("all", np.ones(len(lawv), bool)), ("separated", sep)):
            Is = I[:, :m.sum()] if sub == "all" else np.random.default_rng(7).integers(0, m.sum(), size=(NB, m.sum()))
            b, w, tot, lv = s["between"][m], s["within"][m], s["total"][m], lawv[m]
            dS, dR = c["dS"][m], c["dR"][m]
            kt = ratio_boot(b, lv, Is); dt = ratio_boot(tot, lv, Is)
            dSs = ratio_boot(dS, 2 * lv, Is); dRs = ratio_boot(dR, 2 * lv, Is)
            q = lambda x: [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]  # noqa: E731
            blk[sub] = dict(n_ctx=int(m.sum()), kappa_T=float(b.sum() / lv.sum()), kappa_T_ci=q(kt),
                            D_T=float(tot.sum() / lv.sum()), D_T_ci=q(dt), between_share=float(b.sum() / tot.sum()),
                            within_over_law=float(w.sum() / lv.sum()),
                            between_abs=float(b.mean()), within_abs=float(w.mean()), total_abs=float(tot.mean()),
                            dS_over_2law=float(dS.sum() / (2 * lv).sum()), dS_ci=q(dSs), dR_over_2law=float(dR.sum() / (2 * lv).sum()), dR_ci=q(dRs),
                            dS_abs=float(dS.mean()), dR_abs=float(dR.mean()),
                            pre_dev_mean_px=float(fn["pre_dev_mean"][m].mean()), pre_dev_max_median=float(np.median(fn["pre_dev"][m])),
                            unmeasured_rate=float((fn["pre_dev"][m] > 6.0).mean()))
            if sub == "all":
                blk["_kt_samples"] = kt
        se = T.nested_stats(fn["pre_dev_mean"][..., None])
        blk["pre_error_between_share"] = float(se["between"].sum() / se["total"].sum())
        bc = np.bincount(fn["broad"].ravel(), minlength=6) / fn["broad"].size
        blk["broad_excess_tv"] = float(0.5 * np.abs(bc - 1 / 6).sum())
        cb = T.coupled_stats(np.eye(6)[fc["broad"]])
        blk["broad_change"] = dict(S_only=float(cb["dS"].mean() / 2), R_only=float(cb["dR"].mean() / 2))
        lg = fc["pre_dev"] <= 2.5
        a, bb = T.coupled_flags(lg)
        blk["pre_legal_2.5"] = dict(rate=float(lg.mean()), after_S_change_given_legal=float((a & bb).sum() / max(a.sum(), 1)))
        blk["timing"] = {str(x): float((fn["tau_err"] == x).mean()) for x in range(-2, 3)}
        out[tracker] = blk
    out["appearance"] = dict(nested=AU.appearance(rn, pool, True), coupled=AU.appearance(rc, pool, False))
    return out


def h3_t1(S):
    def ok(x):
        a = x["cv"]["all"]
        return dict(kappa=a["kappa_T_ci"][0] >= KAPPA_LB, diversity=a["D_T_ci"][0] >= DIV_LB, s_over_r=a["dS_ci"][0] > a["dR_ci"][1])
    res = {}
    for name in ARMS["GHIER"]:
        res[name] = "incomplete" if S.get(name) is None else ok(S[name])
    done = [v for v in res.values() if v != "incomplete"]
    both = "incomplete" if len(done) < 2 else ("supported" if all(all(v.values()) for v in done) else "not supported")
    s41 = res["GHIER_s41"]
    return dict(per_seed=res, verdict_both_seeds=both,
                verdict_seed41_prospective="incomplete" if s41 == "incomplete" else ("supported" if all(s41.values()) else "not supported"),
                thresholds=dict(kappa_T_LB=KAPPA_LB, D_T_LB=DIV_LB))


def h3_t3(S):
    per_seed = {}
    for k, sd in enumerate((40, 41)):
        x = S.get(ARMS["GHIER"][k])
        tests = []
        for comp in ("GLAT", "GNOISE"):
            y = S.get(ARMS[comp][k])
            if x is None or y is None:
                continue
            a, b = x["cv"]["_kt_samples"], y["cv"]["_kt_samples"]          # same contexts, same bootstrap indices: paired
            tests.append(dict(name=f"GHIER-{comp}", metric="kappa_T", est=float(x["cv"]["all"]["kappa_T"] - y["cv"]["all"]["kappa_T"]),
                              s=a - b, mes=MES_KT))
        per_seed[sd] = A3.classify(tests) if len(tests) == 2 else "incomplete"
    out = dict(per_seed=per_seed)
    if all(v != "incomplete" for v in per_seed.values()):
        out["min_over_seeds"] = {t["name"]: A3.min_over_seeds([per_seed[sd][j]["class"] for sd in (40, 41)])
                                 for j, t in enumerate(per_seed[40])}
    return out


def strip(S):
    for v in S.values():
        if isinstance(v, dict):
            for tr in ("cv", "legal"):
                if tr in v:
                    v[tr].pop("_kt_samples", None)
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", default="")
    a = ap.parse_args()
    pool = SE.p3_pool("dev3ev" if a.check else "dev3t")
    lawv = np.array([T.law(pool, i)["v"].var(0).sum() for i in range(256)])
    sep = separated(pool)
    I = np.random.default_rng(12345).integers(0, 256, size=(NB, 256))
    if a.check:
        S = {a.check: arm_summary(os.path.join(C.RUNS3, "eval", a.check), pool, lawv, sep, I)}
        out = dict(status=f"CODE CHECK on {a.check} (dev3ev; exploratory, already observed)", summary=strip(S))
        p = os.path.join(C.RES3, "amend", f"s3a_check_{a.check}.json")
    else:
        S = {}
        for name in sum(ARMS.values(), ()) + EXPL:
            d = os.path.join(C.RUNS3, "eval", f"{name}__dev3t")
            S[name] = arm_summary(d, pool, lawv, sep, I) if os.path.exists(os.path.join(d, "DONE_score")) else None
        out = dict(status="S3-A mechanical analysis", separated_contexts=int(sep.sum()), H3_T1=h3_t1(S), H3_T3=h3_t3(S), summary=strip(S))
        p = os.path.join(C.RES3, "s3a_analysis.json")
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("written", p, "separated contexts", int(sep.sum()))


if __name__ == "__main__":
    main()
