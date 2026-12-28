"""PPL-3 analysis (PROTOCOL_PPL3.md §1, §4, §5), applied mechanically. CPU only; never opens a GPU ledger job.
Written and committed before any PPL-3 evaluation output existed (dry run on the PPL-2 outputs: every PPL-3 item "not run").
-> results/s3/ppl3/p3_analysis.json        usage: venv python rncm/study3/ppl3/p3_analyze.py
Missing items are reported as "not run" (never imputed).

Branch precedence (§4.3; fixed with this script, before outcomes): 1, then 2, then 3, then 4; the interaction status is
reported separately in every case."""
import os, sys
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    os.environ.pop("CUDA_VISIBLE_DEVICES")                     # VM pickle crash (eval3.py header); CUDA is never used
import json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402
torch.cuda.is_available = lambda: False
import p3common as Q  # noqa: E402  (PPL-3 routing; outputs NOT redirected: PPL-2 paths stay PPL-2's)
import p2_analyze as A  # noqa: E402
import p2_analyze_s2 as S2  # noqa: E402
C = Q.C
ci, boot_idx, boot_mean, boot_ratio, NB = A.ci, A.boot_idx, A.boot_mean, A.boot_ratio, A.NB
NS = A.NS
EVAL3 = A.EVAL3
OUT = os.path.join(Q.RES, "p3_analysis.json")
NEW = ("LAT40SG", "C0ST")
MARG = dict(precision=0.05, cov_over_ceiling=0.05, idn_failure=0.05, kl_m0=0.20, kl_m1=0.20, kl_m8=0.20)
CONTRASTS = dict(d_VQ=("LAT40SG", "LAT40"), d_CAT=("C0", "C0ST"))          # blocked - open
PRIOR_ARMS = ("GLAT", "DP", "LAT40", "C0", "CA", "CB", "CAB") + NEW
CMP_ARMS = ("C0", "CB", "CAB")
B_ARMS = ("CB", "CAB")
MS = (1, 2, 4, 8)


def e2(arm, seed, *sub):
    return os.path.join(Q.EDIR2(f"{arm}_s{seed}"), *sub)


def e3(arm, seed, *sub):
    return os.path.join(Q.EDIR3(f"{arm}_s{seed}"), *sub)


def edir_any(arm, seed, *sub):
    return e3(arm, seed, *sub) if arm in NEW else e2(arm, seed, *sub)


def est(v):
    return dict(est=float(v[0]), ci95=ci(v[1]))


def p_two(b):
    b = np.asarray(b)
    return float(max(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())), 1.0 / NB))


# ------------------------------------------------------------------------------------------------ loading
def std_np(arm, seed, ev, tag=None, frames=True):
    """-> dict(z, f) of an arm's std item (tag None) / ORACLE / SHUF; PPL-3 arms from their own dirs."""
    if arm in NEW:
        d = os.path.join(EVAL3, f"P3_{arm}_s{seed}__dev3t") if tag is None else e3(arm, seed, tag)
        z, p = os.path.join(d, "fwd2.npz"), os.path.join(d, "fwd2.pt")
        if not os.path.exists(z):
            return None
        out = dict(z=dict(np.load(z)))
        if frames and os.path.exists(p):
            out["f"] = A.frame_arrays(torch.load(p, weights_only=False), ev)
        return out
    return A.load_std(arm if tag is None else f"{arm}_{tag}", seed, ev, need_frames=frames)


def item_np(d, ev, frames=True):
    z, p = os.path.join(d, "fwd2.npz"), os.path.join(d, "fwd2.pt")
    if not os.path.exists(z):
        return None
    out = dict(z=dict(np.load(z)))
    if frames and os.path.exists(p):
        out["f"] = A.frame_arrays(torch.load(p, weights_only=False), ev)
    return out


def ctxdep(arm, seed):
    """per-context (256) arrays from ctxdep.pt (PPL-3 dir for every arm) -> dict name -> (256,)."""
    p = e3(arm, seed, "ctxdep.pt")
    if not os.path.exists(p):
        return None
    r = torch.load(p, weights_only=False)
    k = r["rows_per_context"]
    out = {}
    for order in ("random", "slot"):
        for m in (0, 1, 8):
            x = r.get(f"{order}_m{m}")
            if x is None:
                continue
            for nm in ("ce_c", "ce_x", "kl", "tv"):
                out[f"{order}_{nm}_m{m}"] = x[nm].numpy().reshape(-1, k).mean(1)
    return out


# ------------------------------------------------------------------------------------------------ Phase 2
def quality2(seed, ev):
    Iv, Ic = boot_idx(2048, 1000 + seed), boot_idx(256, 2000 + seed)
    Qd = {}
    for arm in ("GLAT", "GFLAT", "GHIER", "LAT40", "C0") + NEW:
        for tag in (None, "ORACLE", "SHUF"):
            if arm in ("GFLAT", "GHIER") and tag:
                continue
            x = std_np(arm, seed, ev, tag, frames=arm != "GHIER")
            if x is None:
                continue
            q = {m: boot_mean(v, Iv) for m, v in A.val_arrays(x).items()}
            ca = A.cov_arrays(x)
            if ca:
                q["cov_over_ceiling"] = boot_ratio(*ca["cov"], Ic)
                q["spread_ratio"] = boot_ratio(*ca["spread"], Ic)
            Qd[arm if tag is None else f"{arm}_{tag}"] = q
    Ik = boot_idx(256, 2100 + seed)
    K = {}
    for arm in PRIOR_ARMS:
        cd = ctxdep(arm, seed)
        if cd is None:
            continue
        K[arm] = {nm: boot_mean(v, Ik) for nm, v in cd.items()}
        rel = cd["random_ce_c_m0"] - cd["random_ce_c_m1"]
        K[arm]["reliance_ce_drop_m0_to_m1"] = boot_mean(rel, Ik)
    return Qd, K


def measure(Qd, K, arm, m):
    if m.startswith("kl_"):
        return K.get(arm, {}).get(f"random_kl_{m[3:]}")
    return Qd.get(arm, {}).get(m)


def primary2(Qd, K):
    tests = []
    for m in MARG:
        vals = {a: measure(Qd, K, a, m) for a in ("LAT40", "LAT40SG", "C0", "C0ST")}
        if any(v is None for v in vals.values()):
            tests.append(dict(measure=m, status="not run", missing=[a for a, v in vals.items() if v is None]))
            continue
        d = {nm: (vals[a][0] - vals[b][0], vals[a][1] - vals[b][1]) for nm, (a, b) in CONTRASTS.items()}
        d["I"] = (d["d_CAT"][0] - d["d_VQ"][0], d["d_CAT"][1] - d["d_VQ"][1])
        for nm, v in d.items():
            tests.append(dict(measure=m, contrast=nm, est=v[0], ci95=ci(v[1]), p_two_sided=p_two(v[1]), margin=MARG[m]))
    ok = [t for t in tests if "p_two_sided" in t]
    if ok:
        rej = A.holm(np.array([t["p_two_sided"] for t in ok]))
        for t, r in zip(ok, rej):
            t["holm_rejected"] = bool(r)
    return dict(tests=tests, family_size=len(ok), complete=len(ok) == 18)


def status(per_seed, measure_, contrast):
    rows = []
    for s, x in per_seed.items():
        t = [r for r in x["primary"]["tests"] if r.get("measure") == measure_ and r.get("contrast") == contrast]
        if not t or "est" not in t[0]:
            return "not run"
        rows.append(t[0])
    mg = rows[0]["margin"]
    if all(r["holm_rejected"] and r["est"] >= mg for r in rows):
        return "S+"
    if all(r["holm_rejected"] and r["est"] <= -mg for r in rows):
        return "S-"
    if all(-mg < r["ci95"][0] and r["ci95"][1] < mg for r in rows):
        return "L"
    return "U"


def branch(per_seed):
    st = {m: {c: status(per_seed, m, c) for c in ("d_VQ", "d_CAT", "I")} for m in MARG}
    p = st["precision"]
    if "not run" in p.values():
        return dict(statuses=st, branch="incomplete")
    vq, cat, it = p["d_VQ"], p["d_CAT"], p["I"]
    three = it in ("S+", "S-") or ({vq, cat} <= {"S+", "S-", "L"} and (vq == "L") != (cat == "L"))
    if vq == "S+" and cat == "S+":
        b = "1: blocking the prior-fitting gradient improves precision in both families (pathway harms prediction)"
    elif vq == "L" and cat == "L":
        b = "2: the pathway has little effect on precision in both families"
    elif three:
        b = "3: the pathway effect differs between the representation families (report the interaction; no universal claim)"
    else:
        b = "4: mixed / unresolved (report estimates and shares)"
    return dict(statuses=st, branch=b, interaction_status_precision=it, branch3_condition_also_holds=bool(three))


def shares(Qd):
    need = ("LAT40", "LAT40SG", "C0", "C0ST")
    if not all(a in Qd for a in need):
        return "not run"
    pr = {a: Qd[a]["precision"] for a in need}
    G = (pr["C0"][0] - pr["LAT40"][0], pr["C0"][1] - pr["LAT40"][1])
    out = dict(G_C0_minus_LAT40=est(G))
    for nm, (a, b) in dict(d_VQ=("LAT40SG", "LAT40"), d_CAT=("C0", "C0ST"), R_open=("C0ST", "LAT40"), R_blocked=("C0", "LAT40SG")).items():
        d = (pr[a][0] - pr[b][0], pr[a][1] - pr[b][1])
        out[nm] = est(d)
        out[f"{nm}_share_of_G"] = dict(est=float(d[0] / G[0]), ci95=ci(d[1] / G[1]))
    out["decomposition_1"] = "G = d_VQ + R_blocked"
    out["decomposition_2"] = "G = d_CAT + R_open"
    return out


def shortcut(K):
    """branch-1 diagnostic (computed always; read only under branch 1): open vs blocked within family."""
    out = {}
    for fam, (op, bl) in dict(VQ=("LAT40", "LAT40SG"), CAT=("C0ST", "C0")).items():
        if op in K and bl in K:
            r = {}
            for nm in ("reliance_ce_drop_m0_to_m1", "random_kl_m8", "random_kl_m0", "random_kl_m1"):
                a, b = K[op][nm], K[bl][nm]
                r[f"open_minus_blocked_{nm}"] = est((a[0] - b[0], a[1] - b[1]))
            r["open_larger_reliance_and_smaller_kl_m8"] = bool(r["open_minus_blocked_reliance_ce_drop_m0_to_m1"]["est"] > 0 and r["open_minus_blocked_random_kl_m8"]["est"] < 0)
            out[fam] = r
        else:
            out[fam] = "not run"
    return out


def gaps2(Qd):
    if "GLAT" not in Qd:
        return "not run"
    P0 = Qd["GLAT"]["precision"]
    out = {}
    for a in ("LAT40", "LAT40SG", "C0", "C0ST"):
        if a not in Qd:
            out[a] = "not run"; continue
        X = Qd[a]["precision"]
        r = dict(prior_precision=est(X))
        if f"{a}_ORACLE" in Qd:
            O = Qd[f"{a}_ORACLE"]["precision"]
            r.update(oracle_precision=est(O), within_model_gap=est((O[0] - X[0], O[1] - X[1])))
        if f"{a}_SHUF" in Qd:
            r["shuf_precision"] = est(Qd[f"{a}_SHUF"]["precision"])
        out[a] = r
    return out


def pathway_gain(arm, seed):
    p = edir_any(arm, seed, "pgain.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def ctxuse_json(arm, seed):
    p = edir_any(arm, seed, "ctxuse.json")
    if not os.path.exists(p):
        return "not run"
    r = json.load(open(p, encoding="utf-8"))
    vt = r["valid_tokens"]
    return dict(table={k: {kk: v[kk] for kk in ("ce_correct", "ce_shuffled", "delta_ce", "kl", "tv")} for k, v in vt.items()},
                plan_agreement={o: {kk: v[kk] for kk in v if not kk.startswith("per_slot")} for o, v in r["plan_agreement"].items()},
                posterior_entropy_nats=r.get("posterior_entropy_nats"), posterior_maxp=r.get("posterior_maxp"), kappa=r.get("kappa"),
                context_only_rate_nats=r.get("context_only_rate_nats"))


def plans_of(arm, seed):
    """(PRIOR COV plans (256,16,20), VALID (256,16,20)) of any arm."""
    if arm in NEW:
        pc = torch.load(e3(arm, seed, "plans_std.pt"), weights_only=False)["S_cov"].long().numpy().reshape(256, 16, NS)
        va = torch.load(e3(arm, seed, "cond", "plans.pt"), weights_only=False)["VALID"].long().numpy()
        return pc, va
    return A.plans_cov(arm, seed)[0], A.valid_plans(arm, seed)


def rctx_block(seed):
    """§1.3: r_ctx numerator (PRIOR conditioning gap), denominator (VALID gap), and the log decomposition vs G-LAT-40."""
    I = boot_idx(256, 11 + seed)
    G = {}
    for a in PRIOR_ARMS:
        try:
            pc, va = plans_of(a, seed)
        except FileNotFoundError:
            continue
        Rs, Ro = va[:, 8:], np.roll(va, -2, 0)[:, 8:]
        num = (A.nn_to_refs(pc[:, :8], Ro) - A.nn_to_refs(pc[:, :8], Rs)).mean(1)
        den = (A.nn_to_refs(va[:, :8], Ro) - A.nn_to_refs(va[:, :8], Rs)).mean(1)
        G[a] = (num, den)
    out = {}
    for a, (num, den) in G.items():
        r = dict(numerator_prior_gap_slots=dict(est=float(num.mean()), ci95=ci(num[I].mean(1))),
                 denominator_valid_gap_slots=dict(est=float(den.mean()), ci95=ci(den[I].mean(1))),
                 r_ctx=dict(est=float(num.mean() / den.mean()), ci95=ci(num[I].mean(1) / den[I].mean(1))))
        if "LAT40" in G and a != "LAT40":
            n0, d0 = G["LAT40"]
            lr = np.log(num.mean() / den.mean()) - np.log(n0.mean() / d0.mean())
            ln = np.log(num.mean() / n0.mean()) if num.mean() > 0 and n0.mean() > 0 else float("nan")
            ld = np.log(den.mean() / d0.mean())
            r["vs_LAT40"] = dict(log_r_ratio=float(lr), log_numerator_ratio=float(ln), log_denominator_ratio=float(ld),
                                 numerator_share_of_log_ratio=float(ln / lr) if lr else None,
                                 denominator_share_of_log_ratio=float(-ld / lr) if lr else None,
                                 r_ratio=float(np.exp(lr)), numerator_ratio=float(np.exp(ln)), denominator_ratio=float(np.exp(ld)))
        out[a] = r
    return out


def coordination(seed, names):
    try:
        import simevents as SE
        import s3a_analyze as SA
    except Exception as e:                                           # pragma: no cover
        return dict(status=f"not computed: {e}")
    pool = SE.p3_pool("dev3t")
    lawv = np.array([SA.T.law(pool, i)["v"].var(0).sum() for i in range(256)])
    sets, _ = SA.build_sets(pool)
    sets = dict(all=sets["all"])
    S, KT = {}, {}
    for a, dn in names.items():
        ed = os.path.join(EVAL3, dn)
        cache = os.path.join(Q.RUNS, "amend_cache", dn) if dn.startswith("P3_") else (
            os.path.join(C.RUNS3, "amend_cache", dn) if dn.startswith(("GLAT", "GHIER")) else os.path.join(Q.RUNS2, "amend_cache", dn))
        try:
            F = SA.load_arm(ed, pool, cache)
        except FileNotFoundError:
            F = None
        if F is None:
            S[a] = "not run"; continue
        try:
            s = SA.arm_summary(F, lawv, sets)
        except Exception as e:
            S[a] = f"error: {type(e).__name__}: {e}"; continue
        co = s["cv"]["all"]["coordination_all_samples"]
        S[a] = dict(kappa_T=co["kappa_T"], D_T=co["D_T"], design_check_shared_S=s["design_check_shared_S"])
        KT[a] = s["cv"]["_kt"]
    return S, KT


def coord2(seed):
    names = dict(GLAT=f"GLAT_s{seed}__dev3t", GHIER=f"GHIER_s{seed}__dev3t", GFLAT=f"P2_GFLAT_s{seed}__dev3t",
                 LAT40=f"P2_LAT40_s{seed}__dev3t", C0=f"P2_C0_s{seed}__dev3t", LAT40SG=f"P3_LAT40SG_s{seed}__dev3t", C0ST=f"P3_C0ST_s{seed}__dev3t")
    r = coordination(seed, names)
    if isinstance(r, dict):
        return r
    S, KT = r
    con = {}
    for nm, (a, b) in CONTRASTS.items():
        if a in KT and b in KT and KT[a] is not None and KT[b] is not None:
            con[nm] = dict(est=S[a]["kappa_T"]["est"] - S[b]["kappa_T"]["est"], ci95=ci(KT[a] - KT[b]))
    return dict(per_arm=S, contrasts=con)


def cond2(seed):
    out = {}
    for a in ("LAT40", "LAT40SG", "C0", "C0ST"):
        try:
            pc, va = plans_of(a, seed)
        except FileNotFoundError:
            out[a] = "not run"; continue
        blk = dict(plan_stats=A.plan_stats(pc[:, :8], va, seed), within_context_diversity=float(A.pairwise_within(pc).mean()),
                   pooled_prior=A.ent_live(pc), pooled_valid=A.ent_live(va))
        d = edir_any(a, seed, "cond")
        I = boot_idx(256, 21 + seed)
        dec = {}
        for t in ("VALID", "OTHER", "RECOMB", "PRIOR"):
            f = os.path.join(d, f"score_{t}.npz")
            if os.path.exists(f):
                z = dict(np.load(f))
                p = 1 - z["cov_ill"].astype(float)
                ok = np.isfinite(z["cov_cov"]) & np.isfinite(z["cov_cov_ceiling_ctx"])
                dec[t] = dict(precision=dict(est=float(p.mean()), ci95=ci(p[I].mean(1))), cov_over_ceiling=float(z["cov_cov"][ok].mean() / z["cov_cov_ceiling_ctx"][ok].mean()))
        blk["decoded"] = dec
        out[a] = blk
    return out


def curves(seed):
    out = {}
    for a in ("LAT40", "LAT40SG", "C0", "C0ST"):
        p = os.path.join(Q.RUNS if a in NEW else Q.RUNS2, f"gen_{a}_s{seed}", "log.jsonl")
        if not os.path.exists(p):
            out[a] = "not run"; continue
        rows = [json.loads(l) for l in open(p) if l.strip()]
        ev = [r["eval"] for r in rows if "eval" in r]
        tr = [r for r in rows if "step" in r]
        keep = ("step", "loss", "loss_r", "loss_s", "loss_prior", "commit", "loss_commit", "live_latent", "kappa", "q_entropy", "mi_batch", "sec")
        out[a] = dict(eval_every_500=[{k: e[k] for k in ("step", "fwd_ce", "posterior_gain", "ce_own_plan") if k in e} for e in ev],
                      train_every_500=[{k: r[k] for k in keep if k in r} for r in tr if r["step"] % 500 == 0 or r["step"] == 1],
                      final_step=tr[-1]["step"] if tr else None, wall_sec=tr[-1]["sec"] if tr else None)
    return out


def flags2(seed, Qd, coord, ev):
    """PROTOCOL_PPL2.md §4.1 information-discard and collapse rules, unchanged, for the PPL-3 arms."""
    out = {}
    if "GLAT" not in Qd:
        return "not run"
    pg_glat = (json.load(open(e2("GLAT", seed, "pgain.json"))) if os.path.exists(e2("GLAT", seed, "pgain.json")) else {}).get("posterior_gain")
    o_glat = A.load_std("GLAT_ORACLE", seed, ev, need_frames=False)
    o_glat = float((1 - o_glat["z"]["val_ill"].astype(float)).mean()) if o_glat else None
    kt = coord.get("per_arm", {}) if isinstance(coord, dict) else {}
    kt_glat = kt.get("GLAT", {}).get("kappa_T", {}).get("est") if isinstance(kt.get("GLAT"), dict) else None
    for a in NEW:
        r = {}
        if f"{a}_ORACLE" in Qd and o_glat is not None:
            r["oracle_below_glat_oracle_minus_0_05"] = Qd[f"{a}_ORACLE"]["precision"][0] < o_glat - 0.05
        pg = (pathway_gain(a, seed) or {}).get("posterior_gain")
        if pg is not None:
            r["collapse_posterior_gain_lt_0_05"] = pg < 0.05
            if pg_glat:
                r["posterior_gain_below_half_glat"] = pg < 0.5 * pg_glat
        if isinstance(kt.get(a), dict) and kt_glat is not None:
            r["collapse_kappa_T_below_glat_minus_0_05"] = kt[a]["kappa_T"]["est"] < kt_glat - 0.05
        out[a] = r
    return out


# ------------------------------------------------------------------------------------------------ Phase 1.2 / Phase 4
def cmp_conditions(arm, seed, ev):
    """condition -> per-context arrays (val 1,024): precision, idn_failure, pos_err (FE); COV arrays where they exist."""
    out = {}

    def add(name, x, n=1024, src=None):
        if x is None:
            return
        v = A.val_arrays(x)
        r = {k: np.asarray(v[k])[:n] for k in ("precision", "idn_failure", "pos_err_true_px") if k in v}
        ca = A.cov_arrays(x) if name in ("NONE", "PRIOR_random20", "PRIOR_slot20") or name.startswith("PRIORCOV") else None
        if ca:
            r["cov"] = ca["cov"]; r["spread"] = ca["spread"]
        r["source"] = src
        out[name] = r
    add("NONE", item_np(e3(arm, seed, "compact", "NONE"), ev), src="ppl3 compact NONE")
    add("PRIOR_random20", A.load_std(arm, seed, ev), src="ppl2 std rows 0..1023")
    add("PRIOR_slot20", A.load_std(f"{arm}_slot", seed, ev), src="ppl2 std_slot rows 0..1023")
    add("ORACLE_20", A.load_std(f"{arm}_ORACLE", seed, ev), src="ppl2 swap ORACLE rows 0..1023")
    add("SHUF_20", A.load_std(f"{arm}_SHUF", seed, ev), src="ppl2 swap SHUF rows 0..1023")
    for m in MS:
        for kind in ("ORACLE_first", "ORACLE_rand", "PRIOR_slot", "PRIOR_random"):
            add(f"{kind}{m}", item_np(e2(arm, seed, "prefix", f"{kind}{m}"), ev), src="ppl2 prefix")
        for kind in ("SHUF_first", "SHUF_rand"):
            add(f"{kind}{m}", item_np(e3(arm, seed, "compact", f"{kind}{m}"), ev), src="ppl3 compact")
        add(f"PRIORCOV_slot{m}", item_np(e3(arm, seed, "compact", f"PRIORCOV_slot{m}"), ev), src="ppl3 compact (val + COV)")
    return out


def dist_label(arm, cond):
    if cond.endswith("20") or cond in ("ORACLE_20", "PRIOR_random20", "PRIOR_slot20"):
        return "in distribution" if not cond.startswith("SHUF") else "mismatched plan (OOD by construction)"
    if cond.startswith("SHUF"):
        return "mismatched plan (OOD by construction)"
    if cond == "NONE":
        return "OOD (m = 0 never trained)"
    first = cond.startswith(("ORACLE_first", "PRIOR_slot", "PRIORCOV_slot"))
    if arm in B_ARMS and first:
        return "in distribution (first-m truncation)"
    return "OOD (realizer never saw this visibility pattern)"


def phase4_arm(arm, seed, ev, cost):
    conds = cmp_conditions(arm, seed, ev)
    I = boot_idx(1024, 4000 + seed)
    Ic = boot_idx(256, 4100 + seed)
    tab = {}
    for c, r in conds.items():
        row = dict(distribution=dist_label(arm, c), source=r["source"])
        for k in ("precision", "idn_failure", "pos_err_true_px"):
            if k in r:
                row[k] = est(boot_mean(r[k], I))
        if "cov" in r:
            row["cov_over_ceiling"] = est(boot_ratio(*r["cov"], Ic))
            row["spread_ratio"] = est(boot_ratio(*r["spread"], Ic))
        tab[c] = row
    out = dict(conditions=tab)
    # retained fraction f(m) = (Q(m) - Q(0)) / (Q(20) - Q(0)) on precision, per condition family
    fam = dict(PRIOR_slot=("PRIOR_slot", "PRIOR_slot20"), PRIOR_random=("PRIOR_random", "PRIOR_random20"),
               ORACLE_first=("ORACLE_first", "ORACLE_20"), ORACLE_rand=("ORACLE_rand", "ORACLE_20"))
    ret = {}
    if "NONE" in conds:
        q0 = conds["NONE"]["precision"]
        for nm, (pre, full) in fam.items():
            if full not in conds:
                continue
            q20 = conds[full]["precision"]
            den = q20 - q0
            dI = den[I].mean(1)
            meaningful = den.mean() >= 0.05 and ci(dI)[0] > 0
            r = dict(full_minus_none=dict(est=float(den.mean()), ci95=ci(dI)), denominator_meaningful=bool(meaningful))
            for m in MS:
                k = f"{pre}{m}"
                if k in conds and meaningful:
                    num = conds[k]["precision"] - q0
                    r[f"m{m}"] = dict(est=float(num.mean() / den.mean()), ci95=ci(num[I].mean(1) / dI))
                elif k in conds:
                    r[f"m{m}"] = "denominator not meaningful"
            ret[nm] = r
    out["retained_fraction_precision"] = ret if ret else "not run (NONE missing)"
    # plan control
    ctl = {}
    for m in MS + (20,):
        o = f"ORACLE_first{m}" if m != 20 else "ORACLE_20"
        s = f"SHUF_first{m}" if m != 20 else "SHUF_20"
        if o in conds and s in conds:
            d = conds[o]["precision"] - conds[s]["precision"]
            ctl[f"oracle_minus_shuf_precision_first{m}"] = dict(est=float(d.mean()), ci95=ci(d[I].mean(1)))
        if "NONE" in conds and "pos_err_true_px" in conds["NONE"]:
            fe0 = conds["NONE"]["pos_err_true_px"]
            if o in conds and "pos_err_true_px" in conds[o]:
                d = fe0 - conds[o]["pos_err_true_px"]
                ctl[f"plan_pull_FE_none_minus_oracle_first{m}_px"] = dict(est=float(d.mean()), ci95=ci(d[I].mean(1)))
            if s in conds and "pos_err_true_px" in conds[s]:
                d = conds[s]["pos_err_true_px"] - fe0
                ctl[f"mismatch_push_FE_shuf_first{m}_minus_none_px"] = dict(est=float(d.mean()), ci95=ci(d[I].mean(1)))
    for m in MS:
        o, s = f"ORACLE_rand{m}", f"SHUF_rand{m}"
        if o in conds and s in conds:
            d = conds[o]["precision"] - conds[s]["precision"]
            ctl[f"oracle_minus_shuf_precision_rand{m}"] = dict(est=float(d.mean()), ci95=ci(d[I].mean(1)))
    out["plan_control"] = ctl
    # §1.2 components
    comp = {}
    pce = e2(arm, seed, "prefix", "ce.json")
    if os.path.exists(pce):
        g = json.load(open(pce))["gain_vs_m0"]
        comp["realization_ce_gain"] = g
        comp["single_slot_share_rand1"] = g["rand_m1"] / g["rand_m20"]
        comp["redundancy_index"] = 1 - g["rand_m20"] / (20 * g["rand_m1"])
        comp["ordered_ce_first_minus_rand"] = {f"m{m}": g[f"first_m{m}"] - g[f"rand_m{m}"] for m in MS}
    for m in MS:
        for x, y, nm in ((f"ORACLE_first{m}", f"ORACLE_rand{m}", f"ordered_oracle_first_minus_rand_m{m}"),
                         (f"PRIOR_slot{m}", f"PRIOR_random{m}", f"ordered_prior_slot_minus_random_m{m}")):
            if x in conds and y in conds:
                d = conds[x]["precision"] - conds[y]["precision"]
                comp[nm] = dict(est=float(d.mean()), ci95=ci(d[I].mean(1)))
    if "NONE" in conds:
        comp["context_alone_precision"] = est(boot_mean(conds["NONE"]["precision"], I))
        for c in ("PRIOR_slot20", "PRIOR_random20", "ORACLE_20"):
            if c in conds:
                d = conds[c]["precision"] - conds["NONE"]["precision"]
                comp[f"{c}_minus_NONE"] = dict(est=float(d.mean()), ci95=ci(d[I].mean(1)))
        for m in MS:
            for c in (f"PRIOR_random{m}", f"ORACLE_rand{m}", f"PRIOR_slot{m}", f"ORACLE_first{m}"):
                if c in conds:
                    d = conds[c]["precision"] - conds["NONE"]["precision"]
                    comp[f"{c}_minus_NONE"] = dict(est=float(d.mean()), ci95=ci(d[I].mean(1)))
    out["ordering_components"] = comp
    # realizer relies mainly on context (§5.3)
    if "NONE" in conds and "PRIOR_random20" in conds:
        out["context_reliance_point"] = dict(none_precision=float(conds["NONE"]["precision"].mean()),
                                             prior20_precision=float(conds["PRIOR_random20"]["precision"].mean()),
                                             oracle20_precision=float(conds["ORACLE_20"]["precision"].mean()) if "ORACLE_20" in conds else None,
                                             none_ge_prior20_minus_0_05=bool(conds["NONE"]["precision"].mean() >= conds["PRIOR_random20"]["precision"].mean() - 0.05))
    out["_conds"] = conds
    return out


CALLS = {0: 4, 1: 5, 2: 6, 4: 6, 8: 7, 20: 8}


def flat_calls(seed, ev):
    out = {}
    for k in (4, 5, 6, 7, 8):
        x = item_np(e3("GFLAT", seed, "flatcalls", f"FLAT_pass{k}"), ev)
        if x is None:
            continue
        v = A.val_arrays(x)
        r = dict(precision=np.asarray(v["precision"]), idn_failure=np.asarray(v["idn_failure"]))
        ca = A.cov_arrays(x)
        if ca:
            r["cov"] = ca["cov"]
        out[k] = r
    x = A.load_std("GFLAT", seed, ev, need_frames=False)
    if x is not None:
        v = A.val_arrays(x)
        out["std8"] = dict(precision=np.asarray(v["precision"])[:1024], idn_failure=np.asarray(v["idn_failure"])[:1024], cov=A.cov_arrays(x)["cov"])
    return out


def matched(arm, seed, p4, fl):
    """PRIOR slot m (m calls from CALLS) vs G-FLAT at the same call count: paired over contexts."""
    I, Ic = boot_idx(1024, 4200 + seed), boot_idx(256, 4300 + seed)
    conds = p4["_conds"]
    out = {}
    for m, k in CALLS.items():
        c = "NONE" if m == 0 else ("PRIOR_slot20" if m == 20 else f"PRIORCOV_slot{m}")
        if c not in conds and m not in (0, 20):
            c = f"PRIOR_slot{m}"
        if c not in conds or k not in fl:
            out[f"m{m}_vs_FLAT{k}"] = "not run"; continue
        r = dict(plan_condition=c, calls=k)
        for q in ("precision", "idn_failure"):
            d = conds[c][q] - fl[k][q]
            r[q] = dict(est=float(d.mean()), ci95=ci(d[I].mean(1)), plan=float(conds[c][q].mean()), flat=float(fl[k][q].mean()))
        if "cov" in conds[c] and "cov" in fl[k]:
            a = boot_ratio(*conds[c]["cov"], Ic); b = boot_ratio(*fl[k]["cov"], Ic)
            r["cov_over_ceiling"] = dict(est=a[0] - b[0], ci95=ci(a[1] - b[1]), plan=a[0], flat=b[0])
        out[f"m{m}_vs_FLAT{k}"] = r
    return out


def efficiency_rule(p4all):
    """§5.3: a shortened setting (m < 20) non-inferior to G-FLAT at matched calls on precision AND COV (95% LB > -0.05)
    at both seeds."""
    res = {}
    for arm in CMP_ARMS:
        for m in (0, 1, 2, 4, 8):
            key = f"m{m}_vs_FLAT{CALLS[m]}"
            rows = [p4all.get(f"s{s}", {}).get(arm, {}).get("matched", {}).get(key) for s in Q.SEEDS]
            if any(not isinstance(r, dict) or "cov_over_ceiling" not in r for r in rows):
                res[f"{arm} {key}"] = "not run / no COV"
                continue
            res[f"{arm} {key}"] = bool(all(r["precision"]["ci95"][0] > -0.05 and r["cov_over_ceiling"]["ci95"][0] > -0.05 for r in rows))
    return res


def p3short(seed):
    names = {a: f"P3_{a}_s{seed}_short1__dev3t" for a in CMP_ARMS}
    names.update({f"{a}_full": f"P2_{a}_s{seed}__dev3t" for a in CMP_ARMS})
    names.update(GFLAT=f"P2_GFLAT_s{seed}__dev3t", GHIER=f"GHIER_s{seed}__dev3t")
    r = coordination(seed, names)
    if isinstance(r, dict):
        return r
    S, KT = r
    con = {}
    for a in CMP_ARMS:
        if a in KT and f"{a}_full" in KT:
            con[f"{a} short1 - full"] = dict(est=S[a]["kappa_T"]["est"] - S[f"{a}_full"]["kappa_T"]["est"], ci95=ci(KT[a] - KT[f"{a}_full"]))
    return dict(per_arm=S, contrasts=con)


# ------------------------------------------------------------------------------------------------ main
def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k != "_conds"}
    return o


def main():
    ev = C.dev2()
    cost = json.load(open(os.path.join(Q.RES, "cost.json"))) if os.path.exists(os.path.join(Q.RES, "cost.json")) else "not run"
    per, p4 = {}, {}
    for seed in Q.SEEDS:
        t = time.time()
        Qd, K = quality2(seed, ev)
        co = coord2(seed)
        per[f"s{seed}"] = dict(quality={a: {m: est(v) for m, v in q.items()} for a, q in Qd.items()},
                               ctxdep={a: {m: est(v) for m, v in k.items()} for a, k in K.items()},
                               primary=primary2(Qd, K), shares_of_posterior_type_gap=shares(Qd), shortcut_diagnostic=shortcut(K),
                               gaps=gaps2(Qd), posterior_gain={a: pathway_gain(a, seed) for a in ("GLAT", "LAT40", "LAT40SG", "C0", "C0ST")},
                               ctxuse={a: ctxuse_json(a, seed) for a in ("LAT40", "LAT40SG", "C0", "C0ST")},
                               cond=cond2(seed), coordination=co, training_curves=curves(seed), flags=flags2(seed, Qd, co, ev),
                               rctx_normalization=rctx_block(seed), sec=None)
        fl = flat_calls(seed, ev)
        p4[f"s{seed}"] = {}
        for arm in CMP_ARMS:
            r = phase4_arm(arm, seed, ev, cost)
            r["matched"] = matched(arm, seed, r, fl)
            p4[f"s{seed}"][arm] = r
        p4[f"s{seed}"]["GFLAT_calls"] = {str(k): dict(precision=float(v["precision"].mean()), idn_failure=float(v["idn_failure"].mean()))
                                        for k, v in fl.items()}
        p4[f"s{seed}"]["coordination_short_plan"] = p3short(seed)
        per[f"s{seed}"]["sec"] = time.time() - t
    out = dict(phase2=dict(per_seed=per, branch=branch(per)), phase4=dict(per_seed=strip(p4), efficiency_rule=efficiency_rule(p4)),
               phase1_cost=cost, protocol="PROTOCOL_PPL3.md", ledger_total_h=C.ledger.total(), at=time.strftime("%Y-%m-%d %H:%M:%S"))
    A.write(out, OUT)
    return out


if __name__ == "__main__":
    main()
