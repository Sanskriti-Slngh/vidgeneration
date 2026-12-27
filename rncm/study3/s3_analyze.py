"""Study 3 analysis (12 h tier: S3-1 replication, S3-2 coordination): every rule of PREREG.md applied mechanically.
Reads runs/s3/eval/<name>/ and results/s3/readout_calibration.json; writes results/s3/analysis.json. Missing inputs are
reported as "incomplete", never imputed. CPU only. --smoke runs every function on the S3-0 smoke outputs (8 contexts,
technical check only) and writes results/s3/phase0/analyze_smoke.json.
usage: CUDA_VISIBLE_DEVICES=-1 venv python rncm/study3/s3_analyze.py [--smoke]"""
import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s3common as C  # noqa: E402
import estimators as ES  # noqa: E402
import gates as G  # noqa: E402
import simevents as SE  # noqa: E402

NB = 10_000
EV = os.path.join(C.RUNS3, "eval")
SMOKE = False
P_S, F_R, N_PAIR = 16, 8, 16
VALID_FLOOR = 0.5                 # H3-1: an arm's valid-event rate below this cannot support coordination
MES = dict(ill=0.05, precision=0.05, cov=0.05, excess_tv=0.05, kappa=0.15, coverage=0.05)
KAPPA_MIN, R_ONLY_MAX, S_ONLY_MIN = 0.5, 0.2, 0.5      # H3-1 (absolute)


# ------------------------------------------------------------------------------------------------------------ io
def edir(name):
    return os.path.join(EV, name + ("_smoke" if SMOKE else ""))


def ready(name, what="score", d=None):
    return os.path.exists(os.path.join(d or edir(name), "DONE_score" if what == "score" else "DONE_gen"))


def dirs(name):
    """amendment S3-A (review finding 4): an arm evaluated under the amendment writes ALL its outputs (dev2 std, G6
    pathway, masked family and the dev3t Phase 3 items) to <name>__dev3t; arms evaluated before it use <name>. dev2 and
    pathway files are pool-independent and are looked up in <name> first, then <name>__dev3t."""
    return [edir(name)] if SMOKE else [edir(name), os.path.join(EV, name + "__dev3t")]


def find(name, fname):
    for d in dirs(name):
        if os.path.exists(os.path.join(d, fname)):
            return os.path.join(d, fname)
    return None


def p3_dir(name, pool_tag):
    """Phase 3 items are pool-specific: dev3ev outputs in <name>, dev3t outputs in <name>__dev3t (never mixed)."""
    return edir(name) if (SMOKE or pool_tag == "dev3ev") else os.path.join(EV, name + "__dev3t")


def rho():
    c = json.load(open(SE.CAL_PATH, encoding="utf-8"))
    r = c.get("rho_present")
    assert r is not None and np.isfinite(r), "readout not calibrated"
    return float(r), c


def std_arrays(name):
    p = find(name, "fwd2.npz")
    if p is None:
        return None
    d = os.path.dirname(p)
    # std-only evaluations (S3-1 hold: GHIER_s41) mark DONE_score_std; Phase 3 readiness is unaffected
    if not (ready(name, d=d) or os.path.exists(os.path.join(d, "DONE_score_std"))):
        return None
    z = dict(np.load(p))
    out = dict(ill=z["val_ill"].astype(float), idn=z["val_idn"].astype(float), det=z["val_det_px"].astype(float),
               cov=z["cov_cov"].astype(float), ceil=z["cov_cov_ceiling_ctx"].astype(float))
    out["precision"] = 1 - out["ill"]
    for k in ("level_ce", "tokgates", "pathway"):
        q = find(name, f"{k}.pt")
        out[k] = torch.load(q, weights_only=False) if q is not None else None
    for X in ("gen", "masked", "masked_reenc", "masked_up"):
        q = find(name, f"cov_{X}.npz")
        if q is not None:
            out[f"cov_{X}"] = dict(np.load(q))["cov_cov"].astype(float)
    return out


def events(r, rh):
    """valid class per sample after the presence rule (-1 = invalid / unreadable) and the reason code."""
    cls = np.asarray(r["ev_cls"]).astype(int)
    reason = np.asarray(r["ev_reason"]).astype(int).copy()
    reason[(reason == 0) & (np.asarray(r["ev_presence"]) < rh)] = 3
    return np.where(reason == 0, cls, -1), reason


def p3_arrays(name, rh, pool_tag="dev3ev"):
    d = p3_dir(name, pool_tag)
    if not ready(name, d=d) or not os.path.exists(os.path.join(d, "nested.pt")):
        return None
    n = torch.load(os.path.join(d, "nested.pt"), weights_only=False)
    c = torch.load(os.path.join(d, "coupled.pt"), weights_only=False)
    En, Rn = events(n, rh)
    Ec, Rc = events(c, rh)
    k = En.shape[0]
    out = dict(E=En.reshape(k, P_S, F_R), reason=Rn.reshape(k, P_S, F_R), Ec=Ec.reshape(k, N_PAIR, 4), n_ctx=k)
    tr = os.path.join(d, "nested_tracked.npz")
    out["traj"] = np.load(tr)["tracked"][:, :, 1:].reshape(k, P_S, F_R, -1) if os.path.exists(tr) else None    # frames 5..14
    out["app"] = n["app"].float().numpy().reshape(k, P_S, F_R, -1)
    out["sharp"] = n["sharp"].float().numpy().reshape(k, P_S, F_R)
    pw = find(name, "pathway.pt")
    out["pathway"] = torch.load(pw, weights_only=False) if pw is not None else None
    return out


# ------------------------------------------------------------------------------------------------------------ stats
def boot_idx(n, seed=12345):
    return np.random.default_rng(seed + n).integers(0, n, size=(NB, n))


def ci(s):
    return [float(np.nanquantile(s, 0.025)), float(np.nanquantile(s, 0.975))]


def paired(a, b, den=None):
    """improvement samples of mean(a) - mean(b) over contexts defined in both (optionally / mean(den)); context bootstrap."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if den is not None:
        den = np.asarray(den, float); ok &= np.isfinite(den)
    a, b = a[ok], b[ok]
    I = boot_idx(len(a))
    s = a[I].mean(1) - b[I].mean(1)
    est = a.mean() - b.mean()
    if den is not None:
        dd = den[ok]
        s = s / dd[I].mean(1); est = est / dd.mean()
    return float(est), s, int(ok.sum())


def classify(tests, alpha=0.05):
    """Study 2's rule (s2_analyze.classify): Holm step-down over the family; supported / harmful need a Holm rejection,
    the sign, |est| >= MES and the rank-level CI excluding 0; equivalent: that CI inside +-MES; else inconclusive."""
    for t in tests:
        t["p"] = float(min(1.0, 2 * min((t["s"] <= 0).mean(), (t["s"] >= 0).mean())))
    order = sorted(range(len(tests)), key=lambda i: tests[i]["p"])
    m, run = len(tests), 0.0
    for rank, i in enumerate(order):
        t = tests[i]
        run = max(run, min(1.0, (m - rank) * t["p"]))
        t["p_holm"], t["holm_reject"] = float(run), bool(run <= alpha)
        a = alpha / (m - rank)
        lo, hi = np.quantile(t["s"], [a / 2, 1 - a / 2])
        t["ci_holm"], t["ci95"] = [float(lo), float(hi)], ci(t["s"])
        mes = t["mes"]
        if lo > 0 and t["est"] >= mes:
            c = "supported"
        elif hi < 0 and t["est"] <= -mes:
            c = "harmful"
        elif -mes < lo and hi < mes:
            c = "equivalent"
        else:
            c = "inconclusive"
        t["class"] = "inconclusive" if c in ("supported", "harmful") and not t["holm_reject"] else c
    for t in tests:
        t.pop("s", None)
    return tests


def min_over_seeds(classes):
    """principal claims: a class holds only if it holds at every seed; otherwise inconclusive."""
    return classes[0] if classes and all(c == classes[0] for c in classes) else "inconclusive"


# ------------------------------------------------------------------------------------------------------------ gates
def tok_gates(name, parent=None):
    s = std_arrays(name)
    if s is None or s["tokgates"] is None:
        return "incomplete"
    tg = s["tokgates"]
    codes = tg["codes"].long().numpy()
    gid = C.Mo.GROUP_OF.numpy()
    out = dict(tokenizer=tg["tok"], psnr_upto=tg["psnr_upto"], psnr_mean_video=tg["psnr_mean_video"])
    out["G1"] = {f"G{g}": G.decide(G.usage_gate, codes[:, gid == g].astype(np.int64)) for g in range(4)}
    out["G1_pass"] = all(v["pass"] for v in out["G1"].values())
    pp = None
    if parent is not None:
        sp = std_arrays(parent)
        pp = sp["tokgates"]["psnr_upto"][3] if sp is not None and sp["tokgates"] is not None else None
    prefix = {k: v for k, v in tg["psnr_upto"].items() if k < 3} if C.tok_arm(tg["tok"]) == "A_ovr" else None
    out["G2"] = G.decide(G.recon_gate, tg["psnr_upto"][3], psnr_parent=pp, psnr_prefix=prefix,
                         psnr_mean_video=tg["psnr_mean_video"] if prefix else None)
    out["G2_parent"] = parent if pp is not None else "unavailable"
    if s["level_ce"] is not None:
        uni = [G.unigram_entropy(codes[:, gid == g].astype(np.int64)) for g in range(4)]
        out["G3_flag"] = G.decide(G.chance_gate, s["level_ce"]["fwd_ce"], uni)
    return out


def pathway_gates(name, arm):
    q = find(name, "pathway.pt")                    # G6 uses dev2 only: independent of the Phase 3 pool
    if q is None:
        return "incomplete"
    pw = torch.load(q, weights_only=False)
    if arm == "naive":
        return dict(G6=G.decide(G.naive_control_gate, pw["kl_swap"]), **{k: v for k, v in pw.items()})
    return dict(G6=G.decide(G.pathway_gate, pw["kl_swap"], posterior_gain=pw.get("posterior_gain") if arm == "lat" else None),
                **{k: v for k, v in pw.items()})


# ------------------------------------------------------------------------------------------------------------ P3 stats
def law_of(pool, i):
    return np.asarray(pool.ev[i]["law"], float)


def kappa_parts(E):
    """per context A_w, A_b (nan if undefined) of nested outcomes E (n, P, F)."""
    aw, ab, nv = [], [], []
    for i in range(E.shape[0]):
        K = int(max(E[i].max(), 0) + 1)
        c = ES.agreement_components(E[i], max(K, 1))
        ok = c["aw_den"] > 0 and c["ab_den"] > 0
        aw.append(c["aw_num"] / c["aw_den"] if ok else np.nan); ab.append(c["ab_num"] / c["ab_den"] if ok else np.nan)
        nv.append(c["n_valid"] / c["n"])
    return np.array(aw), np.array(ab), np.array(nv)


def kappa_boot(E, seed=0):
    aw, ab, nv = kappa_parts(E)
    ok = np.isfinite(aw)
    est = ES.kappa_pooled([ES.agreement_components(E[i], int(max(E[i].max(), 0) + 1)) for i in range(E.shape[0])])
    if ok.sum() < 2:
        return dict(est, ci95=[np.nan, np.nan], samples=None)
    a, b = aw[ok], ab[ok]
    I = boot_idx(len(a), 777 + seed)
    Aw, Ab = a[I].mean(1), b[I].mean(1)
    s = (Aw - Ab) / (1 - Ab)
    return dict(est, ci95=ci(s), samples=s, n_ctx_defined=int(ok.sum()))


def change_rates(Ec):
    """coupled (n, Q, 4): rows (sa, ra), (sa, rb), (sb, ra), (sb, rb). R-only: same S key, different R key; S-only: same
    R key, different S key. Per context: share of pairs with both outcomes valid whose events differ; nan if none."""
    def rate(x, y):
        ok = (x >= 0) & (y >= 0)
        ch = (x != y) & ok
        n = ok.sum(1)
        return np.where(n > 0, ch.sum(1) / np.maximum(n, 1), np.nan), ok.mean(1)
    r1, v1 = rate(np.concatenate([Ec[:, :, 0], Ec[:, :, 2]], 1), np.concatenate([Ec[:, :, 1], Ec[:, :, 3]], 1))
    s1, w1 = rate(np.concatenate([Ec[:, :, 0], Ec[:, :, 1]], 1), np.concatenate([Ec[:, :, 2], Ec[:, :, 3]], 1))
    return dict(r_only=r1, s_only=s1, r_pair_valid=v1, s_pair_valid=w1)


def mean_ci(x, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return dict(est=float(np.mean(x)) if len(x) else np.nan, ci95=[np.nan, np.nan], n=len(x))
    I = boot_idx(len(x), 999 + seed)
    return dict(est=float(x.mean()), ci95=ci(x[I].mean(1)), n=len(x))


def column_table(p, pool):
    """per context column scores (excess_tv, coverage, cond_cov, excess_ent, valid) and the L2 calibration estimate."""
    null = ES.NullCache(n_mc=2000)
    rows = []
    for i in range(p["n_ctx"]):
        law = law_of(pool, i)
        r = ES.column_scores(p["E"][i], law, null, key=i)
        r["l2"] = ES.l2_calibration(p["E"][i], law)
        rows.append(r)
    return {k: np.array([r[k] for r in rows], float) for k in rows[0]}


def validity_kappa(E):
    """compensation (question 4): agreement share of validity (valid = 1, invalid = 0) between vs within prefixes.
    High = an S draw decides whether the event is legal (finer levels do not rescue it); 0 = validity is decided within R."""
    V = (E >= 0).astype(int)
    return kappa_boot(V, seed=5)


def prefix_validity_profile(E):
    v = (E >= 0).mean(2)                                                # n, P: share of a prefix's completions valid
    return dict(all_invalid=float((v == 0).mean()), mixed=float(((v > 0) & (v < 1)).mean()), all_valid=float((v == 1).mean()),
                rescue_given_invalid_sibling=_rescue(E))


def _rescue(E):
    """P(completion valid | another completion of the same prefix is invalid), pooled over (context, prefix) pairs."""
    V = (E >= 0)
    n_inv = (~V).sum(2)
    F = E.shape[2]
    num = (V.sum(2) * n_inv).sum()                 # ordered pairs (valid, invalid) within a prefix
    den = ((F - 1) * n_inv).sum()                  # ordered pairs (any other, invalid)
    return float(num / den) if den else float("nan")


def var_shares(p):
    out = {}
    for key in ("traj", "app"):
        Y = p.get(key)
        if Y is None:
            out[key] = "incomplete"; continue
        comps = []
        for i in range(Y.shape[0]):
            y = Y[i]
            if np.isfinite(y).all():
                comps.append(G.variance_components(y))
        out[key] = G.variance_share(comps) if comps else "no finite contexts"
        if comps:
            b, w = np.array([c["between"] for c in comps]), np.array([c["within"] for c in comps])
            I = boot_idx(len(b), 4242)
            out[key]["ci95"] = ci(b[I].mean(1) / (b[I].mean(1) + w[I].mean(1)))
    return out


def p3_summary(name, pool, pool_tag="dev3ev"):
    p = p3_arrays(name, RHO, pool_tag)
    if p is None:
        return None, "incomplete"
    E = p["E"]
    k = kappa_boot(E)
    cr = change_rates(p["Ec"])
    col = column_table(p, pool)
    rs = np.bincount(p["reason"].ravel(), minlength=5)
    s = dict(n_ctx=p["n_ctx"], valid_rate=float((E >= 0).mean()),
             invalid_reasons=dict(zip(["valid", "pre_bounce", "no_class", "absent", "blend"], (rs / rs.sum()).round(4).tolist())),
             kappa={kk: v for kk, v in k.items() if kk != "samples"},
             r_only_change=mean_ci(cr["r_only"], 1), s_only_change=mean_ci(cr["s_only"], 2),
             coupled_pair_valid=dict(r=float(np.mean(cr["r_pair_valid"])), s=float(np.mean(cr["s_pair_valid"]))),
             columns={kk: mean_ci(v, 3 + j) for j, (kk, v) in enumerate(col.items())},
             mi_share_descriptive=float(np.nanmean([ES.mi_share(E[i], int(max(E[i].max(), 0) + 1), "chaoshen")
                                                     if (E[i] >= 0).sum() > 1 else np.nan for i in range(len(E))])),
             compensation=dict(validity_kappa={kk: v for kk, v in validity_kappa(E).items() if kk != "samples"},
                               prefix_validity=prefix_validity_profile(E)),
             variance_shares=var_shares(p),
             sharpness=float(np.nanmean(p["sharp"])))
    return dict(p=p, k=k, cr=cr, col=col), s


# ------------------------------------------------------------------------------------------------------------ families
def h3_0():
    """Family R: A_ovr - A on ILL and COV / ceiling at tokenizer seed 1 (generator seed 41); seed 0 under the same
    protocol (generator seeds 40, 41) for the replication / seed-luck reading."""
    pairs = dict(tok1_gen41=("A_ovr_s1", "A_s1"), tok0_gen40=("GHIER_s40", "Aref_s40"), tok0_gen41=("GHIER_s41", "Aref_s41"))
    res = {}
    for tag, (x, y) in pairs.items():
        X, Y = std_arrays(x), std_arrays(y)
        if X is None or Y is None:
            res[tag] = "incomplete"; continue
        tests = []
        est, s, n = paired(Y["ill"], X["ill"]); tests.append(dict(name="ILL", est=est, s=s, mes=MES["ill"], n=n))
        est, s, n = paired(X["cov"], Y["cov"], den=Y["ceil"]); tests.append(dict(name="COV/ceiling", est=est, s=s, mes=MES["cov"], n=n))
        res[tag] = dict(tests=classify(tests), arms=dict(x=x, y=y),
                        means={a: dict(ill=float(np.nanmean(A["ill"])), cov_over_ceiling=float(np.nanmean(A["cov"]) / np.nanmean(A["ceil"])),
                                       idn=float(np.nanmean(A["idn"])), det=float(np.nanmean(A["det"])))
                               for a, A in ((x, X), (y, Y))})
    if not isinstance(res.get("tok1_gen41"), dict):
        return dict(res, verdict="incomplete")
    t1 = {t["name"]: t for t in res["tok1_gen41"]["tests"]}
    rep = all(t["class"] == "supported" for t in t1.values())
    luck = {}
    if isinstance(res.get("tok0_gen40"), dict):
        t0 = {t["name"]: t for t in res["tok0_gen40"]["tests"]}
        for m in t1:
            luck[m] = bool(t0[m]["est"] > 0 and t1[m]["ci95"][1] < 0.5 * t0[m]["est"])
    if rep:
        verdict = "replicated: A_ovr better than A on ILL and COV / ceiling at tokenizer seed 1"
    elif any(luck.values()):
        verdict = "not replicated, with evidence that seed 0 overstated the effect (seed-1 CI below half the seed-0 estimate on " + \
                  ", ".join(m for m, v in luck.items() if v) + ")"
    else:
        verdict = "not replicated (failure to replicate; NOT evidence of seed luck: the seed-1 interval does not exclude half the seed-0 effect)"
    return dict(res, seed_luck_rule="seed-1 95% CI upper bound < 0.5 x seed-0 estimate (same protocol, generator seed 40)",
                seed_luck=luck, verdict=verdict)


def h3_1(S3):
    """absolute criteria at each G-HIER seed: kappa 95% LB >= 0.5, R-only change 95% UB <= 0.2, S-only change 95% LB >= 0.5,
    valid-event rate >= 0.5."""
    out = {}
    for name in ("GHIER_s40", "GHIER_s41"):
        s = S3.get(name)
        if not isinstance(s, dict):
            out[name] = "incomplete"; continue
        crit = dict(valid_rate=s["valid_rate"] >= VALID_FLOOR, kappa=s["kappa"]["ci95"][0] >= KAPPA_MIN,
                    r_only=s["r_only_change"]["ci95"][1] <= R_ONLY_MAX, s_only=s["s_only_change"]["ci95"][0] >= S_ONLY_MIN)
        out[name] = dict(criteria=crit, all=all(crit.values()), kappa=s["kappa"]["kappa"], kappa_ci95=s["kappa"]["ci95"],
                         r_only=s["r_only_change"], s_only=s["s_only_change"], valid_rate=s["valid_rate"])
    if any(not isinstance(v, dict) for v in out.values()):
        return dict(out, verdict="incomplete")
    ok = all(v["all"] for v in out.values())
    return dict(out, verdict="supported (both seeds)" if ok else "not supported")


def arm_compare(x, y, S3, P3, tag, metrics):
    """improvement of arm x over arm y at one seed. metrics: precision, cov (dev2), excess_tv, coverage (dev3ev columns),
    kappa (dev3ev, secondary)."""
    X, Y = std_arrays(x), std_arrays(y)
    tests = []
    for m in metrics:
        if m == "precision":
            if X is None or Y is None:
                return "incomplete"
            est, s, n = paired(X["precision"], Y["precision"])
        elif m == "cov":
            if X is None or Y is None:
                return "incomplete"
            est, s, n = paired(X["cov"], Y["cov"], den=Y["ceil"])
        elif m in ("excess_tv", "coverage"):
            if P3.get(x) is None or P3.get(y) is None:
                return "incomplete"
            a, b = P3[x]["col"][m], P3[y]["col"][m]
            est, s, n = paired(b, a) if m == "excess_tv" else paired(a, b)     # lower excess TV is better
        else:
            raise ValueError(m)
        tests.append(dict(name=f"{tag}:{m}", metric=m, est=est, s=s, mes=MES[m], n=n))
    return tests


def kappa_diff(x, y, P3):
    if P3.get(x) is None or P3.get(y) is None:
        return "incomplete"
    a, b = P3[x]["k"]["samples"], P3[y]["k"]["samples"]
    if a is None or b is None:
        return "undefined"
    return dict(est=float(P3[x]["k"]["kappa"] - P3[y]["k"]["kappa"]), ci95_unpaired=ci(a - b), mes=MES["kappa"],
                note="descriptive (independent bootstrap draws; contexts are shared, so this interval is conservative)")


def confirmatory(S3, P3):
    """Holm family per seed over H3-2 (G-HIER - G-NOISE: precision, excess TV, COV / ceiling) and H3-3 (G-HIER - G-LAT:
    COV / ceiling, excess TV). Equal-step comparisons (G-NOISE trains 2.33x the compute of G-HIER, PREREG.md)."""
    per_seed = {}
    for sd in (40, 41):
        h, nz, lt = f"GHIER_s{sd}", f"GNOISE_s{sd}", f"GLAT_s{sd}"
        t2 = arm_compare(h, nz, S3, P3, "H3-2", ("precision", "excess_tv", "cov"))
        t3 = arm_compare(h, lt, S3, P3, "H3-3", ("cov", "excess_tv"))
        if t2 == "incomplete" or t3 == "incomplete":
            per_seed[sd] = "incomplete"; continue
        per_seed[sd] = classify(t2 + t3)
    if any(v == "incomplete" for v in per_seed.values()):
        return dict(per_seed=per_seed, verdicts="incomplete")
    cls = {}
    for t in per_seed[40]:
        cls[t["name"]] = min_over_seeds([next(u["class"] for u in per_seed[sd] if u["name"] == t["name"]) for sd in (40, 41)])
    pooled = {}
    for t in per_seed[40]:
        a = [next(u for u in per_seed[sd] if u["name"] == t["name"]) for sd in (40, 41)]
        pooled[t["name"]] = dict(est=float(np.mean([u["est"] for u in a])), per_seed=[u["est"] for u in a],
                                 ci95_per_seed=[u["ci95"] for u in a])

    def verdict(prefix, primaries):
        c = [cls[f"{prefix}:{m}"] for m in primaries]
        if any(x == "harmful" for x in c):
            return "comparison arm better on " + ", ".join(m for m, x in zip(primaries, c) if x == "harmful")
        if any(x == "supported" for x in c):
            return "G-HIER better on " + ", ".join(m for m, x in zip(primaries, c) if x == "supported")
        if all(x == "equivalent" for x in c):
            return "equivalent on every primary metric"
        return "inconclusive"
    v2 = verdict("H3-2", ("precision", "excess_tv", "cov"))
    if v2 == "equivalent on every primary metric":
        v2 += " -> B supported: trained shared randomness is enough (at equal steps)"
    return dict(per_seed=per_seed, classes_min_over_seeds=cls, pooled_descriptive=pooled,
                verdicts={"H3-2 (G-HIER vs G-NOISE, equal steps)": v2, "H3-3 (G-HIER vs G-LAT)": verdict("H3-3", ("cov", "excess_tv"))})


def exploratory(S3, P3):
    """single-seed and OOD-diagnostic contrasts (labelled exploratory): H3-4 G-MASK, H3-5 decoder consistency, H3-6
    G-FLAT, equal-compute G-NOISE-EC, naive-noise control, kappa differences."""
    out = {}
    out["H3-6 G-HIER - G-FLAT (seed 40, exploratory)"] = _cls(arm_compare("GHIER_s40", "GFLAT_s40", S3, P3, "H3-6", ("cov", "precision")))
    out["G-HIER - G-NOISE-EC (equal compute, seed 40, exploratory)"] = _cls(arm_compare("GHIER_s40", "GNOISE_EC_s40", S3, P3, "EC",
                                                                                         ("precision", "excess_tv", "cov")))
    out["G-HIER - G-NAIVE (negative control, seed 40)"] = _cls(arm_compare("GHIER_s40", "GNAIVE_s40", S3, P3, "naive", ("precision", "excess_tv", "cov")))
    # H3-4 / H3-5: masked family, dev2 COV contexts 0..255 (G-HIER's masked pattern is untrained: OOD diagnostic, G5)
    fam = {}
    for name in ("GHIER_s40", "GHIER_s41", "GMASK_s40"):
        s = std_arrays(name)
        if s is None or "cov_gen" not in s or "cov_masked" not in s:
            fam[name] = "incomplete"; continue
        ceil = s["ceil"][:len(s["cov_gen"])]
        f = dict(masked_minus_gen=_pd(s["cov_masked"], s["cov_gen"], ceil))
        if "cov_masked_reenc" in s:
            f["reenc_minus_masked"] = _pd(s["cov_masked_reenc"], s["cov_masked"], ceil)
        if "cov_masked_up" in s:
            f["up_minus_masked"] = _pd(s["cov_masked_up"], s["cov_masked"], ceil)
        fam[name] = f
    out["masked family (COV / ceiling differences; G-HIER masked = OOD diagnostic, G-MASK trained)"] = fam
    h, m = std_arrays("GHIER_s40"), std_arrays("GMASK_s40")
    if h is not None and m is not None and "cov_masked" in h and "cov_masked" in m:
        gh = h["cov_masked"] - h["cov_gen"]; gm = m["cov_masked"] - m["cov_gen"]
        est, s, n = paired(gm, gh, den=h["ceil"][:len(gh)])
        out["H3-4 (G-MASK gap - G-HIER gap, seed 40, exploratory)"] = _cls([dict(name="H3-4", est=est, s=s, mes=MES["cov"], n=n)])
    out["kappa differences (descriptive)"] = {f"{x} - {y}": kappa_diff(x, y, P3) for x, y in
                                              (("GHIER_s40", "GLAT_s40"), ("GHIER_s41", "GLAT_s41"), ("GHIER_s40", "GNOISE_s40"),
                                               ("GHIER_s41", "GNOISE_s41"), ("GHIER_s40", "GNAIVE_s40"), ("GHIER_s40", "GMASK_s40"),
                                               ("GHIER_s40", "GFLAT_s40"))}
    return out


def _pd(a, b, ceil):
    est, s, n = paired(a, b, den=ceil)
    return dict(est=est, ci95=ci(s), n=n)


def _cls(t):
    return t if t == "incomplete" else classify(t)


# ------------------------------------------------------------------------------------------------------------ main
P3_ARMS = ("GHIER_s40", "GHIER_s41", "GLAT_s40", "GLAT_s41", "GNOISE_s40", "GNOISE_s41", "GNAIVE_s40", "GMASK_s40", "GFLAT_s40", "GNOISE_EC_s40")
ARM_OF = dict(GHIER="hier", GLAT="lat", GNOISE="noise", GNAIVE="naive", GMASK="mask", GFLAT="flat", GNOISE_EC="noise")
TOKS = dict(A_s1="Aref_s40", A_ovr_s1="GHIER_s40")         # new tokenizer -> run whose tokenizer is its seed-0 parent


def main():
    global SMOKE, RHO, EV
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    SMOKE = a.smoke
    RHO, cal = rho()
    if SMOKE:
        names = [f"smoke_{arm}" for arm in ("hier", "mask", "flat", "lat", "noise", "naive")]
        pool = SE.dev3ev(512)
        S3 = {}
        out = dict(readout=dict(rho=RHO, G7=cal.get("G7", {}).get("pass")))
        for n in names:
            arm = n.split("_")[1]
            _, s = p3_summary(n, pool)
            out[n] = dict(p3=s, gates=pathway_gates(n, arm), tok=tok_gates(n, parent=None))
        out["H3-1 smoke (smoke_hier as both seeds)"] = h3_1({"GHIER_s40": out["smoke_hier"]["p3"], "GHIER_s41": out["smoke_hier"]["p3"]})
        P3 = {n: p3_summary(n, pool)[0] for n in names}
        out["compare smoke (hier vs noise)"] = _cls(arm_compare("smoke_hier", "smoke_noise", S3, P3, "smoke", ("precision", "excess_tv", "cov")))
        p = os.path.join(C.RES3, "phase0", "analyze_smoke.json")
        json.dump(out, open(p, "w", encoding="utf-8"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        print("analysis smoke ok ->", p)
        return
    pool = SE.dev3ev(512)
    out = dict(readout=dict(rho_present=RHO, G7=cal.get("G7")), notes="PREREG.md; equal-step G-NOISE comparisons; exploratory labelled")
    out["tokenizer gates"] = {t: tok_gates_for(t) for t in ("A_s1", "A_ovr_s1")}
    S3, P3 = {}, {}
    for n in P3_ARMS:
        r, s = p3_summary(n, pool)
        P3[n], S3[n] = r, s
    out["arms"] = {n: dict(p3=S3[n], G6=pathway_gates(n, ARM_OF[n.rsplit("_s", 1)[0]]), std=_std_summary(n),
                           G3=_g3(n)) for n in P3_ARMS}
    out["arms_std_only"] = {n: _std_summary(n) for n in ("Aref_s40", "Aref_s41", "A_s1", "A_ovr_s1")}
    out["H3-0 (family R)"] = h3_0()
    # amendment S3-A (study3/AMENDMENT_S3A.md §4.4): every Phase 3 output generated after the amendment is on the fresh
    # pool dev3t; its event-based (readout v2.1) summaries are computed against dev3t, never dev3ev. The dev3ev outputs
    # (G-HIER s40 only) stay as recorded above.
    has_t = any(os.path.exists(os.path.join(p3_dir(n, "dev3t"), "DONE_score")) for n in P3_ARMS)
    poolT = SE.dev3t(512) if has_t else None
    S3T, P3T = {}, {}
    for n in P3_ARMS:
        r, s = p3_summary(n, poolT, "dev3t") if poolT is not None else (None, "incomplete")
        P3T[n], S3T[n] = r, s
    out["arms_dev3t (event readout v2.1, amendment pool)"] = {n: S3T[n] for n in P3_ARMS}
    # H3-1 (original criteria, NOT revised): seed 40 as recorded on dev3ev; seed 41 under the amendment on dev3t
    out["H3-1 (coordination exists, G-HIER, absolute)"] = dict(
        h3_1({"GHIER_s40": S3["GHIER_s40"], "GHIER_s41": S3T["GHIER_s41"]}),
        pools=dict(GHIER_s40="dev3ev (as recorded)", GHIER_s41="dev3t (amendment S3-A)"))
    # H3-2 / H3-3 (original Holm families, unchanged membership): precision and COV / ceiling on dev2; excess TV with the
    # v2.1 readout on the amendment pool dev3t for every arm (paired contexts). See AMENDMENT_S3A.md §4.4.
    conf = confirmatory(S3, P3T)
    conf["amendment_S3A"] = ("families and rules unchanged; excess-TV columns from dev3t for every arm. Excess TV is computed on "
                             "v2.1-valid samples only; if either arm's v2.1 valid rate is below 0.5 its class is reported but labelled "
                             "measurement-limited and is not interpreted as evidence about the future distribution")
    conf["excess_tv_measurement_limited"] = {n: (S3T[n]["valid_rate"] < VALID_FLOOR) if isinstance(S3T[n], dict) else "incomplete"
                                             for n in P3_ARMS}
    out["confirmatory H3-2 / H3-3"] = conf
    out["exploratory"] = exploratory(S3, P3T)
    p = os.path.join(C.RES3, "analysis.json")
    json.dump(out, open(p + ".tmp", "w", encoding="utf-8"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(p + ".tmp", p)
    print("wrote", p)


def tok_gates_for(t):
    run = {"A_s1": "A_s1", "A_ovr_s1": "A_ovr_s1"}[t]
    return tok_gates(run, parent=TOKS[t])


def _g3(n):
    s = std_arrays(n)
    if s is None or s["level_ce"] is None or s["tokgates"] is None:
        return "n/a"
    codes = s["tokgates"]["codes"].long().numpy(); gid = C.Mo.GROUP_OF.numpy()
    return G.decide(G.chance_gate, s["level_ce"]["fwd_ce"], [G.unigram_entropy(codes[:, gid == g].astype(np.int64)) for g in range(4)])


def _std_summary(n):
    s = std_arrays(n)
    if s is None:
        return "incomplete"
    return dict(ill=float(np.nanmean(s["ill"])), precision=float(np.nanmean(s["precision"])), idn=float(np.nanmean(s["idn"])),
                det_px=float(np.nanmean(s["det"])), cov_over_ceiling=float(np.nanmean(s["cov"]) / np.nanmean(s["ceil"])),
                level_ce=s["level_ce"]["fwd_ce"] if s["level_ce"] is not None else None,
                psnr_upto=s["tokgates"]["psnr_upto"] if s["tokgates"] is not None else None)


RHO = None

if __name__ == "__main__":
    main()
