"""Study 2 analysis: every preregistered rule applied mechanically (prereg/S2.md sections 3.5, 4.3, 5, 6; implementation
choices in PROGRESS_S2.md). Reads runs/s2/{d1,eval,h9} and results/s2/h0_metrics.json; writes results/s2/analysis.json.
Missing inputs are reported as "incomplete", never imputed. CPU only.
usage: CUDA_VISIBLE_DEVICES=-1 venv python rncm/study2/s2_analyze.py"""
import functools, json, os, pickle, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s2common as C  # noqa: E402
import models as Mo  # noqa: E402

EPS = 4.361
NB = 10_000
D1, EV, H9 = (os.path.join(C.RUNS2, k) for k in ("d1", "eval", "h9"))
rng = np.random.default_rng(0)


PARTS = os.path.join(C.RES2, "analysis_parts")


def part(key, fn):
    """resumable: a finished part is pickled (native CPU crashes are frequent); only parts whose inputs are final."""
    os.makedirs(PARTS, exist_ok=True)
    p = os.path.join(PARTS, key + ".pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    r = fn()
    pickle.dump(r, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print("part", key, flush=True)
    return r


def load(path):
    return dict(np.load(path)) if os.path.exists(path) else None


# ------------------------------------------------------------------------------------------------------------ stats
@functools.lru_cache(maxsize=None)
def boot_idx(n):
    return np.random.default_rng(12345 + n).integers(0, n, size=(NB, n))


def paired(a, b, den=None):
    """improvement samples of mean(a) - mean(b) over contexts defined in both (optionally divided by mean(den))."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    if den is not None:
        den = np.asarray(den, float); ok &= ~np.isnan(den)
    a, b = a[ok], b[ok]
    I = boot_idx(len(a))
    s = a[I].mean(1) - b[I].mean(1)
    est = a.mean() - b.mean()
    if den is not None:
        dd = den[ok]
        s = s / dd[I].mean(1); est = est / dd.mean()
    return float(est), s, int(ok.sum())


def classify(tests, alpha=0.05):
    """tests: list of dict(name, est, s, mes) with est = improvement. Holm step-down (audit 2026-12-26):
    adjusted p(i) = max_{j<=i} min(1, (m-j+1) p(j)) over ascending p, so rejection stops at the first non-rejection.
    supported / harmful need a Holm rejection, the matching sign, |est| >= MES and the rank-level CI (alpha/(m-rank+1))
    excluding 0; equivalent: that CI inside +-MES; inconclusive otherwise. `class_interval_only` keeps the earlier
    rule (each rank-level CI read on its own, no stopping) for the audit comparison."""
    for t in tests:
        t["p"] = float(min(1.0, 2 * min((t["s"] <= 0).mean(), (t["s"] >= 0).mean())))
    order = sorted(range(len(tests)), key=lambda i: tests[i]["p"])
    m = len(tests)
    run = 0.0
    for rank, i in enumerate(order):
        t = tests[i]
        run = max(run, min(1.0, (m - rank) * t["p"]))
        t["p_holm"] = float(run)
        t["holm_reject"] = bool(run <= alpha)
        a = alpha / (m - rank)
        lo, hi = np.quantile(t["s"], [a / 2, 1 - a / 2])
        t["ci_holm"] = [float(lo), float(hi)]
        t["ci95"] = [float(np.quantile(t["s"], 0.025)), float(np.quantile(t["s"], 0.975))]
        mes = t["mes"]
        if lo > 0 and t["est"] >= mes:
            old = "supported"
        elif hi < 0 and t["est"] <= -mes:
            old = "harmful"
        elif -mes < lo and hi < mes:
            old = "equivalent"
        else:
            old = "inconclusive"
        t["class_interval_only"] = old
        if old in ("supported", "harmful") and not t["holm_reject"]:
            t["class"] = "inconclusive"
        else:
            t["class"] = old
    for t in tests:
        t.pop("s", None)
    return tests


def ratio_ci(num_s, den_s, est):
    r = num_s / den_s
    return dict(est=float(est), ci95=[float(np.nanquantile(r, 0.025)), float(np.nanquantile(r, 0.975))])


# ------------------------------------------------------------------------------------------------------------ D1
def free_mask():
    ev = C.dev2()
    return ~ev.det.all((1, 2)).numpy()


def d1_arm(name, core):
    d = os.path.join(D1, name)
    if not os.path.exists(os.path.join(d, "DONE_score")):
        return dict(status="incomplete")
    g = lambda f: load(os.path.join(d, f + ".npz"))
    out = dict(status="complete", core=core)
    dr = g("det2_draft")
    det_gen = dr["val_det_px"]
    mes = 0.1 * np.nanmean(det_gen)
    out["DET_gen"] = float(np.nanmean(det_gen)); out["MES_DET"] = float(mes)
    tests = []
    for key, f, sign in (("U", "det2_k1_oracle_C3", +1), ("M", "det2_k1_masked_C3", -1), ("Rnd", "det2_k1_random_C3", -1)):
        z = g(f)
        a, b = (det_gen, z["val_det_px"]) if sign > 0 else (z["val_det_px"], det_gen)
        est, s, n = paired(a, b)
        tests.append(dict(name=f"{name}:{key}", est=est, s=s, mes=mes, n=n))
    out["_tests"] = tests
    # plan following (dev2 free contexts, altvalid C3 and C3g, C1)
    import metrics as Mt
    pg_arr = g("dev2_draft")["alt_dist"]
    n = len(pg_arr)
    fm = free_mask()[:n]
    ev = C.dev2()
    altpos = torch.load(os.path.join(d, "dev2_altrecon.pt"), weights_only=False)["alt_pos"][:n]
    far = Mt.traj_dist(altpos, ev.pos[:n]).numpy() > EPS
    alt = load(os.path.join(d, "dev2_altrecon.npz"))
    out["PF_free_contexts"] = int(fm.sum()); out["PF_free_far_contexts"] = int((fm & far).sum())
    pg = (g("dev2_draft")["alt_dist"] <= EPS).astype(float)
    pc = (alt["alt_dist"] <= EPS).astype(float)
    out["PF"] = {}
    for case in ("C3", "C3g", "C1"):
        z = g(f"dev2_k1_altvalid_{case}")
        if z is None:
            continue
        pa = (z["alt_dist"] <= EPS).astype(float)
        for sub, msk in (("free", fm), ("free_far", fm & far)):
            a_, g_, c_ = pa[msk], pg[msk], pc[msk]
            I = boot_idx(len(a_))
            num = a_[I].mean(1) - g_[I].mean(1); den = c_[I].mean(1) - g_[I].mean(1)
            est = (a_.mean() - g_.mean()) / (c_.mean() - g_.mean())
            out["PF"][f"{case}_{sub}"] = dict(PF_alt=float(a_.mean()), PF_gen=float(g_.mean()), PF_ceil=float(c_.mean()), n=int(msk.sum()),
                                             PFR=ratio_ci(num, den, est))
    # context following (det2, other, C3)
    o = (g("det2_k1_other_C3")["truth_dist"] <= EPS).astype(float)
    gg = (dr["truth_dist"] <= EPS).astype(float)
    I = boot_idx(len(o))
    out["CF"] = ratio_ci(o[I].mean(1), gg[I].mean(1), o.mean() / gg.mean())
    out["CF"].update(share_other=float(o.mean()), share_gen=float(gg.mean()))
    # descriptive tables: every item's means
    tab = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".npz") and not f.startswith("cov_") and f != "dev2_altrecon.npz":
            z = load(os.path.join(d, f))
            tab[f[:-4]] = {k: float(np.nanmean(v)) for k, v in z.items() if k in
                           ("val_ill", "val_idn", "val_det_px", "jerk", "truth_dist", "alt_dist", "traj_change_vs_draft", "psnr_truth", "psnr_draft", "sharp", "motion")}
        if f.startswith("cov_") and f.endswith(".npz"):
            z = load(os.path.join(d, f))
            tab[f[:-4]] = dict(cov_over_ceiling=float(np.nanmean(z["cov_cov"]) / np.nanmean(z["cov_cov_ceiling_ctx"])),
                               spread_ratio=float(np.nanmean(z["cov_spread_model"]) / np.nanmean(z["cov_spread_sim"])))
    out["items"] = tab
    for pool in ("dev2", "det2"):
        p = os.path.join(d, f"{pool}_tokenkl.pt")
        if os.path.exists(p):
            kl = torch.load(p)
            out[f"tokenkl_{pool}"] = {k: dict(kl_first=float(v[:, 0].nanmean()), argmax_change=float(v[:, 1].nanmean()),
                                              kl_G3_C2=float(v[:, 2].nanmean())) for k, v in kl.items()}
    return out


def d1_rules(arm):
    """prereg 3.5 labels from an arm's classified tests and PF / CF."""
    t = {x["name"].split(":")[1]: x for x in arm["tests"]}
    pfr = arm["PF"].get("C3_free", {}).get("PFR")
    if pfr is None:
        return dict(status="incomplete")
    U, M, R = t["U"]["class"], t["M"]["class"], t["Rnd"]["class"]
    P, Plo, Phi = pfr["est"], pfr["ci95"][0], pfr["ci95"][1]
    cf = arm["CF"]["est"]
    lab = "mixed"
    if U == "supported" and M == "supported" and P >= 0.5 and Plo > 0.2:
        lab = "H-A useful intermediate plan"
    elif U == "equivalent" and M == "equivalent" and Phi < 0.2:
        lab = "H-B fine levels ignore the coarse levels"
    elif (P >= 0.2 or R == "supported") and U != "supported" and t["M"]["est"] <= 0:
        lab = "H-C influential but " + ("detrimental" if M == "harmful" else "redundant" if M == "equivalent" else "detrimental/redundant (M inconclusive)")
    mech = "MIXED"
    if U == "equivalent" and P < 0.2 and cf >= 0.8:
        mech = "IGNORE"
    elif U == "supported" and P >= 0.2 and cf >= 0.8:
        mech = "USE-AND-COMPENSATE"
    elif (U == "supported" or P >= 0.2) and cf < 0.5:
        mech = "USE-NO-COMPENSATE"
    return dict(H=lab, mechanism=mech, U=U, M=M, Rnd=R, PFR=P, PFR_ci95=pfr["ci95"], CF=cf)


def mask_freqs(n=1_000_000):
    """frequency under train_masks (10^6 draws, prereg 3.3) of the exact mask families D1 and H9 present to the generator."""
    torch.manual_seed(0)
    gid = Mo.GROUP_OF
    G = Mo.GROUPS
    cnt, tot = {}, 0
    add = lambda k, v: cnt.__setitem__(k, cnt.get(k, 0) + int(v.sum()))
    for _ in range(n // 50_000):
        m, _ = Mo.train_masks(50_000, torch.device("cpu"))
        tot += len(m)
        h = torch.stack([m[:, gid == g].sum(1) for g in range(4)], 1)        # hidden count per group
        full = h == torch.tensor(G); none = h == 0
        for j in range(4):
            vis_below = none[:, :j].all(1); hid_above = full[:, j + 1:].all(1)
            add(f"D1 generate level {j}, first pass (<{j} visible, {j}.. hidden)", vis_below & full[:, j] & hid_above)
            add(f"D1 generate level {j}, later passes (<{j} visible, {j} partly hidden, >{j} hidden)",
                vis_below & ~full[:, j] & ~none[:, j] & hid_above)
        for k in range(3):
            pre = full[:, :k + 1].all(1); above = full[:, k + 2:].all(1)
            add(f"D1 masked k={k}: levels <={k} hidden while level {k + 1} partly visible", pre & ~full[:, k + 1] & above)
        for j in (0, 1):
            o = 1 - j
            add(f"H9 feedback coarse pass, block in G{j} (2 hidden in G{j}, all else visible)",
                (h[:, j] == 2) & none[:, o] & none[:, 2:].all(1))
            add(f"H9 blind coarse pass, block in G{j} (2 hidden in G{j}, G{o} visible, fine hidden)",
                (h[:, j] == 2) & none[:, o] & full[:, 2:].all(1))
    out = {k: v / tot for k, v in cnt.items()}
    out["n_draws"] = tot
    out["visible_code_corruption_rate_in_training"] = 0.10
    return out


# ------------------------------------------------------------------------------------------------------------ screens
def ev_arrays(name):
    d = os.path.join(EV, name)
    if not os.path.exists(os.path.join(d, "DONE_score")):
        return None
    z = load(os.path.join(d, "fwd2.npz")); z1 = load(os.path.join(d, "fwd1.npz"))
    fvd = json.load(open(os.path.join(d, "fvd.json"))) if os.path.exists(os.path.join(d, "fvd.json")) else {}
    out = dict(ill=z["val_ill"], idn=z["val_idn"], det=z["val_det_px"], cov=z["cov_cov"], ceil=z["cov_cov_ceiling_ctx"], fvd=fvd.get("fwd2"))
    out["summary"] = {}
    for item in sorted(os.listdir(d)):
        if item.endswith(".npz"):
            q = load(os.path.join(d, item))
            s = {k: float(np.nanmean(v)) for k, v in q.items() if k in ("val_ill", "val_idn", "val_det_px", "sharp", "motion", "psnr_truth")}
            if "cov_cov" in q:
                s["cov_over_ceiling"] = float(np.nanmean(q["cov_cov"]) / np.nanmean(q["cov_cov_ceiling_ctx"]))
            if item[:-4] in fvd:
                s["fvd"] = fvd[item[:-4]]
            out["summary"][item[:-4]] = s
    if os.path.exists(os.path.join(d, "level_ce.pt")):
        out["summary"]["level_ce"] = torch.load(os.path.join(d, "level_ce.pt"), weights_only=False)["fwd_ce"]
    return out


def compare(x, y, ref, metrics=("ill", "idn", "det", "cov"), tag=""):
    """improvement of x over y (lower ILL / IDN / DET, higher COV), MES from ref arm."""
    tests = []
    for m in metrics:
        if m == "cov":
            est, s, n = paired(x["cov"], y["cov"], den=ref["ceil"])
            mes = 0.03
        else:
            est, s, n = paired(y[m], x[m])
            mes = 0.1 * np.nanmean(ref[m])
        tests.append(dict(name=f"{tag}{m}", est=est, s=s, mes=float(mes), n=n))
    return classify(tests)


def closure(a, t, b):
    """(mean a - mean t) / (mean a - mean b) on ILL, joint context bootstrap."""
    A, T, B = (np.asarray(v["ill"], float) for v in (a, t, b))
    ok = ~(np.isnan(A) | np.isnan(T) | np.isnan(B))
    A, T, B = A[ok], T[ok], B[ok]
    I = boot_idx(len(A))
    num = A[I].mean(1) - T[I].mean(1); den = A[I].mean(1) - B[I].mean(1)
    r = ratio_ci(num, den, (A.mean() - T.mean()) / (A.mean() - B.mean()))
    r["den_ci95"] = [float(np.quantile(den, 0.025)), float(np.quantile(den, 0.975))]
    r["defined"] = bool(r["den_ci95"][0] > 0)
    return r


def screens():
    names = ["A_ref240", "B_ref240", "B_flat", "B_fine", "A_att", "A_T", "A_ovr", "B_res", "B_ctxA", "B_ref240_s41"]
    E = {n: ev_arrays(n) for n in names}
    out = dict(arms={n: ("incomplete" if E[n] is None else E[n]["summary"]) for n in names})
    A, B = E["A_ref240"], E["B_ref240"]
    if A is None or B is None:
        out["status"] = "references incomplete"
        return out
    out["REF_gate"] = compare(B, A, A, ("ill",), "B_ref240 vs A_ref240 ")[0]
    if E["B_ref240_s41"] is not None:
        s41 = E["B_ref240_s41"]
        out["seed_noise"] = {m: float(abs(np.nanmean(B[m]) - np.nanmean(s41[m]))) for m in ("ill", "idn", "det")}
        out["seed_noise"]["cov_over_ceiling"] = float(abs(np.nanmean(B["cov"]) - np.nanmean(s41["cov"])) / np.nanmean(B["ceil"]))
    else:
        out["seed_noise"] = "unmeasured"
    if E["A_ovr"] is not None and E["B_res"] is not None:
        Ao, Br = E["A_ovr"], E["B_res"]
        tests, info = [], {}
        for m in ("ill", "idn", "det", "cov"):
            if m == "cov":
                comp = 0.5 * ((Ao["cov"] - A["cov"]) + (B["cov"] - Br["cov"])); agg = 0.5 * ((Br["cov"] - A["cov"]) + (B["cov"] - Ao["cov"]))
                den = A["ceil"]; mes = 0.03
                ec, sc, n = paired(comp, np.zeros_like(comp), den=den); ea, sa, _ = paired(agg, np.zeros_like(agg), den=den)
            else:
                comp = 0.5 * ((A[m] - Ao[m]) + (Br[m] - B[m])); agg = 0.5 * ((A[m] - Br[m]) + (Ao[m] - B[m]))
                mes = 0.1 * np.nanmean(A[m])
                ec, sc, n = paired(comp, np.zeros_like(comp)); ea, sa, _ = paired(agg, np.zeros_like(agg))
            tests.append(dict(name=f"composition main effect {m}", est=ec, s=sc, mes=float(mes), n=n))
            info[m] = dict(aggregation_main_effect=ea, aggregation_ci95=[float(np.quantile(sa, 0.025)), float(np.quantile(sa, 0.975))])
        tests = classify(tests)
        ill = tests[0]
        agg_ill = info["ill"]["aggregation_main_effect"]
        agg_sup = info["ill"]["aggregation_ci95"][0] > 0 and agg_ill >= ill["mes"]
        verdict = "supported" if ill["class"] == "supported" and ill["est"] > agg_ill else \
                  "rejected" if ill["class"] == "equivalent" or (agg_sup and agg_ill > ill["est"]) else "inconclusive"
        out["H1"] = dict(tests=tests, aggregation=info, verdict=verdict)
    else:
        out["H1"] = "incomplete"
    for key, arm, lo_rule in (("H2", "A_T", None), ("H5", "A_att", None)):
        if E[arm] is None:
            out[key] = "incomplete"; continue
        c = closure(A, E[arm], B)
        if not c["defined"]:
            v = "undefined (denominator CI includes 0)"
        elif key == "H2":
            v = "supported" if c["est"] >= 0.5 and c["ci95"][0] > 0.3 else "rejected" if c["est"] <= 0.2 else "inconclusive"
        else:
            v = "supported (capacity does not explain B)" if c["est"] < 1 / 3 and c["ci95"][1] < 2 / 3 else \
                "rejected (capacity explains B)" if c["est"] > 2 / 3 else "inconclusive"
        out[key] = dict(closure=c, verdict=v, comparison=compare(E[arm], A, A, tag=f"{arm} vs A_ref240 "))
    for key, arm in (("H3", "B_flat"), ("H3b", "B_fine")):
        if E[arm] is None:
            out[key] = "incomplete"; continue
        t = compare(B, E[arm], B, tag=f"B_ref240 vs {arm} ")
        cls = {x["name"].split()[-1]: x["class"] for x in t}
        if key == "H3":
            v = "supported" if "supported" in (cls["ill"], cls["cov"]) else "rejected" if all(c == "equivalent" for c in cls.values()) else "inconclusive"
        else:
            v = "supported" if "supported" in cls.values() else "rejected" if all(c == "equivalent" for c in cls.values()) else "inconclusive"
        out[key] = dict(tests=t, verdict=v)
    if E["B_fine"] is not None:
        nz = load(os.path.join(EV, "B_ref240", "fwd2_nullplan.npz"))
        if nz is not None:
            Bn = dict(ill=nz["val_ill"], idn=nz["val_idn"], det=nz["val_det_px"], cov=nz["cov_cov"], ceil=nz["cov_cov_ceiling_ctx"])
            out["H3b"]["secondary_nullplan_decode"] = compare(Bn, E["B_fine"], B, tag="B_ref240-null vs B_fine ")
    if E["B_ctxA"] is not None:
        est, s, n = paired(E["B_ctxA"]["ill"], B["ill"])
        mes = 0.1 * np.nanmean(B["ill"]); gap = np.nanmean(A["ill"]) - np.nanmean(B["ill"])
        lo, hi = np.quantile(s, [0.025, 0.975])
        v = "supported (context encoder not the driver)" if -mes < lo and hi < mes else \
            "rejected (swap moves >= half the gap)" if abs(est) >= 0.5 * gap else "inconclusive"
        out["H4"] = dict(delta_ill=est, ci95=[float(lo), float(hi)], mes=float(mes), half_gap=float(0.5 * gap), verdict=v,
                         comparison=compare(E["B_ctxA"], B, B, tag="B_ctxA vs B_ref240 "))
    else:
        out["H4"] = "incomplete"
    # seed-noise rule (prereg 1.1)
    if isinstance(out["seed_noise"], dict):
        for key in ("H1", "H2", "H3", "H3b", "H4", "H5"):
            if isinstance(out.get(key), dict):
                for t in (out[key].get("tests") or out[key].get("comparison") or []):
                    m = t["name"].split()[-1]
                    sn = out["seed_noise"].get("cov_over_ceiling" if m == "cov" else m)
                    if sn is not None and abs(t["est"]) < sn:
                        t["seed_noise_label"] = "within seed noise"
    return out


def h6():
    out = {}
    for arm in "AB":
        p = os.path.join(EV, f"S1{arm}", "natural_errors.pt")
        if not os.path.exists(p):
            out[arm] = "incomplete"; continue
        r = torch.load(p, weights_only=False)
        full = r["full_sample_pos_err"].numpy()
        lv = np.stack([r["level"][g]["natural_pos_err"].numpy() for g in range(4)], 1)
        I = boot_idx(len(full))
        num = full[I].mean(1); den = lv[I].mean(1).max(1)
        out[arm] = dict(ratio=ratio_ci(num, den, full.mean() / lv.mean(0).max()), full_sample=float(full.mean()), oracle=float(r["oracle_pos_err"].mean()),
                        level={g: dict(natural=float(r["level"][g]["natural_pos_err"].mean()), random=float(r["level"][g]["random_pos_err"].mean()),
                                       mismatch=float(r["level"][g]["mismatch"].mean()), natural_psnr=float(r["level"][g]["natural_psnr_clean"].mean()),
                                       random_psnr=float(r["level"][g]["random_psnr_clean"].mean())) for g in range(4)})
    if all(isinstance(out[a], dict) for a in "AB"):
        ra, rb = out["A"]["ratio"], out["B"]["ratio"]
        overlap = not (ra["ci95"][0] > rb["ci95"][1] or rb["ci95"][0] > ra["ci95"][1])
        out["verdict"] = "supported" if rb["est"] <= 1.15 and ra["est"] >= 1.3 else "rejected" if overlap else "inconclusive"
    return out


# ------------------------------------------------------------------------------------------------------------ H9
def draft_err(d):
    """per-context mean position error of the det2 draft (same formula as h9_ci's per-round callback)."""
    det = torch.load(os.path.join(d, "det2_R0.pt"), weights_only=False)["det"].float()
    pp = C.det2().pos[:len(det), 1:].float()
    e1 = (det - pp).norm(dim=-1).mean(-1); e2 = (det - pp.flip(2)).norm(dim=-1).mean(-1)
    return torch.minimum(e1, e2).mean(1)


def h9(arms=("B", "A")):
    out, tests = {}, []
    for arm in arms:
        d = os.path.join(H9, arm)
        if not os.path.exists(os.path.join(d, "DONE_score")):
            out[arm] = "incomplete"; continue
        meta = json.load(open(os.path.join(d, "meta.json")))
        r = dict(gates={k: v for k, v in meta.items() if k.startswith("gate_")}, items={})
        for f in sorted(os.listdir(d)):
            if f.endswith(".npz") and "_R" in f:
                z = load(os.path.join(d, f))
                s = {k: float(np.nanmean(v)) for k, v in z.items() if k in ("val_ill", "val_idn", "val_det_px")}
                if "cov_cov" in z:
                    s["cov_over_ceiling"] = float(np.nanmean(z["cov_cov"]) / np.nanmean(z["cov_cov_ceiling_ctx"]))
                r["items"][f[:-4]] = s
        bo = load(os.path.join(d, "cov_R0.npz"))
        if bo is not None and "cov_ill_per_sample" in bo:
            ill = bo["cov_ill_per_sample"]
            r["best_of_N_ill"] = {N: float(ill[:, :N].min(1).mean()) for N in (1, 2, 4, 16)}
        for variant in ("full", "eighth"):
            for metric, pool, key in (("ill", "dev2", "val_ill"), ("det", "det2", "val_det_px")):
                fb = load(os.path.join(d, f"{pool}_{variant}_feedback_R8.npz")); bl = load(os.path.join(d, f"{pool}_{variant}_blind_R8.npz"))
                est, s, n = paired(bl[key], fb[key])
                tests.append(dict(name=f"{arm} {variant} {metric} R8 (blind - feedback)", est=est, s=s, mes=float(0.1 * np.nanmean(bl[key])), n=n))
            for k in ("block_change",):
                r[f"{variant}_block_change_feedback"] = meta[f"dev2_{variant}_feedback"][k]
                r[f"{variant}_block_change_blind"] = meta[f"dev2_{variant}_blind"][k]
            pr = {mode: torch.load(os.path.join(d, f"det2_{variant}_{mode}_per_round_pos_err.pt")) for mode in ("feedback", "blind")}
            e0 = draft_err(d)
            r[f"{variant}_per_round_pos_err"] = {mode: [float(e0.mean())] + v.mean(0).tolist() for mode, v in pr.items()}
            rates = {}
            for mode, v in pr.items():
                full = torch.cat([e0[:, None], v], 1)
                dlt = full[:, 1:] - full[:, :-1]
                rates[mode] = dict(improve=(dlt < -0.5).float().mean(0).tolist(), worsen=(dlt > 0.5).float().mean(0).tolist())
            r[f"{variant}_per_round_improve_worsen(0.5px)"] = rates
        out[arm] = r
    if tests:
        tests = classify(tests)
        out["tests"] = tests
        cls = [t["class"] for t in tests]
        out["H9_verdict_part1"] = "supported" if "supported" in cls else ("equivalent in every cell" if all(c == "equivalent" for c in cls) else "not supported, not equivalent everywhere")
    return out


def ci_fine(arms=("B", "A")):
    out = {}
    for arm in arms:
        d = os.path.join(H9, arm)
        if not os.path.exists(os.path.join(d, "ci_scored.npz")):
            out[arm] = "incomplete"; continue
        r = torch.load(os.path.join(d, "ci_gen.pt"), weights_only=False)
        sc = load(os.path.join(d, "ci_scored.npz"))
        trip = r["trip"].numpy()
        pos_eq = r["pos_eq"].numpy()
        idn_ok = np.zeros(len(trip), bool)
        eq_idx = r["frames_idx"].numpy()
        ic, ir = sc["idn_cand"], sc["idn_ref"][sc["cand_ctx"]]
        idn_ok[eq_idx] = (np.isnan(ic) & np.isnan(ir)) | (ic == ir)
        incls = pos_eq & idn_ok
        lp = {k: v.numpy() for k, v in r["lp"].items()}
        oracle, draft = r["oracle"].numpy(), r["draft"].numpy()
        nC, nP = oracle.shape
        cls = [[[] for _ in range(nP)] for _ in range(nC)]
        cand = [[[] for _ in range(nP)] for _ in range(nC)]
        for (c, i, v), ok in zip(trip, incls):
            cand[c][i].append(v)
            if ok:
                cls[c][i].append(v)
        lse = lambda x: float(np.logaddexp.reduce(x)) if len(x) else -np.inf
        rows = []
        for c in range(nC):
            for i in range(nP):
                K = np.array(cls[c][i], int)
                row = dict(c=c, i=i, cls_size=len(K), n_cand=len(cand[c][i]), draft_in_class=bool(draft[c, i] in cls[c][i]))
                for case, base in (("a", oracle), ("b", draft)):
                    f, h = lp[f"{case}_full"][c, i], lp[f"{case}_hid"][c, i]
                    row[f"ci_exact_{case}"] = float(f[oracle[c, i]] - h[oracle[c, i]])
                    row[f"ci_class_{case}"] = lse(f[K]) - lse(h[K])
                    cv = np.array(cand[c][i], int)
                    row[f"covered_mass_{case}_full"] = float(np.exp(f[cv]).sum()); row[f"covered_mass_{case}_hid"] = float(np.exp(h[cv]).sum())
                rows.append(row)

        def agg(key, sel=None):
            per = np.array([np.mean([r_[key] for r_ in rows if r_["c"] == c and (sel is None or sel(r_))] or [np.nan]) for c in range(nC)])
            per = per[~np.isnan(per)]
            if not len(per):
                return dict(est=None, n=0)
            I = boot_idx(len(per))
            b = per[I].mean(1)
            return dict(est=float(per.mean()), ci95=[float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))], n_contexts=int(len(per)))
        res = {k: agg(k) for k in ("ci_exact_a", "ci_class_a", "ci_exact_b", "ci_class_b")}
        res["ci_class_c"] = agg("ci_class_b", lambda r_: not r_["draft_in_class"])
        res["ci_exact_c"] = agg("ci_exact_b", lambda r_: not r_["draft_in_class"])
        res["draft_tokens_outside_class"] = float(np.mean([not r_["draft_in_class"] for r_ in rows]))
        res["mean_class_size"] = float(np.mean([r_["cls_size"] for r_ in rows])); res["mean_candidates"] = float(np.mean([r_["n_cand"] for r_ in rows]))
        res["covered_mass"] = {k: float(np.mean([r_[k] for r_ in rows])) for k in rows[0] if k.startswith("covered_mass")}
        ps = r["psnr"].numpy() >= 35.0
        dist = r["dist"].numpy()
        res["psnr_rule_agreement"] = dict(
            agree=float((ps == incls).mean()), psnr_eq_but_not_consequence_eq=float((ps & ~incls).mean()),
            consequence_eq_but_not_psnr_eq=float((~ps & incls).mean()),
            mean_downstream_px_of_psnr_eq_not_consequence_eq=float(dist[ps & ~incls].mean()) if (ps & ~incls).any() else None)
        res["precondition_ci_class_c_positive"] = bool(res["ci_class_c"]["est"] is not None and res["ci_class_c"]["ci95"][0] > 0)
        out[arm] = res
    return out


def main():
    res = dict(D1={}, D1_rules={})
    d1_tests = []
    for name, core in (("A", False), ("B", False)):
        r = part(f"d1_{name}", lambda: d1_arm(name, core)) if os.path.exists(os.path.join(D1, name, "DONE_score")) else d1_arm(name, core)
        r = dict(r); r["_tests"] = [dict(t) for t in r.get("_tests", [])]
        res["D1"][name] = r
        if r["status"] == "complete":
            d1_tests += r.pop("_tests")
    if d1_tests:
        d1_tests = classify(d1_tests)
        for t in d1_tests:
            res["D1"][t["name"].split(":")[0]].setdefault("tests", []).append(t)
        for name in ("A", "B"):
            if res["D1"][name]["status"] == "complete":
                res["D1_rules"][name] = d1_rules(res["D1"][name])
    for name in ("A_ref240", "B_ref240", "B_flat", "A_att", "A_T", "A_ovr", "B_res", "B_ctxA", "B_ref240_s41"):
        r = part(f"d1_{name}", lambda: d1_arm(name, True)) if os.path.exists(os.path.join(D1, name, "DONE_score")) else d1_arm(name, True)
        r = dict(r)
        if r["status"] == "complete":
            r["_tests"] = [dict(t) for t in r["_tests"]]
            r["tests"] = classify(r.pop("_tests"))   # per-arm family (core screens; not in the prereg Holm family)
            res["D1_rules"][name] = d1_rules(r)
        res["D1"][name] = r
    res["mask_freqs"] = part("mask_freqs", mask_freqs)
    res["screens"] = screens()
    sc = res["screens"]
    # H-D (B only): M equivalent for B_ref240 and B_ref240 better than B_fine
    if isinstance(res["D1_rules"].get("B_ref240"), dict) and isinstance(sc.get("H3b"), dict):
        m_eq = res["D1_rules"]["B_ref240"].get("M") == "equivalent"
        better = any(t["class"] == "supported" for t in sc["H3b"]["tests"] if t["name"].split()[-1] in ("ill", "idn", "det"))
        res["H-D"] = dict(M_equivalent_B_ref240=m_eq, B_ref240_better_than_B_fine=better, verdict="supported" if m_eq and better else "not supported")
    else:
        res["H-D"] = "incomplete"
    res["H6"] = h6()
    res["H9"] = h9()
    res["CI_fine"] = ci_fine()
    cf = res["CI_fine"]
    if isinstance(res["H9"].get("tests"), list):
        eq_all = all(t["class"] == "equivalent" for t in res["H9"]["tests"])
        ci_nonpos = all(isinstance(cf.get(a), dict) and cf[a]["ci_class_c"]["est"] is not None and cf[a]["ci_class_c"]["ci95"][1] <= 0 for a in "AB")
        res["H9"]["verdict"] = "supported" if res["H9"]["H9_verdict_part1"] == "supported" else \
            "rejected for these checkpoints" if eq_all and ci_nonpos else "inconclusive"
    h0 = os.path.join(C.RES2, "h0_metrics.json")
    res["H0"] = json.load(open(h0)) if os.path.exists(h0) else "incomplete"
    json.dump(res, open(os.path.join(C.RES2, "analysis.json"), "w"), indent=1, default=float)
    print("written results/s2/analysis.json", flush=True)


if __name__ == "__main__":
    main()
