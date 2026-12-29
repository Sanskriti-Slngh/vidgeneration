"""PPL-4 analysis (PROTOCOL_PPL4.md §3-§4), applied mechanically. CPU only; never opens a GPU ledger job.
Written and committed BEFORE any PPL-4 evaluation output existed (dry run: every new-cell item "not run").
-> results/s3/ppl4/p4_analysis.json        usage: venv python rncm/study3/ppl4/p4_analyze.py
Missing items are reported as "not run" (never imputed).

Cells (one training run per cell and seed): AH = PPL-3 LAT40SG (reused), AS, SH, SS (new). Every per-context
bootstrap uses PPL-3's indices (val 2,048: boot_idx(2048, 1000 + seed); COV 256: boot_idx(256, 2000 + seed)), so the
cells and every reference arm are PAIRED (same contexts, same keys) and AH's values equal PPL-3's LAT40SG values."""
import os, sys
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    os.environ.pop("CUDA_VISIBLE_DEVICES")                     # VM pickle crash (eval3.py header); CUDA is never used
import json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ppl3"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
torch.cuda.is_available = lambda: False
import p3_analyze as A3  # noqa: E402  (PPL-3 loaders; its routing is PPL-3's, outputs not redirected)
import p4common as Q  # noqa: E402  (PPL-4 paths only; no ledger job is opened here)
A = A3.A
C = Q.C
ci, boot_idx, boot_mean, boot_ratio, NB = A.ci, A.boot_idx, A.boot_mean, A.boot_ratio, A.NB
NS = A.NS
EVAL3 = A.EVAL3
OUT = os.path.join(Q.RES, "p4_analysis.json")
CELLS = ("AH", "AS", "SH", "SS")
NEW = ("AS", "SH", "SS")
REF = ("C0", "CAB", "GFLAT", "GHIER")
PRIMARY = ("precision", "cov_over_ceiling", "idn_failure")
MARG = dict(precision=0.05, cov_over_ceiling=0.05, idn_failure=0.05, spread_ratio=0.05, oracle_precision=0.05,
            valid_precision=0.05, kl_m0=0.20, kl_m1=0.20, kl_m8=0.20, ce_prior_own=0.20, kl_q_prior=0.20)
# factorial contrasts (weights on AH, AS, SH, SS)
FACT = dict(selection=(-0.5, -0.5, 0.5, 0.5), target=(-0.5, 0.5, -0.5, 0.5), interaction=(1.0, -1.0, -1.0, 1.0))
SIMPLE = dict(AS=(-1, 1, 0, 0), SH=(-1, 0, 1, 0), SS=(-1, 0, 0, 1))
# Level C (§4.3): non-inferiority bounds vs G-FLAT and vs G-HIER, Bonferroni over the 4 cells: 97.5% two-sided CIs
C_BOUNDS = dict(precision=("lo", -0.02), cov_over_ceiling=("lo", -0.03), idn_failure=("hi", 0.03), spread_ratio=("lo", -0.05))
C_PCT = (1.25, 98.75)
PPL2_STD = dict(precision=("lo", -0.05), cov_over_ceiling=("lo", -0.05), idn_failure=("hi", 0.05))
B_ORACLE_NI, B_GAP = -0.03, -0.05


def arm_of(cell, seed):
    return Q.arm_name(cell, seed)


def edir(cell, seed, *sub):
    if cell == "AH":
        return os.path.join(Q.Q3.EDIR3(f"LAT40SG_s{seed}"), *sub)
    return os.path.join(Q.EDIR4(arm_of(cell, seed)), *sub)


def edir4(cell, seed, *sub):
    """PPL-4's own eval dir (postq for every cell incl. AH)."""
    return os.path.join(Q.EDIR4(arm_of(cell, seed)), *sub)


def est(v):
    return dict(est=float(v[0]), ci95=ci(v[1]))


def p_two(b):
    b = np.asarray(b)
    return float(max(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())), 1.0 / NB))


def pct(v, lo_hi):
    return [float(np.percentile(v, lo_hi[0])), float(np.percentile(v, lo_hi[1]))]


# ------------------------------------------------------------------------------------------------ loading
def std_item(name, seed, ev, tag=None):
    """cells: AH via PPL-3 (LAT40SG); new cells from PPL-4 dirs; references via PPL-2 / PPL-3 loaders."""
    if name == "AH":
        return A3.std_np("LAT40SG", seed, ev, tag, frames=False)
    if name in NEW:
        d = os.path.join(EVAL3, f"P4_{arm_of(name, seed)}__dev3t") if tag is None else edir(name, seed, tag)
        return A3.item_np(d, ev, frames=False)
    if tag is not None:
        return None
    return A3.std_np(name, seed, ev, None, frames=False)


def quality(seed, ev):
    Iv, Ic = boot_idx(2048, 1000 + seed), boot_idx(256, 2000 + seed)
    Qd = {}
    for nm in CELLS + REF:
        for tag in (None, "ORACLE", "SHUF"):
            if nm in REF and tag is not None:
                continue
            x = std_item(nm, seed, ev, tag)
            if x is None:
                continue
            q = {m: boot_mean(v, Iv) for m, v in A.val_arrays(x).items() if m in ("precision", "idn_failure")}
            ca = A.cov_arrays(x)
            if ca:
                q["cov_over_ceiling"] = boot_ratio(*ca["cov"], Ic)
                q["spread_ratio"] = boot_ratio(*ca["spread"], Ic)
            Qd[nm if tag is None else f"{nm}_{tag}"] = q
    # secondary measures with their own context sets
    for nm in CELLS:
        q = Qd.setdefault(f"{nm}_SEC", {})
        if f"{nm}_ORACLE" in Qd:
            q["oracle_precision"] = Qd[f"{nm}_ORACLE"]["precision"]
            if nm in Qd:
                o, p = Qd[f"{nm}_ORACLE"]["precision"], Qd[nm]["precision"]
                q["within_model_gap"] = (o[0] - p[0], o[1] - p[1])
        f = edir(nm, seed, "cond", "score_VALID.npz")
        if os.path.exists(f):
            z = dict(np.load(f))
            q["valid_precision"] = boot_mean(1 - z["cov_ill"].astype(float), boot_idx(256, 21 + seed)) if z["cov_ill"].ndim == 1 else \
                boot_mean((1 - z["cov_ill"].astype(float)).reshape(256, -1).mean(1), boot_idx(256, 21 + seed))
        cd = ctxdep(nm, seed)
        if cd is not None:
            Ik = boot_idx(256, 2100 + seed)
            for m in (0, 1, 8):
                if f"random_kl_m{m}" in cd:
                    q[f"kl_m{m}"] = boot_mean(cd[f"random_kl_m{m}"], Ik)
        pq = postq(nm, seed)
        if pq is not None:
            Ip = boot_idx(1024, 3000 + seed)
            for k in ("ce_prior_own", "kl_q_prior", "ce_prior_argmin", "H_q", "maxp", "sel_eq_argmin"):
                q[k] = boot_mean(pq["per_context"][k].numpy(), Ip)
        pl = plans(nm, seed)
        if pl is not None:
            pc, va = pl
            Id = boot_idx(256, 21 + seed)
            q["within_context_diversity"] = boot_mean(A.pairwise_within(pc).astype(float), Id)
    return Qd


def ctxdep(cell, seed):
    p = edir(cell, seed, "ctxdep.pt")
    if not os.path.exists(p):
        return None
    r = torch.load(p, weights_only=False)
    k = r["rows_per_context"]
    out = {}
    for m in (0, 1, 8):
        x = r.get(f"random_m{m}")
        if x is not None:
            for nm in ("ce_c", "ce_x", "kl", "tv"):
                out[f"random_{nm}_m{m}"] = x[nm].numpy().reshape(-1, k).mean(1)
    return out


def postq(cell, seed):
    p = edir4(cell, seed, "postq.pt")
    return torch.load(p, weights_only=False) if os.path.exists(p) else None


def plans(cell, seed):
    try:
        pc = torch.load(edir(cell, seed, "plans_std.pt"), weights_only=False)["S_cov"].long().numpy().reshape(256, 16, NS)
        va = torch.load(edir(cell, seed, "cond", "plans.pt"), weights_only=False)["VALID"].long().numpy()
        return pc, va
    except FileNotFoundError:
        return None


def jsonf(cell, seed, name):
    p = edir(cell, seed, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else "not run"


# ------------------------------------------------------------------------------------------------ contrasts
def val(Qd, cell, m):
    if m in PRIMARY or m == "spread_ratio":
        return Qd.get(cell, {}).get(m)
    return Qd.get(f"{cell}_SEC", {}).get(m)


def combo(Qd, m, w):
    vs = [val(Qd, c, m) for c in CELLS]
    if any(v is None for v, wi in zip(vs, w) if wi != 0):
        return None
    e = sum(wi * v[0] for v, wi in zip(vs, w) if wi != 0)
    b = sum(wi * v[1] for v, wi in zip(vs, w) if wi != 0)
    return e, b


def family(Qd, contrasts, measures):
    tests = []
    for m in measures:
        for nm, w in contrasts.items():
            d = combo(Qd, m, w)
            if d is None:
                tests.append(dict(measure=m, contrast=nm, status="not run")); continue
            tests.append(dict(measure=m, contrast=nm, est=float(d[0]), ci95=ci(d[1]), p_two_sided=p_two(d[1]), margin=MARG[m]))
    ok = [t for t in tests if "p_two_sided" in t]
    if ok:
        for t, r in zip(ok, A.holm(np.array([t["p_two_sided"] for t in ok]))):
            t["holm_rejected"] = bool(r)
    return dict(tests=tests, family_size=len(ok), complete=len(ok) == len(tests))


def status(per_seed, fam, m, contrast, use_holm=True):
    rows = []
    for s, x in per_seed.items():
        t = [r for r in x[fam]["tests"] if r["measure"] == m and r["contrast"] == contrast]
        if not t or "est" not in t[0]:
            return "not run"
        rows.append(t[0])
    mg = rows[0]["margin"]
    sig = (lambda r: r["holm_rejected"]) if use_holm else (lambda r: r["ci95"][0] > 0 or r["ci95"][1] < 0)
    if all(sig(r) and r["est"] >= mg for r in rows):
        return "S+"
    if all(sig(r) and r["est"] <= -mg for r in rows):
        return "S-"
    if all(-mg < r["ci95"][0] and r["ci95"][1] < mg for r in rows):
        return "L"
    return "U"


def secondary_family(Qd):
    ms = ("spread_ratio", "oracle_precision", "valid_precision", "kl_m0", "kl_m1", "kl_m8", "ce_prior_own", "kl_q_prior")
    out = {}
    for m in ms:
        for nm, w in dict(FACT, **{f"simple_{k}": v for k, v in SIMPLE.items()}).items():
            d = combo(Qd, m, w)
            out[f"{m}|{nm}"] = "not run" if d is None else dict(est=float(d[0]), ci95=ci(d[1]), p_two_sided=p_two(d[1]))
    return out


# ------------------------------------------------------------------------------------------------ levels
def gap_shares(Qd):
    """R = C0 - AH (PRIOR precision, the PPL-3 R_blocked gap); shares of R from each main effect / simple effect."""
    if "C0" not in Qd or "AH" not in Qd:
        return "not run"
    R = (Qd["C0"]["precision"][0] - Qd["AH"]["precision"][0], Qd["C0"]["precision"][1] - Qd["AH"]["precision"][1])
    out = dict(R_C0_minus_AH=est(R))
    for nm, w in dict(FACT, **{f"simple_{k}": v for k, v in SIMPLE.items()}).items():
        d = combo(Qd, "precision", w)
        if d is None:
            out[nm] = "not run"; continue
        out[nm] = dict(effect=est(d), share_of_R=dict(est=float(d[0] / R[0]), ci95=ci(d[1] / R[1])))
    return out


def level_A(per_seed):
    st = {nm: status(per_seed, "primary", "precision", nm) for nm in FACT}
    sim = {c: status(per_seed, "simple", "precision", c) for c in SIMPLE}
    if "not run" in st.values():
        return dict(statuses=st, simple=sim, level_A="incomplete")
    factors = [nm for nm in ("selection", "target") if st[nm] == "S+"]
    inter_only = (not factors) and st["interaction"] == "S+" and any(v == "S+" for v in sim.values())
    met = bool(factors) or inter_only
    if factors:
        expl = f"main effect(s) {', '.join(factors)} raise sampled-plan precision (S+)"
    elif inter_only:
        expl = "no main effect; the combination (interaction S+) raises sampled-plan precision"
    else:
        expl = "neither code selection nor the prior target explains the gap (gap left unresolved; not attributed to the STE or codebook timing, which were not tested)"
    return dict(statuses=st, simple=sim, level_A=met, explanation=expl,
                harms=[nm for nm in ("selection", "target") if st[nm] == "S-"])


def level_B(per_seed):
    out = {}
    for c in NEW:
        r = dict(prior_gain=status(per_seed, "simple", "precision", c),
                 cov_not_worse=status(per_seed, "simple", "cov_over_ceiling", c) != "S-",
                 idn_not_worse=status(per_seed, "simple", "idn_failure", c) != "S+")
        o_ok, g_ok, rows = [], [], {}
        for s, x in per_seed.items():
            Qd = x["_Q"]
            o = combo(Qd, "oracle_precision", SIMPLE[c]); g = combo(Qd, "within_model_gap", SIMPLE[c])
            if o is None or g is None:
                o_ok.append(None); g_ok.append(None); continue
            oc, gc = ci(o[1]), ci(g[1])
            o_ok.append(oc[0] > B_ORACLE_NI); g_ok.append(g[0] <= B_GAP and gc[1] < 0)
            rows[s] = dict(oracle_delta=dict(est=float(o[0]), ci95=oc), gap_delta=dict(est=float(g[0]), ci95=gc))
        if None in o_ok or r["prior_gain"] == "not run":
            r["level_B"] = "incomplete"
        else:
            r.update(oracle_non_inferior=all(o_ok), gap_reduced=all(g_ok))
            r["level_B"] = bool(r["prior_gain"] == "S+" and r["oracle_non_inferior"] and r["gap_reduced"] and r["cov_not_worse"] and r["idn_not_worse"])
        r["per_seed"] = rows
        out[c] = r
    return out


def level_C(per_seed):
    out = {}
    for c in CELLS:
        r = dict(per_seed={})
        ok_all, ex_all, std2_all, done = True, True, True, True
        for s, x in per_seed.items():
            Qd = x["_Q"]
            rs = {}
            for g in ("GFLAT", "GHIER"):
                rg = {}
                for m, (side, b) in C_BOUNDS.items():
                    a, gg = Qd.get(c, {}).get(m), Qd.get(g, {}).get(m)
                    if a is None or gg is None:
                        done = False; rg[m] = "not run"; continue
                    d = (a[0] - gg[0], a[1] - gg[1])
                    lo, hi = pct(d[1], C_PCT)
                    ok = lo > b if side == "lo" else hi < b
                    rg[m] = dict(est=float(d[0]), ci97_5=[lo, hi], bound=b, side=side, ok=bool(ok))
                    ok_all &= ok
                    if m == "precision":
                        ex_all &= lo > 0
                    if m in PPL2_STD:
                        s2, b2 = PPL2_STD[m]
                        c95 = ci(d[1])
                        std2_all &= (c95[0] > b2) if s2 == "lo" else (c95[1] < b2)
                rs[g] = rg
            r["per_seed"][s] = rs
        if not done:
            r["level_C"] = "incomplete"
        else:
            r.update(level_C=bool(ok_all), exceeds_both_on_precision=bool(ex_all), ppl2_0_05_standard=bool(std2_all))
        # "matching C0 and ORACLE >= 0.60 alone is insufficient": reported, never counted as Level C
        c0m = []
        for s, x in per_seed.items():
            Qd = x["_Q"]
            a, b0, o = Qd.get(c, {}).get("precision"), Qd.get("C0", {}).get("precision"), Qd.get(f"{c}_SEC", {}).get("oracle_precision")
            if a is None or b0 is None or o is None:
                c0m.append(None); continue
            c0m.append(bool(ci(a[1] - b0[1])[0] > -0.03 and o[0] >= 0.60))
        r["c0_level_with_oracle_0_60"] = "incomplete" if None in c0m else all(c0m)
        out[c] = r
    return out


# ------------------------------------------------------------------------------------------------ descriptive
def absolute(Qd):
    rows = {}
    for nm in ("CAB", "C0", "AH", "AS", "SH", "SS", "GFLAT", "GHIER"):
        q = Qd.get(nm)
        if q is None:
            rows[nm] = "not run"; continue
        r = {m: est(v) for m, v in q.items()}
        sec = Qd.get(f"{nm}_SEC", {})
        if "oracle_precision" in sec:
            r["oracle_precision"] = est(sec["oracle_precision"])
        rows[nm] = r
    return rows


def utilization(cell, seed):
    pl = plans(cell, seed)
    pq = postq(cell, seed)
    out = {}
    if pl is not None:
        pc, va = pl
        out.update(pooled_prior=A.ent_live(pc), pooled_valid=A.ent_live(va), plan_stats=A.plan_stats(pc[:, :8], va, seed))
    if pq is not None:
        out["postq"] = pq["summary"]
    pg = jsonf(cell, seed, "pgain.json")
    out["posterior_gain"] = pg if pg == "not run" else pg.get("posterior_gain")
    out["ctxuse"] = A3.ctxuse_json("LAT40SG", seed) if cell == "AH" else ctxuse(cell, seed)
    return out


def ctxuse(cell, seed):
    p = edir(cell, seed, "ctxuse.json")
    if not os.path.exists(p):
        return "not run"
    r = json.load(open(p, encoding="utf-8"))
    vt = r["valid_tokens"]
    return dict(table={k: {kk: v[kk] for kk in ("ce_correct", "ce_shuffled", "delta_ce", "kl", "tv")} for k, v in vt.items()},
                plan_agreement={o: {kk: v[kk] for kk in v if not kk.startswith("per_slot")} for o, v in r["plan_agreement"].items()},
                context_only_rate_nats_p4=r.get("context_only_rate_nats_p4"), posterior_entropy_nats_p4=r.get("posterior_entropy_nats_p4"),
                q_entropy_nats_at_kappa_p4=r.get("q_entropy_nats_at_kappa_p4"))


def flags(cell, seed, Qd, ev):
    """PROTOCOL_PPL2.md §4.1 collapse / information-discard rules (kappa_T rule not computed in PPL-4)."""
    r = {}
    o_glat = A.load_std("GLAT_ORACLE", seed, ev, need_frames=False)
    o_glat = float((1 - o_glat["z"]["val_ill"].astype(float)).mean()) if o_glat else None
    sec = Qd.get(f"{cell}_SEC", {})
    if "oracle_precision" in sec and o_glat is not None:
        r["oracle_below_glat_oracle_minus_0_05"] = bool(sec["oracle_precision"][0] < o_glat - 0.05)
    pg = jsonf(cell, seed, "pgain.json")
    pg_glat = json.load(open(A3.e2("GLAT", seed, "pgain.json"))).get("posterior_gain") if os.path.exists(A3.e2("GLAT", seed, "pgain.json")) else None
    if pg != "not run":
        r["collapse_posterior_gain_lt_0_05"] = pg["posterior_gain"] < 0.05
        if pg_glat:
            r["posterior_gain_below_half_glat"] = pg["posterior_gain"] < 0.5 * pg_glat
    return r


def curves(cell, seed):
    p = (os.path.join(Q.RUNS3, f"gen_LAT40SG_s{seed}", "log.jsonl") if cell == "AH"
         else os.path.join(Q.RUNS, f"gen_{arm_of(cell, seed)}", "log.jsonl"))
    if not os.path.exists(p):
        return "not run"
    rows = [json.loads(l) for l in open(p) if l.strip()]
    ev = [r["eval"] for r in rows if "eval" in r]
    tr = [r for r in rows if "step" in r]
    keep = ("step", "loss", "loss_r", "loss_s", "commit", "live_latent", "q_entropy", "q_maxp", "sel_eq_argmin", "sec")
    return dict(eval_every_500=[{k: e[k] for k in ("step", "fwd_ce", "posterior_gain", "ce_own_plan") if k in e} for e in ev],
                train_every_500=[{k: r[k] for k in keep if k in r} for r in tr if r["step"] % 500 == 0 or r["step"] == 1],
                final_step=tr[-1]["step"] if tr else None, wall_sec=tr[-1]["sec"] if tr else None)


def cost(cell, seed):
    lat = jsonf(cell, seed, "latency.json")
    return dict(latency=lat if lat == "not run" else {k: v.get("median") for k, v in lat.get("sec_per_batch_256", {}).items()},
                generator_calls=8, note="architecture and sampler identical to LAT40SG (PPL-3: 8 calls, 146.8 GFLOPs per sample); "
                "selection / target change training only; the prior samples the plan at generation in every cell")


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k != "_Q"}
    return o


def main():
    ev = C.dev2()
    per = {}
    for seed in Q.SEEDS:
        t = time.time()
        Qd = quality(seed, ev)
        per[f"s{seed}"] = dict(_Q=Qd, primary=family(Qd, FACT, PRIMARY), simple=family(Qd, SIMPLE, PRIMARY),
                               secondary=secondary_family(Qd), gap_shares=gap_shares(Qd), absolute=absolute(Qd),
                               secondary_levels={c: {m: est(v) for m, v in Qd.get(f"{c}_SEC", {}).items()} for c in CELLS},
                               utilization={c: utilization(c, seed) for c in CELLS}, flags={c: flags(c, seed, Qd, ev) for c in NEW},
                               training_curves={c: curves(c, seed) for c in CELLS}, inference_cost={c: cost(c, seed) for c in CELLS},
                               sec=None)
        per[f"s{seed}"]["sec"] = time.time() - t
    statuses = {fam: {f"{m}|{c}": status(per, fam, m, c) for m in PRIMARY for c in (FACT if fam == "primary" else SIMPLE)}
                for fam in ("primary", "simple")}
    out = dict(statuses=statuses, level_A=level_A(per), level_B=level_B(per), level_C=level_C(per),
               per_seed=strip(per), protocol="PROTOCOL_PPL4.md", ledger_total_h=C.ledger.total() if os.path.exists(C.ledger.PATH) else 0.0,
               at=time.strftime("%Y-%m-%d %H:%M:%S"))
    A.write(out, OUT)
    return out


if __name__ == "__main__":
    main()
