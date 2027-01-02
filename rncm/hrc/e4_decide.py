"""E4 v2 Stage 1 decision (E4_V2_AMENDMENTS.md §C4). Reads the Stage 1 JSONs; writes results/hrc/e4/e4_stage1_decision.json.
Outcomes (amendment B6):
  PASS          every criterion of the rule is met at both seeds
  FAIL          some criterion is RESOLVED on the failing side at some seed (its CI lies entirely beyond the threshold)
  INCONCLUSIVE  neither: an estimate on the passing side whose CI does not clear its bound, an estimate on the failing
                side whose CI still reaches the threshold, an unresolved ratio denominator, or a failed positive
                control / invalid negative control that the rule depends on
  INCOMPLETE    a required file is missing or unreadable, a run is a smoke run or incomplete, it has non-finite values,
                the pipeline tests are not all_ok, or F is inadequate (KL(p || q_SEQ) > 0.25 TC_p) in a world the rule uses
Precedence within a rule: INCOMPLETE > FAIL > INCONCLUSIVE > PASS."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), "results", "hrc", "e4")
SEEDS = (40, 41)
F_ADEQ = 0.25
ORDER = {"INCOMPLETE": 3, "FAIL": 2, "INCONCLUSIVE": 1, "PASS": 0}


def worst(*outs):
    return max(outs, key=lambda o: ORDER[o]) if outs else "INCOMPLETE"


def ge(b, tau, lo_gt=None):
    """criterion est >= tau (and CI lower bound > lo_gt when given)."""
    if b is None or b.get("est") is None:
        return "INCOMPLETE"
    est, (lo, hi) = b["est"], b["ci95"]
    if est >= tau and (lo_gt is None or lo > lo_gt):
        return "PASS"
    if hi < tau or (lo_gt is not None and hi <= lo_gt):
        return "FAIL"
    return "INCONCLUSIVE"


def le(b, tau, hi_lt=None):
    if b is None or b.get("est") is None:
        return "INCOMPLETE"
    est, (lo, hi) = b["est"], b["ci95"]
    if est <= tau and (hi_lt is None or hi < hi_lt):
        return "PASS"
    if lo > tau or (hi_lt is not None and lo >= hi_lt):
        return "FAIL"
    return "INCONCLUSIVE"


def abs_le(b, tau):
    """|effect| <= tau (null-world bound): PASS if |est| <= tau; FAIL if the CI excludes [-tau, tau]."""
    if b is None or b.get("est") is None:
        return "INCOMPLETE"
    est, (lo, hi) = b["est"], b["ci95"]
    if abs(est) <= tau:
        return "PASS"
    if lo > tau or hi < -tau:
        return "FAIL"
    return "INCONCLUSIVE"


def guarded_ratio(r, tau=0.5, den_min=0.05):
    """ratio criterion est <= tau with CI upper < 1, only when the denominator is resolved (CI lower >= den_min)."""
    if r is None or r.get("den") is None:
        return "INCOMPLETE", "missing"
    d = r["den"]
    if d["est"] <= 0:
        return "INCONCLUSIVE", "denominator <= 0 (the static comparator already matches the sequential floor)"
    if d["ci95"][0] < den_min:
        return "INCONCLUSIVE", f"denominator unresolved (CI lower {d['ci95'][0]:.4f} < {den_min})"
    if r.get("est") is None:
        return "INCONCLUSIVE", "ratio undefined"
    return le(dict(est=r["est"], ci95=r["ci95"]), tau, hi_lt=1.0), "resolved"


def load(world, seed, pipeline_ok):
    fn = os.path.join(RES, f"e4_{world}_s{seed}.json")
    if not os.path.exists(fn):
        return None, f"missing {os.path.basename(fn)}"
    try:
        R = json.load(open(fn, encoding="utf-8"))
    except Exception as e:                                             # noqa: BLE001
        return None, f"unreadable {os.path.basename(fn)}: {e}"
    if R.get("smoke") or not R.get("complete"):
        return None, f"{world} s{seed}: smoke or incomplete"
    if R.get("nonfinite", 1) != 0:
        return None, f"{world} s{seed}: non-finite values"
    if not pipeline_ok:
        return None, "pipeline tests not all_ok"
    if R["F_adequacy"]["ratio"] > F_ADEQ:
        return None, f"{world} s{seed}: F inadequate (ratio {R['F_adequacy']['ratio']:.3f} > {F_ADEQ})"
    return R, None


def decide(get):
    """get(world, seed) -> (R or None, reason). Returns the rule table."""
    out = {}

    def per_seed(world, fn):
        res, why = [], []
        for s in SEEDS:
            R, reason = get(world, s)
            if R is None:
                res.append("INCOMPLETE"); why.append(reason); continue
            try:
                o, note = fn(R)
            except KeyError as e:
                o, note = "INCOMPLETE", f"missing key {e}"
            res.append(o); why.append(f"s{s}: {note}")
        return worst(*res), why

    # ---- 4A (measurement), some d at both seeds
    def a_rule(R, d):
        dd = R["4AB"]["d"][str(d)]["delta"]
        return worst(ge(dd["MEAS_CTX-MEAS_STATE"], 0.5, 0.0), ge(dd["MEAS_SHUF-MEAS_STATE"], 0.25, 0.0)), \
            f"CTX {dd['MEAS_CTX-MEAS_STATE']['est']:.3f}, SHUF {dd['MEAS_SHUF-MEAS_STATE']['est']:.3f}"
    a_pos = {d: per_seed("POS-BIJ-H", lambda R, d=d: a_rule(R, d)) for d in (1, 2)}

    def a_null(R, d):
        pos = [get("POS-BIJ-H", s)[0] for s in SEEDS]
        if any(p is None for p in pos):
            return "INCOMPLETE", "positive world missing"
        dd = R["4AB"]["d"][str(d)]["delta"]
        outs = []
        for key in ("MEAS_CTX-MEAS_STATE", "MEAS_SHUF-MEAS_STATE"):
            tau = 0.1 * min(p["4AB"]["d"][str(d)]["delta"][key]["est"] for p in pos)
            outs.append(abs_le(dd[key], max(tau, 0.0)))
        return worst(*outs), "null within 10% of the positive effects"
    a_nul = {d: per_seed("STATIC-BIJ", lambda R, d=d: a_null(R, d)) for d in (1, 2)}
    best_d = min((1, 2), key=lambda d: ORDER[worst(a_pos[d][0], a_nul[d][0])])
    out["4A_measurement"] = dict(outcome=worst(a_pos[best_d][0], a_nul[best_d][0]), d=best_d,
                                 positive={d: a_pos[d] for d in (1, 2)}, null={d: a_nul[d] for d in (1, 2)})

    # ---- 4B (learning, beyond copies)
    sup = per_seed("POS-BIJ-H", lambda R: (ge(R["4AB"]["auroc"]["G_SRC_SUP"], 0.9), f"SUP AUROC {R['4AB']['auroc']['G_SRC_SUP']['est']:.3f}"))

    def b_rule(R):
        au, dd = R["4AB"]["auroc"], R["4AB"]["d"]["1"]["delta"]
        return worst(ge(au["G_SRC_STATE"], 0.9), ge(dd["G_SRC_CTX-G_SRC_STATE"], 0.0, 0.0),
                     ge(dd["G_SRC_SHUF-G_SRC_STATE"], 0.25, 0.0)), \
            f"AUROC {au['G_SRC_STATE']['est']:.3f}, CTX {dd['G_SRC_CTX-G_SRC_STATE']['est']:.3f}, SHUF {dd['G_SRC_SHUF-G_SRC_STATE']['est']:.3f}"
    b_pos = per_seed("POS-BIJ-H", b_rule)

    def b_copy(R_bij):
        outs, notes = [], []
        for s in SEEDS:
            Rc, reason = get("POS-COPY-H", s)
            Rb, reason_b = get("POS-BIJ-H", s)
            if Rc is None or Rb is None:
                outs.append("INCOMPLETE"); notes.append(reason or reason_b); continue
            diff = abs(Rb["4AB"]["auroc"]["G_SRC_STATE"]["est"] - Rc["4AB"]["auroc"]["G_SRC_STATE"]["est"])
            inv = "PASS" if diff <= 0.05 else "FAIL"
            eq_valid = ge(Rc["4AB"]["auroc"]["G_SRC_EQ"], 0.9)
            eq_fail = le(Rb["4AB"]["auroc"]["G_SRC_EQ"], 0.7, hi_lt=None)
            eq = eq_fail if eq_valid == "PASS" else ("INCONCLUSIVE" if eq_valid != "INCOMPLETE" else "INCOMPLETE")
            outs.append(worst(inv, eq))
            notes.append(f"s{s}: |AUROC BIJ - COPY| {diff:.3f}; EQ copy {Rc['4AB']['auroc']['G_SRC_EQ']['est']:.3f} (validity), "
                         f"EQ bij {Rb['4AB']['auroc']['G_SRC_EQ']['est']:.3f}")
        return worst(*outs), notes
    bc = b_copy(None)

    def b_null(R):
        pos = [get("POS-BIJ-H", s)[0] for s in SEEDS]
        if any(p is None for p in pos):
            return "INCOMPLETE", "positive world missing"
        dd, outs = R["4AB"]["d"]["1"]["delta"], []
        for key in ("G_SRC_CTX-G_SRC_STATE", "G_SRC_SHUF-G_SRC_STATE"):
            tau = max(0.1 * min(p["4AB"]["d"]["1"]["delta"][key]["est"] for p in pos), 0.0)
            outs.append(abs_le(dd[key], tau))
        return worst(*outs), "gate deltas within 10% of POS-BIJ's (v2: FULL-NULL as in 4A)"
    b_nul = per_seed("STATIC-BIJ", b_null)
    b_sup_gate = sup[0]
    b_out = worst(b_pos[0], bc[0], b_nul[0]) if b_sup_gate == "PASS" else ("INCOMPLETE" if b_sup_gate == "INCOMPLETE" else "INCONCLUSIVE")
    out["4B_learning"] = dict(outcome=b_out, sup_control=sup, positive=b_pos, beyond_copies=bc, null=b_nul,
                              note="if the SUP positive control does not PASS, 4B is INCONCLUSIVE (gate design), not FAIL")

    # ---- 4C (dynamic vs static at matched compute), primary P_dyn = 4
    def c_rule(R):
        row = R["4C"]["budgets"]["4"]
        ro, rnote = guarded_ratio(row["ratio_dyn_over_static_excess"])
        return worst(ge(row["D_static_star_minus_dyn"], 0.0, 0.0), ge(row["D_ctx_minus_dyn"], 0.0, 0.0),
                     ge(row["D_random_minus_dyn"], -0.01), ro), \
            f"D* {row['D_static_star_minus_dyn']['est']:.4f} (static* {row['static_star']}), D_ctx {row['D_ctx_minus_dyn']['est']:.4f}, ratio: {rnote}"
    c_pos = per_seed("POS-BIJ-H", c_rule)

    def c_null(R):
        pos = [get("POS-BIJ-H", s)[0] for s in SEEDS]
        if any(p is None for p in pos):
            return "INCOMPLETE", "positive world missing"
        tau = max(0.1 * min(p["4C"]["budgets"]["4"]["D_static_star_minus_dyn"]["est"] for p in pos), 0.0)
        return abs_le(R["4C"]["budgets"]["4"]["D_static_star_minus_dyn"], tau), f"null |D| <= {tau:.4f} (10% of POS-BIJ)"
    c_nul = per_seed("STATIC-BIJ", c_null)

    def c_small(R):
        row = R["4C"]["budgets"]["3"]
        return worst(ge(row["D_static_star_minus_dyn"], 0.0, 0.0), ge(row["D_ctx_minus_dyn"], 0.0, 0.0)), \
            f"exact D* {row['D_static_star_minus_dyn']['est']:.4f}, D_ctx {row['D_ctx_minus_dyn']['est']:.4f}"
    c_sm = per_seed("SMALL-BIJ-H", c_small)
    out["4C_dynamic_vs_static"] = dict(outcome=worst(c_pos[0], c_nul[0]), positive=c_pos, null=c_nul,
                                       exact_small_world=dict(outcome=c_sm[0], detail=c_sm[1], role="secondary (exact)"))

    # ---- 4D (revision attribution; exact, enumerable world)
    def d_rule(R):
        at, mc = R["4D"]["attribution_4_steps"], R["4D"]["matched_cost"]
        central = worst(ge(at["CONF-DEP"], 0.0, 0.0), ge(at["UNIFORM-DEP"], 0.0, 0.0), ge(at["NONE-DEP"], 0.0, 0.0))
        cost = ge(mc["UNIFORM@matched-DEP@4"], 0.0, 0.0)
        return central, f"CONF-DEP {at['CONF-DEP']['est']:.4f}, UNIFORM-DEP {at['UNIFORM-DEP']['est']:.4f}; matched cost: {cost}"
    d_c = per_seed("SMALL-BIJ-H", d_rule)

    def d_cost(R):
        mc = R["4D"]["matched_cost"]
        return ge(mc["UNIFORM@matched-DEP@4"], 0.0, 0.0), f"UNIFORM@{mc['UNIFORM_steps']} - DEP@4 {mc['UNIFORM@matched-DEP@4']['est']:.4f}"
    d_m = per_seed("SMALL-BIJ-H", d_cost)

    def d_fwd(R):
        fw, rv = R["4D"]["forward"], R["4D"]["revisers"]["DEP"]["KL_p"]["4"]
        b = dict(est=fw["SEQ"]["KL_p"]["est"] - rv["est"], ci95=[fw["SEQ"]["KL_p"]["ci95"][0] - rv["ci95"][1], fw["SEQ"]["KL_p"]["ci95"][1] - rv["ci95"][0]])
        return ge(b, 0.0, 0.0), f"SEQ forward {fw['SEQ']['KL_p']['est']:.4f} vs DEP@4 {rv['est']:.4f} (conservative interval)"
    d_f = per_seed("SMALL-BIJ-H", d_fwd)
    out["4D_revision_attribution"] = dict(outcome=d_c[0], dependency_vs_confidence_and_random=d_c, matched_cost_vs_uniform=d_m,
                                          vs_improved_forward=d_f,
                                          note="central = dependency-guided beats confidence-only, random matched-count and no "
                                               "revision at 4 steps (exact KL to p); the cost comparisons are reported separately")

    # ---- 4E (discovery)
    def e_rule(R):
        """NEW (amendment B1/B2): the switch location is hidden, so accuracy is capped by the Bayes ceiling; v2's 80%
        becomes 80% of the ceiling. E1 state gate beats the context-only and position-only gates (paired, CI > 0);
        E2 the same on held-out switch locations; E3 accuracy rises as decisions develop (k = 0 -> 4)."""
        k4, k0 = R["4E"]["by_k"]["4"], R["4E"]["by_k"]["0"]
        a4, b4 = k4["G_GEN_STATE"]["acc"], k4["BAYES_CEILING"]["acc"]
        e0 = ge(a4, 0.8 * b4["est"])
        e1 = worst(ge(k4["paired"]["STATE-CTX"], 0.0, 0.0), ge(k4["paired"]["STATE-POS"], 0.0, 0.0))
        bh, sh = k4["BAYES_CEILING"].get("acc_held_out_configs"), k4["G_GEN_STATE"].get("acc_held_out_configs")
        e2 = "INCOMPLETE" if bh is None or sh is None else worst(ge(sh, 0.8 * bh["est"]), ge(k4["paired"].get("STATE-POS_held_out"), 0.0, 0.0))
        a0 = k0["G_GEN_STATE"]["acc"]
        se = ((a4["ci95"][1] - a4["ci95"][0]) ** 2 + (a0["ci95"][1] - a0["ci95"][0]) ** 2) ** 0.5 / 3.92
        dv = a4["est"] - a0["est"]
        e3 = ge(dict(est=dv, ci95=[dv - 1.96 * se, dv + 1.96 * se]), 0.0, 0.0)
        return worst(e0, e1, e2, e3), (f"acc@4 {a4['est']:.3f} vs 0.8 x Bayes {0.8 * b4['est']:.3f}: {e0}; beats CTX/POS {e1}; "
                                       f"held-out {e2}; develops {e3}")
    e_pos = per_seed("POS-BIJ-H", e_rule)
    e_nul = per_seed("STATIC-BIJ", lambda R: (ge(dict(est=R["4E"]["by_k"]["0"]["G_GEN_STATE"]["abstain_rate"],
                                                           ci95=[R["4E"]["by_k"]["0"]["G_GEN_STATE"]["abstain_rate"]] * 2), 0.8),
                                              f"abstain {R['4E']['by_k']['0']['G_GEN_STATE']['abstain_rate']:.3f}"))
    out["4E_discovery"] = dict(outcome=worst(e_pos[0], e_nul[0]), positive=e_pos, null=e_nul)
    return out


def main():
    pt = os.path.join(RES, "e4_pipeline_tests.json")
    pipeline_ok = os.path.exists(pt) and json.load(open(pt, encoding="utf-8")).get("all_ok", False)
    cache = {}

    def get(world, seed):
        if (world, seed) not in cache:
            cache[(world, seed)] = load(world, seed, pipeline_ok)
        return cache[(world, seed)]
    out = decide(get)
    out["pipeline_tests_all_ok"] = pipeline_ok
    json.dump(out, open(os.path.join(RES, "e4_stage1_decision.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    print(json.dumps({k: v["outcome"] for k, v in out.items() if isinstance(v, dict)}, indent=1))


if __name__ == "__main__":
    main()
