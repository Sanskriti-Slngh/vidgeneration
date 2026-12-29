"""Markdown tables from results/s3/ppl4/p4_analysis.json (formatting only; no computation beyond rounding).
-> results/s3/ppl4/p4_tables.md        usage: venv python rncm/study3/ppl4/p4_tables.py"""
import json, os
RNCM = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(RNCM, "results", "s3", "ppl4")
d = json.load(open(os.path.join(RES, "p4_analysis.json"), encoding="utf-8"))
L = []
f3 = lambda x: "—" if x is None else f"{x:.3f}"
ci = lambda c: "—" if not c else f"[{c[0]:+.3f}, {c[1]:+.3f}]"


def cell(e):
    if not isinstance(e, dict) or "est" not in e:
        return "not run"
    return f3(e["est"])


L.append("## Absolute sampled-plan results (PRIOR; ORACLE = posterior plan of the true future)\n")
for s in ("s40", "s41"):
    ab = d["per_seed"][s]["absolute"]
    L.append(f"**{s}**\n\n| arm | precision | COV / ceiling | IDN failure | spread ratio | ORACLE precision |\n|---|---|---|---|---|---|")
    for a in ("CAB", "C0", "AH", "AS", "SH", "SS", "GFLAT", "GHIER"):
        r = ab.get(a)
        if not isinstance(r, dict):
            L.append(f"| {a} | not run | | | | |"); continue
        L.append(f"| {a} | " + " | ".join(cell(r.get(m)) for m in ("precision", "cov_over_ceiling", "idn_failure", "spread_ratio", "oracle_precision")) + " |")
    L.append("")
L.append("## Factorial contrasts (primary family, Holm within seed)\n\n| measure | contrast | s40 est [95% CI] | s41 est [95% CI] | status |\n|---|---|---|---|---|")
for t40 in d["per_seed"]["s40"]["primary"]["tests"]:
    m, c = t40["measure"], t40["contrast"]
    t41 = [t for t in d["per_seed"]["s41"]["primary"]["tests"] if t["measure"] == m and t["contrast"] == c][0]
    fmt = lambda t: "not run" if "est" not in t else f"{t['est']:+.3f} {ci(t['ci95'])}{' H' if t.get('holm_rejected') else ''}"
    L.append(f"| {m} | {c} | {fmt(t40)} | {fmt(t41)} | {d['statuses']['primary'][f'{m}|{c}']} |")
L.append("\n## Simple effects vs AH (simple family, Holm within seed)\n\n| measure | cell − AH | s40 | s41 | status |\n|---|---|---|---|---|")
for t40 in d["per_seed"]["s40"]["simple"]["tests"]:
    m, c = t40["measure"], t40["contrast"]
    t41 = [t for t in d["per_seed"]["s41"]["simple"]["tests"] if t["measure"] == m and t["contrast"] == c][0]
    fmt = lambda t: "not run" if "est" not in t else f"{t['est']:+.3f} {ci(t['ci95'])}{' H' if t.get('holm_rejected') else ''}"
    L.append(f"| {m} | {c} | {fmt(t40)} | {fmt(t41)} | {d['statuses']['simple'][f'{m}|{c}']} |")
L.append("\n(H = Holm-rejected)\n\n## Levels\n")
L.append("```json\n" + json.dumps(dict(level_A=d["level_A"], level_B={k: {kk: vv for kk, vv in v.items() if kk != "per_seed"} for k, v in d["level_B"].items()},
                                        level_C={k: {kk: vv for kk, vv in v.items() if kk != "per_seed"} for k, v in d["level_C"].items()}), indent=1) + "\n```\n")
L.append("## Shares of R = C0 − AH (PRIOR precision)\n\n| effect | s40 effect | s40 share of R | s41 effect | s41 share of R |\n|---|---|---|---|---|")
g40, g41 = d["per_seed"]["s40"]["gap_shares"], d["per_seed"]["s41"]["gap_shares"]
if isinstance(g40, dict):
    L.append(f"| R | {cell(g40['R_C0_minus_AH'])} {ci(g40['R_C0_minus_AH']['ci95'])} | | {cell(g41['R_C0_minus_AH'])} {ci(g41['R_C0_minus_AH']['ci95'])} | |")
    for k in ("selection", "target", "interaction", "simple_AS", "simple_SH", "simple_SS"):
        a, b = g40.get(k), g41.get(k)
        fm = lambda x: ("not run", "") if not isinstance(x, dict) else (f"{x['effect']['est']:+.3f}", f"{x['share_of_R']['est']:+.2f} {ci(x['share_of_R']['ci95'])}")
        L.append(f"| {k} | {fm(a)[0]} | {fm(a)[1]} | {fm(b)[0]} | {fm(b)[1]} |")
L.append("\n## Secondary levels per cell (estimates)\n")
for s in ("s40", "s41"):
    sl = d["per_seed"][s]["secondary_levels"]
    keys = ("oracle_precision", "within_model_gap", "valid_precision", "kl_m0", "kl_m1", "kl_m8", "ce_prior_own", "kl_q_prior", "H_q", "maxp", "sel_eq_argmin", "within_context_diversity")
    L.append(f"**{s}**\n\n| cell | " + " | ".join(keys) + " |\n|---|" + "---|" * len(keys))
    for c in ("AH", "AS", "SH", "SS"):
        L.append(f"| {c} | " + " | ".join(cell(sl.get(c, {}).get(k)) for k in keys) + " |")
    L.append("")
open(os.path.join(RES, "p4_tables.md"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("written", os.path.join(RES, "p4_tables.md"))
