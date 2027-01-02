"""GD Experiment 3 decision: the original CD1 rule (cd1_decide constants, unchanged) applied to each family separately.
Reads results/hrc/gd/cd1_repair_<toy>_s<seed>.json -> results/hrc/gd/cd1_repair_results.json
  --smoke reads runs/hrc/cd1_repair/<toy>_s<seed>_smoke/ (plumbing only; not a result)."""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cd1_decide import AUROC_MIN, NULL_FRAC  # noqa: E402
import cd1_repair as RP  # noqa: E402

FAMILIES = {"3a_SUP (positive control)": ("SUP-LCD", "SUP-LCI"), "3a_SUP-SEP (positive control)": ("SUP-SEP-LCD", "SUP-SEP-LCI"),
            "3b_U": ("U-LCD", "U-LCI"), "3c_ST-SEP": ("ST-SEP-LCD", "ST-SEP-LCI")}


def rule(P, N, lcd, lci):
    au = P["variants"][lcd]["auroc_true"]
    d_pos, d_null = P["delta"][f"{lci}-{lcd}"], N["delta"][f"{lci}-{lcd}"]
    sw_pos, sw_null = P["variants"][lcd]["swap"], N["variants"][lcd]["swap"]
    pos_ok = dict(auroc=au >= AUROC_MIN, lcd_beats_lci=d_pos["est"] > 0 and d_pos["ci95"][0] > 0)
    null_ok = dict(delta_within=abs(d_null["est"]) <= NULL_FRAC * d_pos["est"] if d_pos["est"] > 0 else False,
                   swap_within=abs(sw_null["est"]) <= NULL_FRAC * sw_pos["est"] if sw_pos["est"] > 0 else False)
    return dict(auroc_LCD=au, delta_pos=d_pos, delta_null=d_null, swap_pos=sw_pos, swap_null=sw_null,
                positive=pos_ok, null=null_ok, ok=all(pos_ok.values()) and all(null_ok.values()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--seeds", default="40,41")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    load = lambda t, s: json.load(open(os.path.join(RP.RUNS, f"{t}_s{s}_smoke", f"cd1_repair_{t}_s{s}_smoke.json") if a.smoke
                                       else os.path.join(RP.RES, f"cd1_repair_{t}_s{s}.json"), encoding="utf-8"))
    R, missing = {}, []
    for t in ("pos", "null"):
        for s_ in seeds:
            try:
                R[t, s_] = load(t, s_)
            except FileNotFoundError:
                missing.append(f"{t}_s{s_}")
    fam = {}
    for f, (lcd, lci) in FAMILIES.items():
        per = {s_: rule(R["pos", s_], R["null", s_], lcd, lci) for s_ in seeds if ("pos", s_) in R and ("null", s_) in R}
        status = "INCOMPLETE" if missing else ("GO" if all(v["ok"] for v in per.values()) else "NO-GO")
        fam[f] = dict(per_seed=per, status=status, GO=status == "GO")
    refs = {f"{t}_s{s_}": {k: R[t, s_]["variants"][k]["rmce"]["est"] for k in ("F-DENSE", "F-EMPTY", "F-ORACLE")} for t, s_ in R}
    traces = {f"{t}_s{s_}": {k: {q: v[q]["last100"] for q in v} for k, v in R[t, s_].get("train_trace", {}).items()} for t, s_ in R}
    out = dict(rule=dict(auroc_min=AUROC_MIN, null_fraction=NULL_FRAC, source="cd1_decide.py, unchanged"),
               families=fam, missing_runs=missing, frozen_predictor_refs=refs, final_training_losses=traces, smoke=a.smoke,
               note="3a is a positive control (direct edge supervision) and is reported separately from 3b/3c")
    fn = os.path.join(RP.RUNS, "cd1_repair_results_smoke.json") if a.smoke else os.path.join(RP.RES, "cd1_repair_results.json")
    json.dump(out, open(fn, "w", encoding="utf-8", newline="\n"), indent=1)
    print({f: v["status"] for f, v in fam.items()}, "->", fn)


if __name__ == "__main__":
    main()
