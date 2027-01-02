"""CD1 decision (matrix §1 rule, as applied in §5.3). CPU. Reads results/hrc/cd_design/cd1_<toy>_s<seed>.json.
-> results/hrc/cd_design/cd1_results.json"""
import json, os

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "hrc", "cd_design")
SEEDS = (40, 41)
AUROC_MIN, NULL_FRAC = 0.9, 0.1


def main():
    R = {f"{t}_s{s}": json.load(open(os.path.join(RES, f"cd1_{t}_s{s}.json"), encoding="utf-8")) for t in ("pos", "null") for s in SEEDS}
    per_seed = {}
    for s in SEEDS:
        P, N = R[f"pos_s{s}"], R[f"null_s{s}"]
        au = P["arms"]["LCD"]["auroc_true"]
        d_pos, d_null = P["delta"]["LCI-LCD"], N["delta"]["LCI-LCD"]
        sw_pos, sw_null = P["arms"]["LCD"]["swap"], N["arms"]["LCD"]["swap"]
        pos_ok = dict(auroc=au >= AUROC_MIN, lcd_beats_lci=d_pos["est"] > 0 and d_pos["ci95"][0] > 0)
        null_ok = dict(delta_within=abs(d_null["est"]) <= NULL_FRAC * d_pos["est"] if d_pos["est"] > 0 else False,
                       swap_within=abs(sw_null["est"]) <= NULL_FRAC * sw_pos["est"] if sw_pos["est"] > 0 else False)
        per_seed[s] = dict(auroc_LCD=au, delta_pos_LCI_minus_LCD=d_pos, delta_null_LCI_minus_LCD=d_null,
                           swap_pos=sw_pos, swap_null=sw_null, positive=pos_ok, null=null_ok,
                           ok=all(pos_ok.values()) and all(null_ok.values()),
                           note_null=("the null bound is relative to the positive toy's effect; with no positive effect "
                                      "(est <= 0) it cannot be met" if d_pos["est"] <= 0 or sw_pos["est"] <= 0 else ""))
    go = all(v["ok"] for v in per_seed.values())
    table = {k: {a: dict(rmce=v["rmce"]["est"], ci95=v["rmce"]["ci95"], auroc=v.get("auroc_true"), params=v["params"],
                          passes=v["plan_passes"], score_sd=v.get("score_sd_over_contexts"),
                          swap=v["swap"]["est"] if "swap" in v else None) for a, v in r["arms"].items()} for k, r in R.items()}
    deltas = {k: r["delta"] for k, r in R.items()}
    out = dict(per_seed=per_seed, GO=go, verdict="GO" if go else "NO-GO: redesign the gate or the controls; no GPU request",
               rule=dict(auroc_min=AUROC_MIN, null_fraction=NULL_FRAC), arms=table, deltas=deltas)
    json.dump(out, open(os.path.join(RES, "cd1_results.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    print(json.dumps({k: out[k] for k in ("per_seed", "GO", "verdict")}, indent=1))


if __name__ == "__main__":
    main()
