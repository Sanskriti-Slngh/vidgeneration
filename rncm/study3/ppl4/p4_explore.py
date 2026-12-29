"""PPL-4 EXPLORATORY (not preregistered; written after the preregistered analysis): paired deltas of each cell vs C0 and
CAB on the primary measures, with the same per-seed bootstrap draws as p4_analyze.quality(). Descriptive only; no level,
status or verdict reads this file. Writes results/s3/ppl4/p4_exploratory.json."""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import p4_analyze as PA

def main():
    ev = PA.C.dev2()
    out = dict(note="exploratory, post hoc, descriptive; not part of PROTOCOL_PPL4 levels", per_seed={})
    for seed in PA.Q.SEEDS:
        Qd = PA.quality(seed, ev)
        r = {}
        for c in ("AH", "AS", "SH", "SS"):
            for ref in ("C0", "CAB", "GFLAT", "GHIER"):
                for m in ("precision", "cov_over_ceiling", "idn_failure", "spread_ratio"):
                    a, b = Qd.get(c, {}).get(m), Qd.get(ref, {}).get(m)
                    if a is None or b is None:
                        continue
                    d = (a[0] - b[0], a[1] - b[1])
                    r[f"{c}-{ref}|{m}"] = dict(est=float(d[0]), ci95=PA.ci(d[1]))
        out["per_seed"][f"s{seed}"] = r
    out["at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(out, open(os.path.join(PA.Q.RES, "p4_exploratory.json"), "w", newline="\n"), indent=1)
    for s, r in out["per_seed"].items():
        for k, v in r.items():
            if k.startswith("SS-") or k.startswith("AH-C0"):
                print(s, k, round(v["est"], 3), [round(x, 3) for x in v["ci95"]])

if __name__ == "__main__":
    main()
