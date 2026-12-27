"""Study 3 exploratory arms G-NAIVE / G-MASK / G-FLAT (seed 40): their evalT jobs hit the scheduler wall limit
(2026-12-27 03:45, shared GPU) after completing the dev2 fwd2 item (2,048 val + COV 256 x 16), which eval3 writes in
one piece. That item was scored on CPU (eval3 score, marker _fwd2only). This script summarizes it with the F1 metric
code beside G-HIER_s40 and G-LAT_s40 (same contexts and keys). Exploratory, seed 40 only; no dev3t trajectory item
exists for these arms. CPU only. Writes results/s3/followup/explore_arms_fwd2only.json."""
import os, sys
if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
    os.environ.pop("CUDA_VISIBLE_DEVICES")
import json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402
torch.cuda.is_available = lambda: False
import s3common as C  # noqa: E402
import lat_factorial_analyze as A  # noqa: E402

DIRS = {"GHIER": "GHIER_s40", "GLAT": "GLAT_s40__dev3t", "GNAIVE": "GNAIVE_s40__dev3t", "GMASK": "GMASK_s40__dev3t",
        "GFLAT": "GFLAT_s40__dev3t"}


def main():
    zs = {t: A.arrays(np.load(os.path.join(C.RUNS3, "eval", d, "fwd2.npz"))) for t, d in DIRS.items()}
    out = dict(note=__doc__, metrics={})
    for m, (kind, key, den, direction) in A.METRICS.items():
        cols = [key] + ([den] if den else [])
        n = len(zs["GHIER"][key])
        ok = np.ones(n, bool)
        for z in zs.values():
            for c in cols:
                ok &= np.isfinite(z[c].astype(float))
        sub = {t: {c: z[c][ok] for c in cols} for t, z in zs.items()}
        I = np.random.default_rng(7000 + len(m)).integers(0, int(ok.sum()), size=(A.NB, int(ok.sum())))
        st = A.stat_samples(sub, key, den, I)
        out["metrics"][m] = dict(direction=direction, n_contexts=int(ok.sum()),
                                 per_arm={t: dict(est=p, ci95=A.ci(s)) for t, (p, s) in st.items()},
                                 vs_GHIER={t: dict(est=st[t][0] - st["GHIER"][0], ci95=A.ci(st[t][1] - st["GHIER"][1]))
                                           for t in st if t != "GHIER"})
    lce = {}
    for t, d in DIRS.items():
        p = os.path.join(C.RUNS3, "eval", d, "level_ce.pt")
        if os.path.exists(p):
            r = torch.load(p, weights_only=False)["fwd_ce"]
            lce[t] = {k: float(v) for k, v in (r.items() if isinstance(r, dict) else enumerate(r))}
    out["level_ce"] = lce
    os.makedirs(os.path.join(C.RES3, "followup"), exist_ok=True)
    json.dump(out, open(os.path.join(C.RES3, "followup", "explore_arms_fwd2only.json"), "w", encoding="utf-8"), indent=1)
    for m, b in out["metrics"].items():
        print(m, {t: round(v["est"], 3) for t, v in b["per_arm"].items()})
    print("level_ce", lce)


if __name__ == "__main__":
    main()
