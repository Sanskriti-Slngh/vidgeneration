"""Coverage ceiling: the simulator scored as if it were a perfect model (review criticism 6).

K "model" futures and M reference futures are both drawn from the simulator for the same contexts (exact positions,
no tracker), so any shortfall from COV = 1 is a property of the metric (sample counts, eps), not of a model.
Metric-calibration pool only. Writes rncm/results/coverage_ceiling.json.
"""
import json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "ncm_bidir")); import paths  # noqa: F401,E402
sys.path.insert(0, HERE)
import diversity, probe  # noqa: E402
import metrics as M  # noqa: E402
import splits  # noqa: E402


def main(n=256):
    diversity.SEEDS["rncm_metric_cal"] = splits.seed("metric_cal")
    Ks, Ms = (16, 64, 256), 64
    tr = probe.Truth("rncm_metric_cal", n, m=1 + max(Ks) + Ms)
    pos = tr.pos.numpy().astype(np.float64)  # n, m, T, 2, 2 (numpy: torch CPU ops crash intermittently on this VM)
    refs = pos[:, 1:1 + Ms]
    draws = (~tr.det).sum((1, 2))  # digit-frames after a random draw: 0 = fully determined context
    draws = draws.numpy()
    strata = dict(all=np.ones(n, bool), determined=draws == 0, some_free=(draws > 0) & (draws <= 8), mostly_free=draws > 8)
    out = dict(pool="metric_cal", n_contexts=n, M=Ms, strata_sizes={k: int(v.sum()) for k, v in strata.items()}, cov={}, prec={})
    for K in Ks:
        model = pos[:, 1 + Ms:1 + Ms + K]
        for eps in (1.0, 2.0, 4.0, 6.0, 8.0):
            dist = np.sqrt(((model[:, :, None] - refs[:, None]) ** 2).sum(-1).mean((-1, -2)))  # n, K, M
            c = (dist.min(1) <= eps).mean(1)
            p = (dist.min(2) <= eps).mean(1)
            out["cov"][f"K{K}_eps{eps}"] = {k: round(float(c[v].mean()), 3) for k, v in strata.items() if v.any()}
            out["prec"][f"K{K}_eps{eps}"] = {k: round(float(p[v].mean()), 3) for k, v in strata.items() if v.any()}
    d = os.path.join(os.path.dirname(HERE), "results")
    with open(os.path.join(d, "coverage_ceiling.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
