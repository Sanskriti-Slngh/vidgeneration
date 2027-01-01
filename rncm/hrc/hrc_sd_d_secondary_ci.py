"""Approach D: confidence intervals for the generation metrics of d1.json (CPU only; reporting, not gating).

APPROACH_D_PREREGISTRATION.md §5 lists DET_px, VREF_dist, IDN, COV / ceiling and realization consistency as secondary
metrics "reported with CIs; not gating". d1.json (hrc_sd_d_eval.py analyze) gives only their point estimates, so this
script adds the CIs from the same per-context scored files and the same bootstrap (hrc_sd_eval.boot, seed 0, 2000
resamples of contexts). It changes no decision: the gating contrasts (A, C1, C2) stay exactly as in d1.json.

Per arm and seed, for self-decoding (gen_k0..2) and cross-decoding (xdec, common untouched SDd decoder):
  LEGAL, VREF (higher better), DET_px, VREF_dist (px, lower better), IDN (identity-failure rate, lower better;
  defined only where identity is determinable), each with a 95% CI over the 768 primary contexts;
  realization consistency (track distance between realizations 80_501 and 80_511 of plan key 80_001, px);
  COV / ceiling over the 128 COV contexts (ratio of means, contexts resampled).
Paired contrasts MEAS - X for X in RANDB, DENSE, EMPTY on every metric.

Usage: python hrc/hrc_sd_d_secondary_ci.py [--root runs/hrc/sd_d] [--out results/hrc/sd_d/d1_secondary_ci.json]
"""
import argparse, json, os, sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import hrc_common as H  # noqa: E402
import hrc_sd_d as DD  # noqa: E402
import hrc_sd_d_eval as E  # noqa: E402

METRICS = ("LEGAL", "VREF", "DET_px", "VREF_dist", "IDN")
LOWER_BETTER = ("DET_px", "VREF_dist", "IDN", "track_distance_px")


def boot_pair(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return E.boot(np.where(np.isnan(a) | np.isnan(b), np.nan, a - b))


def cov_arrays(d):
    q = os.path.join(d, "cov_scored.npz")
    if not os.path.exists(q):
        return None
    Z = np.load(q)
    return Z["cov"].astype(np.float64), Z["cov_ceiling_ctx"].astype(np.float64), Z["ids"]


def boot_ratio(num, den, num2=None, den2=None, seed=0, nboot=E.NBOOT):
    """ratio of means nanmean(num)/nanmean(den) (or its paired difference with a second arm) over resampled contexts."""
    def stat(ix):
        r = np.nanmean(num[ix]) / np.nanmean(den[ix])
        return r if num2 is None else r - np.nanmean(num2[ix]) / np.nanmean(den2[ix])
    n = len(num)
    rng = np.random.default_rng(seed)
    b = np.array([stat(rng.integers(0, n, n)) for _ in range(nboot)])
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(est=float(stat(np.arange(n))), ci95=[float(lo), float(hi)], n=int(n))


def track_dist(d):
    a_, b_ = os.path.join(d, "gen_k0_pv.npz"), os.path.join(d, "gen_k0_r2_pv.npz")
    ta, tb = np.load(a_)["tracked"].astype(np.float64), np.load(b_)["tracked"].astype(np.float64)
    return np.sqrt(((ta - tb) ** 2).sum(-1)).mean((1, 2))


def seed_block(root, seed):
    per = {}
    for arm in DD.D1_ARMS:
        d = os.path.join(root, "eval", DD.arm_name(arm, seed))
        per[arm] = dict(self=E.per_ctx_gen(d, ("gen_k0", "gen_k1", "gen_k2")), xdec=E.per_ctx_gen(d, ("xdec",)),
                        track=track_dist(d), cov=cov_arrays(d))
        assert per[arm]["self"] is not None and per[arm]["xdec"] is not None and per[arm]["cov"] is not None, arm
    ids0 = per["MEAS"]["cov"][2]
    assert all(list(per[a]["cov"][2]) == list(ids0) for a in per), "COV contexts differ between arms"
    out = dict(arms={}, contrasts_MEAS_minus={})
    for arm, p in per.items():
        row = {mode: {m: E.boot(p[mode][m]) for m in METRICS} for mode in ("self", "xdec")}
        row["consistency"] = dict(track_distance_px=E.boot(p["track"]))
        row["COV_over_ceiling"] = boot_ratio(p["cov"][0], p["cov"][1])
        out["arms"][arm] = row
    m = per["MEAS"]
    for x in ("RANDB", "DENSE", "EMPTY"):
        p = per[x]
        c = {mode: {k: boot_pair(m[mode][k], p[mode][k]) for k in METRICS} for mode in ("self", "xdec")}
        c["consistency"] = dict(track_distance_px=boot_pair(m["track"], p["track"]))
        c["COV_over_ceiling"] = boot_ratio(m["cov"][0], m["cov"][1], p["cov"][0], p["cov"][1])
        out["contrasts_MEAS_minus"][x] = c
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DD.ROOT if hasattr(DD, "ROOT") else os.path.join(H.RUNS, "sd_d"))
    ap.add_argument("--out", default=os.path.join(H.RES, "sd_d", "d1_secondary_ci.json"))
    a = ap.parse_args(argv)
    res = dict(label="Approach D generation metrics with 95% bootstrap CIs (PREREGISTRATION §5 secondary; not gating; "
                     "the decisions are in d1.json)",
               bootstrap=dict(resampled="contexts", nboot=E.NBOOT, seed=0, percentile=[2.5, 97.5]),
               direction=dict(higher_better=["LEGAL", "VREF", "COV_over_ceiling"], lower_better=list(LOWER_BETTER)),
               per_seed={str(s): seed_block(a.root, s) for s in DD.SEEDS})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
