"""Corrected branching-intent evaluator validation (Stage 0-CPU task 2, approved 2026-12-29). Writes
results/branchintent/validation_v2.json. The original validation (validation.json: 13 / 14 checks, readout agreement
0.756 FAIL) is preserved unchanged and is never written by this script.

What changes (REVIEW_CGCDIAG.md §4; bi_readout_audit.py):
  The readout bi_metrics.goal_readout measures net geodesic progress over frames 4..14: a HEADING statistic. The
  original check compared it with the simulator's FINAL intent, which is not identifiable from frames when the last
  switch is late (ideal observer 0.278 on last-switch-in-final-2 samples). The corrected evaluator names the readout
  'heading' and validates it against the DOMINANT intent (the goal held for most of frames 5..14), with the original
  target 0.80 unchanged. Goal calibration (goal_tv) is unchanged in definition: the same readout applied to references
  and samples, now documented as heading calibration.
  Final-intent agreement is still reported, overall and on identifiable samples (no switch, or >= 5 frames since the
  last switch), as descriptive numbers, not as checks (the >= 5 cut was chosen after the audit).

Procedure: run the original validation code unchanged into a scratch directory (identical seeds), verify that it
reproduces validation.json exactly, then recompute the simulator futures with the same generator seed while recording
the goal sequences (verified to give identical trajectories), and add the corrected readout check.
usage: python bi_validate_v2.py [SCRATCH_DIR]
"""
import os, sys, json, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import bi_sim as B  # noqa: E402
import bi_metrics as BM  # noqa: E402
import bi_validate as V  # noqa: E402

RNCM = os.path.dirname(HERE)
OUT = os.path.join(RNCM, "results", "branchintent")
ORIG = os.path.join(OUT, "validation.json")


def futures_with_goals(ds, rng):
    n = len(ds["_eps"])
    P = np.zeros((n, V.K, V.NF, 2)); G = np.zeros((n, V.K, V.NF), int); G0 = np.zeros((n, V.K), int)
    for i, e in enumerate(ds["_eps"]):
        for k in range(V.K):
            P[i, k], G[i, k], G0[i, k] = B.future(rng, e["state4"], e["D"], e["free"])
    return P, G, G0


def main(scratch):
    orig_bytes = open(ORIG, "rb").read()
    V.OUT = scratch                                        # the original code writes its validation.json here
    V.main()
    rep = json.load(open(os.path.join(scratch, "validation.json")))
    orig = json.load(open(ORIG))
    assert open(ORIG, "rb").read() == orig_bytes, "the preserved validation.json must not change"
    same = {k: rep["checks"][k] == orig["checks"][k] for k in orig["checks"]}
    numeric_same = abs(rep["goal_readout_agreement"] - orig["goal_readout_agreement"]) < 1e-12
    # same dev set and same generator seed as the original: identical simulator futures, now with goal sequences
    dev = B.make_set(V.SEED_DEV, V.N_DEV, V.M_REF)
    P, G, G0 = futures_with_goals(dev, np.random.default_rng(V.SEED_GEN))
    P_chk, Gf_chk = V.sim_futures(dev, np.random.default_rng(V.SEED_GEN))
    assert np.array_equal(P, P_chk) and np.array_equal(G[..., -1], Gf_chk), "futures must reproduce the original draw"
    rd = np.array([[BM.goal_readout(dev["pos"][i, B.T_CTX - 1], P[i, k], dev["D"][i], dev["free"][i]) for k in range(V.K)]
                   for i in range(V.N_DEV)])
    dom = np.apply_along_axis(lambda g: np.bincount(g, minlength=B.N_LM).argmax(), -1, G)
    seq = np.concatenate([G0[..., None], G], -1)
    sw = np.diff(seq, axis=-1) != 0                                   # (n, K, NF) switch at future frame t
    any_sw = sw.any(-1)
    last = np.where(any_sw, V.NF - 1 - np.argmax(sw[..., ::-1], -1), -1)
    since = np.where(any_sw, V.NF - 1 - last, V.NF)                    # frames since the last switch
    ident = (~any_sw) | (since >= 5)
    heading_vs_dom = float((rd == dom).mean())
    res = dict(
        note="corrected evaluator; validation.json (original, failed readout check) preserved unchanged",
        original_reproduced=dict(all_checks_identical=bool(all(same.values())), per_check=same, readout_agreement_identical=bool(numeric_same)),
        readout_name="heading (net geodesic progress over frames 4..14; bi_metrics.goal_readout, unchanged)",
        heading_vs_dominant_intent=heading_vs_dom,
        heading_vs_final_intent=float((rd == G[..., -1]).mean()),
        heading_vs_initial_intent=float((rd == G0).mean()),
        descriptive=dict(final_intent_agreement_identifiable=float((rd == G[..., -1])[ident].mean()), share_identifiable=float(ident.mean()),
                         final_intent_agreement_no_switch=float((rd == G[..., -1])[~any_sw].mean()),
                         final_intent_agreement_last_switch_final2=float((rd == G[..., -1])[any_sw & (since <= 1)].mean())),
        generators=rep["generators"], eps=rep["eps"], goal_tv_floor=rep["goal_tv_floor"])
    checks = {k: v for k, v in rep["checks"].items() if k != "readout_agreement"}
    checks["heading_readout_vs_dominant_intent"] = heading_vs_dom >= 0.8          # target unchanged (0.80)
    res["checks_v2"] = {k: bool(v) for k, v in checks.items()}
    res["replaced_check"] = dict(readout_agreement_final_intent=rep["goal_readout_agreement"], passed=bool(rep["checks"]["readout_agreement"]),
                                 status="replaced: target not identifiable from frames (review item 4); preserved in validation.json")
    res["all_checks_pass_v2"] = bool(all(checks.values()))
    json.dump(res, open(os.path.join(OUT, "validation_v2.json"), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("original_reproduced", "heading_vs_dominant_intent", "descriptive", "checks_v2", "all_checks_pass_v2")}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="bi_v2_"))
