"""Audit of the branching-intent goal readout (review item 4). CPU / numpy only. Does NOT modify validation.json
(its failed readout check is preserved). Writes results/branchintent/readout_audit.json.

Simulator futures from the dev-set states (seed as in bi_validate's dev set) with the full goal sequence recorded:
  accuracy of the net-progress readout (bi_metrics.goal_readout) against
    final intent  (goal at frame 14)       what the validation check compared against
    initial intent (goal drawn at frame 4)  the branch decision
    dominant intent (goal held longest over frames 5-14)
  split by switch history (none; any; last switch in the final two frames), and by frames since the last switch;
  an ideal-observer estimate: 5-nearest-neighbour vote over the context's 100 exact references (same state, labelled
  by the simulator), for final and initial intent: what any frame-based readout can reach at this sample size.
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import bi_sim as B  # noqa: E402
import bi_metrics as BM  # noqa: E402

RNCM = os.path.dirname(HERE)
OUT = os.path.join(RNCM, "results", "branchintent", "readout_audit.json")
SEED_DEV, SEED_AUD = 81_101, 81_301
N, K, NF = int(os.environ.get("BI_N", 256)), 16, B.T - B.T_CTX


def refs_with_goals(rng, e, m):
    P, gf, g0 = np.zeros((m, NF, 2)), np.zeros(m, int), np.zeros(m, int)
    for i in range(m):
        P[i], gs, g0[i] = B.future(rng, e["state4"], e["D"], e["free"])
        gf[i] = gs[-1]
    return P, gf, g0


def main():
    dev = B.make_set(SEED_DEV, N)                      # same contexts as bi_validate's dev set (refs redrawn with labels)
    rng = np.random.default_rng(SEED_AUD)
    rows = []
    for i, e in enumerate(dev["_eps"]):
        p4 = dev["pos"][i, B.T_CTX - 1]
        RP, Rf, R0 = refs_with_goals(rng, e, 100)
        for k in range(K):
            P, gs, g0 = B.future(rng, e["state4"], e["D"], e["free"])
            sw = np.flatnonzero(np.diff(np.r_[g0, gs]) != 0)            # future-frame indices (0..9) where the goal changed
            last = int(sw[-1]) if len(sw) else -1
            dom = int(np.bincount(gs, minlength=B.N_LM).argmax())
            rd = BM.goal_readout(p4, P, e["D"], e["free"])
            d = BM.rmse(P[None], RP)
            nn = np.argsort(d)[:5]
            rows.append(dict(rd=rd, final=int(gs[-1]), init=int(g0), dom=dom, n_sw=len(sw), last=last,
                             nn_final=int(np.bincount(Rf[nn], minlength=B.N_LM).argmax()),
                             nn_init=int(np.bincount(R0[nn], minlength=B.N_LM).argmax())))
    r = {k: np.array([x[k] for x in rows]) for k in rows[0]}
    acc = lambda a, b, m=None: float((a == b)[m].mean()) if m is not None else float((a == b).mean())
    none, anysw, late = r["n_sw"] == 0, r["n_sw"] > 0, (r["last"] >= NF - 2)
    res = dict(n_samples=len(rows), share_no_switch=float(none.mean()), share_any_switch=float(anysw.mean()), share_last_switch_final2=float(late.mean()))
    for tgt in ("final", "init", "dom"):
        res[f"readout_vs_{tgt}"] = dict(all=acc(r["rd"], r[tgt]), no_switch=acc(r["rd"], r[tgt], none), any_switch=acc(r["rd"], r[tgt], anysw),
                                       last_switch_final2=acc(r["rd"], r[tgt], late))
    res["ideal_observer_knn5"] = dict(final=dict(all=acc(r["nn_final"], r["final"]), no_switch=acc(r["nn_final"], r["final"], none),
                                                 any_switch=acc(r["nn_final"], r["final"], anysw), last_switch_final2=acc(r["nn_final"], r["final"], late)),
                                      init=dict(all=acc(r["nn_init"], r["init"]), any_switch=acc(r["nn_init"], r["init"], anysw)))
    res["readout_vs_final_by_frames_since_last_switch"] = {int(NF - 1 - t): dict(n=int((r["last"] == t).sum()), acc=acc(r["rd"], r["final"], r["last"] == t))
                                                          for t in range(1, NF) if (r["last"] == t).sum() > 0}
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
