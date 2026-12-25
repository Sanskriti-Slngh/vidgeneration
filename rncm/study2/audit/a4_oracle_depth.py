"""Study 2 audit A4 (CPU only, exploratory, study-1 dev pool): oracle upper bound on adaptive generation depth.
Per context, gen_budget2 (84 tokens) is the 84-token prefix of the SAME fwd2 sample as the 340-token result, so an
oracle that stops at 84 tokens whenever that prefix is already legal (ILL = 0) and otherwise uses all 340 tokens is a
valid per-context selection. Control: the same oracle selection between two INDEPENDENT 340-token samples (fwd1 vs
fwd2), which measures the gain a selector gets from sampling noise alone (best-of-2). Per-pass costs from
a1_params_flops.json (generator pass 13.2 GFLOP, decoder 11 GFLOP, both independent of the token budget).
usage: venv python rncm/study2/audit/a4_oracle_depth.py"""
import os, json, numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "a1_params_flops.json")))
GP, DEC = F["gen"]["flops_per_pass"] / 1e9, F["B"]["flops_decode"] / 1e9
out = {}
for arm in "AB":
    d = os.path.join(HERE, "runs", "s1", "eval", f"{arm}_gen")
    L = lambda it, k: np.load(os.path.join(d, it + ".npz"))["val_" + k]
    ill84, ill340, ill340b = L("gen_budget2", "ill"), L("fwd2", "ill"), L("fwd1", "ill")
    det84, det340 = L("gen_budget2", "det_px"), L("fwd2", "det_px")
    stop = ill84 == 0
    orc = np.where(stop, ill84, ill340)
    # pass counts: fwd2 = 2 passes per group -> 84 tokens = 6 passes, 340 = 8; decoder once either way
    cost84, cost340 = 6 * GP + DEC, 8 * GP + DEC
    out[arm] = dict(ill_84=float(ill84.mean()), ill_340=float(ill340.mean()), share_stop_at_84=float(stop.mean()),
                    oracle_ill=float(orc.mean()), oracle_gflops=float(np.where(stop, cost84, cost340).mean()), gflops_340=cost340,
                    oracle_det_px=float(np.nanmean(np.where(stop, det84, det340))), det_340=float(np.nanmean(det340)),
                    best_of_2_noise_control_ill=float(np.minimum(ill340, ill340b).mean()),
                    gain_oracle_depth=float(ill340.mean() - orc.mean()),
                    gain_best_of_2_full=float(ill340.mean() - np.minimum(ill340, ill340b).mean()),
                    worse_at_340_than_84=float(((ill340 == 1) & (ill84 == 0)).mean()))
    print(arm, json.dumps({k: round(v, 4) for k, v in out[arm].items()}))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "a4_oracle_depth.json"), "w"), indent=1)
