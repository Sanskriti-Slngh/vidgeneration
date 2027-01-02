"""CD1 post-hoc diagnostic (EXPLORATORY, written after the CD1 gate arms were seen to fail; no rule uses it).
Question: is the signal a learned gate trains on informative? For the trained DENSE and ORACLE toy models, the gate
gradient -dRM-CE/dg_ij at the all-open graph, per evaluation context, is scored against the true graph of the
context's regime (AUROC), and the context-mean gradient against each regime's true graph.
-> results/hrc/cd_design/cd1_diag.json"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import cd1_toy as T  # noqa: E402


def grads(m, world, ev, n=1024):
    c, r, z, masks = ev
    c, r, z, masks = c[:n], r[:n], z[:n], masks[:n]
    g = T.OFF.float().expand(n, T.S, T.S).clone().requires_grad_(True)
    tot = 0.0
    for t in range(T.N_MASK):
        hid = masks[:, t]
        tot = tot + T.rmce(m.plan(c, z, hid, g), z, hid).sum()
    tot.backward()
    return -g.grad.detach(), r


def main():
    out = {}
    for toy in ("pos", "null"):
        world = T.World(toy)
        erng = np.random.default_rng(86_900 + (0 if toy == "pos" else 1))
        c, r, z = world.sample(erng, T.N_EVAL)
        ev = (c, r, z, T.rm_masks(erng, T.N_EVAL, T.N_MASK))
        for seed in (40, 41):
            for arm in ("DENSE", "ORACLE"):
                p = os.path.join(T.RUNS, f"{toy}_s{seed}", f"{arm}.pt")
                if not os.path.exists(p):
                    continue
                m = T.Toy(arm); m.load_state_dict(torch.load(p)); m.eval()
                G, rr = grads(m, world, ev)
                per_ctx = T.auroc(G, world.true[rr])
                mean_all = T.auroc(G.mean(0, keepdim=True).expand_as(G), world.true[rr])
                per_reg = [T.auroc(G[rr == k].mean(0, keepdim=True).expand(int((rr == k).sum()), T.S, T.S), world.true[rr[rr == k]])
                           for k in range(T.R)]
                out[f"{toy}_s{seed}_{arm}"] = dict(auroc_per_context_gradient=per_ctx, auroc_global_mean_gradient=mean_all,
                                                  auroc_regime_mean_gradient=float(np.mean(per_reg)))
                print(toy, seed, arm, out[f"{toy}_s{seed}_{arm}"], flush=True)
    json.dump(out, open(os.path.join(T.RES, "cd1_diag.json"), "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main()
