"""GD Experiment 3 correctness checks (CPU). -> results/hrc/gd/cd1_repair_tests.json"""
import copy, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F_  # noqa: E402

import cd1_toy as T  # noqa: E402
import cd1_repair as RP  # noqa: E402

S = T.S


def main():
    R = {}
    torch.manual_seed(0)
    world = T.World("pos")
    rng = np.random.default_rng(0)
    c, r, z = world.sample(rng, 32)
    hid = T.rm_masks(rng, 32)[:, 0]
    f = RP.train_frozen_predictor(world, 40, "pos", steps=5)

    # 1 one pass per source == per-edge removal
    u, valid = RP.removal_utility(f, c, z, hid)
    with torch.no_grad():
        base = F_.cross_entropy(f.plan(c, z, hid, RP.OFFf.expand(32, S, S)).flatten(0, 1), z.flatten(), reduction="none").view(32, S)
        dmax = 0.0
        for i, j in [(0, 1), (3, 7), (11, 2), (5, 9), (8, 0)]:
            g = RP.OFFf.expand(32, S, S).clone(); g[:, i, j] = 0.0
            ce = F_.cross_entropy(f.plan(c, z, hid, g).flatten(0, 1), z.flatten(), reduction="none").view(32, S)
            e = (ce - base)[:, j]
            v = valid[:, i, j]
            if v.any():
                dmax = max(dmax, float((e[v] - u[v, i, j]).abs().max()))
    R["utility_one_pass_per_source"] = dict(max_abs=dmax, valid_only_visible_to_hidden=bool(
        torch.equal(valid, (~hid)[:, :, None] & hid[:, None, :] & T.OFF)), ok=dmax < 1e-5)

    # 2 frozen predictor: no grad, bit-identical after utility and ST gate training; gates get gradients
    sd0 = copy.deepcopy(f.state_dict())
    g1 = RP.train_utility_gate("LCD", f, world, 40, "pos", steps=3)
    g2 = RP.train_st_gate("LCD", f, world, 40, "pos", steps=3)
    same = all(torch.equal(sd0[k], v) for k, v in f.state_dict().items())
    nograd = all((not p.requires_grad) and p.grad is None for p in f.parameters())
    disjoint = not ({id(p) for p in g1.parameters()} & {id(p) for p in f.parameters()})
    gate = RP.GateMLP()
    loss = T.rmce(f.plan(c, z, hid, T.topk_st(gate(c), 24)), z, hid).mean()
    loss.backward()
    gets = any(p.grad is not None and p.grad.abs().sum() > 0 for p in gate.parameters())
    R["frozen_predictor"] = dict(unchanged=same, no_grad=nograd, gate_params_disjoint=disjoint, st_gate_gets_gradient=bool(gets),
                                 ok=same and nograd and disjoint and bool(gets))

    # 3 supervision target and loss
    tr = world.true[r]
    big = torch.where(tr > 0, torch.full_like(tr, 20.0), torch.full_like(tr, -20.0))
    R["supervision"] = dict(loss_at_truth=float(RP.sup_loss(big, tr)), loss_at_zero=float(RP.sup_loss(torch.zeros_like(tr), tr)),
                            edges_per_graph=tr.flatten(1).sum(1).unique().tolist())
    R["supervision"]["ok"] = R["supervision"]["loss_at_truth"] < 1e-6 and abs(R["supervision"]["loss_at_zero"] - np.log(2)) < 1e-5 \
        and R["supervision"]["edges_per_graph"] == [24.0]

    # 4 separate supervised gate: the predictor's loss sends no gradient into the gate
    gate = RP.GateMLP(); pred = T.Toy("SEP")
    s = gate(c)
    lp = T.rmce(pred.plan(c, z, hid, T.hard_topk(s.detach(), 24)), z, hid).mean()
    lp.backward()
    R["sup_sep_isolation"] = dict(ok=all(p.grad is None for p in gate.parameters()))

    R["all_ok"] = all(v["ok"] for v in R.values() if isinstance(v, dict))
    os.makedirs(RP.RES, exist_ok=True)
    json.dump(R, open(os.path.join(RP.RES, "cd1_repair_tests.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
