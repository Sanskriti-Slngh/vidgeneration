"""CD1 CPU tests (before the CD1 runs). -> results/hrc/cd_design/cd1_tests.json"""
import json, math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import cd1_toy as T  # noqa: E402

S = T.S


def main():
    R = {}
    torch.manual_seed(0)
    world = T.World("pos")
    rng = np.random.default_rng(0)
    c, r, z = world.sample(rng, 64)
    hid = T.rm_masks(rng, 64)[:, 0]
    m = T.Toy("LCD").eval()

    # 1 multiplicative gate == additive log-g bias (-inf for closed) on binary graphs
    g = (torch.rand(64, S, S) < 0.3).float() * T.OFF
    b = m.blocks[0]
    x = torch.randn(64, T.NCTX + S, m.D); u = torch.randn(64, S, m.D)
    M = m.mask_matrix(g, 64)
    a1 = b.attn(x, u, M)
    h = b.ln1(torch.cat([x, u], 1)); Q = x.shape[1]
    q = b.q(h[:, :Q]).view(64, Q, b.H, -1).transpose(1, 2); k = b.k(h).view(64, Q + S, b.H, -1).transpose(1, 2)
    v = b.v(h).view(64, Q + S, b.H, -1).transpose(1, 2)
    bias = torch.where(M > 0, torch.log(M.clamp_min(1e-30)), torch.full_like(M, float("-inf")))
    a2 = b.o((torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]) + bias[:, None], -1) @ v).transpose(1, 2).reshape(64, Q, m.D))
    R["multiplicative_equals_log_bias"] = dict(max_abs=float((a1 - a2).abs().max()), ok=float((a1 - a2).abs().max()) < 1e-5)

    # 2 closed edge: changing a closed source's value leaves the target's logits unchanged
    g = torch.zeros(64, S, S); g[:, 1, 0] = 1.0                       # only 1 -> 0 open
    hid2 = torch.ones(64, S, dtype=torch.bool); hid2[:, 1] = False; hid2[:, 2] = False
    z2 = z.clone(); z2[:, 2] = (z2[:, 2] + 1) % T.V
    with torch.no_grad():
        l1, l2 = m.plan(c, z, hid2, g), m.plan(c, z2, hid2, g)
    closed = float((l1[:, 0] - l2[:, 0]).abs().max())
    z3 = z.clone(); z3[:, 1] = (z3[:, 1] + 1) % T.V
    with torch.no_grad():
        l3 = m.plan(c, z3, hid2, g)
    R["closed_edge_no_leak"] = dict(closed_max_abs=closed, open_changes=float((l1[:, 0] - l3[:, 0]).abs().max()),
                                    ok=closed == 0.0 and float((l1[:, 0] - l3[:, 0]).abs().max()) > 0)

    # 3 budgets exact: LCI / LCD / LCD-shuf / VIS <= k / CNT / RAND
    helpers = dict(LCD=m, LCD_rank=torch.randn(S, S), LCI_rank=torch.randn(S, S))
    ok = {}
    for name in ("LCI", "LCD", "LCDSHUF", "LCIPP", "CNT", "RAND1", "ORACLE"):
        arm = T.Arm(name, 24, world, helpers)
        mm = T.Toy(name, n_extra=S if name == "LCIPP" else 0)
        with torch.no_grad():
            gg, _, _ = arm(mm, c, r, hid)
        ok[name] = bool(((gg > 0.5).flatten(1).sum(1) == 24).all() and not (gg[:, ~T.OFF] > 0).any() and set(gg.unique().tolist()) <= {0.0, 1.0})
    arm = T.Arm("VIS", 24, world, helpers)
    with torch.no_grad():
        gg, _, _ = arm(m, c, r, hid)
    ok["VIS"] = bool(((gg.flatten(1).sum(1) <= 24).all()) and not (gg * hid[:, :, None]).any())
    R["budgets"] = dict(per_arm=ok, ok=all(ok.values()))

    # 4 ST gate: forward value exactly binary; gradient reaches closed edges
    s = torch.randn(4, S, S, requires_grad=True)
    gst = T.topk_st(s, 24)
    gst.sum().backward()
    R["st_gate"] = dict(binary=bool(set(gst.detach().unique().tolist()) <= {0.0, 1.0}), grad_closed=bool((s.grad[(gst.detach() == 0) & T.OFF] != 0).any()))
    R["st_gate"]["ok"] = R["st_gate"]["binary"] and R["st_gate"]["grad_closed"]

    # 5 pre-pass reads only the context (no code value)
    with torch.no_grad():
        p1 = m.prepass(c)
    R["prepass_context_only"] = dict(ok=bool(torch.equal(p1, m.prepass(c))))          # takes no z argument at all

    # 6 world: true graphs have 24 edges, null toy shares one partition; context moves marginals
    wn = T.World("null")
    cc, rr, zz = world.sample(np.random.default_rng(1), 20000)
    marg = np.stack([np.bincount(zz[rr == k, 0].numpy(), minlength=T.V) / (rr == k).sum().item() for k in range(T.R)])
    R["world"] = dict(edges=world.true.flatten(1).sum(1).tolist(), null_shared=bool((wn.true == wn.true[0]).all()),
                      pos_differ=bool(not (world.true == world.true[0]).all()), union_pos=world.union_edges,
                      marginal_tv_between_regimes=float(0.5 * np.abs(marg[0] - marg[1]).sum()))
    R["world"]["ok"] = R["world"]["null_shared"] and R["world"]["pos_differ"] and all(e == 24 for e in R["world"]["edges"]) \
        and R["world"]["marginal_tv_between_regimes"] > 0.05
    R["all_ok"] = all(v["ok"] for v in R.values() if isinstance(v, dict))
    os.makedirs(T.RES, exist_ok=True)
    json.dump(R, open(os.path.join(T.RES, "cd1_tests.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
