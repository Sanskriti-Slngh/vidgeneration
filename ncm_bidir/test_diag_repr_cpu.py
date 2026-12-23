"""CPU unit test for diag_repr's gradient bookkeeping (no GPU used: everything on device 'cpu').
1. Toy module: a loss that uses only one of two output heads -> autograd.grad(allow_unused=True) returns None for the other head;
   flat_grads must zero-fill it with that parameter's shape, keep the parameter order, and safe_cos must return None for a zero vector.
2. The real A2 checkpoint on CPU: the level-0..2 and level-3..4 parts of the full revision loss each leave some output heads
   unused (None); the vectors must still have identical layout, and the backbone / heads / inputs split must cover the shared set.
"""
import torch
import torch.nn as nn

import paths  # noqa: F401
import diag_repr as D


def toy():
    torch.manual_seed(0)
    net = nn.ModuleDict(dict(tf=nn.Linear(4, 4), heads=nn.ModuleList([nn.Linear(4, 3), nn.Linear(4, 2)])))
    named = list(net.named_parameters())
    params = [p for _, p in named]
    x = torch.randn(5, 4)
    h = net["tf"](x)
    loss_a = net["heads"][0](h).pow(2).mean()          # does not use heads.1
    loss_b = net["heads"][1](h).pow(2).mean()          # does not use heads.0
    ga = torch.autograd.grad(loss_a, params, retain_graph=True, allow_unused=True)
    gb = torch.autograd.grad(loss_b, params, allow_unused=True)
    none_a = [n for (n, _), g in zip(named, ga) if g is None]
    assert none_a == ["heads.1.weight", "heads.1.bias"], none_a
    idx = list(range(len(params)))
    va, vb = D.flat_grads(ga, params, idx), D.flat_grads(gb, params, idx)
    n_total = sum(p.numel() for p in params)
    assert va.numel() == vb.numel() == n_total
    # ordering and zero blocks
    off = 0
    for i, (n, p) in enumerate(named):
        blk = va[off:off + p.numel()]
        if ga[i] is None:
            assert torch.all(blk == 0), n
        else:
            assert torch.equal(blk, ga[i].flatten().double()), n
        off += p.numel()
    head0 = [i for i, (n, _) in enumerate(named) if n.startswith("heads.0")]
    assert D.safe_cos(D.flat_grads(gb, params, head0), D.flat_grads(ga, params, head0)) is None   # zero vector -> undefined
    assert abs(D.safe_cos(va, va) - 1.0) < 1e-12
    assert D.r4(None) is None
    assert [D.param_part(n) for n, _ in named] == ["backbone", "backbone", "heads", "heads", "heads", "heads"]
    return dict(toy="ok", none_for_loss_a=none_a)


def real():
    dev = torch.device("cpu")
    tok = D.load_tok(D.TOK, dev)
    model, _ = D.load_rev(D.A2P, tok, dev)
    model.train()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    x = D.eval_set("val", 2, 15).float()
    with torch.no_grad():
        z_ctx, codes = D.encode_batch(tok, x)
    torch.manual_seed(1)
    contribs = D.corrupt_contribs(tok, codes)
    w = [model.rlens[k] ** (1 - model.alpha) for k in range(D.M + 1)]
    W = sum(w)
    ce = D.level_ce(model.rev_logits(tok, contribs, "full", z_ctx=z_ctx), codes[:D.M + 1])
    l012 = sum(w[k] * ce[k] for k in D.COARSE) / W
    l34 = sum(w[k] * ce[k] for k in D.FINE) / W
    lf = model.loss(tok, z_ctx[:1], [c[:1] for c in codes])[0]
    g012 = torch.autograd.grad(l012, params, retain_graph=True, allow_unused=True)
    g34 = torch.autograd.grad(l34, params, retain_graph=True, allow_unused=True)
    grev = torch.autograd.grad(l012 + l34, params, allow_unused=True)
    gf = torch.autograd.grad(lf, params, allow_unused=True)
    none012 = sorted({".".join(n.split(".")[:2]) for (n, _), g in zip(named, g012) if g is None})
    none34 = sorted({".".join(n.split(".")[:2]) for (n, _), g in zip(named, g34) if g is None})
    assert any(n.startswith("heads.3") for n in none012) and any(n.startswith("heads.0") for n in none34), (none012, none34)
    shared = [i for i in range(len(named)) if gf[i] is not None and grev[i] is not None]
    v012, v34, vf = (D.flat_grads(g, params, shared) for g in (g012, g34, gf))
    assert v012.numel() == v34.numel() == vf.numel() == sum(params[i].numel() for i in shared)
    parts = {}
    for i in shared:
        parts.setdefault(D.param_part(named[i][0]), []).append(i)
    assert sum(len(v) for v in parts.values()) == len(shared) and "backbone" in parts and "heads" in parts, parts.keys()
    cos = {pt: dict(F_L012=D.r4(D.safe_cos(D.flat_grads(gf, params, ix), D.flat_grads(g012, params, ix))),
                    F_L34=D.r4(D.safe_cos(D.flat_grads(gf, params, ix), D.flat_grads(g34, params, ix))))
           for pt, ix in parts.items()}
    only_f = sorted({named[i][0].split(".")[0] for i in range(len(named)) if gf[i] is not None and grev[i] is None})
    only_r = sorted({named[i][0].split(".")[0] for i in range(len(named)) if grev[i] is not None and gf[i] is None})
    return dict(real="ok", none_in_L012_loss=none012, none_in_L34_loss=none34, shared_tensors=len(shared),
                parts={k: len(v) for k, v in parts.items()}, only_forward=only_f, only_revision=only_r, cos_one_video=cos)


if __name__ == "__main__":
    print(toy())
    print(real())
    print("CPU unit test passed")
