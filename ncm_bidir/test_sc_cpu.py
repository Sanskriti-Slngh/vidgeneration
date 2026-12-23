"""CPU unit tests for the self-correction pilot (no GPU: everything on device 'cpu'). Run: python test_sc_cpu.py
 1 state_simulate reproduces sim.simulate (states, draws); render of the kept states reproduces its frames
 2 draft_feats reproduces RevNCM.generate_rev(mode='off') exactly (same seed); rerun with the drawn coarse codes reproduces the draft
 3 Equiv: response-weighted distance equals the actual latent distance of a one-cell code change; symmetric, zero diagonal
 4 targets_chain: drawn = truth -> no errors, targets = true codes; every code an error -> targets = true codes (re-residualization
   from correct parents reproduces the tokenizer); a wrong parent changes the level-1 target (dependency is real)
 5 Corrector: blind coarse outputs ignore fine tokens, cross outputs do not; replacer starts at the NCM logits
 6 loss: correct->correct, correct->incorrect, incorrect->correct, incorrect->incorrect values and gradient directions; transitions()
   classifies the same four cases; flagged vs changed vs semantically changed
 7 select_matched and auroc
"""
import numpy as np
import torch

import paths  # noqa: F401
import sc_core as C
import sc_data as SD
from sim import simulate
from probe import render
from train_gen import load_tok
from revise import load_rev
from eval_bidir import TOK, A0P

torch.set_grad_enabled(True)
DEV = torch.device("cpu")
RES = {}


def t1_sim():
    s = simulate(4242, 300, True)
    st = SD.state_simulate(4242, 300, True)
    assert np.array_equal(st["pos"], s["pos"]) and np.array_equal(st["before4"], s["before4"])
    digits = SD.load_digits(train=True)
    g = torch.from_numpy(digits[st["ids"]].astype(np.float32) / 255.0)
    fr = render(g, torch.from_numpy(st["pos"]).long())
    assert torch.allclose(fr, torch.from_numpy(s["video"]), atol=1e-6), (fr - torch.from_numpy(s["video"])).abs().max()
    RES["t1"] = "ok"


def t2_draft(tok, g):
    x = torch.from_numpy(simulate(77, 2, False)["video"]).float()
    z_ctx = tok.encode_latent(x[:, :5])
    torch.manual_seed(123)
    ref, info = g.generate_rev(tok, z_ctx, "off")
    torch.manual_seed(123)
    f = C.draft_feats(g, tok, z_ctx)
    assert torch.equal(f["zhat"], ref), (f["zhat"] - ref).abs().max()
    for k in C.COARSE:
        assert torch.equal(f["codes"][k], info["draft_codes"][k])
    torch.manual_seed(123)
    cc, _, _ = C.draft_coarse(g, tok, z_ctx)
    torch.manual_seed(123)
    zl, ll = C.draft_ll(g, tok, z_ctx)
    torch.manual_seed(123)
    _, znat = g.generate(tok, z_ctx, random_levels=[0, 1, 2])
    assert all(torch.equal(cc[k], f["codes"][k]) for k in C.COARSE) and torch.equal(zl, ref) and torch.equal(znat, ref)
    ll_ref = sum(torch.log(f["stats"][k][..., 2]).sum(1) for k in C.COARSE)
    assert torch.allclose(ll, ll_ref, atol=1e-4), (ll, ll_ref)
    z2 = C.rerun(g, tok, [f["codes"][k] for k in C.COARSE], f["pkv"])
    assert torch.equal(z2, ref), (z2 - ref).abs().max()
    shapes = {k: tuple(v.shape) for k, v in f["h"].items()}
    RES["t2"] = dict(ok=True, h_shapes=shapes)
    return f, x


def t3_equiv(tok, eq):
    k = 1
    L = tok.vq.lens[k]
    centre = L // 2
    base = torch.randint(0, 1024, (1, L))
    diffs = []
    for a, b in ((3, 900), (10, 11), (500, 7)):
        ca, cb = base.clone(), base.clone()
        ca[0, centre], cb[0, centre] = a, b
        with C.no_amp():
            d_lat = (tok.vq.embed_level(k, ca) - tok.vq.embed_level(k, cb)).norm().item()
        diffs.append((round(d_lat, 5), round(eq.D[k][a, b].item(), 5)))
        assert abs(d_lat - eq.D[k][a, b].item()) <= 1e-3 * max(1.0, d_lat), (d_lat, eq.D[k][a, b])
    for kk in C.COARSE:
        D = eq.D[kk]
        assert torch.allclose(D, D.T, atol=1e-4) and D.diagonal().abs().max() < 1e-3
    RES["t3"] = dict(ok=True, latent_vs_table=diffs)


def t4_targets(tok, eq, x):
    z_true = tok.encode_latent(x[:, 5:])
    true = tok.vq.encode(z_true)
    eq.set_tau({0: 0.0, 1: 0.0, 2: 0.0})
    T, E, _ = C.targets_chain(tok, z_true, [true[k] for k in C.COARSE], eq)
    assert all(not E[k].any() for k in C.COARSE) and all(torch.equal(T[k], true[k]) for k in C.COARSE)
    eq.set_tau({0: -1.0, 1: -1.0, 2: -1.0})       # every code an error -> parents are the targets -> true codes
    drawn = [torch.randint(0, 1024, true[k].shape) for k in C.COARSE]
    T, E, _ = C.targets_chain(tok, z_true, drawn, eq)
    assert all(E[k].all() for k in C.COARSE) and all(torch.equal(T[k], true[k]) for k in C.COARSE)
    eq.set_tau({0: 1e9, 1: -1.0, 2: -1.0})        # level 0 never an error -> wrong level-0 parent kept -> level-1 target re-residualized
    wrong0 = (true[0] + 1) % 1024
    T, E, _ = C.targets_chain(tok, z_true, [wrong0, drawn[1], drawn[2]], eq)
    changed = (T[1] != true[1]).float().mean().item()
    assert changed > 0, "re-residualized level-1 target identical to the true code despite a wrong parent"
    RES["t4"] = dict(ok=True, share_level1_targets_changed_by_wrong_parent=round(changed, 3))


def t5_corrector(tok, f):
    torch.manual_seed(0)
    m = C.Corrector(tok.vq.lens, layers=2)
    det_c, rep_c = m(f, "cross")
    det_b, rep_b = m(f, "blind")
    for k in C.COARSE:
        assert torch.equal(rep_c[k], f["logits"][k] + 0) and torch.equal(rep_b[k], f["logits"][k] + 0), "replacer must start at NCM logits"
    f2 = dict(f, h=dict(f["h"]), vec=dict(f["vec"]))
    for k in m.fine_levels:
        f2["h"][k] = f["h"][k] + torch.randn_like(f["h"][k])
        f2["vec"][k] = f["vec"][k] + torch.randn_like(f["vec"][k])
    det_b2, _ = m(f2, "blind")
    det_c2, _ = m(f2, "cross")
    db = max((det_b[k] - det_b2[k]).abs().max().item() for k in C.COARSE)
    dc = max((det_c[k] - det_c2[k]).abs().max().item() for k in C.COARSE)
    assert db == 0.0 and dc > 1e-4, (db, dc)
    n_par = sum(p.numel() for p in m.parameters())
    RES["t5"] = dict(ok=True, blind_maxdiff=db, cross_maxdiff=round(dc, 5), params_2layer=n_par)


class TinyEq:
    """Hand-made equivalence over V=4 codes: {0,1} equivalent, {2}, {3}."""
    def __init__(self):
        D = torch.tensor([[0, .1, 5, 5], [.1, 0, 5, 5], [5, 5, 0, 5], [5, 5, 5, 0]], dtype=torch.float32)
        self.D = {k: D for k in C.COARSE}
        self.tau = {k: 0.5 for k in C.COARSE}
        self.M = {k: D <= 0.5 for k in C.COARSE}


def t6_loss():
    eq, alpha = TinyEq(), 2.0
    big = 20.0
    onehot = lambda c: torch.full((4,), -big).index_fill(0, torch.tensor([c]), big)
    # (name, drawn, target, flag?, replacement, expected L_out, expected transition)
    cases = [("c->c kept", 1, 0, False, 1, 0.0, "cc"), ("c->c replaced in class", 1, 0, True, 0, 0.0, "cc"),
             ("c->i", 1, 0, True, 2, alpha, "ci"), ("i->c", 2, 0, True, 1, 0.0, "ic"),
             ("i->i kept", 2, 0, False, 2, 1.0, "ii"), ("i->i wrong replacement", 2, 0, True, 3, 1.0, "ii")]
    out = {}
    for name, drawn, tgt, flag, repl, exp, tr in cases:
        det = torch.tensor([[big if flag else -big]], requires_grad=True)
        rep = onehot(repl)[None, None]
        e = eq.D[0][torch.tensor([[drawn]]), torch.tensor([[tgt]])] > eq.tau[0]
        Mt = eq.M[0][torch.tensor([[tgt]])]
        g, qE, ef, o, _ = C.position_terms(det, rep, e, Mt, alpha)
        assert abs(o.item() - exp) < 1e-4, (name, o.item(), exp)
        fl, final = C.decide(det.detach(), rep, torch.tensor([[drawn]]))
        trn = C.transitions(0, torch.tensor([[drawn]]), final, torch.tensor([[tgt]]), eq, fl)
        got = [kk for kk in ("cc", "ci", "ic", "ii") if trn[kk].item()]
        assert got == [tr], (name, got, tr)
        out[name] = dict(L_out=round(o.item(), 4), transition=got[0], changed=bool(trn["changed"].item()), sem_changed=bool(trn["sem_changed"].item()))
    # flagged but unchanged (replacement = drawn) and changed within the class (not semantically changed)
    fl, final = C.decide(torch.tensor([[big]]), onehot(2)[None, None], torch.tensor([[2]]))
    trn = C.transitions(0, torch.tensor([[2]]), final, torch.tensor([[0]]), eq, fl)
    assert trn["flagged"].item() and not trn["changed"].item()
    assert out["c->c replaced in class"]["changed"] and not out["c->c replaced in class"]["sem_changed"]
    # gradient directions at an undecided gate (g = 0.5)
    def grad_det(drawn, tgt, repl):
        det = torch.zeros(1, 1, requires_grad=True)
        e = eq.D[0][torch.tensor([[drawn]]), torch.tensor([[tgt]])] > eq.tau[0]
        _, _, _, o, _ = C.position_terms(det, onehot(repl)[None, None], e, eq.M[0][torch.tensor([[tgt]])], alpha)
        o.sum().backward()
        return det.grad.item()
    assert grad_det(1, 0, 2) > 0   # correct code, bad replacement: loss falls as the gate closes
    assert grad_det(2, 0, 1) < 0   # wrong code, good replacement: loss falls as the gate opens
    assert grad_det(2, 0, 3) == 0  # wrong code, bad replacement: indifferent (L_rep / L_det still train)
    # full loss is finite and the replacement term trains even when the gate is closed (anti-collapse)
    det = {k: torch.full((1, 1), -big, requires_grad=True) for k in C.COARSE}
    rep = {k: torch.zeros(1, 1, 4, requires_grad=True) for k in C.COARSE}
    E = {k: torch.tensor([[True]]) for k in C.COARSE}
    T = {k: torch.tensor([[0]]) for k in C.COARSE}
    loss, _ = C.sc_loss(det, rep, E, T, eq, {k: 1 / 3 for k in C.COARSE})
    loss.backward()
    assert torch.isfinite(loss) and rep[0].grad.abs().sum() > 0
    RES["t6"] = dict(ok=True, cases=out)


def t7_misc():
    score = torch.tensor([[0.9, 0.1, 0.5, 0.7], [0.2, 0.3, 0.4, 0.1]])
    cand = torch.tensor([[True, True, False, True], [True, True, True, True]])
    sel = C.select_matched(score, cand, torch.tensor([2, 0]))
    assert sel.tolist() == [[True, False, False, True], [False, False, False, False]]
    b, short = C.shared_budget(torch.tensor([3, 1]), torch.tensor([[True, True, False, False], [True, True, True, True]]),
                               torch.tensor([[True, True, True, False], [False, False, False, False]]))
    assert b.tolist() == [2, 0] and short.tolist() == [1, 1]
    rng = np.random.default_rng(0)
    s, l = rng.normal(size=200), rng.random(200) < 0.3
    s[:20] = 0.0
    brute = np.mean([(a > b) + 0.5 * (a == b) for a in s[l] for b in s[~l]])
    assert abs(C.auroc(s, l) - brute) < 1e-9
    RES["t7"] = "ok"


if __name__ == "__main__":
    t1_sim()
    tok = load_tok(TOK, DEV)
    g, _ = load_rev(A0P, tok, DEV, init_only=True)
    g.eval()
    with torch.no_grad():
        f, x = t2_draft(tok, g)
        eq = C.Equiv(tok)
        t3_equiv(tok, eq)
        t4_targets(tok, eq, x)
    t5_corrector(tok, f)
    t6_loss()
    t7_misc()
    print(RES)
    print("CPU unit tests passed")
