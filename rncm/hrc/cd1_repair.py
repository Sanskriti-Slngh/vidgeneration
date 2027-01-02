"""GD Experiment 3: repairing the CD1 learning mechanism (protocol §3.4). CPU only; CD1 toy, settings and rule unchanged.
  python cd1_repair.py --toy pos|null --seed 40|41 [--smoke]
A full run is REFUSED unless runs/hrc/GD_RUN_APPROVED exists.
-> runs/hrc/cd1_repair/<toy>_s<seed>/ and results/hrc/gd/cd1_repair_<toy>_s<seed>.json

  3a SUP-LCD / SUP-LCI         CD1's LCD / LCI + lambda * BCE(sigmoid(s), true graph of c's regime)   (positive control)
     SUP-SEP-LCD / SUP-SEP-LCI separate gate network (MLP on c / constant scores), BCE only; the predictor is trained
                               by RM-CE under the gate's top-k graph, with no gradient into the gate
  3b U-LCD / U-LCI             separate gate network regressing the measured edge-removal utility of a FROZEN
                               predictor F (trained under random graphs)
  3c ST-SEP-LCD / ST-SEP-LCI   the same separate gates and F, trained by CD1's straight-through top-k estimator"""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F_  # noqa: E402

import cd1_toy as T  # noqa: E402

S, K = T.S, T.K_TRUE
LAMBDA = 1.0
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(os.path.dirname(HERE), "runs", "hrc", "cd1_repair")
RES = os.path.join(os.path.dirname(HERE), "results", "hrc", "gd")
APPROVAL = os.path.join(os.path.dirname(HERE), "runs", "hrc", "GD_RUN_APPROVED")
OFFf = T.OFF.float()


class GateMLP(nn.Module):
    """separate context-only gate network: c (8) -> 64 -> 64 -> S*S scores [i source, j target]."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(T.CD, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, S * S))

    def forward(self, c):
        return self.net(c).view(-1, S, S)


class GateConst(nn.Module):
    """context-independent: learned constant scores (the LCI analogue for a separate gate)."""
    def __init__(self):
        super().__init__()
        self.s = nn.Parameter(torch.zeros(S, S))

    def forward(self, c):
        return self.s.expand(len(c), S, S)


TRACES = {}                     # training-loss traces (A6 / F5 qualification: optimisation failure vs representation)


def trace(name, **losses):
    t = TRACES.setdefault(name, {})
    for k, v in losses.items():
        t.setdefault(k, []).append(float(v))


def summarize_traces():
    out = {}
    for name, t in TRACES.items():
        out[name] = {k: dict(first50=float(np.mean(v[:50])), last100=float(np.mean(v[-100:])),
                             every250=[float(np.mean(v[i:i + 25])) for i in range(0, len(v), 250)]) for k, v in t.items()}
    return out


def sup_loss(s, true):
    return F_.binary_cross_entropy_with_logits(s[:, T.OFF], true[:, T.OFF])


def data(world, seed, toy, salt):
    return np.random.default_rng(1000 * seed + (0 if toy == "pos" else 1) + salt)


# ------------------------------------------------------------------------------------------------ 3a
def train_sup_shared(name, world, seed, toy, steps):
    """SUP-LCD / SUP-LCI: CD1's arm, same training, plus the supervision term on its scores."""
    arm = T.Arm(name.replace("SUP-", ""), K, world)
    torch.manual_seed(seed)
    m = T.Toy(arm.name)
    opt = torch.optim.AdamW(m.parameters(), lr=T.LR)
    rng = data(world, seed, toy, 0)                                           # CD1's data stream
    for _ in range(steps):
        c, r, z = world.sample(rng, T.BATCH)
        hid = T.rm_masks(rng, T.BATCH)[:, 0]
        g, extra, s = arm(m, c, r, hid)
        lr_ = T.rmce(m.plan(c, z, hid, g, extra=extra), z, hid).mean()
        ls = sup_loss(s, world.true[r])
        loss = lr_ + LAMBDA * ls
        opt.zero_grad(); loss.backward(); opt.step()
        trace(name, rmce=lr_.item(), bce=ls.item())
    m.eval()
    return m, arm


def train_sup_sep(kind, world, seed, toy, steps):
    """separate gate (BCE only) + predictor trained under the gate's (detached) top-k graph."""
    torch.manual_seed(seed)
    gate = GateMLP() if kind == "LCD" else GateConst()
    pred = T.Toy("SEP")
    og = torch.optim.AdamW(gate.parameters(), lr=T.LR)
    op = torch.optim.AdamW(pred.parameters(), lr=T.LR)
    rng = data(world, seed, toy, 0)
    for _ in range(steps):
        c, r, z = world.sample(rng, T.BATCH)
        hid = T.rm_masks(rng, T.BATCH)[:, 0]
        s = gate(c)
        lg = sup_loss(s, world.true[r])
        og.zero_grad(); lg.backward(); og.step()
        g = T.hard_topk(s.detach(), K)
        lp = T.rmce(pred.plan(c, z, hid, g), z, hid).mean()
        op.zero_grad(); lp.backward(); op.step()
        trace(f"SUP-SEP-{kind}", bce=lg.item(), rmce=lp.item())
    gate.eval(); pred.eval()
    return gate, pred


# ------------------------------------------------------------------------------------------------ frozen predictor
def train_frozen_predictor(world, seed, toy, steps):
    torch.manual_seed(seed)
    f = T.Toy("F")
    opt = torch.optim.AdamW(f.parameters(), lr=T.LR)
    rng = data(world, seed, toy, 7)
    for _ in range(steps):
        c, r, z = world.sample(rng, T.BATCH)
        hid = T.rm_masks(rng, T.BATCH)[:, 0]
        q = torch.from_numpy(rng.uniform(0.1, 1.0, (T.BATCH, 1, 1))).float()
        g = (torch.from_numpy(rng.random((T.BATCH, S, S))).float() < q).float() * OFFf
        loss = T.rmce(f.plan(c, z, hid, g), z, hid).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        trace("F", rmce=loss.item())
    f.eval()
    for p in f.parameters():
        p.grad = None                                                         # drop the last training step's grads
        p.requires_grad_(False)
    return f


@torch.no_grad()
def removal_utility(f, c, z, hid):
    """r[b, i, j] = CE_j(all open except source i) - CE_j(all open), for visible i, hidden j; nan elsewhere.
    One pass per source (exact: in the single-hop forward, target j's prediction depends only on edges into j)."""
    B = len(c)
    base = F_.cross_entropy(f.plan(c, z, hid, OFFf.expand(B, S, S)).flatten(0, 1), z.flatten(), reduction="none").view(B, S)
    r = torch.full((B, S, S), float("nan"))
    for i in range(S):
        g = OFFf.expand(B, S, S).clone(); g[:, i, :] = 0.0
        ce = F_.cross_entropy(f.plan(c, z, hid, g).flatten(0, 1), z.flatten(), reduction="none").view(B, S)
        r[:, i, :] = ce - base
    valid = (~hid)[:, :, None] & hid[:, None, :] & T.OFF
    return torch.where(valid, r, torch.full_like(r, float("nan"))), valid


def train_utility_gate(kind, f, world, seed, toy, steps):
    torch.manual_seed(seed)
    gate = GateMLP() if kind == "LCD" else GateConst()
    opt = torch.optim.AdamW(gate.parameters(), lr=T.LR)
    rng = data(world, seed, toy, 0)
    for _ in range(steps):
        c, r, z = world.sample(rng, T.BATCH)
        hid = T.rm_masks(rng, T.BATCH)[:, 0]
        u, valid = removal_utility(f, c, z, hid)
        s = gate(c)
        loss = ((s - torch.nan_to_num(u)) ** 2 * valid).sum() / valid.sum().clamp_min(1)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            uv, sv = u[valid], s.detach()[valid]
            trace(f"U-{kind}", mse=loss.item(), target_var=float(uv.var()),
                  corr=float(torch.corrcoef(torch.stack([uv, sv]))[0, 1]) if sv.std() > 0 else 0.0)
    gate.eval()
    return gate


def train_st_gate(kind, f, world, seed, toy, steps):
    torch.manual_seed(seed)
    gate = GateMLP() if kind == "LCD" else GateConst()
    opt = torch.optim.AdamW(gate.parameters(), lr=T.LR)
    rng = data(world, seed, toy, 0)
    for _ in range(steps):
        c, r, z = world.sample(rng, T.BATCH)
        hid = T.rm_masks(rng, T.BATCH)[:, 0]
        g = T.topk_st(gate(c), K)
        loss = T.rmce(f.plan(c, z, hid, g), z, hid).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        trace(f"ST-SEP-{kind}", rmce=loss.item())
    gate.eval()
    return gate


# ------------------------------------------------------------------------------------------------ evaluation
@torch.no_grad()
def eval_gate(pred, scorefn, ev, swap=None, fixed=None):
    """RM-CE of predictor `pred` under top-K of scorefn(c) (or of scorefn(c[swap])); fixed: a graph function of r."""
    c, r, z, masks = ev
    out, scores = torch.zeros(len(c)), []
    for a in range(0, len(c), 512):
        b = slice(a, a + 512)
        if fixed is not None:
            g = fixed(r[b]); s = None
        else:
            src = c[b] if swap is None else c[swap[b]]
            s = scorefn(src); g = T.hard_topk(s, K)
            scores.append(s)
        rows = [T.rmce(pred.plan(c[b], z[b], masks[b, t], g), z[b], masks[b, t]) for t in range(T.N_MASK)]
        out[b] = torch.stack(rows, 1).mean(1)
    return out, (torch.cat(scores) if scores else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--toy", choices=("pos", "null"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if not a.smoke and not os.path.exists(APPROVAL):
        raise SystemExit("refused: GD runs are not approved (runs/hrc/GD_RUN_APPROVED missing)")
    steps = 20 if a.smoke else T.STEPS
    n_eval = 256 if a.smoke else T.N_EVAL
    world = T.World(a.toy)
    erng = np.random.default_rng(86_900 + (0 if a.toy == "pos" else 1))              # CD1's evaluation contexts
    c, r, z = world.sample(erng, n_eval)
    ev = (c, r, z, T.rm_masks(erng, n_eval, T.N_MASK))
    swap = T.derange(n_eval, torch.Generator().manual_seed(86_600))
    tag = f"{a.toy}_s{a.seed}" + ("_smoke" if a.smoke else "")
    os.makedirs(os.path.join(RUNS, tag), exist_ok=True)
    res = dict(toy=a.toy, seed=a.seed, steps=steps, n_eval=n_eval, k=K, lam=LAMBDA, variants={})
    t0 = time.time()
    rm = {}

    def record(name, rmce, scores=None, swap_rm=None, extra=None):
        info = dict(rmce=T.boot(rmce.numpy()))
        if scores is not None:
            info["auroc_true"] = T.auroc(scores, world.true[r])
        if swap_rm is not None:
            info["swap"] = T.boot((swap_rm - rmce).numpy())
        info.update(extra or {})
        rm[name] = rmce
        res["variants"][name] = info
        print(name, {k: (v["est"] if isinstance(v, dict) else v) for k, v in info.items()}, round(time.time() - t0), flush=True)

    # 3a shared (CD1 arms + supervision)
    for name in ("SUP-LCD", "SUP-LCI"):
        m, arm = train_sup_shared(name, world, a.seed, a.toy, steps)
        out, sc = T.evaluate(m, arm, world, ev)
        sw, _ = T.evaluate(m, arm, world, ev, swap=swap)
        record(name, out, sc, sw)
        torch.save(m.state_dict(), os.path.join(RUNS, tag, f"{name}.pt"))
    # 3a separate
    for kind in ("LCD", "LCI"):
        gate, pred = train_sup_sep(kind, world, a.seed, a.toy, steps)
        out, sc = eval_gate(pred, gate, ev)
        sw, _ = eval_gate(pred, gate, ev, swap=swap)
        record(f"SUP-SEP-{kind}", out, sc, sw)
    # frozen predictor and its references
    f = train_frozen_predictor(world, a.seed, a.toy, steps)
    torch.save(f.state_dict(), os.path.join(RUNS, tag, "F.pt"))
    for ref, fn in (("F-DENSE", lambda rr: OFFf.expand(len(rr), S, S)), ("F-EMPTY", lambda rr: torch.zeros(len(rr), S, S)),
                    ("F-ORACLE", lambda rr: world.true[rr])):
        out, _ = eval_gate(f, None, ev, fixed=fn)
        record(ref, out)
    for fam, trainer in (("U", train_utility_gate), ("ST-SEP", train_st_gate)):
        for kind in ("LCD", "LCI"):
            gate = trainer(kind, f, world, a.seed, a.toy, steps)
            out, sc = eval_gate(f, gate, ev)
            sw, _ = eval_gate(f, gate, ev, swap=swap)
            record(f"{fam}-{kind}", out, sc, sw)
    d = lambda x, y: T.boot((rm[x] - rm[y]).numpy())
    res["delta"] = {f"{x}-{y}": d(x, y) for x, y in (
        ("SUP-LCI", "SUP-LCD"), ("SUP-SEP-LCI", "SUP-SEP-LCD"), ("U-LCI", "U-LCD"), ("ST-SEP-LCI", "ST-SEP-LCD"),
        ("U-LCD", "F-ORACLE"), ("F-EMPTY", "U-LCD"), ("ST-SEP-LCD", "U-LCD"))}
    res["train_trace"] = summarize_traces()
    res["train_s"] = round(time.time() - t0, 1)
    os.makedirs(RES, exist_ok=True)
    fn = os.path.join(RES if not a.smoke else os.path.join(RUNS, tag), f"cd1_repair_{tag}.json")
    json.dump(res, open(fn, "w", encoding="utf-8", newline="\n"), indent=1)
    print("written", fn)


if __name__ == "__main__":
    main()
