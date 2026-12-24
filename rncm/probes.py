"""Information diagnostics per tokenizer (ARCHITECTURE.md B4; M1, M2): one small AO probe (2 layers, width 192) trained
on real codes with random masks, so every conditional below is a masking pattern of the same network.
For token i in group g (context always visible), in nats per token, estimated as held-out cross-entropies:
  H_a(i) = CE(c_i | c_<g)               group g and finer masked
  H_b(i) = CE(c_i | c_<g, c_g,-i)       finer masked, only i masked inside its group
  H_c(i) = CE(c_i | c_-i)               only i masked
  I_within = H_a - H_b,  I_up = H_b - H_c
  TC_g = sum_i H_a(i) - H(c_g | c_<g), the joint by the chain rule over a random order inside g (ORDERS orders)
  R_g  = H(c_>g | c_<=g), chain rule over one random order of all finer tokens (nats per video)
Null calibration: the same probe recipe trained and evaluated on codes whose positions are permuted across videos
(each position's code taken from an independent random video, so every true MI is 0); the arm's estimates are
reported raw and minus the null. Only between-arm differences are interpreted.

Training data: single videos from the training stream (MNIST train digits); evaluation: dev contexts 0..N_EVAL-1.
usage: venv python rncm/probes.py --arm C
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import models as Mo  # noqa: E402
import simcoupled as S  # noqa: E402
import splits, ledger  # noqa: E402
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location("rncm_train_gen", os.path.join(HERE, "train_gen.py"))  # rncm's, not ncm_mac/src's
_tg = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_tg)
load_tok = _tg.load_tok; encode_batch = _tg.encode_batch

dev = torch.device("cuda")
N_EVAL, ORDERS = 256, 8


def make_probe():
    return Mo.AOGen(D=192, layers=2, heads=4).to(dev)


def permute(codes, rng):
    """null: every position's code from an independent random video of the batch."""
    B = codes.shape[0]
    src = torch.randint(0, B, codes.shape, device=codes.device, generator=rng)
    return codes.gather(0, src)


def train_probe(tok, videos, null, seed):
    torch.manual_seed(seed)
    probe = make_probe().train()
    B = 64
    total = math.ceil(videos / B)
    opt = torch.optim.AdamW(probe.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.01)
    warm = max(1, int(0.02 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler()
    src = S.Source(30_000 + seed + 100 * null)
    g = torch.Generator(device=dev).manual_seed(seed)
    for step in range(total):
        codes, ctx = encode_batch(tok, src.single(B).to(dev))
        if null:
            codes = permute(codes, g)
        mask, _ = Mo.train_masks(B, dev)
        with torch.autocast("cuda", dtype=torch.float16):
            lg = probe(ctx, codes, mask)
        loss = F.cross_entropy(lg[mask].float(), codes[mask])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        JOB.tick()
    return probe.eval()


@torch.no_grad()
def ce_at(probe, ctx, codes, mask, pos):
    """CE (B,) of the true code at position pos (B,) under mask (B, 340)."""
    with torch.autocast("cuda", dtype=torch.float16):
        lg = probe(ctx, codes, mask).float()
    lp = lg.log_softmax(-1)
    ar = torch.arange(len(codes), device=dev)
    return -lp[ar, pos, codes[ar, pos]]


@torch.no_grad()
def estimate(probe, codes, ctx, seed=0):
    B = codes.shape[0]
    gid = Mo.GROUP_OF.to(dev)
    rng = torch.Generator(device=dev).manual_seed(seed)
    Ha, Hb, Hc = torch.zeros(B, Mo.N_TOK, device=dev), torch.zeros(B, Mo.N_TOK, device=dev), torch.zeros(B, Mo.N_TOK, device=dev)
    for g in range(4):
        m = (gid >= g)[None].expand(B, -1)
        with torch.autocast("cuda", dtype=torch.float16):
            lp = probe(ctx, codes, m).float().log_softmax(-1)
        sl = slice(Mo.OFFS[g], Mo.OFFS[g + 1])
        Ha[:, sl] = -lp[:, sl].gather(-1, codes[:, sl, None])[..., 0]
    for i in range(Mo.N_TOK):
        g = int(gid[i])
        pos = torch.full((B,), i, device=dev)
        mb = (gid > g)[None].expand(B, -1).clone(); mb[:, i] = True
        Hb[:, i] = ce_at(probe, ctx, codes, mb, pos)
        mc = torch.zeros(B, Mo.N_TOK, dtype=torch.bool, device=dev); mc[:, i] = True
        Hc[:, i] = ce_at(probe, ctx, codes, mc, pos)
    joint = torch.zeros(B, 4, device=dev)
    for o in range(ORDERS):
        for g in range(4):
            n, off = Mo.GROUPS[g], Mo.OFFS[g]
            order = torch.rand(B, n, device=dev, generator=rng).argsort(1) + off
            mask = (gid >= g)[None].expand(B, -1).clone()
            for j in range(n):
                p = order[:, j]
                joint[:, g] += ce_at(probe, ctx, codes, mask, p) / ORDERS
                mask[torch.arange(B, device=dev), p] = False
    R = torch.zeros(B, 3, device=dev)
    for g in range(3):
        fine = torch.nonzero(gid > g)[:, 0]
        order = fine[torch.rand(B, len(fine), device=dev, generator=rng).argsort(1)]
        mask = (gid > g)[None].expand(B, -1).clone()
        for j in range(len(fine)):
            p = order[:, j]
            R[:, g] += ce_at(probe, ctx, codes, mask, p)
            mask[torch.arange(B, device=dev), p] = False
    per_group = lambda X: [X[:, Mo.OFFS[g]:Mo.OFFS[g + 1]].mean().item() for g in range(4)]
    TC = torch.stack([Ha[:, Mo.OFFS[g]:Mo.OFFS[g + 1]].sum(1) - joint[:, g] for g in range(4)], 1)
    return dict(H_a=per_group(Ha), H_b=per_group(Hb), H_c=per_group(Hc),
                I_within=per_group(Ha - Hb), I_up=per_group(Hb - Hc),
                TC=TC.mean(0).tolist(), joint=joint.mean(0).tolist(), R=R.mean(0).tolist(),
                per_video=dict(TC=TC.cpu().numpy().tolist(), R=R.cpu().numpy().tolist(),
                               I_within=torch.stack([(Ha - Hb)[:, Mo.OFFS[g]:Mo.OFFS[g + 1]].mean(1) for g in range(4)], 1).cpu().numpy().tolist(),
                               I_up=torch.stack([(Hb - Hc)[:, Mo.OFFS[g]:Mo.OFFS[g + 1]].mean(1) for g in range(4)], 1).cpu().numpy().tolist()))


JOB = None


def main():
    global JOB
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices="ABCD")
    ap.add_argument("--videos", type=int, default=200_000)
    a = ap.parse_args()
    JOB = ledger.Job(f"S1a probes {a.arm}")
    t0 = time.time()
    tok = load_tok(a.arm)
    ev = S.EvalSet.cached("dev", splits.seed("dev"), 2048, 64, "train", 16)
    codes, ctx = encode_batch(tok, ev.frames[:N_EVAL].to(dev))
    out = dict(arm=a.arm, train_videos=a.videos, n_eval=N_EVAL, orders=ORDERS)
    for null in (False, True):
        probe = train_probe(tok, a.videos, null, seed=1)
        c = permute(codes, torch.Generator(device=dev).manual_seed(5)) if null else codes
        out["null" if null else "real"] = estimate(probe, c, ctx)
        JOB.tick(force=True)
    r, n = out["real"], out["null"]
    out["minus_null"] = {k: [x - y for x, y in zip(r[k], n[k])] for k in ("I_within", "I_up", "TC")}
    out["sec"] = round(time.time() - t0, 1)
    os.makedirs(os.path.join(HERE, "results", "s1"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", "s1", f"probes_{a.arm}.json"), "w"))
    print(json.dumps({k: v for k, v in out.items() if k not in ("real", "null")}, indent=1))
    print("real", json.dumps({k: v for k, v in r.items() if k != "per_video"}))
    JOB.close()


if __name__ == "__main__":
    main()
