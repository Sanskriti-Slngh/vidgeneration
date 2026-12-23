"""Main experiment: does paying for a concept first make the continuous latent cheaper to generate? See PREREGISTRATION.md. -> results/main_*.npz

usage: python codelength.py --time            (speed only, random inputs)
       python codelength.py --seeds 0 1 2     (the registered arms; finished arms are skipped)
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import CTX, HERE, ROOT, blobs
from cache import CTRL
from common import DEV
from flow import time_features
from share_gpu import should_yield
from train_gen import load_tok

R, WID, LAYERS, HEADS, CD = 24, 128, 3, 4, 260  # latent directions, network width, depth, heads, conditioning size per token
B, STEPS, LR = 64, 1500, 1e-3
ST = np.load(os.path.join(HERE, "cache", "basis.npz"))
FLOOR = 0.3467                      # noise floor = quantization error per channel (cache.py)
LMIN, LMAX = -9.0, -math.log(FLOOR)
VAR = torch.from_numpy(ST["var"][:R]).float()


def patch(a, s=2):
    """(n, T, H, W, c) -> (n, T * H/s * W/s, s*s*c)"""
    n, T, H, W, c = a.shape
    return a.reshape(n, T, H // s, s, W // s, s, c).transpose(0, 1, 2, 4, 3, 5, 6).reshape(n, T * (H // s) * (W // s), s * s * c)


def pad(a):
    return a.astype(np.float16)  # widened with zeros to CD numbers on the GPU, in cond_of (memory)


@torch.no_grad()
def load():
    """Everything the arms need, as float16 arrays: context, latent, conditioning per arm, codes and the predictor's coarse inputs."""
    joint, single = (load_tok(os.path.join(ROOT, "runs", t), DEV) for t in ("tok_joint", "tok_single"))
    mu, U, scale = (torch.from_numpy(np.asarray(ST[k])).float().to(DEV) for k in ("mu", "U", "scale"))
    cbs = [joint.vq.cb(k).cpu() for k in range(3)] + [single.vq.cb(0).cpu()]
    out = {}
    for s in ("fit", "test"):
        d = np.load(os.path.join(HERE, "cache", s + ".npz")); n = len(d["z"])
        o = dict(x=patch(d["ctx"][..., :R]), z=patch(d["z"][..., :R]), codes=d["codes"][:, :36].astype(np.int64), ctrl=d["ctrl"].astype(np.int64), entropy=d["entropy"])
        up, coarse = {1: [], 2: [], 3: []}, []
        for i in range(0, n, 250):
            zh = joint.vq.cumulative(list(torch.from_numpy(o["codes"][i:i + 250]).to(DEV).split([1, 8, 27], 1)))
            for k in (1, 2, 3):
                up[k].append((torch.einsum("ncthw,ck->nthwk", zh[k - 1] - mu.view(1, -1, 1, 1, 1), U[:, :R]) / scale).cpu().numpy().astype(np.float32))
            coarse.append(torch.cat([torch.zeros(len(zh[0]), 1, 64, device=DEV), joint.vq.to_level_grid(zh[0], 1), joint.vq.to_level_grid(zh[1], 2)], 1).cpu().numpy())
        o["coarse"] = np.concatenate(coarse).astype(np.float16)
        for k in (1, 2, 3):
            o[f"C{k}"] = pad(patch(np.concatenate(up[k])))
        c = np.zeros((n, 640, 65), np.float32); c[:, CTRL, :64] = cbs[3].numpy()[o["ctrl"]]; c[:, CTRL, 64] = 1
        o["control"] = pad(patch(c.reshape(n, 10, 8, 8, 65)))
        for name, keep in (("oracle", None), ("free", d["det"])):
            o[name] = pad(np.concatenate([patch(blobs(d["pos"][i:i + 250, CTX:].astype(np.float32), None if keep is None else keep[i:i + 250])[..., None], 16) for i in range(0, n, 250)]))
        o["shuffled"] = o["C3"][np.random.default_rng(3).permutation(n)]
        out[s] = o
    return out, cbs


class Net(nn.Module):
    """Small joint transformer over the 80 context tokens and the query tokens; noise level (if any) by adaptive layer norm."""

    def __init__(self, n_q, d_in, d_cond, d_out, timed):
        super().__init__()
        D = WID
        self.cx, self.qi = nn.Linear(4 * R, D), nn.Linear(d_in, D)
        self.co = nn.Linear(d_cond, D) if d_cond else None
        self.pos = nn.Parameter(torch.randn(80 + n_q, D) * 0.02)
        self.ln = nn.ModuleList([nn.LayerNorm(D) for _ in range(2 * LAYERS + 1)])
        self.qkv, self.ao = nn.ModuleList([nn.Linear(D, 3 * D) for _ in range(LAYERS)]), nn.ModuleList([nn.Linear(D, D) for _ in range(LAYERS)])
        self.mlp = nn.ModuleList([nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D)) for _ in range(LAYERS)])
        self.t = nn.Sequential(nn.Linear(256, D), nn.SiLU(), nn.Linear(D, 4 * LAYERS * D)) if timed else None
        self.out = nn.Linear(D, d_out)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x, q, cond=None, lam=None, mask=None):
        h = self.qi(q)
        if cond is not None:
            h = h + self.co(cond)
        h = torch.cat([self.cx(x), h], 1) + self.pos
        n, N, D = h.shape
        m = self.t(time_features((lam - LMIN) / (LMAX - LMIN))).view(n, LAYERS, 4, 1, D) if self.t is not None else None
        for i in range(LAYERS):
            a = self.ln[2 * i](h)
            if m is not None:
                a = a * (1 + m[:, i, 0]) + m[:, i, 1]
            qq, k, v = self.qkv[i](a).view(n, N, 3, HEADS, D // HEADS).permute(2, 0, 3, 1, 4)
            h = h + self.ao[i](F.scaled_dot_product_attention(qq, k, v, attn_mask=mask).transpose(1, 2).reshape(n, N, D))
            a = self.ln[2 * i + 1](h)
            if m is not None:
                a = a * (1 + m[:, i, 2]) + m[:, i, 3]
            h = h + self.mlp[i](a)
        return self.out(self.ln[-1](h[:, 80:]))


def denoise(net, x, z, cond, lam, noise):
    """Squared error of the predicted clean latent, per video, at signal-to-noise exp(lam); and the preconditioned training loss."""
    s2 = VAR.to(z.device).repeat(4)          # known variance of every input number: the network only learns what is beyond a linear shrink
    sig2 = torch.exp(-lam)[:, None, None]
    y = z + sig2.sqrt() * noise
    tot = s2 + sig2
    f = net(x, y / tot.sqrt(), cond, lam)
    target = (z - y * s2 / tot) / (sig2 * s2 / tot).sqrt()
    e = (f - target).pow(2)
    return (e * (sig2 * s2 / tot)).sum((1, 2)), e.mean()


class Batches:
    def __init__(self, d, keys, idx):
        self.t, self.idx = {k: torch.from_numpy(d[k]) for k in keys}, idx

    def get(self, i):
        return {k: (v[i].to(DEV).float() if v.is_floating_point() else v[i].to(DEV)) for k, v in self.t.items()}


def optimise(net, loss_fn, val_fn, data, steps, seed):
    """Same recipe for every network: AdamW, warm-up, cosine decay; the best of the checks on 500 held-back videos is kept."""
    opt = torch.optim.AdamW(net.parameters(), LR, betas=(0.9, 0.95), weight_decay=0.05)
    gen, best = torch.Generator().manual_seed(seed), (float("inf"), None, 0)
    for s in range(1, steps + 1):
        for g in opt.param_groups:
            g["lr"] = LR * min(1, s / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * s / steps)))
        loss = loss_fn(data.get(torch.randint(0, 5500, (B,), generator=gen)))
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if s % 250 == 0 or s == steps:
            net.eval()
            with torch.no_grad():
                v = val_fn()
            net.train()
            if v < best[0]:
                best = (v, {k: p.detach().clone() for k, p in net.state_dict().items()}, s)
    net.load_state_dict(best[1]); net.eval()
    return best[2]


GRID = torch.linspace(LMIN, LMAX, 25); GRID = (GRID[1:] + GRID[:-1]) / 2; DL = (LMAX - LMIN) / 24


@torch.no_grad()
def codelength(net, d, key, idx, draws=2):
    """1/2 * integral of exp(lam) * error: nats per video, and its density over the noise levels. Same noise for every arm."""
    data, out = Batches(d, ["x", "z"] + ([key] if key else []), idx), []
    for i in range(0, len(idx), 64):
        b = data.get(idx[i:i + 64]); rows = torch.zeros(len(b["x"]), len(GRID))
        for r in range(draws):
            g = torch.Generator().manual_seed(10_000 * r + i)
            for j, lam in enumerate(GRID):
                noise = torch.randn(b["z"].shape, generator=g).to(DEV)
                rows[:, j] += (0.5 * math.exp(lam) * DL * denoise(net, b["x"], b["z"], cond_of(b, key), torch.full((len(b["x"]),), lam.item(), device=DEV), noise)[0]).cpu() / draws
        out.append(rows)
    return torch.cat(out).numpy()


def cond_of(b, key):
    return F.pad(b[key], (0, CD - b[key].shape[2])) if key else torch.zeros(len(b["x"]), 160, CD, device=DEV)  # the direct arm has the same network, fed zeros


def run_denoiser(D, key, seed, steps):
    torch.manual_seed(seed)
    net = Net(160, 4 * R, CD, 4 * R, True).to(DEV)
    data = Batches(D["fit"], ["x", "z"] + ([key] if key else []), None)

    def loss_fn(b):
        lam = LMIN + 2 + (LMAX - LMIN - 2) * torch.rand(B, device=DEV)  # below exp(-7) nothing is visible and nothing is learned
        return denoise(net, b["x"], b["z"], cond_of(b, key), lam, torch.randn_like(b["z"]))[1]

    best = optimise(net, loss_fn, lambda: codelength(net, D["fit"], key, torch.arange(5500, 6000), 1).sum(1).mean(), data, steps, seed)
    return codelength(net, D["test"], key, torch.arange(512)), best, sum(p.numel() for p in net.parameters())


def run_predictor(D, cbs, which, seed, steps):
    """Price of a concept: cross-entropy of its 36 codes. C3 level by level (each level sees the true coarser reconstruction, as in NCM); the control's
    codes in one pass. Output scores = match with the codebook vectors."""
    torch.manual_seed(seed)
    net = Net(36, 64, 0, 64, False).to(DEV)
    lens = [1, 8, 27] if which == "codes" else [36]
    books = [(c / c.std()).to(DEV) for c in (cbs[:3] if which == "codes" else cbs[3:])]
    bias = nn.ParameterList([nn.Parameter(torch.zeros(1024)) for _ in books]).to(DEV); net.bias = bias
    mask = torch.ones(116, 116, dtype=torch.bool)
    mask[:80, 80:] = False
    o = 80
    for l in lens:
        mask[o:o + l, 80:] = False; mask[o:o + l, o:o + l] = True; o += l
    mask = mask.to(DEV)

    def nll(b):
        h = net(b["x"], b["coarse"] if which == "codes" else torch.zeros(len(b["x"]), 36, 64, device=DEV), mask=mask)
        return torch.cat([F.cross_entropy((a @ bk.T + bi).transpose(1, 2), y, reduction="none") for a, bk, bi, y in zip(h.split(lens, 1), books, bias, b[which].split(lens, 1))], 1)

    keys = ["x", "coarse", which]
    data = Batches(D["fit"], keys, None)
    ev = lambda d, idx: torch.cat([nll(Batches(d, keys, None).get(idx[i:i + 128])).cpu() for i in range(0, len(idx), 128)])
    best = optimise(net, lambda b: nll(b).mean(), lambda: ev(D["fit"], torch.arange(5500, 6000)).sum(1).mean().item(), data, steps, seed)
    with torch.no_grad():
        return ev(D["test"], torch.arange(512)).numpy(), best, sum(p.numel() for p in net.parameters())


def flops():
    """Training cost of one predictor step relative to one denoiser step (for the direct arm's extra steps)."""
    from flops import count
    a, p = Net(160, 4 * R, CD, 4 * R, True), Net(36, 64, 0, 64, False)
    fa = count(lambda: a(torch.zeros(1, 80, 4 * R), torch.zeros(1, 160, 4 * R), torch.zeros(1, 160, CD), torch.zeros(1)).sum().backward())
    fp = count(lambda: p(torch.zeros(1, 80, 4 * R), torch.zeros(1, 36, 64)).sum().backward())
    return fp / fa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    extra = flops()
    if a.time:
        net = Net(160, 4 * R, CD, 4 * R, True).to(DEV); opt = torch.optim.AdamW(net.parameters()); rnd = lambda *s: torch.randn(*s, device=DEV)
        for i in range(60):
            if i == 10:
                torch.mps.synchronize(); t = time.time()
            denoise(net, rnd(B, 80, 4 * R), rnd(B, 160, 4 * R), rnd(B, 160, CD), rnd(B).clamp(-2, 1), rnd(B, 160, 4 * R))[1].backward(); opt.step(); opt.zero_grad()
        torch.mps.synchronize(); s = (time.time() - t) / 50
        return print(f"{s * 1000:.0f} ms per step, {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M parameters, one run {s * STEPS / 60:.1f} min plus checks; predictor step = {extra:.2f} denoiser steps", flush=True)
    D, cbs = load(); t0 = time.time(); print("data ready", flush=True)
    arms = [("direct", None), ("C3", "C3"), ("control", "control"), ("oracle", "oracle"), ("free", "free")]
    jobs = [(n, k, s) for s in a.seeds for n, k in arms] + [("price_codes", "codes", s) for s in a.seeds] + [("price_ctrl", "ctrl", s) for s in a.seeds]
    jobs += [(n, n, 0) for n in ("shuffled", "C1", "C2")]
    for name, key, seed in jobs:
        path = os.path.join(HERE, "results", f"main_{name}_s{seed}.npz")
        if os.path.exists(path):
            continue
        while should_yield():
            time.sleep(20)
        t = time.time()
        if name.startswith("price"):
            v, best, np_ = run_predictor(D, cbs, key, seed, STEPS)
        else:
            v, best, np_ = run_denoiser(D, key, seed, round(STEPS * (1 + extra)) if name == "direct" else STEPS)
        np.savez(path, nats=v, best_step=best, params=np_, sec=time.time() - t)
        print(f"{name} seed {seed}: done in {time.time() - t:.0f} s (best step {best}, {np_ / 1e6:.2f}M parameters); total {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
