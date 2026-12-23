"""Exploratory (not pre-registered): is the decoder fragile, or are NCM's latent errors simply meaningful? Reference: the latent change caused by
really moving both digits, rescaled to the same size as NCM's error. -> results/q4_decoder_control.json"""
import json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import CTX, HERE, ROOT
from common import DEV, amp
from probe import render
from train_gen import load_gen
g, tok, _ = load_gen(os.path.join(ROOT, "runs", "gen_ncm_10k"), DEV)
te = np.load(os.path.join(HERE, "cache", "test.npz")); n = 128; torch.manual_seed(0); rng = np.random.default_rng(0)
v, pos, gl = torch.from_numpy(te["video"][:n].astype(np.float32) / 255), torch.from_numpy(te["pos"][:n, CTX:].astype(np.int64)), torch.from_numpy(te["glyphs"][:n])
out = {}
with torch.no_grad():
    enc = lambda a: torch.cat([tok.encode_latent(b.to(DEV)) for b in a.split(32)]); dec = lambda a: torch.cat([tok.decode_latent(b) for b in a.split(32)])
    z, zc = enc(v[:, CTX:]), enc(v[:, :CTX]); base = dec(z)
    codes = [torch.cat(c) for c in zip(*[tok.vq.encode(a) for a in z.split(32)])]
    with amp():
        own = torch.cat([g.generate(tok, zc[i:i + 32], random_levels=list(range(8)), oracle=[c[i:i + 32] for c in codes], oracle_levels=3)[1] for i in range(0, n, 32)]).float()
    e = own - z; size = e.flatten(1).norm(dim=1).view(-1, 1, 1, 1, 1)
    damage = lambda d: (dec(z + d * size / d.flatten(1).norm(dim=1).view(-1, 1, 1, 1, 1)) - base).pow(2).mean((1, 2, 3)).cpu().numpy()
    D = {"NCM fine levels": damage(e), "random": damage(torch.randn_like(e))}
    for px in (2, 4, 8):  # every digit moved by px pixels in a random direction, the same in all frames
        a = torch.rand(n, 1, 2, 1) * 2 * np.pi; sh = (torch.cat([a.cos(), a.sin()], -1) * px).round().long()
        p = (pos + sh).clamp(0, 31); f = render(gl[:, None].expand(-1, 10, -1, -1, -1).reshape(-1, 2, 32, 32), p.reshape(-1, 1, 2, 2)).view(n, 10, 64, 64)
        dz = enc(f) - z; D[f"digits moved {px} px"] = damage(dz); out[f"own size of a {px} px move, relative to NCM's error"] = round((dz.flatten(1).norm(dim=1) / size.flatten()).mean().item(), 3)
idx = [rng.integers(0, n, n) for _ in range(2000)]
for k, a in D.items():
    r = [D["NCM fine levels"][i].mean() / a[i].mean() for i in idx]; out["damage of NCM's error relative to: " + k] = [round(float(x), 3) for x in (D["NCM fine levels"].mean() / a.mean(), *np.percentile(r, [2.5, 97.5]))]
print(json.dumps(out, indent=1)); json.dump(out, open(os.path.join(HERE, "results", "q4_decoder_control.json"), "w"), indent=1)
