"""Qualitative figures.

samples   : for a few test videos, rows = ground truth, tokenizer reconstruction, then samples per method.
coarse2fine: NCM's partial reconstructions zhat^(k) decoded after each level k (one test video).

usage: python src/viz.py samples --runs '{"NCM":"runs/gen_ncm","MaskGIT":"runs/gen_maskgit"}' --ids 0 1 2
       python src/viz.py coarse2fine --run runs/gen_ncm --id 0
"""
import argparse, json, os, sys
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DEV, amp
from data import eval_set
from train_gen import load_gen, encode_batch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAD, LABEL_W = 2, 120


def strip(frames, n_ctx=0):
    """frames (T, 64, 64) in [0,1] -> uint8 image row; context frames tinted."""
    T = frames.shape[0]
    row = np.full((64, T * (64 + PAD), 3), 255, np.uint8)
    for t in range(T):
        f = (frames[t].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        rgb = np.stack([f, f, f], -1)
        if t < n_ctx:
            rgb = (rgb * np.array([0.75, 0.85, 1.0])).astype(np.uint8)
        row[:, t * (64 + PAD):t * (64 + PAD) + 64] = rgb
    return row


def labeled(rows, labels):
    W = LABEL_W + max(r.shape[1] for r in rows)
    H = sum(r.shape[0] + PAD for r in rows)
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    y = 0
    for r, lab in zip(rows, labels):
        img.paste(Image.fromarray(r), (LABEL_W, y))
        d.text((4, y + 26), lab, fill=(0, 0, 0))
        y += r.shape[0] + PAD
    return img


@torch.no_grad()
def samples(runs, ids, n_samples, out, sampler):
    test = eval_set("test", max(ids) + 1, 15)[ids]
    x = test.to(DEV)
    rows, labels = [], []
    gens = {name: load_gen(path, DEV) for name, path in runs.items()}
    first_tok = next(iter(gens.values()))[1]
    recon = first_tok.decode_codes(first_tok.encode_codes(x[:, 5:]))
    for i in range(len(ids)):
        rows.append(strip(test[i], n_ctx=5)); labels.append(f"#{ids[i]} ground truth")
        rows.append(strip(torch.cat([test[i, :5], recon[i].cpu()]), n_ctx=5)); labels.append("  tokenizer recon")
        for name, (g, tok, cfg) in gens.items():
            z_ctx, _ = encode_batch(tok, x[i:i + 1].expand(n_samples, -1, -1, -1))
            torch.manual_seed(i)
            with amp():
                _, zhat = g.generate(tok, z_ctx, **sampler.get(name, {}))
            pred = tok.decode_latent(zhat.float()).cpu()
            for s in range(n_samples):
                rows.append(strip(torch.cat([test[i, :5], pred[s]]), n_ctx=5)); labels.append(f"  {name} s{s + 1}")
    labeled(rows, labels).save(out)
    print("wrote", out)


@torch.no_grad()
def coarse2fine(run, vid, out, sampler):
    g, tok, cfg = load_gen(run, DEV)
    x = eval_set("test", vid + 1, 15)[vid:vid + 1].to(DEV)
    z_ctx, codes = encode_batch(tok, x)
    torch.manual_seed(0)
    with amp():
        gen_codes, _ = g.generate(tok, z_ctx, **sampler)
    rows, labels = [strip(x[0].cpu(), n_ctx=5)], ["ground truth"]
    for name, cs in [("tokenizer", codes), ("NCM sample", gen_codes)]:
        zh = tok.vq.cumulative(cs)
        for k, z in enumerate(zh):
            rows.append(strip(tok.decode_latent(z)[0].cpu()))
            labels.append(f"{name} L{k} {tuple(tok.vq.levels[k])}")
    labeled(rows, labels).save(out)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["samples", "coarse2fine"])
    ap.add_argument("--runs", default="{}")
    ap.add_argument("--run")
    ap.add_argument("--ids", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--id", type=int, default=0)
    ap.add_argument("--n_samples", type=int, default=2)
    ap.add_argument("--sampler", default="{}")
    ap.add_argument("--out")
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    if a.what == "samples":
        samples(json.loads(a.runs), a.ids, a.n_samples, a.out or os.path.join(ROOT, "results", "samples.png"), json.loads(a.sampler))
    else:
        coarse2fine(a.run, a.id, a.out or os.path.join(ROOT, "results", "coarse2fine.png"), json.loads(a.sampler))
