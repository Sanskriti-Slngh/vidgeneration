"""Overfitting sanity check: after training NCM on a fixed pool of N videos (train_gen.py --fixed N), can it
reproduce them? Teacher-forced loss on the pool, then generation from the pool's own context frames:
per-level exact code match with the true codes, and PSNR of the generated frames against the ground truth
and against the tokenizer's reconstruction (the best any generator over these codes can do).

usage: python src/overfit_check.py --run runs/overfit_ncm
"""
import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DEV, amp
from data import Stream
from train_gen import load_gen, encode_batch, val_loss
from evaluate import psnr_frames

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    dev = DEV
    g, tok, cfg = load_gen(a.run, dev)
    pool = torch.from_numpy(Stream(1, 15, fixed=cfg["fixed"], deterministic=cfg.get("det", False)).pool)
    res = dict(run=a.run, n_videos=len(pool), teacher_forced=val_loss(g, tok, pool, dev))
    g.eval()
    for name, sampler in [("greedy", dict(temperature=0)), ("T=1", dict(temperature=1.0))]:
        torch.manual_seed(0)
        match, p_gt, p_rec = np.zeros(g.K), [], []
        for i in range(0, len(pool), 32):
            x = pool[i:i + 32].to(dev)
            z_ctx, codes = encode_batch(tok, x)
            with amp():
                gen_codes, zhat = g.generate(tok, z_ctx, **sampler)
            match += np.array([(gc == c).float().mean().item() * len(x) for gc, c in zip(gen_codes, codes)])
            pred = tok.decode_latent(zhat.float())
            rec = tok.decode_codes(codes)
            gt = x[:, 5:]
            p_gt.append(psnr_frames(pred.reshape(-1, 64, 64), gt.reshape(-1, 64, 64)).cpu())
            p_rec.append(psnr_frames(pred.reshape(-1, 64, 64), rec.reshape(-1, 64, 64)).cpu())
            if i == 0:
                res.setdefault("recon_psnr_vs_gt", round(psnr_frames(rec.reshape(-1, 64, 64), gt.reshape(-1, 64, 64)).mean().item(), 2))
        res[name] = dict(code_match_per_level=[round(v, 3) for v in (match / len(pool)).tolist()],
                         psnr_vs_gt=round(torch.cat(p_gt).mean().item(), 2),
                         psnr_vs_recon=round(torch.cat(p_rec).mean().item(), 2))
    print(json.dumps(res, indent=1))
    with open(os.path.join(ROOT, "results", "overfit.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
