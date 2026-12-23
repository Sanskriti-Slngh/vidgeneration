"""How much do the other codes of the same level tell you? Teacher-forced loss on hidden codes when a
fixed fraction of the level's true codes is revealed (true coarser levels always given, clean inputs).
Run on models trained with random masking: ncm_mask (per level, multiscale) and maskgit (single-scale).
If revealing same-level codes barely lowers the loss, sampling them independently (NCM) loses little.

usage: python src/reveal_curve.py --runs runs/gen_ncm_mask runs/gen_maskgit
"""
import argparse, json, os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DEV, amp
from data import eval_set
from train_gen import load_gen, encode_batch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    dev = DEV
    val = eval_set(a.split, a.n, 15)
    for run in a.runs:
        g, tok, cfg = load_gen(run, dev)
        if hasattr(g, "corrupt"):
            g.corrupt = False
        for reveal in [0.0, 0.25, 0.5, 0.75, 0.9]:
            ces, n = 0.0, 0
            for i in range(0, len(val), 64):
                x = val[i:i + 64].to(dev)
                z_ctx, codes = encode_batch(tok, x)
                torch.manual_seed(i)
                with amp():
                    _, c, _ = g.loss(tok, z_ctx, codes, mask_ratio=1.0 - reveal)
                ces, n = ces + c.float().cpu() * len(x), n + len(x)
            row = dict(run=run, split=a.split, reveal=reveal, ce_hidden=[round(v, 3) for v in (ces / n).tolist()])
            print(json.dumps(row), flush=True)
            with open(os.path.join(ROOT, "results", "reveal_curve.jsonl"), "a") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
