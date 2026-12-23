"""Positive control for reveal_curve.py: can the masked NCM use revealed same-level codes at all?

Train a small ncm_mask on synthetic codes whose within-level dependence is known, through the same loss code:
  shared : all codes of a level equal one random value -> any revealed code gives away the rest (loss -> 0)
  indep  : every code is an independent uniform draw   -> revealing codes cannot help (loss stays at ln V)
A flat curve on real codes means "nearly independent given the coarser levels" only if 'shared' falls.

Runs on the CPU in a few minutes. usage: python src/reveal_control.py
"""
import json, math, os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generators import NCMGenerator
from tokenizer import SCHEDULES, VideoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V, B = 16, 16


def make(kind, lens):
    if kind == "shared":
        return [torch.randint(0, V, (B, 1)).expand(B, n).clone() for n in lens]
    return [torch.randint(0, V, (B, n)) for n in lens]


def main():
    torch.set_num_threads(4)
    levels = SCHEDULES["joint"][:5]  # up to 5x5x5: enough to show the mechanism
    for kind in ("shared", "indep"):
        torch.manual_seed(0)
        tok = VideoTokenizer(levels, vocab=V).eval()
        g = NCMGenerator(levels, [V] * len(levels), D=96, n_layer=2, n_head=4, masked=True)
        opt = torch.optim.AdamW(g.parameters(), lr=1e-3)
        z = torch.zeros(B, 64, 5, 8, 8)  # uninformative context
        for step in range(400):
            loss, _, _ = g.loss(tok, z, make(kind, g.lens))
            opt.zero_grad(); loss.backward(); opt.step()
        g.eval(); g.corrupt = False
        with torch.no_grad():
            for reveal in (0.0, 0.25, 0.5, 0.9):
                ce = torch.stack([g.loss(tok, z, make(kind, g.lens), mask_ratio=1 - reveal)[1] for _ in range(10)]).mean(0)
                row = dict(control=kind, reveal=reveal, ln_V=round(math.log(V), 3), ce_hidden=[round(v, 3) for v in ce.tolist()])
                print(json.dumps(row), flush=True)
                with open(os.path.join(ROOT, "results", "reveal_control.jsonl"), "a") as f:
                    f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
