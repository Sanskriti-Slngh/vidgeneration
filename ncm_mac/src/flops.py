"""Compute per video, counted operation by operation (torch's FlopCounterMode, attention as plain matrix products) on CPU.
Training = forward + backward of the generator on one video; the frozen tokenizer is left out (same for every run of a family).
Inference = the generator's passes for one video at a given decoding setting. 1 multiply-add = 2 FLOPs.

usage: python src/flops.py --tok runs/tok_joint --model ncm --D 256 --layers 6 --heads 4
"""
import argparse, json, os, sys
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_gen import build, load_tok


def count(fn):
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops()


def measure(args, samplers=()):
    tok = load_tok(args["tok"], torch.device("cpu"))
    g = build(dict(args, alpha=args.get("alpha", 0.5)), tok)
    x = torch.rand(1, 15, 64, 64)
    z, codes = tok.encode_latent(x[:, :5]), tok.encode_codes(x[:, 5:])
    out = dict(params_M=round(sum(p.numel() for p in g.parameters()) / 1e6, 2), train=count(lambda: g.loss(tok, z, codes)[0].backward()))
    g.eval()
    for s in samplers:
        out[json.dumps(s, sort_keys=True)] = count(lambda: g.generate(tok, z, **s))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True)
    ap.add_argument("--model", required=True)
    for k, d in (("D", 256), ("layers", 6), ("heads", 4)):
        ap.add_argument("--" + k, type=int, default=d)
    a = vars(ap.parse_args())
    s = [dict(steps=n) for n in (1, 8, 32)] if a["model"] == "maskgit" else [dict(soft=True, soft_from=3)]
    print(json.dumps(measure(a, s)))
