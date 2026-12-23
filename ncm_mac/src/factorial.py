"""Experiment: which of NCM's 8 levels should be random? Every one of the 2^8 choices, the other levels using soft decisions.
For each: FVD (1,024 videos) and the trajectory / identity scores of probe.py (256 contexts x 8 samples) -> results/factorial_*.jsonl.

usage: python src/factorial.py --run runs/gen_ncm_10k --shard 0/2
"""
import argparse, json, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DEV
from data import eval_set
from evaluate import real_features
from fvd import I3DFeatures, frechet
from probe import ROOT, Truth, load_probe, score
from probe_eval import samples
from share_gpu import YIELD, should_yield


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--n_fvd", type=int, default=1024)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--only", default=None, help="comma-separated subset numbers (bit k = level k random)")
    a = ap.parse_args()
    i, of = map(int, a.shard.split("/"))
    path = os.path.join(ROOT, "results", f"factorial_{os.path.basename(a.run)}_{a.split}_{i}of{of}.jsonl")
    done = {json.loads(l)["mask"] for l in open(path)} if os.path.exists(path) else set()
    x, truth, nets, i3d = eval_set(a.split, 2048, 15), Truth(a.split, a.n, m=50), load_probe(), I3DFeatures(DEV)
    real = real_features(i3d, x, a.split)[:a.n_fvd]
    for mask in (map(int, a.only.split(",")) if a.only else range(i, 256, of)):
        if mask in done:
            continue
        if DEV.type == "mps" and should_yield():  # another job on this Mac needs the memory; the queue restarts this script
            sys.exit(YIELD)
        t, levels = time.time(), [k for k in range(8) if mask >> k & 1]
        job = dict(run=a.run, name="NCM", sampler=dict(random_levels=levels))
        v1 = samples(job, x[:a.n_fvd], 1)[:, 0]
        r = dict(mask=mask, random_levels=levels, run=a.run, split=a.split,
                 fvd=round(frechet(i3d(torch.cat([x[:a.n_fvd, :5], v1], 1), bs=64 if DEV.type == "cuda" else 8), real), 2), **score(samples(job, x[:a.n], a.k), truth, nets, with_fit=False))
        r["sec"] = round(time.time() - t, 1)
        print(json.dumps(r), flush=True)
        with open(path, "a") as f:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
