"""Experiment: score trajectory and digit identity separately (probe.py) -> results/probe.jsonl.

usage: python src/probe_eval.py --controls --jobs '[{"run":"runs/gen_ncm_10k","name":"NCM","sampler":{"random_levels":[0,1,2]}}]'
Controls bracket every number: what perfect, tokenizer-limited and deliberately broken videos score.
"""
import argparse, json, os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DEV
from data import eval_set
from evaluate import Predictor
from probe import ROOT, Truth, load_probe, render, score
from share_gpu import YIELD, should_yield
from train_gen import load_tok


def draw(glyphs, pos):
    """glyphs (n, 2, 32, 32) along pos (n, k, T, 2, 2) -> (n, k, T, 64, 64)."""
    n, k, T = pos.shape[:3]
    g = glyphs[:, None].expand(-1, k * T, -1, -1, -1).reshape(-1, 2, 32, 32)
    return torch.cat([render(g[i:i + 4096], pos.reshape(-1, 1, 2, 2).long()[i:i + 4096])[:, 0] for i in range(0, len(g), 4096)]).view(n, k, T, 64, 64)


@torch.no_grad()
def samples(job, x, k, bs=256 if DEV.type == "cuda" else 32):
    torch.manual_seed(0)
    p = Predictor(job)
    return torch.stack([torch.cat([p.predict(x[i:i + bs]).float().cpu() for i in range(0, len(x), bs)]) for _ in range(k)], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="[]")
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "probe.jsonl"))
    a = ap.parse_args()
    full = Truth(a.split, a.n, m=50 + a.k)
    truth = full
    fresh, truth.pos = full.pos[:, 50:], full.pos[:, :50]  # the last k futures play the "perfect model"
    nets, x = load_probe(), eval_set(a.split, 2048, 15)[:a.n]
    assert torch.equal(truth.video, x[:, 5:])
    key = lambda name, n, split: (name, n, split)
    done = {key(r["name"], r["n"], r["split"]) for r in map(json.loads, open(a.out))} if os.path.exists(a.out) else set()
    out = open(a.out, "a")

    def report(name, videos, **kw):
        """videos: a function, so that finished rows cost nothing on a restart."""
        if key(name, a.n, a.split) in done:
            return
        if DEV.type == "mps" and should_yield():
            sys.exit(YIELD)
        r = dict(name=name, split=a.split, **kw, **score(videos(), truth, nets))
        print(json.dumps(r), flush=True)
        out.write(json.dumps(r) + "\n"); out.flush()

    if a.controls:
        perfect = draw(truth.glyphs, fresh)
        report("control: true futures", lambda: perfect)
        for t, lab in (("tok_joint", "multiscale"), ("tok_single", "single-scale")):
            tok = load_tok(os.path.join(ROOT, "runs", t), DEV)

            @torch.no_grad()
            def recon(tok=tok, f=perfect.flatten(0, 1), bs=256 if DEV.type == "cuda" else 32):
                return torch.cat([tok.decode_codes(tok.encode_codes(f[i:i + bs].to(DEV))).float().cpu() for i in range(0, len(f), bs)]).view_as(perfect)

            report(f"control: true futures through the {lab} tokenizer", recon)
        wrong = truth.glyphs.roll(1, 0)
        report("control: true paths, wrong digits", lambda: draw(wrong, fresh))
        report("control: true paths, digits blended with other digits", lambda: draw(torch.maximum(truth.glyphs, wrong), fresh))
        report("control: right digits, another video's path", lambda: draw(truth.glyphs, fresh.roll(1, 0)))
        report("control: repeat last frame", lambda: x[:, None, 4:5].expand(-1, a.k, 10, -1, -1))
    for job in json.loads(a.jobs):
        report(job["name"], lambda: samples(job, x, a.k), run=job["run"], sampler=job["sampler"])


if __name__ == "__main__":
    main()
