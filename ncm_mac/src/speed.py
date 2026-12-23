"""Clean generation-speed benchmark (run with nothing else on the GPU).

usage: python src/speed.py --jobs '[{"run":"runs/gen_ncm","name":"NCM","sampler":{}}]' --bs 32
Writes results/speed.jsonl: ms per video for generation (tokens -> final latent) and for the tokenizer
decode (latent -> frames), median of 5 timed batches after 2 warm-up batches.
"""
import argparse, json, os, statistics, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DEV, amp, sync
from data import eval_set
from train_gen import load_gen, encode_batch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@torch.no_grad()
def bench(job, x, reps=5, warm=2):
    g, tok, _ = load_gen(job["run"], DEV)
    z_ctx, _ = encode_batch(tok, x.to(DEV))
    gen_t, dec_t = [], []
    for i in range(warm + reps):
        sync(); t0 = time.time()
        with amp():
            _, zhat = g.generate(tok, z_ctx, **job.get("sampler", {}))
        sync(); t1 = time.time()
        tok.decode_latent(zhat.float())
        sync(); t2 = time.time()
        if i >= warm:
            gen_t.append(t1 - t0); dec_t.append(t2 - t1)
    B = len(x)
    nfe = g.nfe(job.get("sampler", {}).get("steps", 8)) if hasattr(g, "N") else g.nfe()
    return dict(job, bs=B, nfe=nfe, gen_ms_per_video=round(1000 * statistics.median(gen_t) / B, 3),
                decode_ms_per_video=round(1000 * statistics.median(dec_t) / B, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    x = eval_set("test", a.bs, 15)
    for job in json.loads(a.jobs):
        r = bench(job, x, reps=3 if job.get("slow") else 5, warm=1 if job.get("slow") else 2)
        print(json.dumps(r), flush=True)
        with open(os.path.join(ROOT, "results", "speed.jsonl"), "a") as f:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
