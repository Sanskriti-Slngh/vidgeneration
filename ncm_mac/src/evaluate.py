"""Evaluation on the SM-MNIST test set (5 context -> 10 predicted frames).

Metrics
  FVD      : I3D-K400 Frechet distance between [5 GT context + 10 predicted] and [15 GT] videos, N=2048 each.
  SSIM/PSNR: on the 10 predicted frames, first 256 test videos, k samples per video; 'best' = sample with
             the highest frame-averaged score per video (SVG / SRVP protocol), 'mean' = average over samples.
  speed    : generation wall-clock per video (batch --bs), excluding tokenizer encode/decode. Only meaningful
             when nothing else runs on the GPU; src/speed.py measures it cleanly.

usage: python src/evaluate.py --jobs '[{"run":"runs/gen_ncm","name":"ncm","sampler":{"temperature":1.0}}]'
       special runs: {"ref":"recon","tok":"runs/tok_joint"}, {"ref":"copy_last"}
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DEV, amp, empty_cache, gpu_gb, sync
from data import eval_set
from fvd import I3DFeatures, frechet
from train_gen import load_gen, load_tok, encode_batch
from share_gpu import YIELD, should_yield

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def _gauss(size=11, sigma=1.5):
    x = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


_G = _gauss()


def ssim_frames(x, y):
    """x, y: (N, H, W) in [0,1] -> SSIM per frame (N,). Gaussian 11x11, sigma 1.5, valid conv (Wang et al.)."""
    x, y = x[:, None].float(), y[:, None].float()
    g = _G.to(x.device)
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mx, my = F.conv2d(x, g), F.conv2d(y, g)
    sxx = F.conv2d(x * x, g) - mx ** 2
    syy = F.conv2d(y * y, g) - my ** 2
    sxy = F.conv2d(x * y, g) - mx * my
    m = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))
    return m.flatten(1).mean(1)


def psnr_frames(x, y):
    mse = (x.float() - y.float()).pow(2).flatten(1).mean(1).clamp_min(1e-10)
    return 10 * torch.log10(1.0 / mse)


class Predictor:
    """Wraps a generator / reference so that predict(x15) -> 10 predicted frames, timing generation only."""

    def __init__(self, job):
        self.job = job
        self.gen_sec = 0.0
        self.n = 0
        ref = job.get("ref")
        if ref == "copy_last":
            self.kind = "copy_last"
        elif ref == "recon_cont":  # the latent before quantization: what a perfect continuous generator would decode to
            self.kind, self.tok = "recon_cont", load_tok(job["tok"], DEV)
        elif ref == "recon":
            self.kind, self.tok = "recon", load_tok(job["tok"], DEV)
            self.trunc = job.get("levels")  # decode only levels 0..levels-1 (None = all)
            # corrupt true codes before decoding: {"p": 0.1, "levels": [k, ...] or null (all), "mode": "random" | "near"}
            # random = uniform random code; near = one of the 10 nearest other codebook vectors (a plausible model error)
            self.corrupt = job.get("corrupt")
        else:
            self.kind = "gen"
            self.g, self.tok, self.cfg = load_gen(job["run"], DEV)
        self.sampler = job.get("sampler", {})

    @torch.no_grad()
    def predict(self, x15, oracle_levels=0):
        x = x15.to(DEV)
        if self.kind == "copy_last":
            return x[:, 4:5].expand(-1, 10, -1, -1)
        if self.kind == "recon_cont":
            return self.tok.decode_latent(self.tok.encode_latent(x[:, 5:]).float())
        if self.kind == "recon":
            codes = self.tok.encode_codes(x[:, 5:])
            if self.corrupt:
                codes = self._corrupt(codes)
            return self.tok.decode_codes(codes if self.trunc is None else codes[:self.trunc])
        z_ctx, codes = encode_batch(self.tok, x)
        sync()
        t = time.time()
        with amp():
            _, zhat = self.g.generate(self.tok, z_ctx, oracle=codes, oracle_levels=oracle_levels, **self.sampler)
        sync()
        self.gen_sec += time.time() - t
        self.n += len(x)
        return self.tok.decode_latent(zhat.float())


def _corrupt_codes(self, codes):
    c = self.corrupt
    vq, out = self.tok.vq, list(codes)
    for k in (range(vq.K) if c.get("levels") is None else c["levels"]):
        V = vq.vocab[k]
        hit = torch.rand(out[k].shape, device=out[k].device) < c["p"]
        if c.get("mode", "random") == "random":
            rep = torch.randint_like(out[k], V)
        else:
            cb = vq.cb(k).float()
            nn_tab = torch.cdist(cb, cb).topk(11, largest=False).indices[:, 1:]  # (V, 10), excludes the code itself
            rep = nn_tab[out[k], torch.randint(0, 10, out[k].shape, device=out[k].device)]
        out[k] = torch.where(hit, rep, out[k])
    return out


Predictor._corrupt = _corrupt_codes


def real_features(i3d, test, split="test"):
    path = os.path.join(RES, f"real_i3d_{split}{len(test)}.npy")
    if os.path.exists(path):
        return np.load(path)
    f = i3d(test)
    np.save(path, f)
    return f


def run_job(job, test, i3d, real_f, n_fvd=2048, n_ssim=256, k=10, bs=32, oracle_levels=0, seed=0):
    torch.manual_seed(seed)
    pred = Predictor(job)
    out = dict(job)
    # FVD
    if n_fvd:
        vids = []
        for i in range(0, n_fvd, bs):
            x = test[i:i + bs]
            p = pred.predict(x, oracle_levels).cpu()
            vids.append(torch.cat([x[:, :5], p], 1))
        vids = torch.cat(vids)
        empty_cache()
        out["fvd"] = round(frechet(i3d(vids, bs=8), real_f[:n_fvd]), 2)
        empty_cache()
        out["n_fvd"] = n_fvd
        out["ms_per_video"] = round(1000 * pred.gen_sec / max(pred.n, 1), 3) if pred.kind == "gen" else None
    # SSIM / PSNR, k samples (references are deterministic -> k = 1)
    if n_ssim:
        kk = k if pred.kind == "gen" else 1
        ss, ps = [], []
        for j in range(kk):
            s_j, p_j = [], []
            for i in range(0, n_ssim, bs):
                x = test[i:i + bs]
                p = pred.predict(x, oracle_levels)
                gt = x[:, 5:].to(DEV)
                B = len(x)
                s_j.append(ssim_frames(p.reshape(-1, 64, 64), gt.reshape(-1, 64, 64)).view(B, 10).cpu())
                p_j.append(psnr_frames(p.reshape(-1, 64, 64), gt.reshape(-1, 64, 64)).view(B, 10).cpu())
            ss.append(torch.cat(s_j))
            ps.append(torch.cat(p_j))
        ss, ps = torch.stack(ss), torch.stack(ps)  # k, N, 10
        best_s = ss.mean(-1).argmax(0)
        best_p = ps.mean(-1).argmax(0)
        ar = torch.arange(ss.shape[1])
        out.update(ssim_best=round(ss[best_s, ar].mean().item(), 4), psnr_best=round(ps[best_p, ar].mean().item(), 3),
                   ssim_mean=round(ss.mean().item(), 4), psnr_mean=round(ps.mean().item(), 3), k=kk, n_ssim=n_ssim,
                   ssim_best_per_frame=[round(v, 4) for v in ss[best_s, ar].mean(0).tolist()])
    if pred.kind == "gen":
        if hasattr(pred.g, "N"):
            out["nfe"] = pred.g.nfe(job.get("sampler", {}).get("steps", 8))
        else:
            out["nfe"] = pred.g.nfe(job.get("sampler", {}).get("steps", 1))
    out["oracle_levels"] = oracle_levels
    return out


KEYS = ("run", "ref", "tok", "name", "tag", "sampler", "levels", "corrupt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True, help="JSON list of jobs")
    ap.add_argument("--n_fvd", type=int, default=2048)
    ap.add_argument("--n_ssim", type=int, default=256)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--split", default="test")
    ap.add_argument("--oracle_levels", type=int, default=0)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--out", default=os.path.join(RES, "metrics.jsonl"))
    ap.add_argument("--polite", action="store_true", help="exit between jobs when an ollama model is loaded")
    ap.add_argument("--skip_done", action="store_true", help="skip jobs already in --out with the same settings (for retries)")
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    test = eval_set(a.split, 2048, 15)  # always the same 2048 fixed videos per split; jobs use the first n
    i3d = I3DFeatures(DEV)
    real_f = real_features(i3d, test, a.split)
    done = set()
    if a.skip_done and os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            done.add(json.dumps([{k: r[k] for k in r if k in KEYS}, r.get("oracle_levels", 0), r.get("split"), r.get("n_fvd")], sort_keys=True))
    for job in json.loads(a.jobs):
        key = json.dumps([{k: job[k] for k in job if k in KEYS}, job.get("oracle_levels", a.oracle_levels), a.split,
                          a.n_fvd if a.n_fvd else None], sort_keys=True)
        if key in done:
            print("skip (done):", job.get("name"), job.get("sampler"), flush=True)
            continue
        if a.polite and should_yield():
            print("yielding the GPU (another job needs the memory)", flush=True)
            sys.exit(YIELD)
        t = time.time()
        r = run_job(job, test, i3d, real_f, n_fvd=a.n_fvd, n_ssim=a.n_ssim, k=job.get("k", a.k), bs=a.bs,
                    oracle_levels=job.get("oracle_levels", a.oracle_levels))
        r.update(split=a.split, eval_sec=round(time.time() - t, 1), gpu_gb=round(gpu_gb(), 2))
        print(json.dumps(r), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
