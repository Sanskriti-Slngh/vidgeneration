"""Step 2 (PREPARED, NOT RUN): what does Wan 2.1's transformer predict as the clean latent of a real clip, given a noisy copy of it?
Ground truth = Step 1's latent.pt (the encoded real video, normalised exactly as Wan's transformer expects). No training, no downloads.

    python step2_predict.py --clips fall --latents results_v2 --dit <wan2.1_t2v_1.3B_bf16.safetensors> --neg <umT5_wan_negative_emb.pt>
                            --other <text_rcm/0.pt> --vae <wan_2.1_vae.safetensors> [--out results_step2]

Wan 2.1 is a flow-matching model:  x_s = (1 - s) z0 + s e  (noise level s from 0 to 1),  and the transformer predicts the velocity v = e - z0.
Its estimate of the clean latent at any step is therefore  z0_hat = x_s - s * v.

A. One-step predictions: for each noise level in LEVELS and seed in SEEDS, noise the ground truth once and read z0_hat from a single
   forward pass. Neutral text (Wan's negative-prompt encoding) and an unrelated prompt (text-sensitivity control).
B. Short denoising runs: start at s0 in STARTS on Wan's own schedule (shift 8, 50 steps, first-order Euler), run to s = 0, recording
   z0_hat at every step. Two conditions: free, and the first HOLD latent frames held to the ground truth (re-noised to each step's level,
   "replacement" conditioning), so the future is predicted from a known past. Final latents are decoded with the Step 1 VAE.

Writes <out>/<clip>/step2.npz (every prediction, float16), step2.json (latent-space errors per latent frame, seed spread, baselines),
decoded_<condition>_<seed>.npy (uint8 video of each final latent, for the pixel and physical measurements of measure_v2.py).
"""
import argparse, hashlib, json, os, sys, time, types

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "third_party"))
for n, k in (("diffusers", {}), ("diffusers.configuration_utils", dict(ConfigMixin=object, register_to_config=lambda f: f)),
             ("diffusers.models", {}), ("diffusers.models.modeling_utils", dict(ModelMixin=torch.nn.Module))):
    m = types.ModuleType(n); m.__dict__.update(k); sys.modules[n] = m   # the official file imports diffusers only for loading helpers
import wan.model as W                                                  # official Wan 2.1 model.py, unchanged
# Turing has no FlashAttention: PyTorch's attention instead, same layout. Batch 1 and no padding mask in Wan 2.1 (context_lens = None),
# so ignoring the lengths is exact; checked against the official code in bottleneck/titan/tests.py (difference 6e-7).
W.flash_attention = lambda q, k, v, **_: F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)

from recon import load_vae  # Step 1's verified loader

DIT_SHA256 = "6f999b0d6cb9a72b3d98ac386ed96f57f8cecae13994a69232514ea4974ad5fd"  # Comfy-Org repackage, as in bottleneck/titan/README.md
LEVELS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)   # A: noise levels
SEEDS = (0, 1, 2)                                # noise draws, the same for every level and condition
STARTS = (0.6, 0.9)                              # B: starting noise levels
STEPS, SHIFT = 50, 8.0                           # Wan's default step count; shift 8 is the authors' value for the 1.3B model
HOLD = 1                                         # B: latent frames held to the ground truth (1 = the first video frame, as image-to-video would)


def schedule(steps=STEPS, shift=SHIFT):
    s = np.linspace(1, 1 / 1000, steps + 1)[:-1]; return np.append(shift * s / (1 + (shift - 1) * s), 0.0)  # as the official scheduler


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def load_dit(path, device):
    sd = {k.removeprefix("model.diffusion_model."): v for k, v in load_file(path).items()}
    with torch.device("meta"): m = W.WanModel(dim=1536, ffn_dim=8960, num_heads=12, num_layers=30)  # 1.3B configuration
    m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True, assign=True)
    m.freqs = torch.cat([W.rope_params(1024, d) for d in (44, 42, 42)], 1)   # built on the meta device; rebuild
    return m.eval().requires_grad_(False).to(device)


def text(path, device):
    """umT5 encoding as stored (padded with zero rows to 512) -> the unpadded [tokens, 4096] that Wan's pipeline passes"""
    e = torch.load(path, map_location="cpu").float().squeeze(); n = int((e.abs().sum(1) > 0).nonzero().max()) + 1
    return e[:n].to(device)


class Denoiser:
    def __init__(self, dit, grid):
        self.m, self.seq = dit, grid[0] * (grid[1] // 2) * (grid[2] // 2)  # tokens after 1x2x2 patching
        self.calls, self.seconds = 0, 0.0

    @torch.no_grad()
    def z0_hat(self, x, s, ctx):
        """the transformer's clean-latent estimate at noise level s (no classifier-free guidance; see README)"""
        t0 = time.perf_counter(); t = torch.tensor([float(int(s * 1000))], device=x.device)   # official scheduler passes int timesteps
        v = self.m([x], t, [ctx], seq_len=self.seq)[0]
        if x.is_cuda: torch.cuda.synchronize()
        self.calls += 1; self.seconds += time.perf_counter() - t0
        return x - s * v


def noise(seed, shape, device):
    g = torch.Generator().manual_seed(seed); return torch.randn(shape, generator=g).to(device)   # drawn on the CPU: identical on any device


def per_frame(a, b):
    """relative L2 error per latent frame: ||a - b|| / ||b||, a and b (16, T, h, w)"""
    return ((a - b).flatten(2).norm(dim=(0, 2)) / b.flatten(2).norm(dim=(0, 2))).tolist()


def spread(p, z0):
    """root-mean-square distance of the seeds' predictions from their mean, per latent frame, relative to ||z0|| of that frame. p (K, 16, T, h, w)"""
    d = (p - p.mean(0)).transpose(1, 2).flatten(2).norm(dim=2)          # (K, T)
    return (d.pow(2).mean(0).sqrt() / z0.transpose(0, 1).flatten(1).norm(dim=1)).tolist()


def baselines(z0, x, s):
    """what a model that knows nothing about video would predict. Per-channel Gaussian (Wiener) estimate from the ground truth's own
    channel mean and variance (an oracle for those two numbers only)."""
    mu = z0.mean((1, 2, 3), keepdim=True); var = z0.var((1, 2, 3), keepdim=True)
    k = (1 - s) * var / ((1 - s) ** 2 * var + s ** 2)
    return mu + k * (x - (1 - s) * mu)


def run_A(D, z0, ctxs):
    out, P = {}, {}
    for cname, ctx in ctxs.items():
        for s in LEVELS:
            preds = []
            for k in SEEDS:
                e = noise(k, z0.shape, z0.device); x = (1 - s) * z0 + s * e
                preds.append(D.z0_hat(x, s, ctx))
                if cname == "neutral" and k == SEEDS[0]: wiener = baselines(z0, x, s)
            p = torch.stack(preds); mean = p.mean(0)
            r = dict(error_per_seed=[per_frame(q, z0) for q in p],
                     error_of_seed_mean=per_frame(mean, z0),   # what stays wrong whatever the noise draw
                     seed_spread=spread(p, z0))                 # how much the prediction depends on the noise draw
            if cname == "neutral": r["wiener_baseline"] = per_frame(wiener, z0)
            out[f"{cname} s={s}"] = r; P[f"A_{cname}_{s}"] = p.half().cpu().numpy()
    return out, P


def run_B(D, z0, ctx):
    sig = schedule(); out, P, finals = {}, {}, {}
    for s0 in STARTS:
        i0 = int(np.argmax(sig <= s0)); steps = sig[i0:]                     # Wan's own levels from s0 down to 0
        for hold in (0, HOLD):
            for k in SEEDS:
                e = noise(k, z0.shape, z0.device); x = (1 - steps[0]) * z0 + steps[0] * e; traj = []
                for s, s_next in zip(steps[:-1], steps[1:]):
                    if hold: x[:, :hold] = (1 - s) * z0[:, :hold] + s * e[:, :hold]    # known past, at this step's noise level
                    zh = D.z0_hat(x, float(s), ctx); traj.append(per_frame(zh, z0))
                    x = x + (s_next - s) / s * (x - zh)                              # Euler step of the flow: dx/ds = v = (x - z0_hat) / s
                if hold: x[:, :hold] = z0[:, :hold]
                key = f"start={s0} hold={hold} seed={k}"
                out[key] = dict(levels=[float(v) for v in steps], error_per_step=traj, final_error=per_frame(x, z0)); finals[key] = x.clone()
                P[f"B_{s0}_{hold}_{k}"] = x.half().cpu().numpy()
            # ambiguity: is the ground truth as close to the model's futures as they are to each other? (energy-score ratio, future frames only)
            f0 = hold if hold else 1
            X = torch.stack([finals[f"start={s0} hold={hold} seed={k}"][:, f0:] for k in SEEDS])
            to_truth = float(torch.stack([(xx - z0[:, f0:]).norm() for xx in X]).mean())
            between = float(torch.stack([(X[a] - X[b]).norm() for a in range(len(X)) for b in range(a + 1, len(X))]).mean())
            out[f"start={s0} hold={hold} ambiguity"] = dict(mean_distance_to_truth=to_truth, mean_distance_between_seeds=between,
                                                           ratio=to_truth / between if between > 0 else None, frames=f"latent {f0}..{z0.shape[1] - 1}")
    return out, P, finals


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--clips", required=True); a.add_argument("--latents", default=os.path.join(HERE, "results_v2"))
    a.add_argument("--dit", required=True); a.add_argument("--neg", required=True, help="umT5_wan_negative_emb.pt (neutral text)")
    a.add_argument("--other", required=True, help="an unrelated prompt's encoding (text-sensitivity control)"); a.add_argument("--vae", required=True)
    a.add_argument("--out", default=os.path.join(HERE, "results_step2")); a.add_argument("--device", default="cuda")
    a = a.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.deterministic = True
    sha = sha256(a.dit)
    if sha != DIT_SHA256: raise SystemExit(f"transformer weights {sha[:16]}... are not the published file {DIT_SHA256[:16]}...")
    dit = load_dit(a.dit, a.device); vae, _, vmeta = load_vae(a.vae, a.device)
    assert all(p.dtype == torch.float32 for p in dit.parameters()) and not any(mod.training for mod in dit.modules())
    ctxs = {"neutral": text(a.neg, a.device), "unrelated": text(a.other, a.device)}
    for name in a.clips.split(","):
        L = torch.load(os.path.join(a.latents, name, "latent.pt")); z0 = L["latent"].to(a.device)
        assert L["normalised"] and tuple(z0.shape[:1]) == (16,), "Step 1 latent expected"
        D = Denoiser(dit, tuple(z0.shape[1:])); d = os.path.join(a.out, name); os.makedirs(d, exist_ok=True); t0 = time.perf_counter()
        # sanity: two identical calls give identical predictions, and at a tiny noise level the prediction is close to the ground truth
        x = 0.98 * z0 + 0.02 * noise(99, z0.shape, a.device); p1, p2 = D.z0_hat(x, 0.02, ctxs["neutral"]), D.z0_hat(x, 0.02, ctxs["neutral"])
        sanity = dict(repeatable=bool(torch.equal(p1, p2)), error_at_s_0_02=per_frame(p1, z0), seconds_per_call=D.seconds / 2)
        print(f"{name}: latent {tuple(z0.shape)}, {D.seq} tokens, {sanity['seconds_per_call']:.2f} s per call, repeatable {sanity['repeatable']}", flush=True)
        A, PA = run_A(D, z0, ctxs); print(f"  A done: {D.calls} calls, {time.perf_counter() - t0:.0f} s", flush=True)
        B, PB, finals = run_B(D, z0, ctxs["neutral"]); print(f"  B done: {D.calls} calls, {time.perf_counter() - t0:.0f} s", flush=True)
        with torch.no_grad():
            for key, zf in finals.items():
                y = vae.decode([zf])[0]
                np.save(os.path.join(d, "decoded_" + key.replace("=", "").replace(" ", "_") + ".npy"), y.add(1).mul(127.5).round().clamp(0, 255).byte().permute(1, 2, 3, 0).cpu().numpy())
        np.savez_compressed(os.path.join(d, "step2.npz"), truth=z0.half().cpu().numpy(), **PA, **PB)
        json.dump(dict(clip=name, latent_shape=list(z0.shape), tokens=D.seq, levels_A=LEVELS, seeds=SEEDS, starts_B=STARTS, steps=STEPS, shift=SHIFT, hold=HOLD,
                       guidance="none (one conditional pass; no matching prompt encoding exists)", precision="float32 weights and activations, PyTorch attention",
                       dit_sha256=sha, vae_sha256=vmeta["sha256"], sanity=sanity, A=A, B=B, calls=D.calls, seconds=time.perf_counter() - t0,
                       peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30 if a.device == "cuda" else None),
                  open(os.path.join(d, "step2.json"), "w"), indent=1)
        print(f"  {name} finished: {D.calls} transformer calls, {len(finals)} decodes, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
