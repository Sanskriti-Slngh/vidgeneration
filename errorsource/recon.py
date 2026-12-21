"""Step 1, ground-truth reconstruction: real clip -> Wan 2.1 VAE encoder -> latent -> Wan 2.1 VAE decoder -> video.

    python recon.py --videos <Physics-IQ data/videos> --vae <wan_2.1_vae.safetensors> [--out results] [--device cuda]

For each clip in CLIPS, writes to <out>/<name>/:
    original.npy, recon.npy   (frames, 240, 416, 3) uint8 RGB: what measure.py compares
    latent.pt                 the normalised latent (16, 13, 30, 52) float32, exactly what Wan's transformer works in
    original.mp4, recon.mp4, side_by_side.mp4   for viewing only (lossy)
    meta.json                 shapes, preprocessing, precision, time and memory
"""
import argparse, hashlib, json, os, sys, time

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "third_party", "wan"))
import vae as wan_vae  # official Wan 2.1 file, unchanged (commit 9737cba, Apache 2.0)

# Three real Physics-IQ recordings, centre camera, take 1. seed = approximate object position in the first frame,
# as a fraction of the full frame's width and height, taken from src/track.py (START table, centre view).
CLIPS = {
    "roll": dict(scene="roll-front-box", seed=(.46, .41), property="motion: a ball rolls across, in front of a box"),
    "fall": dict(scene="ball-and-block-fall", seed=(.28, .27), property="collision: a ball falls with a block and hits the table"),
    "duck": dict(scene="duck-falls-in-box", seed=(.50, .22), property="identity: a yellow duck falls into a box; colour and size must persist"),
}
VIEW, TAKE = "center", 1
# published hash of split_files/vae/wan_2.1_vae.safetensors in Comfy-Org/Wan_2.1_ComfyUI_repackaged (Hugging Face X-Linked-ETag, 253,815,318 bytes; read 2026-12-20)
EXPECTED_SHA256 = "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b"

# Preprocessing. Wan's VAE needs 1 + 4k frames (time is compressed 4x after the first frame) and sides divisible by 8
# (space is compressed 8x); the transformer later also needs latent sides divisible by 2, so sides divisible by 16.
FRAMES = 49          # -> 13 latent frames
STRIDE = 2           # every 2nd frame of the 30 fps recording: 15 fps, 3.27 s (Wan generates at 16 fps)
H, W = 240, 416      # scale to height 240 keeping the aspect ratio (16:9 -> 427 wide), then crop the centre 416 columns


def read_clip(path):
    """-> (FRAMES, H, W, 3) uint8 RGB, and how it was made"""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened(): raise SystemExit(f"cannot open {path}")
    fps, w0, h0 = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    need, raw = 1 + (FRAMES - 1) * STRIDE, []
    while len(raw) < need:
        ok, f = cap.read()
        if not ok: break
        raw.append(f)
    cap.release()
    if len(raw) < need: raise SystemExit(f"{path}: {len(raw)} frames, {need} needed")
    sw = round(H * w0 / h0); left = (sw - W) // 2
    if sw < W: raise SystemExit(f"{path}: {w0}x{h0} is too narrow for {W}x{H}")
    out = [cv2.cvtColor(cv2.resize(f, (sw, H), interpolation=cv2.INTER_AREA)[:, left:left + W], cv2.COLOR_BGR2RGB) for f in raw[::STRIDE]]
    return np.stack(out), dict(source=os.path.basename(path), source_size=[w0, h0], source_fps=fps, scaled_size=[sw, H], crop_left=left,
                              frames_used=list(range(0, need, STRIDE)), fps=fps / STRIDE)


def load_vae(path, device):
    """The official WanVAE wrapper (its latent mean/std, autocast and clamping) around weights from the 16-bit safetensors file, in float32."""
    sd = load_file(path)
    source_dtypes = sorted({str(v.dtype) for v in sd.values()})
    with torch.device("meta"):
        model = wan_vae.WanVAE_(dim=96, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[], temperal_downsample=[False, True, True], dropout=0.0)
    model = model.to_empty(device="cpu")
    model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True, assign=True)  # strict: encoder and decoder must both be there
    wan_vae._video_vae = lambda **kw: model  # the wrapper would torch.load a .pth file; hand it this model instead
    vae = wan_vae.WanVAE(z_dim=16, vae_pth=path, dtype=torch.float32, device=device)
    return vae, sd, dict(file=os.path.basename(path), sha256=sha256(path), source_dtypes=source_dtypes, params=sum(p.numel() for p in model.parameters()),
                         run_dtype="float32", latent_mean=vae.mean.tolist(), latent_std=vae.std.tolist())


def verify(vae, sd, file_sha, x, z, y, dtypes_seen):
    """Is this the pretrained VAE, in evaluation mode, giving the deterministic posterior mean, normalised as Wan does, in float32? -> {check: (passed, detail)}"""
    m, C = vae.model, {}
    C["pretrained_file"] = (file_sha == EXPECTED_SHA256, f"file sha256 {file_sha[:16]}..., published {EXPECTED_SHA256[:16]}...")
    own = dict(m.state_dict())
    C["weights"] = (set(own) == set(sd) and all(torch.equal(own[k].cpu(), sd[k].float()) for k in sd),
                    f"{len(sd)} tensors in the file, {len(own)} in the model; every model tensor equals the file's tensor in float32")
    C["eval_mode"] = (not any(s.training for s in m.modules()) and not any(p.requires_grad for p in m.parameters()), "no submodule in training mode, no parameter needs gradients")
    cuda = x.is_cuda
    rng0 = (torch.get_rng_state(), torch.cuda.get_rng_state() if cuda else None)
    with torch.no_grad():
        z2 = vae.encode([x])[0]
        mu = m.encode(x[None], [torch.zeros(16, device=x.device), torch.ones(16, device=x.device)])[0]  # raw encoder mean, no normalisation
        y2 = m.decode((z * vae.std.view(-1, 1, 1, 1) + vae.mean.view(-1, 1, 1, 1))[None], [torch.zeros(16, device=x.device), torch.ones(16, device=x.device)])[0].clamp(-1, 1)
    rng1 = (torch.get_rng_state(), torch.cuda.get_rng_state() if cuda else None)
    C["posterior_mean"] = (torch.equal(z, z2) and torch.equal(rng0[0], rng1[0]) and (not cuda or torch.equal(rng0[1], rng1[1])),
                           "a second encode is bit-identical and no random number was drawn (no sampling from the posterior)")
    zn = (mu - vae.mean.view(-1, 1, 1, 1)) / vae.std.view(-1, 1, 1, 1); dz = float((z - zn).abs().max()); dy = float((y - y2).abs().max())
    C["normalisation"] = (dz < 1e-4 and dy < 1e-4 and len(vae.mean) == 16,
                          f"latent = (encoder mean - Wan mean) / Wan std per channel, max difference {dz:.1e}; decode undoes it, max difference {dy:.1e}")
    tf32 = torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
    # Wan's wrapper turns autocast on with float32 as its target, which casts nothing; any other autocast target would fail here
    tensors = {s for s in dtypes_seen if not s.startswith("autocast")}; casts = {s for s in dtypes_seen if s.startswith("autocast")}
    C["float32"] = (tensors == {"torch.float32"} and all(s.endswith("torch.float32") for s in casts) and all(p.dtype == torch.float32 for p in m.parameters())
                    and z.dtype == y.dtype == torch.float32 and not tf32,
                    f"layer inputs, weights and outputs seen: {sorted(tensors)}; autocast: {sorted(casts) or 'off'}; TF32 allowed: {tf32}")
    return {k: dict(passed=bool(v[0]), detail=v[1]) for k, v in C.items()}


def watch_dtypes(model):
    """forward hooks on every layer with weights: record input, weight and output dtypes, and whether autocast was on"""
    seen, hs = set(), []
    def hook(mod, inp, out):
        for t in [*inp, out, *mod.parameters(recurse=False)]:
            if torch.is_tensor(t): seen.add(str(t.dtype))
        for dev in ("cuda", "cpu", "mps"):
            try:
                if torch.is_autocast_enabled(dev): seen.add(f"autocast {dev} to {torch.get_autocast_dtype(dev)}")
            except RuntimeError: pass  # device type not supported by this build
    for mod in model.modules():
        if any(True for _ in mod.parameters(recurse=False)): hs.append(mod.register_forward_hook(hook))
    return seen, hs


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def timed(device, fn):
    """-> result, seconds, peak GiB allocated by PyTorch during fn (CUDA only)"""
    cuda = device.startswith("cuda")
    if cuda: torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter(); r = fn()
    if cuda: torch.cuda.synchronize()
    return r, time.perf_counter() - t, (torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else None)


def save_mp4(path, frames, fps):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (frames.shape[2], frames.shape[1]))
    for f in frames: w.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    w.release()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--videos", required=True, help="Physics-IQ folder holding <scene>/REAL_take_1__center__0.mp4 (data/videos)")
    a.add_argument("--vae", required=True, help="wan_2.1_vae.safetensors")
    a.add_argument("--out", default=os.path.join(HERE, "results"))
    a.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    a.add_argument("--clips", default=",".join(CLIPS), help="comma-separated subset of: " + ", ".join(CLIPS))
    a = a.parse_args()
    clips = a.clips.split(",")
    if not set(clips) <= set(CLIPS): raise SystemExit(f"unknown clip in {clips}; choose from {list(CLIPS)}")
    t0 = time.perf_counter(); torch.manual_seed(0)
    # true float32 and repeatable convolutions: no TF32 (Ampere and newer would use it by default for convolutions), no autotuned algorithms
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    vae, sd, wmeta = load_vae(a.vae, a.device)
    print(f"VAE loaded: {wmeta['params'] / 1e6:.1f} M parameters, stored as {wmeta['source_dtypes']}, run in float32 on {a.device}, sha256 {wmeta['sha256'][:16]}...", flush=True)
    failed = []

    for name in clips:
        c = CLIPS[name]
        d = os.path.join(a.out, name); os.makedirs(d, exist_ok=True)
        video, pre = read_clip(os.path.join(a.videos, c["scene"], f"REAL_take_{TAKE}__{VIEW}__0.mp4"))
        # uint8 RGB (T, H, W, 3) -> float32 (3, T, H, W) in [-1, 1], as Wan's pipelines prepare images and videos
        x = torch.from_numpy(video).permute(3, 0, 1, 2).float().div(127.5).sub(1).to(a.device)
        seen, hooks = watch_dtypes(vae.model)
        with torch.no_grad():
            z, enc_s, enc_gb = timed(a.device, lambda: vae.encode([x])[0])   # posterior mean, then (mu - mean) / std per channel
            y, dec_s, dec_gb = timed(a.device, lambda: vae.decode([z])[0])   # z * std + mean, decode, clamp to [-1, 1]
        for h in hooks: h.remove()
        checks, chk_s, chk_gb = timed(a.device, lambda: verify(vae, sd, wmeta["sha256"], x, z, y, seen))
        for k, v in checks.items(): print(f"  check {k:15s} {'PASS' if v['passed'] else 'FAIL'}  {v['detail']}", flush=True)
        failed += [f"{name}: {k}" for k, v in checks.items() if not v["passed"]]
        recon = y.add(1).mul(127.5).round().clamp(0, 255).byte().permute(1, 2, 3, 0).cpu().numpy()
        z = z.float().cpu()

        np.save(os.path.join(d, "original.npy"), video); np.save(os.path.join(d, "recon.npy"), recon)
        torch.save(dict(latent=z, normalised=True, latent_mean=wmeta["latent_mean"], latent_std=wmeta["latent_std"], clip=name), os.path.join(d, "latent.pt"))
        save_mp4(os.path.join(d, "original.mp4"), video, pre["fps"]); save_mp4(os.path.join(d, "recon.mp4"), recon, pre["fps"])
        save_mp4(os.path.join(d, "side_by_side.mp4"), np.concatenate([video, recon], 2), pre["fps"])
        meta = dict(clip=name, **c, view=VIEW, take=TAKE, preprocessing=pre, weights=wmeta, device=a.device,
                    torch=torch.__version__, gpu=torch.cuda.get_device_name() if a.device.startswith("cuda") else None,
                    shapes=dict(video_uint8=list(video.shape), vae_input=[1, *x.shape], latent=list(z.shape), decoded=[1, *y.shape]),
                    latent_stats=dict(mean=float(z.mean()), std=float(z.std()), channel_mean=z.mean((1, 2, 3)).tolist(), channel_std=z.std((1, 2, 3)).tolist(),
                                      finite=bool(torch.isfinite(z).all())),
                    decoded_clamped_fraction=float(((y <= -1) | (y >= 1)).float().mean()),
                    checks=checks, seconds=dict(encode=enc_s, decode=dec_s, checks=chk_s), peak_gib=dict(encode=enc_gb, decode=dec_gb, checks=chk_gb))
        json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
        print(f"{name:5s} {c['scene']:20s} video {tuple(x.shape)} -> latent {tuple(z.shape)}  encode {enc_s:.1f} s, decode {dec_s:.1f} s"
              + (f", peak {max(enc_gb, dec_gb):.1f} GiB" if enc_gb is not None else ""), flush=True)
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min -> {a.out}. Next: python measure.py --out {a.out}")
    if failed: raise SystemExit(f"VAE CHECKS FAILED: {failed}. Do not use these results.")


if __name__ == "__main__":
    main()
