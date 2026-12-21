"""Step 2 minimal pilot: single-step clean-latent predictions of Wan 2.1 1.3B on the falling-ball clip at 832x480. No multistep runs, no clamping of latents.

    python step2_pilot.py --dit <wan2.1_t2v_1.3B_bf16.safetensors> --neg <umT5_wan_negative_emb.pt> --vae <wan_2.1_vae.safetensors> --videos <data/videos>

1. Clip: ball-and-block-fall, centre view, take 1; frames 0, 2, ..., 32 of the 30 fps recording (17 frames, 15 fps, 1.07 s), scaled to height 480
   and centre-cropped to 832. Encoded once -> ground-truth latent z0 (16, 5, 60, 104); decoded once -> the oracle reconstruction.
2. Six predictions: noise levels 0.1, 0.4, 0.7 x seeds 0, 1.  x = (1 - s) z0 + s e;  v = DiT(x, t = int(1000 s), neutral text);  z0_hat = x - s v.
3. Latent errors (overall and per latent frame) against z0, next to the noisy-input baseline (z0_hat = x).
4. Every prediction decoded and compared with the oracle reconstruction (whole frame, and inside the ball's outline from the existing
   colour tracker run on the original), frame by frame around the landing and bounce.
-> results_step2_pilot/: pilot.json, latents.pt, oracle.npy, original.npy, pred_s<level>_seed<k>.npy, noisy_s<level>.npy, event_crops.png
"""
import argparse, json, os, time

import cv2
import numpy as np
import torch

import recon                                                           # Step 1: clip reader, VAE loader, VAE checks
from measure import object_model, track
from step2_predict import DIT_SHA256, load_dit, noise, sha256, text    # official WanModel, unchanged, PyTorch attention

HERE = os.path.dirname(os.path.abspath(__file__))
LEVELS, SEEDS = (0.1, 0.4, 0.7), (0, 1)
SCENE, SEED_FRAC = "ball-and-block-fall", (.28, .27)
EVENT = range(0, 9)              # video frames shown and tabulated: falling 0-1, landing 2, bounce 3, settling to 8 (from Step 1's tracks)
CAP_GIB = 20                     # PyTorch memory cap: fail with "out of memory" instead of spilling into system memory (Windows)


def rel(a, b, dims=None):
    """relative L2 error ||a - b|| / ||b||; per latent frame if dims is given"""
    return float((a - b).norm() / b.norm()) if dims is None else ((a - b).transpose(0, 1).flatten(1).norm(dim=1) / b.transpose(0, 1).flatten(1).norm(dim=1)).tolist()


def to_u8(y): return y.add(1).mul(127.5).round().clamp(0, 255).byte().permute(1, 2, 3, 0).cpu().numpy()


def psnr(a, b, mask=None):
    e = (a.astype(np.float64) - b) ** 2
    m = e[mask].mean() if mask is not None else e.mean()
    return float(10 * np.log10(255 ** 2 / max(m, 1e-12)))


def timed(dev, f):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.perf_counter(); r = f(); torch.cuda.synchronize()
    return r, time.perf_counter() - t, torch.cuda.max_memory_allocated() / 2 ** 30


def main():
    a = argparse.ArgumentParser()
    for k in ("dit", "neg", "vae", "videos"): a.add_argument("--" + k, required=True)
    a.add_argument("--out", default=os.path.join(HERE, "results_step2_pilot")); a = a.parse_args()
    dev = "cuda"; os.makedirs(a.out, exist_ok=True); T0 = time.perf_counter(); R = dict(timing_s={}, peak_gib={})
    torch.cuda.set_per_process_memory_fraction(CAP_GIB * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True

    # ---- 1. clip at Wan's native size, one encode and one decode (oracle) ----
    recon.FRAMES, recon.STRIDE, recon.H, recon.W = 17, 2, 480, 832
    video, pre = recon.read_clip(os.path.join(a.videos, SCENE, "REAL_take_1__center__0.mp4"))
    vae, vsd, vmeta = recon.load_vae(a.vae, dev)
    x = torch.from_numpy(video).permute(3, 0, 1, 2).float().div(127.5).sub(1).to(dev)
    seen, hooks = recon.watch_dtypes(vae.model)
    with torch.no_grad():
        z0, R["timing_s"]["encode"], R["peak_gib"]["encode"] = timed(dev, lambda: vae.encode([x])[0])
        y0, R["timing_s"]["decode_oracle"], R["peak_gib"]["decode"] = timed(dev, lambda: vae.decode([z0])[0])
    for h in hooks: h.remove()
    R["vae_checks"] = recon.verify(vae, vsd, vmeta["sha256"], x, z0, y0, seen); del vsd
    if not all(c["passed"] for c in R["vae_checks"].values()): raise SystemExit(f"VAE checks failed: {R['vae_checks']}")
    oracle = to_u8(y0); del x, y0
    np.save(os.path.join(a.out, "original.npy"), video); np.save(os.path.join(a.out, "oracle.npy"), oracle)
    R["clip"] = dict(scene=SCENE, preprocessing=pre, video=list(video.shape), latent=list(z0.shape), tokens=z0.shape[1] * (z0.shape[2] // 2) * (z0.shape[3] // 2),
                     latent_frames_to_video_frames={0: [0], **{j: list(range(4 * j - 3, 4 * j + 1)) for j in range(1, z0.shape[1])}},
                     oracle_vs_original_psnr=psnr(oracle, video))
    print(f"clip {tuple(video.shape)} -> latent {tuple(z0.shape)}, {R['clip']['tokens']} tokens; oracle PSNR vs original {R['clip']['oracle_vs_original_psnr']:.1f} dB", flush=True)

    # ---- 2. six single-step predictions ----
    dsha = sha256(a.dit)
    if dsha != DIT_SHA256: raise SystemExit(f"transformer weights {dsha[:16]}... are not the published file")
    (dit, R["timing_s"]["load_dit"], _) = timed(dev, lambda: load_dit(a.dit, dev))
    assert all(p.dtype == torch.float32 for p in dit.parameters()) and not any(m.training for m in dit.modules())
    ctx = text(a.neg, dev); seq = R["clip"]["tokens"]; P, X, V, E = {}, {}, {}, {}
    torch.cuda.reset_peak_memory_stats(); calls = []
    with torch.no_grad():
        for s in LEVELS:
            for k in SEEDS:
                e = noise(k, z0.shape, dev); xs = (1 - s) * z0 + s * e
                t = torch.tensor([float(int(s * 1000))], device=dev)               # the official scheduler passes int64 timesteps = sigma * 1000
                (v, dt, _) = timed(dev, lambda: dit([xs], t, [ctx], seq_len=seq)[0]); calls.append(dt)
                P[s, k], X[s, k], V[s, k], E[s, k] = xs - s * v, xs, v, e
    R["timing_s"]["transformer_calls"] = calls; R["peak_gib"]["transformer"] = torch.cuda.max_memory_allocated() / 2 ** 30
    R["dit"] = dict(sha256=dsha, precision="float32 weights (stored bfloat16) and activations; attention in float32 via PyTorch (official: bfloat16 FlashAttention)",
                    text="Wan's negative-prompt encoding as the only text; no classifier-free guidance; no prompt describing the scene")
    del dit; torch.cuda.empty_cache()

    # ---- conventions, read from the same six outputs (no extra calls) ----
    conv = {}
    for (s, k), v in V.items():
        xs, e = X[s, k], E[s, k]
        conv[f"s={s} seed={k}"] = dict(official_flow_z0=rel(xs - s * v, z0), official_flow_noise=rel(xs + (1 - s) * v, e),   # v = e - z0
                                       flipped_sign_z0=rel(xs + s * v, z0),                                                 # v = z0 - e
                                       noise_prediction_z0=rel((xs - s * v) / (1 - s), z0))                                 # v read as e
    R["convention_check"] = conv

    # ---- 3. latent errors vs ground truth, with the noisy-input baseline ----
    R["latent"] = {f"s={s} seed={k}": dict(overall=rel(P[s, k], z0), per_latent_frame=rel(P[s, k], z0, 1),
                                           noisy_input_overall=rel(X[s, k], z0), noisy_input_per_latent_frame=rel(X[s, k], z0, 1),
                                           finite=bool(torch.isfinite(P[s, k]).all()), range=[float(P[s, k].min()), float(P[s, k].max())]) for (s, k) in P}
    R["latent"]["seed_difference"] = {f"s={s}": rel(P[s, 0], P[s, 1]) for s in LEVELS}
    torch.save(dict(truth=z0.cpu(), predictions={f"s={s} seed={k}": p.cpu() for (s, k), p in P.items()}, levels=LEVELS, seeds=SEEDS), os.path.join(a.out, "latents.pt"))

    # ---- 4. decode predictions (and seed-0 noisy inputs, to show what the model was given); compare with the oracle ----
    M = object_model(video[0], (SEED_FRAC[0] * pre["scaled_size"][0] - pre["crop_left"], SEED_FRAC[1] * pre["scaled_size"][1]))
    if M is None: raise SystemExit("ball not found near the seed in the original's first frame")   # predictions are already saved
    To, mo = track(video, M); Toracle, _ = track(oracle, M)
    dec, R["pixels"], R["timing_s"]["decode_each"] = {}, {}, []
    with torch.no_grad():
        for (s, k), p in list(P.items()) + [((s, "noisy"), X[s, 0]) for s in LEVELS]:
            y, dt, pk = timed(dev, lambda: vae.decode([p])[0]); R["timing_s"]["decode_each"].append(dt); R["peak_gib"]["decode"] = max(R["peak_gib"]["decode"], pk)
            u = to_u8(y); name = f"pred_s{s}_seed{k}" if k != "noisy" else f"noisy_s{s}"; np.save(os.path.join(a.out, name + ".npy"), u); dec[s, k] = u
            Tp, _ = track(u, M)
            R["pixels"][name] = dict(psnr_vs_oracle=psnr(u, oracle), psnr_vs_oracle_per_frame=[psnr(u[t], oracle[t]) for t in range(len(u))],
                                     ball_psnr_vs_oracle_per_frame={t: (psnr(u[t], oracle[t], mo[t]) if mo[t] is not None else None) for t in EVENT},
                                     ball_centre_shift_px_vs_oracle={t: (None if np.isnan(Tp[t, 0]) or np.isnan(Toracle[t, 0]) else float(np.hypot(*(Tp[t, :2] - Toracle[t, :2])))) for t in EVENT})
    R["tracker_on_original"] = dict(found=int((~np.isnan(To[:, 0])).sum()), of=len(To), diameter_px=M["diameter"]) if M else None

    # ---- event crops: rows = frames 0-8; columns = original, oracle, predictions (seed 0) at each level ----
    side, z = 96, 2; cols = [("original", video), ("oracle", oracle)] + [(f"s={s} seed 0", dec[s, 0]) for s in LEVELS]; rows = []
    c = np.array(M["start"]) if M else np.array([video.shape[2] / 2, video.shape[1] / 2])
    for t in EVENT:
        if not np.isnan(To[t, 0]): c = To[t, :2]                                # last known centre if the tracker misses this frame
        x0, y0 = int(min(max(c[0] - side // 2, 0), video.shape[2] - side)), int(min(max(c[1] - side // 2, 0), video.shape[1] - side))
        tiles = [cv2.resize(v[t, y0:y0 + side, x0:x0 + side], (side * z, side * z), interpolation=cv2.INTER_NEAREST) for _, v in cols]
        row = np.hstack([np.pad(q, ((0, 0), (0, 4), (0, 0)), constant_values=255) for q in tiles])
        bar = np.full((20, row.shape[1], 3), 30, np.uint8); cv2.putText(bar, f"frame {t} ({t / 15:.2f} s)", (4, 14), 0, .5, (255, 255, 255), 1); rows.append(np.vstack([bar, row]))
    head = np.zeros((24, rows[0].shape[1], 3), np.uint8)
    for i, (n, _) in enumerate(cols): cv2.putText(head, n, (6 + i * (side * z + 4), 17), 0, .55, (255, 255, 255), 1)
    cv2.imwrite(os.path.join(a.out, "event_crops.png"), cv2.cvtColor(np.vstack([head, *rows]), cv2.COLOR_RGB2BGR))

    R["timing_s"]["total"] = time.perf_counter() - T0; R["memory_cap_gib"] = CAP_GIB
    json.dump(R, open(os.path.join(a.out, "pilot.json"), "w"), indent=1, default=str)
    print(json.dumps(dict(latent={k: round(v["overall"], 4) for k, v in R["latent"].items() if "overall" in v}, timing=R["timing_s"]["total"], peak=R["peak_gib"]), indent=1))


if __name__ == "__main__":
    main()
