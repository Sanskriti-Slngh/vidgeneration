"""One complete Wan 2.1 1.3B text-to-video generation of the falling-ball scene, from random noise, compared with the real clip's latent.

    python gen_fall.py --dit <wan2.1_t2v_1.3B_bf16.safetensors> --vae <wan_2.1_vae.safetensors> [--seed 0]

Same size, duration and latent normalisation as the ground truth (results_step2_pilot): 832x480, 17 frames, latent (16, 5, 60, 104).
Sampling as the official text2video.py (commit 9737cba): official UniPC solver (fm_solvers_unipc.py), 50 steps, shift 8, classifier-free
guidance 6 with Wan's negative prompt; text = text/fall_prompt.pt (official umT5-XXL, float32). Transformer and activations in float32.
Saved before decoding: the final latent, and the clean-latent estimate z0_hat = x - sigma * v (guided velocity) at SAVE_STEPS.

Comparison, kept apart on purpose:
  raw latent distance   generated vs ground truth, overall and per latent frame, next to the distance between the ground truth and
                        two other physically valid real outcomes (the same recording mirrored, and started 2 frames later), encoded
                        the same way. A generation from random noise has no reason to match the real clip pixel for pixel.
  generation failures   judged on the generated video itself with the existing colour tracker (ball colour from the original):
                        does the ball persist, keep its size, move without jumps, fall, land and come to rest; listed as flags
                        for review, not as verdicts.
-> results_gen_fall/: gen.pt, generated.npy, x0hat_step<k>.npy, references, gen.json, frames.png, x0hat.png
"""
import argparse, json, os, sys, time

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "third_party"))
from wan.fm_solvers_unipc import FlowUniPCMultistepScheduler   # official solver, unchanged; imported first, with the real diffusers
import recon
from measure import components, lab, object_model, track, event_frame
from step2_predict import DIT_SHA256, load_dit, sha256   # official WanModel (unchanged), PyTorch attention; stubs diffusers for model.py

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS, SHIFT, GUIDE = 50, 8.0, 6.0          # 1.3B values used in the pilot (official defaults: 50 steps, shift 5, guidance 5)
SAVE_STEPS = (0, 10, 20, 30, 35, 40, 43, 45, 47, 48, 49)   # clean-latent estimates kept (sigma 1.0 ... 0.14 with shift 8)
DECODE_STEPS = (40, 45)                     # decoded: sigma 0.67 and 0.47, where the layout forms
CAP_GIB = 20


def rel(a, b, per_frame=False):
    if not per_frame: return float((a - b).norm() / b.norm())
    return ((a - b).transpose(0, 1).flatten(1).norm(dim=1) / b.transpose(0, 1).flatten(1).norm(dim=1)).tolist()


def to_u8(y): return y.add(1).mul(127.5).round().clamp(0, 255).byte().permute(1, 2, 3, 0).cpu().numpy()


def emb(path, dev): return torch.load(path, map_location="cpu")["embedding"].float().to(dev)


def ball_track(video, M):
    """existing colour tracker; start = largest ball-coloured region in this video's first frame (the ball need not be where it is in the real clip)"""
    c = components(lab(video[0]), np.array(M["colour"], np.float32), M["threshold"], M["area"] / 5)
    if not c: return None, None
    start = max(c, key=lambda k: k[1])[0]
    return track(video, dict(M, start=start.tolist()))


def motion_summary(T, d):
    """descriptive physics of one track (pixels, frames). Flags are for review, not verdicts."""
    ok = ~np.isnan(T[:, 0]); n = len(T)
    if ok.sum() < 3: return dict(found=int(ok.sum()), of=n, flags=["ball not followed in at least 3 frames"])
    P = T[:, :2]; step = np.hypot(*np.diff(P, axis=0).T); area = T[:, 2]
    rest = [t for t in range(n - 6, n) if ok[t]]
    s = dict(found=int(ok.sum()), of=n, y=[None if np.isnan(v) else round(float(v), 1) for v in P[:, 1]],
             max_step_diameters=float(np.nanmax(step) / d), lowest_point_frame=int(np.nanargmax(P[:, 1])), event_frame=event_frame(T),
             area_ratio_min_max=[float(np.nanmin(area) / np.nanmedian(area)), float(np.nanmax(area) / np.nanmedian(area))],
             drift_last_6_frames_px=float(np.hypot(*(P[rest[-1]] - P[rest[0]]))) if len(rest) > 1 else None)
    f = []
    if ok.mean() < 1: f.append(f"ball not found in frames {[int(t) for t in np.nonzero(~ok)[0]]}")
    if s["max_step_diameters"] > 1.5: f.append(f"jump of {s['max_step_diameters']:.1f} diameters in one frame")
    if s["area_ratio_min_max"][0] < .7 or s["area_ratio_min_max"][1] > 1.3: f.append(f"size changes {s['area_ratio_min_max'][0]:.2f}-{s['area_ratio_min_max'][1]:.2f} of median")
    if s["drift_last_6_frames_px"] is not None and s["drift_last_6_frames_px"] > .25 * d: f.append("still moving at the end")
    s["flags"] = f; return s


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dit", required=True); a.add_argument("--vae", required=True); a.add_argument("--seed", type=int, default=0)
    a.add_argument("--truth", default=os.path.join(HERE, "results_step2_pilot")); a.add_argument("--text", default=os.path.join(HERE, "text"))
    a.add_argument("--videos", required=True); a.add_argument("--out", default=os.path.join(HERE, "results_gen_fall")); a = a.parse_args()
    dev = "cuda"; os.makedirs(a.out, exist_ok=True); T0 = time.perf_counter(); R = dict(timing_s={}, peak_gib={}, seed=a.seed)
    torch.cuda.set_per_process_memory_fraction(CAP_GIB * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.deterministic = True

    truth = torch.load(os.path.join(a.truth, "latents.pt"))["truth"].to(dev)               # (16, 5, 60, 104), normalised as Wan expects
    original, oracle = np.load(os.path.join(a.truth, "original.npy")), np.load(os.path.join(a.truth, "oracle.npy"))
    ctx, ctx_null = emb(os.path.join(a.text, "fall_prompt.pt"), dev), emb(os.path.join(a.text, "negative_fp32.pt"), dev)
    R["text"] = json.load(open(os.path.join(a.text, "encode_text.json"), encoding="utf-8"))["prompt"]

    # ---- generation (text encoder is not loaded in this process) ----
    if sha256(a.dit) != DIT_SHA256: raise SystemExit("transformer weights are not the published file")
    dit = load_dit(a.dit, dev); seq = truth.shape[1] * (truth.shape[2] // 2) * (truth.shape[3] // 2)
    g = torch.Generator().manual_seed(a.seed)
    lat = torch.randn(truth.shape, generator=g).to(dev)        # drawn on the CPU (official: on the GPU), so the run is reproducible anywhere
    sch = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False); sch.set_timesteps(STEPS, device=dev, shift=SHIFT)
    X0, steps = {}, []; torch.cuda.reset_peak_memory_stats(); tg = time.perf_counter()
    with torch.no_grad():
        for i, t in enumerate(sch.timesteps):
            s = float(sch.sigmas[i]); assert int(t) == int(s * 1000)
            tt = torch.stack([t])
            vc = dit([lat], tt, [ctx], seq_len=seq)[0]; vu = dit([lat], tt, [ctx_null], seq_len=seq)[0]
            v = vu + GUIDE * (vc - vu)
            x0 = lat - s * v                                        # the solver's own clean-latent estimate (flow prediction)
            steps.append(dict(step=i, t=int(t), sigma=s, x0hat_vs_truth=rel(x0, truth), cond_minus_uncond=rel(vc, vu)))
            if i in SAVE_STEPS or i in DECODE_STEPS: X0[i] = x0.cpu()
            lat = sch.step(v.unsqueeze(0), t, lat.unsqueeze(0), return_dict=False)[0].squeeze(0)
    R["timing_s"]["generation"] = time.perf_counter() - tg; R["peak_gib"]["transformer"] = torch.cuda.max_memory_allocated() / 2 ** 30
    final = lat.float(); R["steps"] = steps
    for i, st in enumerate(steps):
        if i in X0: st["x0hat_vs_final"] = rel(X0[i].to(dev), final)
    torch.save(dict(final=final.cpu(), x0hat=X0, sigmas=[st["sigma"] for st in steps], timesteps=[st["t"] for st in steps], seed=a.seed,
                    steps=STEPS, shift=SHIFT, guide=GUIDE), os.path.join(a.out, "gen.pt"))     # saved before any decoding
    del dit; torch.cuda.empty_cache()

    # ---- references: two other physically valid real outcomes, encoded like the truth ----
    vae, _, vmeta = recon.load_vae(a.vae, dev)
    recon.FRAMES, recon.STRIDE, recon.H, recon.W = 19, 2, 480, 832          # 19 frames read, to take frames 2..18 for the shifted reference
    v19, _ = recon.read_clip(os.path.join(a.videos, "ball-and-block-fall", "REAL_take_1__center__0.mp4"))
    assert np.array_equal(v19[:17], original), "reference clip does not start where the ground truth does"
    enc = lambda v: vae.encode([torch.from_numpy(np.ascontiguousarray(v)).permute(3, 0, 1, 2).float().div(127.5).sub(1).to(dev)])[0]
    with torch.no_grad(): ref = {"mirrored": enc(original[:, :, ::-1]), "started 2 frames (0.13 s) later": enc(v19[2:])}
    R["latent"] = dict(generated_vs_truth=rel(final, truth), generated_vs_truth_per_frame=rel(final, truth, True),
                       references_vs_truth={k: rel(r, truth) for k, r in ref.items()}, references_vs_truth_per_frame={k: rel(r, truth, True) for k, r in ref.items()},
                       statistics=dict(truth_mean=float(truth.mean()), truth_std=float(truth.std()), generated_mean=float(final.mean()), generated_std=float(final.std()),
                                       channel_std_ratio=(final.std((1, 2, 3)) / truth.std((1, 2, 3))).tolist()),
                       finite=bool(torch.isfinite(final).all()))

    # ---- decode the generated latent and two clean-latent estimates ----
    torch.cuda.reset_peak_memory_stats(); td = time.perf_counter()
    with torch.no_grad():
        gen = to_u8(vae.decode([final])[0]); np.save(os.path.join(a.out, "generated.npy"), gen)
        xd = {k: to_u8(vae.decode([X0[k].to(dev)])[0]) for k in DECODE_STEPS}
    for k, v in xd.items(): np.save(os.path.join(a.out, f"x0hat_step{k}.npy"), v)
    R["timing_s"]["decode"] = time.perf_counter() - td; R["peak_gib"]["decode"] = torch.cuda.max_memory_allocated() / 2 ** 30

    # ---- physical description of each video, same tracker and ball colour (from the original) ----
    pre = json.load(open(os.path.join(a.truth, "pilot.json")))["clip"]["preprocessing"]
    M = object_model(original[0], (.28 * pre["scaled_size"][0] - pre["crop_left"], .27 * pre["scaled_size"][1]))
    R["physics"] = {}
    for name, v in (("original", original), ("oracle", oracle), ("generated", gen)):
        T, _ = ball_track(v, M) if M else (None, None)
        R["physics"][name] = motion_summary(T, M["diameter"]) if T is not None else dict(flags=["no ball-coloured region in the first frame"])

    # ---- pictures ----
    small = lambda f: cv2.resize(f, (416, 240), interpolation=cv2.INTER_AREA)
    rows = []
    for t in (0, 1, 2, 3, 4, 6, 8, 12, 16):
        r = np.hstack([np.pad(small(v[t]), ((0, 0), (0, 4), (0, 0)), constant_values=255) for v in (original, oracle, gen)])
        cv2.putText(r, f"t={t}", (4, 16), 0, .5, (255, 255, 0), 1); rows.append(r)
    head = np.zeros((22, rows[0].shape[1], 3), np.uint8)
    for i, n in enumerate(("original", "oracle (real latent, decoded)", f"generated, seed {a.seed}")): cv2.putText(head, n, (6 + i * 420, 16), 0, .5, (255, 255, 255), 1)
    cv2.imwrite(os.path.join(a.out, "frames.png"), cv2.cvtColor(np.vstack([head, *rows]), cv2.COLOR_RGB2BGR))
    rows = [np.hstack([np.pad(small(v[t]), ((0, 0), (0, 4), (0, 0)), constant_values=255) for v in (xd[DECODE_STEPS[0]], xd[DECODE_STEPS[1]], gen)]) for t in (0, 8, 16)]
    cv2.imwrite(os.path.join(a.out, "x0hat.png"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))

    R["settings"] = dict(size=[832, 480], frames=17, fps=15, steps=STEPS, shift=SHIFT, guide=GUIDE, solver="official FlowUniPCMultistepScheduler",
                         precision="float32 transformer and VAE; text encoder float32 on CPU (official: bfloat16)", vae_sha256=vmeta["sha256"])
    R["timing_s"]["total"] = time.perf_counter() - T0
    json.dump(R, open(os.path.join(a.out, "gen.json"), "w"), indent=1, default=str)
    print(json.dumps(dict(latent=R["latent"]["generated_vs_truth"], references=R["latent"]["references_vs_truth"],
                          flags={k: v["flags"] for k, v in R["physics"].items()}, timing=R["timing_s"], peak=R["peak_gib"]), indent=1))


if __name__ == "__main__":
    main()
