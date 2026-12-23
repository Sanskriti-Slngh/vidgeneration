"""Few-step vs 50-step generation of the falling-ball scene (Wan 2.1 T2V 1.3B). Complete N-step schedules, not truncated 50-step runs.

    python fewstep_fall.py --dit <...> --vae <...>
    -> results_fewstep/n<N>/seed<k>/: gen.pt (final latent, every clean-latent estimate, sigmas, timesteps), generated.npy, gen.json
       results_fewstep/blind/<code>.png (all 12 videos incl. the existing 50-step ones, anonymised), blind_key.json, summary.json

Identical to gen_fall.py (the 50-step runs) except the number of steps: same prompt and negative embeddings, same initial noise
(CPU generator, same seed), official UniPC solver with the same shift 8, guidance 6, float32, 832x480, 17 frames.
The transformer is loaded once for all nine runs; the VAE only after it is freed. Runs are ordered 2-step for every seed, then 5, then 10,
so a time-out leaves complete sets of the cheapest configurations. Existing results are read, never written.
Noise check: the first model call (t=999) sees the same noisy latent in every schedule, so its clean-latent estimate must equal the saved
step-0 estimate of the 50-step run of the same seed.
"""
import argparse, json, os, random, time

import cv2
import numpy as np
import torch

import gen_fall as G                                   # imports the official solver first, then recon / step2_predict (order matters)
from gen_fall import FlowUniPCMultistepScheduler, recon, load_dit, sha256, DIT_SHA256, emb, rel, to_u8

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "results_fewstep"); OLD = os.path.join(HERE, "results_gen_fall")
NS, SEEDS = (2, 5, 10), (0, 1, 2); SHIFT, GUIDE, CAP_GIB = G.SHIFT, G.GUIDE, G.CAP_GIB
FRAMES = (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16)


def sharpness(v):        # mean variance of the Laplacian over frames (grey); reported, no threshold
    return float(np.mean([cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() for f in v]))


def generate(dit, ctx, ctx_null, shape, seq, seed, n, dev):
    lat = torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(dev)      # exactly as gen_fall.py
    sch = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False); sch.set_timesteps(n, device=dev, shift=SHIFT)
    X0 = {}; torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad():
        for i, t in enumerate(sch.timesteps):
            s = float(sch.sigmas[i]); tt = torch.stack([t])
            vc = dit([lat], tt, [ctx], seq_len=seq)[0]; vu = dit([lat], tt, [ctx_null], seq_len=seq)[0]
            v = vu + GUIDE * (vc - vu); X0[i] = (lat - s * v).cpu()
            lat = sch.step(v.unsqueeze(0), t, lat.unsqueeze(0), return_dict=False)[0].squeeze(0)
    torch.cuda.synchronize()
    return lat.float(), X0, time.perf_counter() - t0, [float(x) for x in sch.sigmas], [int(x) for x in sch.timesteps]


def sheet(v, path):
    sm = lambda f: cv2.resize(f, (416, 240), interpolation=cv2.INTER_AREA)
    rows = [np.hstack([np.pad(sm(v[t]), ((0, 3), (0, 3), (0, 0)), constant_values=255) for t in FRAMES[i:i + 4]]) for i in range(0, 12, 4)]
    img = np.vstack(rows)
    for j, t in enumerate(FRAMES): cv2.putText(img, f"frame {t}", (4 + (j % 4) * 419, 14 + (j // 4) * 243), 0, .45, (255, 255, 0), 1)
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def main():
    a = argparse.ArgumentParser(); a.add_argument("--dit", required=True); a.add_argument("--vae", required=True); a = a.parse_args(); dev = "cuda"
    os.makedirs(OUT, exist_ok=True); T0 = time.perf_counter(); S = dict(settings=dict(steps=NS, seeds=SEEDS, shift=SHIFT, guide=GUIDE, precision="float32, TF32 off",
                                                                                   size=[832, 480], frames=17, solver="official FlowUniPCMultistepScheduler"), runs={})
    torch.cuda.set_per_process_memory_fraction(CAP_GIB * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.deterministic = True
    shape = torch.load(os.path.join(HERE, "results_step2_pilot", "latents.pt"))["truth"].shape; truth = torch.load(os.path.join(HERE, "results_step2_pilot", "latents.pt"))["truth"]
    ctx, ctx_null = emb(os.path.join(HERE, "text", "fall_prompt.pt"), dev), emb(os.path.join(HERE, "text", "negative_fp32.pt"), dev)
    if sha256(a.dit) != DIT_SHA256: raise SystemExit("transformer weights are not the published file")
    dit = load_dit(a.dit, dev); seq = shape[1] * (shape[2] // 2) * (shape[3] // 2); S["dit_load_s"] = time.perf_counter() - T0
    old = {s: torch.load(os.path.join(OLD, f"seed{s}", "gen.pt")) for s in SEEDS}
    torch.cuda.reset_peak_memory_stats()
    for n in NS:
        for s in SEEDS:
            final, X0, secs, sig, ts = generate(dit, ctx, ctx_null, shape, seq, s, n, dev)
            d = os.path.join(OUT, f"n{n}", f"seed{s}"); os.makedirs(d, exist_ok=True)
            torch.save(dict(final=final.cpu(), x0hat=X0, sigmas=sig, timesteps=ts, seed=s, steps=n, shift=SHIFT, guide=GUIDE), os.path.join(d, "gen.pt"))
            noise_check = rel(X0[0], old[s]["x0hat"][0])        # same noise + same t=999 call -> same estimate
            S["runs"][f"n{n}_seed{s}"] = dict(steps=n, seed=s, model_calls=2 * n, transformer_s=round(secs, 1), sigmas=sig, timesteps=ts,
                                              noise_check_rel_diff_step0=noise_check, finite=bool(torch.isfinite(final).all()),
                                              vs_50step_same_seed=rel(final.cpu(), old[s]["final"]), vs_real=rel(final.cpu(), truth))
            print(f"{n} steps, seed {s}: {secs:.1f} s, noise check {noise_check:.2e}", flush=True)
            json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    S["peak_gib_transformer"] = torch.cuda.max_memory_allocated() / 2 ** 30; del dit; torch.cuda.empty_cache()

    vae, _, meta = recon.load_vae(a.vae, dev); assert meta["sha256"] == recon.EXPECTED_SHA256, "VAE hash mismatch"
    vids = {}
    with torch.no_grad():
        for n in NS:
            for s in SEEDS:
                d = os.path.join(OUT, f"n{n}", f"seed{s}"); v = to_u8(vae.decode([torch.load(os.path.join(d, "gen.pt"))["final"].to(dev)])[0])
                np.save(os.path.join(d, "generated.npy"), v); vids[(n, s)] = v
    for s in SEEDS: vids[(50, s)] = np.load(os.path.join(OLD, f"seed{s}", "generated.npy"))
    S["sharpness"] = {f"n{n}_seed{s}": sharpness(v) for (n, s), v in vids.items()}
    S["sharpness_oracle"] = sharpness(np.load(os.path.join(HERE, "results_step2_pilot", "oracle.npy")))
    S["transformer_s_50step"] = {s: json.load(open(os.path.join(OLD, f"seed{s}", "gen.json")))["timing_s"]["generation"] for s in SEEDS}

    # anonymised sheets for scoring: codes drawn at random; the key is written to a file and read only after scoring
    keys = list(vids); rng = random.Random(); rng.shuffle(keys); bd = os.path.join(OUT, "blind"); os.makedirs(bd, exist_ok=True); key = {}
    for i, k in enumerate(keys):
        code = f"V{i + 1:02d}"; key[code] = dict(steps=k[0], seed=k[1]); sheet(vids[k], os.path.join(bd, f"{code}.png"))
    json.dump(key, open(os.path.join(OUT, "blind_key.json"), "w"), indent=1)
    S["total_s"] = time.perf_counter() - T0; json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(f"done in {S['total_s']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
