"""PhaseLock (arXiv 2606.06361v2, Sec. 4 and Algorithm 1) on Wan 2.1 T2V 1.3B, falling-ball scene, seeds 0-2, plus a compute-matched unguided run.

    python phaselock_fall.py --dit <...> --vae <...>
    -> results_phaselock/{phaselock,matched52}/seed<k>/: gen.pt, generated.npy, gen.json ; blind/<code>.png, blind_key.json ; summary.json

PhaseLock as published (fixed parameters, no tuning):
  prior    z_few = output latent of a complete K_few = 2 step run from the same z_T (= results_fewstep/n2/seed<k>/gen.pt "final",
           produced by the same solver, prompt, guidance and precision); M_prior = z_few[:, 1:] - z_few[:, :-1] (latent frame differences)
  guidance K_full = 50 steps from the same z_T. After the solver step k, for k_start = 0 <= k < k_end = 25:
           G = M_prior - (z[:, 1:] - z[:, :-1]);  z[:, 1:] += lambda_k * G;  lambda_k = 0.05 * (1 - k / 25).  Frame 0 is not changed.
           No normalisation, no re-noising of the prior (paper, App. F.1.2 / Alg. 1).
  Everything else is identical to the 50-step baseline (gen_fall.py): official UniPC, shift 8, CFG 6, float32, 832x480, 17 frames.
Compute-matched unguided: one complete 52-step run (2 x 52 = 104 transformer calls = PhaseLock's 2 x 2 + 2 x 50).
Deviation from the paper, unavoidable: the paper evaluates image-to-video (frame 0 anchored by a real image); ours is text-to-video, so
frame 0 is generated too. The update itself does not use the image. Same Wan 2.1 VAE (latent scale) as the paper's Wan 2.1 model.
"""
import argparse, json, os, random, time

import numpy as np
import torch

import gen_fall as G
from gen_fall import FlowUniPCMultistepScheduler, recon, load_dit, sha256, DIT_SHA256, emb, rel, to_u8
from fewstep_fall import sharpness, sheet

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "results_phaselock")
OLD, FEW = os.path.join(HERE, "results_gen_fall"), os.path.join(HERE, "results_fewstep")
SEEDS = (0, 1, 2); K_FULL, K_FEW, LAMBDA0, K_START, K_END = 50, 2, 0.05, 0, 25; MATCHED = K_FULL + K_FEW
SAVE = (0, 10, 20, 24, 25, 30, 40, 49)


def lam(k): return LAMBDA0 * (1 - (k - K_START) / (K_END - K_START)) if K_START <= k < K_END else 0.0


def run(dit, ctx, ctx_null, shape, seq, seed, n, dev, prior=None):
    lat = torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(dev)
    sch = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False); sch.set_timesteps(n, device=dev, shift=G.SHIFT)
    X0, log = {}, []; torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad():
        for k, t in enumerate(sch.timesteps):
            s = float(sch.sigmas[k]); tt = torch.stack([t])
            vc = dit([lat], tt, [ctx], seq_len=seq)[0]; vu = dit([lat], tt, [ctx_null], seq_len=seq)[0]
            v = vu + G.GUIDE * (vc - vu)
            if k in SAVE or k == n - 1: X0[k] = (lat - s * v).cpu()
            lat = sch.step(v.unsqueeze(0), t, lat.unsqueeze(0), return_dict=False)[0].squeeze(0)
            if prior is not None and lam(k) > 0:
                M = lat[:, 1:] - lat[:, :-1]; Gk = prior - M
                log.append(dict(step=k, lam=lam(k), delta_rel=float(Gk.norm() / M.norm()), applied_rel=float(lam(k) * Gk.norm() / lat[:, 1:].norm())))
                lat[:, 1:] = lat[:, 1:] + lam(k) * Gk
    torch.cuda.synchronize()
    return lat.float(), X0, time.perf_counter() - t0, log


def main():
    a = argparse.ArgumentParser(); a.add_argument("--dit", required=True); a.add_argument("--vae", required=True); a = a.parse_args(); dev = "cuda"
    os.makedirs(OUT, exist_ok=True); T0 = time.perf_counter()
    torch.cuda.set_per_process_memory_fraction(G.CAP_GIB * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.deterministic = True
    truth = torch.load(os.path.join(HERE, "results_step2_pilot", "latents.pt"))["truth"]; shape = truth.shape
    ctx, ctx_null = emb(os.path.join(HERE, "text", "fall_prompt.pt"), dev), emb(os.path.join(HERE, "text", "negative_fp32.pt"), dev)
    S = dict(paper="arXiv 2606.06361v2", params=dict(K_full=K_FULL, K_few=K_FEW, lambda0=LAMBDA0, k_start=K_START, k_end=K_END, normalised=False),
             base=dict(shift=G.SHIFT, guide=G.GUIDE, precision="float32, TF32 off", size=[832, 480], frames=17), runs={}, checks={})
    if sha256(a.dit) != DIT_SHA256: raise SystemExit("transformer weights are not the published file")
    dit = load_dit(a.dit, dev); seq = shape[1] * (shape[2] // 2) * (shape[3] // 2)
    old = {s: torch.load(os.path.join(OLD, f"seed{s}", "gen.pt")) for s in SEEDS}
    few = {s: torch.load(os.path.join(FEW, "n2", f"seed{s}", "gen.pt")) for s in SEEDS}
    for s in SEEDS:                                   # the prior must be the 2-step run of this seed with the same settings
        assert few[s]["steps"] == K_FEW and few[s]["seed"] == s and few[s]["shift"] == G.SHIFT and few[s]["guide"] == G.GUIDE
    torch.cuda.reset_peak_memory_stats(); fewsum = json.load(open(os.path.join(FEW, "summary.json")))
    for name, n in (("phaselock", K_FULL), ("matched52", MATCHED)):
        for s in SEEDS:
            z = few[s]["final"].to(dev); prior = (z[:, 1:] - z[:, :-1]) if name == "phaselock" else None
            final, X0, secs, log = run(dit, ctx, ctx_null, shape, seq, s, n, dev, prior)
            d = os.path.join(OUT, name, f"seed{s}"); os.makedirs(d, exist_ok=True)
            torch.save(dict(final=final.cpu(), x0hat=X0, seed=s, steps=n, guidance_log=log), os.path.join(d, "gen.pt"))
            noise = rel(X0[0], old[s]["x0hat"][0]); ok = bool(torch.isfinite(final).all())
            prior_s = fewsum["runs"][f"n2_seed{s}"]["transformer_s"] if name == "phaselock" else 0.0
            S["runs"][f"{name}_seed{s}"] = dict(steps=n, calls=2 * n + (2 * K_FEW if name == "phaselock" else 0), transformer_s=round(secs + prior_s, 1),
                                                 transformer_s_without_prior=round(secs, 1), noise_check=noise, finite=ok, guidance_log=log,
                                                 vs_50step=rel(final.cpu(), old[s]["final"]), vs_real=rel(final.cpu(), truth))
            json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
            print(f"{name} seed {s}: {secs:.0f} s, noise check {noise:.2e}, finite {ok}", flush=True)
            if noise > 1e-4 or not ok: raise SystemExit(f"technical validation failed: {name} seed {s}")
    S["peak_gib_transformer"] = torch.cuda.max_memory_allocated() / 2 ** 30; del dit; torch.cuda.empty_cache()

    vae, _, meta = recon.load_vae(a.vae, dev); assert meta["sha256"] == recon.EXPECTED_SHA256, "VAE hash mismatch"
    vids = {}
    with torch.no_grad():
        for name in ("phaselock", "matched52"):
            for s in SEEDS:
                d = os.path.join(OUT, name, f"seed{s}"); v = to_u8(vae.decode([torch.load(os.path.join(d, "gen.pt"))["final"].to(dev)])[0])
                np.save(os.path.join(d, "generated.npy"), v); vids[(name, s)] = v
    S["sharpness"] = {f"{n}_seed{s}": sharpness(v) for (n, s), v in vids.items()}
    keys = list(vids); random.Random().shuffle(keys); bd = os.path.join(OUT, "blind"); os.makedirs(bd, exist_ok=True); key = {}
    for i, k in enumerate(keys):
        code = f"P{i + 1:02d}"; key[code] = dict(method=k[0], seed=k[1]); sheet(vids[k], os.path.join(bd, f"{code}.png"))
    json.dump(key, open(os.path.join(OUT, "blind_key.json"), "w"), indent=1)
    S["total_s"] = time.perf_counter() - T0; json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(f"done in {S['total_s']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
