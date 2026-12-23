"""Decode every saved clean-latent estimate (z0_hat = x - sigma * v) of the generation batch with the VAE only. The transformer is not run.

    python decode_x0hat.py --vae <wan_2.1_vae.safetensors>
    -> results_gen_fall/seed<k>/x0hat_all/step<NN>.npy (17, 480, 832, 3) uint8, sheet.png (rows: steps, columns: frames), decode.json

Same VAE, wrapper, float32 and 20 GiB cap as gen_fall.py; existing outputs are not touched.
"""
import argparse, json, os, sys, time

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "third_party"))
import recon

D = os.path.join(HERE, "results_gen_fall"); FRAMES = (0, 1, 2, 3, 4, 6, 8, 10, 12, 14, 16); CAP_GIB = 20


def to_u8(y): return y.add(1).mul(127.5).round().clamp(0, 255).byte().permute(1, 2, 3, 0).cpu().numpy()


def sheet(vids, labels, path):
    sm = lambda f: cv2.resize(f, (208, 120), interpolation=cv2.INTER_AREA); rows = []
    for v, lab in zip(vids, labels):
        r = np.hstack([np.pad(sm(v[t]), ((0, 2), (0, 2), (0, 0)), constant_values=255) for t in FRAMES])
        r = np.hstack([np.full((r.shape[0], 120, 3), 0, np.uint8), r]); cv2.putText(r, lab, (4, 60), 0, .4, (255, 255, 0), 1); rows.append(r)
    head = np.zeros((18, rows[0].shape[1], 3), np.uint8)
    for i, t in enumerate(FRAMES): cv2.putText(head, f"frame {t}", (124 + i * 210, 13), 0, .4, (255, 255, 255), 1)
    cv2.imwrite(path, cv2.cvtColor(np.vstack([head, *rows]), cv2.COLOR_RGB2BGR))


def main():
    p = argparse.ArgumentParser(); p.add_argument("--vae", required=True); a = p.parse_args(); dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(CAP_GIB * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.deterministic = True
    vae, _, meta = recon.load_vae(a.vae, dev); assert meta["sha256"] == recon.EXPECTED_SHA256, "VAE hash mismatch"
    for s in (0, 1, 2):
        G = torch.load(os.path.join(D, f"seed{s}", "gen.pt")); out = os.path.join(D, f"seed{s}", "x0hat_all"); os.makedirs(out, exist_ok=True)
        steps = sorted(G["x0hat"]); sig = dict(zip(range(len(G["sigmas"])), G["sigmas"])); vids, labs, rec = [], [], {}; t0 = time.perf_counter()
        with torch.no_grad():
            for k in steps:
                v = to_u8(vae.decode([G["x0hat"][k].float().to(dev)])[0]); np.save(os.path.join(out, f"step{k:02d}.npy"), v)
                vids.append(v); labs.append(f"step {k} s={sig[k]:.2f}")
            fin = to_u8(vae.decode([G["final"].float().to(dev)])[0])
        prev = np.load(os.path.join(D, f"seed{s}", "generated.npy"))
        rec = dict(steps=steps, sigmas=[sig[k] for k in steps], final_decode_identical_to_saved=bool((fin == prev).all()),
                   seconds=round(time.perf_counter() - t0, 1), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
        vids.append(fin); labs.append("final")
        sheet(vids, labs, os.path.join(out, "sheet.png")); json.dump(rec, open(os.path.join(out, "decode.json"), "w"), indent=1)
        print(f"seed {s}: {rec}", flush=True)


if __name__ == "__main__":
    main()
