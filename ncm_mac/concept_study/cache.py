"""Build the cached data every experiment reads (one pass of the frozen tokenizers; no training) -> concept_study/cache/*.npz."""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import CTX, HERE, ROOT, determined, entropy_nats, simulate
from common import DEV
from share_gpu import should_yield
from train_gen import load_tok

dev = torch.device("cpu") if should_yield() else DEV  # leave the GPU alone while another job's model is loaded
CTRL = [(t * 64 + h * 8 + w) for t in (1, 4, 6, 9) for h in (1, 4, 6) for w in (1, 4, 6)]
OUT = os.path.join(HERE, "cache")


@torch.no_grad()
def encode(video, joint, single, bs=64):
    zc, z, codes, ctrl = [], [], [], []
    for i in range(0, len(video), bs):
        x = torch.from_numpy(video[i:i + bs]).to(dev)
        zc.append(joint.encode_latent(x[:, :CTX]).cpu()); f = joint.encode_latent(x[:, CTX:])
        z.append(f.cpu()); codes.append(torch.cat(joint.vq.encode(f), 1).cpu().short())
        ctrl.append(single.encode_codes(x[:, CTX:])[0][:, CTRL].cpu().short())
    return torch.cat(zc), torch.cat(z), torch.cat(codes), torch.cat(ctrl)


def main():
    os.makedirs(OUT, exist_ok=True)
    joint, single = (load_tok(os.path.join(ROOT, "runs", t), dev) for t in ("tok_joint", "tok_single"))
    t0, basis = time.time(), None
    for name, seed, n, train in (("fit", 90001, 6000, True), ("test", 777001, 512, False)):
        s = simulate(seed, n, train)
        zc, z, codes, ctrl = encode(s["video"], joint, single)
        if basis is None:  # principal directions of the latent channels, from the fitting videos only
            v = z[:1500].transpose(0, 1).flatten(1).double()
            mu = v.mean(1); ev, U = torch.linalg.eigh(torch.cov(v)); ev, U = ev.flip(0), U.flip(1)
            scale = ev.mean().sqrt()  # one number: the 64 channels have mean variance 1 after scaling
            basis = dict(mu=mu.float().numpy(), U=U.float().numpy(), scale=float(scale), var=(ev / scale ** 2).float().numpy())
            np.savez(os.path.join(OUT, "basis.npz"), **basis)
        proj = lambda a: (torch.einsum("ncthw,ck->nthwk", a - mu.float().view(1, -1, 1, 1, 1), U.float()) / scale).numpy().astype(np.float16)
        np.savez(os.path.join(OUT, name + ".npz"), ctx=proj(zc), z=proj(z), codes=codes.numpy(), ctrl=ctrl.numpy(), pos=s["pos"].astype(np.int8), labels=s["labels"].astype(np.int8),
                 before4=s["before4"], det=determined(s["before4"]), entropy=entropy_nats(s["before4"]), video=(s["video"] * 255).round().astype(np.uint8), glyphs=s["glyphs"])
        print(name, n, "videos", round(time.time() - t0), "s, device", dev, flush=True)
    # how many latent directions matter? (a property of the tokenizer, used only to size the tiny networks)
    var = torch.from_numpy(basis["var"])
    U, m = torch.from_numpy(basis["U"]).to(dev), torch.from_numpy(basis["mu"]).to(dev).view(1, -1, 1, 1, 1)
    x = torch.from_numpy(s["video"][:128]).to(dev)
    with torch.no_grad():
        f = joint.encode_latent(x[:, CTX:])
        psnr = lambda lat: round((-10 * torch.log10((joint.decode_latent(lat) - x[:, CTX:]).pow(2).mean((1, 2, 3)))).mean().item(), 2)
        q = joint.vq.cumulative(joint.vq.encode(f))[-1]
        print("PSNR: quantized", psnr(q), "| continuous", psnr(f), "| top r directions", {r: psnr(torch.einsum("ck,ek,ncthw->nethw", U[:, :r], U[:, :r], f - m) + m) for r in (4, 8, 12, 16, 24, 32)})
        print("variance kept", {r: round((var[:r].sum() / var.sum()).item(), 4) for r in (4, 8, 12, 16, 24, 32)}, "| quantization error per channel:", round(((q - f).pow(2).mean() / basis["scale"] ** 2).item(), 4))


if __name__ == "__main__":
    main()
