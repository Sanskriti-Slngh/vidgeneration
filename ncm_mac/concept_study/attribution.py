"""Q4: where do fine-level errors come from? Q3 (part): do the codes identify the future? Inference only, existing checkpoint. -> results/q4.json"""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import CTX, HERE, ROOT, determined, entropy_nats, futures, simulate
from common import DEV, amp
from data import DIGIT, IMG
from share_gpu import should_yield
from train_gen import load_gen

dev = torch.device("cpu") if should_yield() else DEV
g, tok, _ = load_gen(os.path.join(ROOT, "runs", "gen_ncm_10k"), dev)
vq, scale = tok.vq, float(np.load(os.path.join(HERE, "cache", "basis.npz"))["scale"])
rng, res = np.random.default_rng(0), {}


def boot(f, n, B=2000):
    b = [f(rng.integers(0, n, n)) for _ in range(B)]
    return [round(float(v), 4) for v in (f(np.arange(n)), *np.percentile(b, [2.5, 97.5]))]


def batches(*a, bs=32):
    return [tuple(x[i:i + bs] for x in a) for i in range(0, len(a[0]), bs)]


torch.manual_seed(0)
with torch.no_grad():
    # --- intrinsic uncertainty against the model's loss, 512 new videos
    te = np.load(os.path.join(HERE, "cache", "test.npz"))
    v, codes = torch.from_numpy(te["video"].astype(np.float32) / 255), torch.from_numpy(te["codes"].astype(np.int64))
    nll = []
    for x, c in batches(v, codes):
        x, cs = x.to(dev), list(c.to(dev).split(vq.lens, 1))
        z_ctx, zh = tok.encode_latent(x[:, :CTX]), vq.cumulative(cs)
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            _, pkv = g.tf(g.prefix(z_ctx, g.pos)); row = []
            for k in range(8):
                h, _ = g.tf(g.level_inputs(tok, k, zh[k - 1] if k else None, len(x)), past=pkv)
                row.append(torch.nn.functional.cross_entropy(g.heads[k](h).float().transpose(1, 2), cs[k], reduction="none").sum(1))
        nll.append(torch.stack(row, 1).cpu())
    nll = torch.cat(nll).numpy()
    np.savez(os.path.join(HERE, "results", "ncm_nll_test.npz"), nll=nll, entropy=te["entropy"])
    res["true_entropy_nats"] = boot(lambda i: te["entropy"][i].mean(), 512)
    res["ncm_loss_nats_total"] = boot(lambda i: nll[i].sum(1).mean(), 512)
    res["ncm_loss_nats_per_level"] = [round(float(a), 1) for a in nll.mean(0)]
    res["ncm_loss_nats_levels_0_2"] = boot(lambda i: nll[i, :3].sum(1).mean(), 512)
    print({k: res[k] for k in res}, flush=True)

    # --- are the codes themselves stable? (given the true coarser levels, as in the model's loss)
    n, R = 64, 32
    x = v[:n, CTX:].to(dev); c0 = list(codes[:n].to(dev).split(vq.lens, 1)); zh = [torch.zeros_like(tok.encode_latent(x))] + vq.cumulative(c0)
    counts = [torch.zeros(n, l, vq.vocab[0]) for l in vq.lens]
    for r in range(R):
        z = tok.encode_latent((x + 0.02 * torch.randn_like(x)).clamp(0, 1))
        for k in range(8):
            f = vq.to_level_grid(z - zh[k], k).reshape(-1, vq.d)
            counts[k].scatter_add_(2, vq._nearest(f, vq.cb(k)).view(n, -1, 1).cpu(), torch.ones(n, vq.lens[k], 1))
    same = [(c.gather(2, a.cpu()[..., None])[..., 0] / R).mean(1).numpy() for c, a in zip(counts, c0)]
    ent = []
    for c in counts:
        p = c / R; e = -(p * p.clamp_min(1e-9).log()).sum(2) + ((c > 0).sum(2) - 1) / (2 * R)  # Miller-Madow correction
        ent.append(e.mean(1).numpy())
    res["codes_unchanged_after_2pct_noise"] = [boot(lambda i, a=a: a[i].mean(), n) for a in same]
    res["entropy_from_2pct_noise_nats_per_code"] = [boot(lambda i, a=a: a[i].mean(), n) for a in ent]
    per_code = nll.mean(0) / np.array(vq.lens)
    res["ncm_loss_nats_per_code"] = [round(float(a), 3) for a in per_code]
    fine = slice(3, 8); w = np.array(vq.lens)[fine]
    res["share_of_fine_loss_explained_by_instability"] = round(float((np.array([e.mean() for e in ent])[fine] * w).sum() / (per_code[fine] * w).sum()), 4)
    print({k: res[k] for k in list(res)[4:]}, flush=True)

    # --- videos whose future is completely fixed by the context: every error is the model's own
    keep, seed = [], 500000
    while sum(len(a["video"]) for a in keep) < 256:
        s = simulate(seed, 2000, False); d = determined(s["before4"]).all((1, 2)); seed += 1
        keep.append({k: a[d] for k, a in s.items()})
    vd = torch.from_numpy(np.concatenate([a["video"] for a in keep])[:256])
    E = {k: [] for k in ("quantization", "true concept, soft fine", "own concept, soft fine", "true concept, sampled fine", "own concept, sampled fine", "true concept, no fine levels", "fully soft")}
    px = {k: [] for k in ("model error", "random error, same size", "random error, same size and channel spread")}
    acc = []
    for (x,) in batches(vd):
        x = x.to(dev); z_ctx, z = tok.encode_latent(x[:, :CTX]), tok.encode_latent(x[:, CTX:]); cs = vq.encode(z); zq = vq.cumulative(cs)
        def gen(levels, oracle):
            with torch.autocast(dev.type, dtype=torch.bfloat16):
                return g.generate(tok, z_ctx, random_levels=levels, oracle=cs, oracle_levels=oracle)
        outs = {"quantization": zq[-1], "true concept, no fine levels": zq[2], "true concept, soft fine": gen([0, 1, 2], 3)[1], "true concept, sampled fine": gen(list(range(8)), 3)[1],
                "own concept, sampled fine": gen(list(range(8)), 0)[1], "fully soft": gen([], 0)[1]}
        own, outs["own concept, soft fine"] = gen([0, 1, 2], 0)
        acc.append(torch.stack([(a == b).float().mean(1) for a, b in zip(own[:3], cs[:3])], 1).cpu())
        for k, o in outs.items():
            E[k].append(((o.float() - z).pow(2).mean((1, 2, 3, 4)) / scale ** 2).cpu())
        base, dl = tok.decode_latent(z), outs["true concept, sampled fine"].float() - z
        size = dl.flatten(1).norm(dim=1).view(-1, 1, 1, 1, 1); iso = torch.randn_like(dl); ch = torch.randn_like(dl) * dl.pow(2).mean((2, 3, 4), keepdim=True).sqrt()
        for k, e in zip(px, (dl, iso * size / iso.flatten(1).norm(dim=1).view(-1, 1, 1, 1, 1), ch * size / ch.flatten(1).norm(dim=1).view(-1, 1, 1, 1, 1))):
            px[k].append((tok.decode_latent(z + e) - base).pow(2).mean((1, 2, 3)).cpu())
    E, px = ({k: torch.cat(a).numpy() for k, a in d.items()} for d in (E, px))
    n = len(vd)
    res["latent_error_fixed_futures"] = {k: boot(lambda i, a=a: a[i].mean(), n) for k, a in E.items()}
    for fine in ("soft", "sampled"):
        a, b, q = E[f"true concept, {fine} fine"], E[f"own concept, {fine} fine"], E["quantization"]
        res[f"share_from_conditional_prediction_{fine}"] = boot(lambda i: (a[i] - q[i]).mean() / (b[i] - q[i]).mean(), n)
    res["own_concept_code_accuracy_L0_L1_L2"] = [round(v, 3) for v in torch.cat(acc).mean(0).tolist()]
    p, r1, r2 = (px[k] for k in px)
    res["decoder_sensitivity_vs_random"] = boot(lambda i: p[i].mean() / r1[i].mean(), n)
    res["decoder_sensitivity_vs_channel_matched_random"] = boot(lambda i: p[i].mean() / r2[i].mean(), n)
    print({k: res[k] for k in list(res)[8:]}, flush=True)

    # --- Q3: do the codes tell the true possible futures apart?
    from probe import render
    n, m = 128, 32
    f, _ = futures(te["before4"][:n], m, 21)
    gl = torch.from_numpy(te["glyphs"][:n])[:, None].expand(-1, m * 10, -1, -1, -1).reshape(-1, 2, DIGIT, DIGIT)
    vid = render(gl, torch.from_numpy(f).reshape(-1, 1, 2, 2).long()).view(n * m, 10, IMG, IMG)
    cs = torch.cat([torch.cat(vq.encode(tok.encode_latent(a.to(dev))), 1).cpu() for a in vid.split(64)]).view(n, m, -1)
    dist = np.abs(f[:, :, None] - f[:, None]).max((3, 4, 5)); pair = np.triu(np.ones((m, m), bool), 1)[None] & (dist >= 2)
    off = np.cumsum([0] + vq.lens)
    res["different_futures_with_different_codes"] = {f"levels 0-{k - 1}": round(float((cs[:, :, None, :off[k]] != cs[:, None, :, :off[k]]).any(-1).numpy()[pair].mean()), 4) for k in (1, 2, 3)}
    print(res["different_futures_with_different_codes"], "pairs", int(pair.sum()), flush=True)
json.dump(res, open(os.path.join(HERE, "results", "q4.json"), "w"), indent=1)
