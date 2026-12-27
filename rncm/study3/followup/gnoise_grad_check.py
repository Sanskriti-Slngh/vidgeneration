"""Study 3 follow-up (exploratory, diagnostic): does G-NOISE's min-of-K training step deliver gradients to the generator?

latent_gen.step_loss (kind noise, K > 1) runs K candidate forwards under torch.no_grad() and then the gradient forward,
all inside train_gen3.py's single torch.autocast("cuda", float16) region. Autocast caches the fp16 casts of fp32 leaf
weights for the whole region; a cast made under no_grad carries no autograd history, and the later gradient forward
reuses it. Every autocast-cast weight (all Linear / matmul weights, incl. attention projections and output heads) would
then receive NO gradient; only parameters used in fp32 ops (embeddings, LayerNorm, added position tensors) would learn.

This script runs ONE training step's loss + backward of the actual AOGenS / step_loss code, exactly as train_gen3.py
wraps it, for kind noise (K = 4) and kind naive (K = 1, no no_grad forwards), from the same initialization and the
same random inputs, and records which parameters receive a non-zero gradient. No optimizer step; no checkpoint is
touched; nothing is trained. A third run puts the no_grad forwards OUTSIDE the autocast region (cache not shared) to
confirm the cause. GPU seconds, logged in the Study 3 ledger.
usage: venv python rncm/study3/followup/gnoise_grad_check.py
"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import s3common as C  # noqa: E402
import torch  # noqa: E402
import models as Mo  # noqa: E402
import latent_gen as LG  # noqa: E402


dev = torch.device("cuda")
OUT = os.path.join(C.RES3, "followup", "gnoise_grad_check.json")


def inputs(gen, B=4, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    codes = torch.randint(0, Mo.VOCAB, (B, Mo.N_TOK), generator=g).to(dev)
    cdim = gen.ctx_proj.in_features
    ctx = torch.randn(B, cdim, 5, 8, 8, generator=g).to(dev)          # 5 x 8 x 8 = 320 context tokens
    return ctx, codes


def grads(kind, K, outside=False):
    torch.manual_seed(40)
    gen = LG.AOGenS(kind).to(dev).train()
    ctx, codes = inputs(gen)
    torch.manual_seed(123)
    if outside:          # control: candidate forwards in their own autocast region (separate cast cache)
        B = codes.shape[0]
        mask = LG.r_masks(B, dev); inp = Mo.corrupt(codes, mask)
        s_hid = torch.zeros(B, LG.N_S, dtype=torch.bool, device=dev)
        nus = torch.randint(0, LG.V, (K, B, LG.N_S), device=dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            per = torch.stack([LG.ce_masked_per_example(gen.forward_s(ctx, inp, mask, gen.s_embed_ids(nus[k]), s_hid)[0], codes, mask) for k in range(K)])
        nu = nus[per.argmin(0), torch.arange(B, device=dev)]
        with torch.autocast("cuda", dtype=torch.float16):
            lc, _ = gen.forward_s(ctx, inp, mask, gen.s_embed_ids(nu), s_hid)
            loss = torch.nn.functional.cross_entropy(lc[mask].float(), codes[mask])
    else:
        with torch.autocast("cuda", dtype=torch.float16):               # exactly as train_gen3.py
            loss, _ = LG.step_loss(gen, ctx, codes, K=K)
    loss.backward()
    rows = {}
    for n, p in gen.named_parameters():
        rows[n] = dict(numel=p.numel(), grad=None if p.grad is None else float(p.grad.float().abs().sum()))
    got = [n for n, r in rows.items() if r["grad"]]
    none = [n for n, r in rows.items() if not r["grad"]]
    tot = sum(r["numel"] for r in rows.values())
    frac = sum(rows[n]["numel"] for n in got) / tot
    return dict(kind=kind, K=K, candidate_forwards_outside_autocast=outside, loss=float(loss),
                n_params=len(rows), n_with_grad=len(got), share_of_weights_with_grad=round(frac, 4),
                examples_without_grad=none[:12], examples_with_grad=got[:12])


def main():
    job = C.ledger.Job("S3 follow-up gnoise_grad_check", mem_gib=2.0)
    res = dict(purpose=__doc__.split("\n\n")[0],
               noise_as_trained=grads("noise", 4),
               naive_as_trained=grads("naive", 1),
               noise_candidates_outside_autocast=grads("noise", 4, outside=True),
               torch=torch.__version__)
    job.close()
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
    for k in ("noise_as_trained", "naive_as_trained", "noise_candidates_outside_autocast"):
        r = res[k]
        print(k, "params with grad", r["n_with_grad"], "/", r["n_params"], "weight share", r["share_of_weights_with_grad"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
