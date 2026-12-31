"""EXPLORATORY, post hoc (requested 2026-12-30 after the HRCv2x results): why do the identity probes of hrc_analyze.probes
find no digit identity in z1 / z2 (accuracy 0.13 vs majority 0.126 at both seeds)?

CPU only, no training, no GPU. Reads the saved posteriors (runs/hrc/eval/HRCv2x_s<seed>/post.pt) and re-encodes dev2
with the A_ovr tokenizer on the CPU for positive controls. Questions:
  1. Probe validity: can the SAME probe (dual ridge, 2-fold by context parity, same alpha) read identity from inputs
     that certainly contain it: the glyph images, the full context latent, the pooled context summary that the posterior
     encoder receives, and the true future codes (the encoder's memory)?
  2. Target definition: the preregistered probe scores ORDERED labels (digit slot 0 / slot 1). An unordered target
     (which two digits are present) is also scored, since a representation need not know the simulator's slot order.
  3. Probe capacity: argmax-code one-hot ridge and a Hamming kNN on the argmax codes, besides the soft-q ridge.
  4. Is identity future information at all? Labels are constant over a video and fully visible in frames 0..4, which
     the generator M sees in full (320 context tokens). Any identity in z is therefore redundant for M, and the KL term
     penalises redundant bits. Reported: probe from the context alone vs from context + z.
Nothing here changes a preregistered result or threshold.
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
import hrc_analyze as A  # noqa: E402
import models as Mo  # noqa: E402

torch.set_num_threads(4)
OUT = os.path.join(H.RNCM, "results", "hrc", "identity_probe.json")
N = 2048


def encode_cpu(frames):
    """the evaluation's own encoder path (s2common.encode), on the CPU, with the A_ovr tokenizer HRC eval loads."""
    tok = H.C.load_tok("A_ovr", dev="cpu")
    with torch.no_grad():
        return H.C.encode(tok, frames, bs=64, dev="cpu")


def acc_ordered(P, lab):
    return float(((P[:, :10].argmax(1) == lab[:, 0]).mean() + (P[:, 10:].argmax(1) == lab[:, 1]).mean()) / 2)


def acc_unordered(P, lab):
    """P: (n, 10) predicted presence scores. Score: fraction of the true multiset matched by the top-2 predictions
    (a repeated digit counts once in the set, so for pairs like (1, 1) top-1 must be that digit)."""
    top = np.argsort(-P, 1)[:, :2]
    out = []
    for t, (a, b) in zip(top, lab):
        if a == b:
            out.append(float(t[0] == a))
        else:
            out.append((float(a in t) + float(b in t)) / 2)
    return float(np.mean(out))


def targets(lab):
    Yo = np.concatenate([np.eye(10)[lab[:, 0]], np.eye(10)[lab[:, 1]]], 1)
    Yu = np.clip(np.eye(10)[lab[:, 0]] + np.eye(10)[lab[:, 1]], 0, 1)
    return Yo, Yu


def chance(lab, g):
    """train-fold majority predictor, scored like the probes."""
    Yo, Yu = targets(lab)
    Po, Pu = np.zeros_like(Yo), np.zeros_like(Yu)
    for f in (0, 1):
        tr, te = (g % 2) != f, (g % 2) == f
        Po[te] = Yo[tr].mean(0); Pu[te] = Yu[tr].mean(0)
    return dict(ordered=acc_ordered(Po, lab), unordered=acc_unordered(Pu, lab))


def ridge_probe(X, lab, g):
    Yo, Yu = targets(lab)
    return dict(ordered=acc_ordered(A.ridge_cv(X, Yo, g), lab), unordered=acc_unordered(A.ridge_cv(X, Yu, g), lab))


def knn_probe(codes, lab, g, k=15):
    """Hamming kNN on argmax codes (n, S); votes from the other fold only."""
    Yo, Yu = targets(lab)
    Po, Pu = np.zeros_like(Yo), np.zeros_like(Yu)
    for f in (0, 1):
        tr, te = np.where((g % 2) != f)[0], np.where((g % 2) == f)[0]
        sim = (codes[te][:, None, :] == codes[tr][None, :, :]).sum(-1).astype(np.float64)
        sim += np.random.default_rng(0).random(sim.shape) * 1e-3              # random tie-break
        nn = np.argsort(-sim, 1)[:, :k]
        Po[te] = Yo[tr][nn].mean(1); Pu[te] = Yu[tr][nn].mean(1)
    return dict(ordered=acc_ordered(Po, lab), unordered=acc_unordered(Pu, lab))


def onehot_codes(z, C=256):
    return np.concatenate([np.eye(C, dtype=np.float32)[z[:, s]] for s in range(z.shape[1])], 1)


def bag_of_codes(codes):
    cs = codes.numpy()
    out = []
    for g_ in range(4):
        part = cs[:, Mo.OFFS[g_]:Mo.OFFS[g_ + 1]]
        h = np.zeros((len(cs), Mo.VOCAB), np.float32)
        for i in range(len(cs)):
            np.add.at(h[i], part[i], 1.0)
        out.append(h / part.shape[1])
    return np.concatenate(out, 1)


def main():
    t0 = time.time()
    ev = H.C.dev2()
    lab = ev.labels[:N].numpy()
    g = np.arange(N)
    res = dict(label="EXPLORATORY post-hoc diagnostic (CPU only); no preregistered result or threshold is changed",
               n=N, probe="dual ridge, 2-fold by context parity, alpha=%s (as hrc_analyze.probes)" % A.THR["ridge_alpha"],
               chance=chance(lab, g), controls={}, seeds={})
    codes, ctx = encode_cpu(ev.frames[:N])
    print("encoded", codes.shape, ctx.shape, round(time.time() - t0), "s", flush=True)
    cflat = ctx.permute(0, 2, 3, 4, 1).reshape(N, 320, -1)
    ctrl = dict(glyph_pixels=ev.glyphs[:N].reshape(N, -1).numpy(),
                context_pooled_mean=cflat.mean(1).numpy(),                       # what PostEnc's csum is a linear map of
                context_full=cflat.reshape(N, -1).numpy(),
                future_codes_bag=bag_of_codes(codes))
    for k, X in ctrl.items():
        res["controls"][k] = ridge_probe(X, lab, g)
        print(k, res["controls"][k], flush=True)
    for seed in (40, 41):
        p = torch.load(os.path.join(H.RUNS, "eval", f"HRCv2x_s{seed}", "post.pt"), weights_only=False)
        q1 = p["q1"].float().numpy().reshape(N, -1); q2 = p["q2"].float().numpy().reshape(N, -1)
        z1 = p["z1"].numpy(); z2 = p["z2"].numpy()
        r = dict(soft_q={}, argmax_onehot={}, knn_hamming={}, with_context={})
        for nm, X in dict(z1=q1, z2=q2, both=np.concatenate([q1, q2], 1)).items():
            r["soft_q"][nm] = ridge_probe(X, lab, g)
        for nm, Z in dict(z1=z1, z2=z2, both=np.concatenate([z1, z2], 1)).items():
            r["argmax_onehot"][nm] = ridge_probe(onehot_codes(Z), lab, g)
            r["knn_hamming"][nm] = knn_probe(Z, lab, g)
        pooled = ctrl["context_pooled_mean"]
        r["with_context"]["pooled_context"] = res["controls"]["context_pooled_mean"]
        r["with_context"]["pooled_context+both_q"] = ridge_probe(np.concatenate([pooled, q1, q2], 1), lab, g)
        r["code_usage"] = dict(z1_distinct_tuples=int(len({tuple(x) for x in z1})),
                               z1_distinct_codes_per_slot=[int(len(set(z1[:, s]))) for s in range(z1.shape[1])],
                               z2_distinct_codes_per_slot=[int(len(set(z2[:, s]))) for s in range(z2.shape[1])])
        res["seeds"][f"s{seed}"] = r
        print(seed, json.dumps(r)[:1500], flush=True)
    assert not torch.cuda.is_initialized()
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(OUT, "w", newline="\n"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
