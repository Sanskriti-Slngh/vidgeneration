"""Corrected concept probes (PROTOCOL_HRC.md §12.8 and question D of §12.7; EXPLORATORY; CPU only, CUDA never initialized).

v1 (hrc_identity_probe.py, results/hrc/identity_probe.json, preserved) probed post.pt's z1 / z2, which are keyed GUMBEL
DRAWS from q (hrc_sample.posterior_plan), and its soft q2 is conditioned on the sampled z1. Here:
  sampled   (v1 features, relabelled): soft q1, soft q2 | sampled z1, sampled-code one-hot, sampled-code kNN
  deterministic: z1 = argmax q1; z2 = argmax q(z2 | c, v, z1 = argmax q1), recomputed with the checkpoint's posterior
             encoder on the CPU (dev2 contexts 0..2047, the evaluation's own encoder path); soft q2 | deterministic z1.
Probe: dual ridge, 2-fold by context parity, alpha = THR ridge_alpha (as hrc_analyze.probes); kNN: Hamming, k = 15.
Statistics for every probe: 95% bootstrap CI over contexts (2,000 resamples of the held-out per-context scores) and a
permutation test against chance with the probe REFIT on every permutation (1,000): labels permuted across contexts for
'from z alone'; z rows permuted across contexts (context and target fixed) for 'gain of context + z over context'.
p = (1 + #{null >= observed}) / (1 + 1000).
Targets: digit identity (constant over the video, visible in frames 0..4): ordered (slot 0 / slot 1, the preregistered
probe) and unordered (which two digits are present; top-2 scoring). Future-specific (question D): motion (final - first
position) / 10 and final position, as R^2 gain over the simulator context (state at frame 4 + frame-4 positions).
usage: venv python rncm/hrc/hrc_probe_v2.py --post_dir runs/hrc/eval/HRCv2x_s40 --ckpt runs/hrc/gen_HRCv2_s40/gen.pt
       --out results/hrc/probes/HRCv2x_s40_final.json"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import hrc_common as H  # noqa: E402
import hrc_analyze as A  # noqa: E402

N, NPERM, NBOOT, KNN = 2048, 1000, 2000, 15
ALPHA = A.THR["ridge_alpha"]


# ------------------------------------------------------------------------------------------------ ridge from a kernel
class Ridge:
    """dual ridge from a full uncentered linear kernel K = X X^T, 2-fold by parity, centering by train-fold means exactly
    as hrc_analyze.ridge_cv. hat(f) maps centered train targets to held-out predictions."""
    def __init__(self, K, g, alpha=ALPHA, lazy=False):
        """lazy: keep the centered kernels and solve per call (one refit; no explicit inverse)."""
        self.parts, self.lazy = [], lazy
        for f in (0, 1):
            tr, te = np.where((g % 2) != f)[0], np.where((g % 2) == f)[0]
            Ktt = K[np.ix_(tr, tr)]; Ket = K[np.ix_(te, tr)]
            rm, gm = Ktt.mean(0), Ktt.mean()
            Kc = Ktt - rm[None] - rm[:, None] + gm                           # (X_tr - mu)(X_tr - mu)^T
            Kec = Ket - Ket.mean(1, keepdims=True) - rm[None] + gm           # (X_te - mu)(X_tr - mu)^T
            if lazy:
                self.parts.append((tr, te, (Kc + alpha * np.eye(len(tr)), Kec)))
            else:
                self.parts.append((tr, te, Kec @ np.linalg.solve(Kc + alpha * np.eye(len(tr)), np.eye(len(tr)))))

    def predict(self, Y):
        P = np.zeros_like(Y, dtype=np.float64)
        for tr, te, h in self.parts:
            mu = Y[tr].mean(0)
            P[te] = (h[1] @ np.linalg.solve(h[0], Y[tr] - mu) if self.lazy else h @ (Y[tr] - mu)) + mu
        return P


def kern(X):
    X = np.asarray(X, np.float64)
    return X @ X.T


# ------------------------------------------------------------------------------------------------ scores
def targets_id(lab):
    return (np.concatenate([np.eye(10)[lab[:, 0]], np.eye(10)[lab[:, 1]]], 1),
            np.clip(np.eye(10)[lab[:, 0]] + np.eye(10)[lab[:, 1]], 0, 1))


def per_ctx_ordered(P, lab):
    return ((P[:, :10].argmax(1) == lab[:, 0]).astype(float) + (P[:, 10:].argmax(1) == lab[:, 1]).astype(float)) / 2


def per_ctx_unordered(P, lab):
    top = np.argsort(-P, 1)[:, :2]
    a, b = lab[:, 0], lab[:, 1]
    same = a == b
    s_diff = ((top == a[:, None]).any(1).astype(float) + (top == b[:, None]).any(1).astype(float)) / 2
    return np.where(same, (top[:, 0] == a).astype(float), s_diff)


def boot_mean(x, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (NBOOT, len(x)))
    m = x[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def r2_parts(Y, P, g):
    """per-context squared error and the fold-wise total sum of squares (as hrc_analyze.r2)."""
    se = ((Y - P) ** 2).sum(1)
    sst = np.zeros(len(Y))
    for f in (0, 1):
        te = (g % 2) == f
        mu = Y[(g % 2) != f].mean(0)
        sst[te] = ((Y[te] - mu) ** 2).sum(1)
    return se, sst


def r2_from(se, sst, g):
    return float(np.mean([1 - se[(g % 2) == f].sum() / sst[(g % 2) == f].sum() for f in (0, 1)]))


def boot_r2_gain(se0, se1, sst, g, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(NBOOT):
        i = rng.integers(0, len(g), len(g))
        out.append(r2_from(se1[i], sst[i], g[i]) - r2_from(se0[i], sst[i], g[i]))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


# ------------------------------------------------------------------------------------------------ probes
def identity_from_kernel(K, lab, g, chance, seed):
    """identity from features alone; permutation: labels permuted across contexts, probe refit (hat reused)."""
    R = Ridge(K, g)
    Yo, Yu = targets_id(lab)
    out = {}
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(N) for _ in range(NPERM)]
    for nm, Y, sc in (("ordered", Yo, per_ctx_ordered), ("unordered", Yu, per_ctx_unordered)):
        x = sc(R.predict(Y), lab)
        null = np.array([sc(R.predict(Y[p]), lab[p]).mean() for p in perms])
        out[nm] = dict(acc=float(x.mean()), ci95=boot_mean(x, seed), chance=chance[nm],
                       null_mean=float(null.mean()), null_95=float(np.percentile(null, 95)),
                       p_perm=float((1 + (null >= x.mean()).sum()) / (1 + NPERM)))
    return out


def identity_knn(codes, lab, g, chance, seed):
    Yo, Yu = targets_id(lab)
    nns = {}
    for f in (0, 1):
        tr, te = np.where((g % 2) != f)[0], np.where((g % 2) == f)[0]
        sim = (codes[te][:, None, :] == codes[tr][None, :, :]).sum(-1).astype(np.float64)
        sim += np.random.default_rng(0).random(sim.shape) * 1e-3
        nns[f] = (tr, te, np.argsort(-sim, 1)[:, :KNN])

    def pred(Y):
        P = np.zeros_like(Y, dtype=np.float64)
        for tr, te, nn in nns.values():
            P[te] = Y[tr][nn].mean(1)
        return P
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(N) for _ in range(NPERM)]
    out = {}
    for nm, Y, sc in (("ordered", Yo, per_ctx_ordered), ("unordered", Yu, per_ctx_unordered)):
        x = sc(pred(Y), lab)
        null = np.array([sc(pred(Y[p]), lab[p]).mean() for p in perms])
        out[nm] = dict(acc=float(x.mean()), ci95=boot_mean(x, seed), chance=chance[nm], null_mean=float(null.mean()),
                       null_95=float(np.percentile(null, 95)), p_perm=float((1 + (null >= x.mean()).sum()) / (1 + NPERM)))
    return out


def gain_over_context(Kc, Kz, targets, g, seed, score):
    """gain of context + z over context alone, per target; permutation: z rows permuted across contexts (Kz[p][:, p]),
    probe refit each time. score in {'r2', 'ordered', 'unordered'} (targets: dict name -> (Y, lab or None))."""
    R0 = Ridge(Kc, g); R1 = Ridge(Kc + Kz, g)
    rng = np.random.default_rng(seed)
    obs, base, null, ci = {}, {}, {k: [] for k in targets}, {}
    def sc(Y, P, lab, nm):
        if score == "r2":
            se, sst = r2_parts(Y, P, g); return r2_from(se, sst, g)
        return (per_ctx_ordered if score == "ordered" else per_ctx_unordered)(P, lab).mean()
    for nm, (Y, lab) in targets.items():
        P0, P1 = R0.predict(Y), R1.predict(Y)
        base[nm], obs[nm] = sc(Y, P0, lab, nm), sc(Y, P1, lab, nm)
        if score == "r2":
            se0, sst = r2_parts(Y, P0, g); se1, _ = r2_parts(Y, P1, g)
            ci[nm] = boot_r2_gain(se0, se1, sst, g, seed)
        else:
            f = per_ctx_ordered if score == "ordered" else per_ctx_unordered
            ci[nm] = boot_mean(f(P1, lab) - f(P0, lab), seed)
    for _ in range(NPERM):
        p = rng.permutation(N)
        Rp = Ridge(Kc + Kz[np.ix_(p, p)], g, lazy=True)
        names = list(targets)
        Pall = Rp.predict(np.concatenate([targets[nm][0] for nm in names], 1))     # one solve for every target
        o = 0
        for nm in names:
            Y, lab = targets[nm]
            null[nm].append(sc(Y, Pall[:, o:o + Y.shape[1]], lab, nm) - base[nm]); o += Y.shape[1]
    return {nm: dict(context_only=float(base[nm]), context_plus_z=float(obs[nm]), gain=float(obs[nm] - base[nm]),
                     ci95=ci[nm], null_mean=float(np.mean(null[nm])), null_95=float(np.percentile(null[nm], 95)),
                     p_perm=float((1 + (np.array(null[nm]) >= obs[nm] - base[nm]).sum()) / (1 + NPERM)))
            for nm in targets}


def onehot(z, C=256):
    return np.concatenate([np.eye(C, dtype=np.float32)[z[:, s]] for s in range(z.shape[1])], 1)


# ------------------------------------------------------------------------------------------------ main
def deterministic_codes(ckpt, ctx, codes):
    import hrc_eval as HE
    import torch.nn.functional as F
    m = HE.load_model(ckpt, torch.device("cpu"))
    z1s, z2s, q2s = [], [], []
    with torch.no_grad():
        for i in range(0, len(ctx), 256):
            lq1, lq2, z1 = m.posterior_logits(ctx[i:i + 256].float(), codes[i:i + 256])         # draw=None -> argmax z1
            z1s.append(z1); z2s.append(lq2.argmax(-1)); q2s.append(F.softmax(lq2.float(), -1))
    return torch.cat(z1s).numpy(), torch.cat(z2s).numpy(), torch.cat(q2s).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--post_dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip_sampled", action="store_true", help="deterministic codes only (D checkpoints)")
    a = ap.parse_args()
    torch.set_num_threads(4)
    t0 = time.time()
    ev = H.C.dev2()
    lab = ev.labels[:N].numpy(); g = np.arange(N)
    Yo, Yu = targets_id(lab)
    # chance: train-fold majority predictor
    Po, Pu = np.zeros_like(Yo), np.zeros_like(Yu)
    for f in (0, 1):
        tr, te = (g % 2) != f, (g % 2) == f
        Po[te] = Yo[tr].mean(0); Pu[te] = Yu[tr].mean(0)
    chance = dict(ordered=float(per_ctx_ordered(Po, lab).mean()), unordered=float(per_ctx_unordered(Pu, lab).mean()))
    tok = H.C.load_tok("A_ovr", dev="cpu")
    with torch.no_grad():
        codes, ctx = H.C.encode(tok, ev.frames[:N], bs=64, dev="cpu")
    post = torch.load(os.path.join(a.post_dir, "post.pt"), weights_only=False)
    z1d, z2d, q2d = deterministic_codes(a.ckpt, ctx, codes)
    q1 = post["q1"].float().numpy().reshape(N, -1)
    res = dict(label="EXPLORATORY (PROTOCOL_HRC.md §12.8 / §12.7 D); CPU only. " + a.label, post_dir=os.path.relpath(a.post_dir, H.RNCM),
               ckpt=os.path.relpath(a.ckpt, H.RNCM), n=N, n_perm=NPERM, n_boot=NBOOT, alpha=ALPHA, chance=chance,
               deterministic_check=dict(z1_det_equals_sampled=float((z1d == post["z1"].numpy()).mean()),
                                        z2_det_equals_sampled=float((z2d == post["z2"].numpy()).mean())),
               identity={}, identity_beyond_context={}, future_specific={})
    print("codes ready", round(time.time() - t0), "s", res["deterministic_check"], flush=True)
    feats = {}
    if not a.skip_sampled:
        q2s = post["q2"].float().numpy().reshape(N, -1)
        z1s, z2s = post["z1"].numpy(), post["z2"].numpy()
        feats.update({"sampled/soft_q1": q1, "sampled/soft_q2_given_sampled_z1": q2s,
                      "sampled/soft_both": np.concatenate([q1, q2s], 1),
                      "sampled/onehot_z1": onehot(z1s), "sampled/onehot_z2": onehot(z2s),
                      "sampled/onehot_both": onehot(np.concatenate([z1s, z2s], 1))})
        for nm, Z in {"sampled/knn_z1": z1s, "sampled/knn_z2": z2s, "sampled/knn_both": np.concatenate([z1s, z2s], 1)}.items():
            res["identity"][nm] = identity_knn(Z, lab, g, chance, a.seed); print(nm, res["identity"][nm], flush=True)
    q2dd = q2d.reshape(N, -1)
    feats.update({"deterministic/onehot_z1": onehot(z1d), "deterministic/onehot_z2_given_det_z1": onehot(z2d),
                  "deterministic/onehot_both": onehot(np.concatenate([z1d, z2d], 1)),
                  "deterministic/soft_q2_given_det_z1": q2dd, "deterministic/soft_both": np.concatenate([q1, q2dd], 1)})
    res["identity"]["deterministic/knn_both"] = identity_knn(np.concatenate([z1d, z2d], 1), lab, g, chance, a.seed)
    Kz = {}
    for nm, X in feats.items():
        Kz[nm] = kern(X)
        res["identity"][nm] = identity_from_kernel(Kz[nm], lab, g, chance, a.seed)
        print(nm, json.dumps(res["identity"][nm])[:300], round(time.time() - t0), "s", flush=True)
    # identity beyond context (the observed-information side of D)
    cflat = ctx.permute(0, 2, 3, 4, 1).reshape(N, 320, -1).numpy().astype(np.float64)
    Kpool, Kfull = kern(cflat.mean(1)), kern(cflat.reshape(N, -1))
    zb = "deterministic/onehot_both"
    for cn, Kc in (("pooled_context", Kpool), ("full_context", Kfull)):
        for score in ("ordered", "unordered"):
            Y = Yo if score == "ordered" else Yu
            r = gain_over_context(Kc, Kz[zb], {"identity": (Y, lab)}, g, a.seed, score)["identity"]
            res["identity_beyond_context"][f"{cn}/{score}"] = r
            print("beyond", cn, score, r, round(time.time() - t0), "s", flush=True)
    # future-specific information (D): motion and final position, gain over the simulator context
    pos = ev.pos[:N].numpy().astype(np.float64)
    sctx = np.concatenate([np.asarray(ev.state4[:N], np.float64).reshape(N, -1), pos[:, 0].reshape(N, -1)], 1)
    tg = {"motion": (((pos[:, -1] - pos[:, 0]) / 10).reshape(N, -1), None), "final_position": (pos[:, -1].reshape(N, -1), None)}
    Ks = kern(sctx)
    for zn in (zb, "deterministic/soft_both"):
        res["future_specific"][zn] = gain_over_context(Ks, Kz[zn], tg, g, a.seed, "r2")
        print("future", zn, res["future_specific"][zn], round(time.time() - t0), "s", flush=True)
    assert not torch.cuda.is_initialized()
    res["seconds"] = round(time.time() - t0)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w", newline="\n"), indent=1)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
