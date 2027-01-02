"""POST-HOC, EXPLORATORY (user items 6-7, 2027-01-01). CPU only; no sealed pool; no verdict changes.

Item 6, codebook under-use versus information collapse (D1 DENSE z*; dev2 0..2047, the contexts E0 used):
  diversity     per-slot codes and entropy; distinct / collision (Renyi-2) entropy of the full fine tuple, of its
                ARRANGEMENT (which slots share a code; codes relabelled by first appearance) and of its code multiset
  probe         held-out R^2 gain (over E0's linear baseline) for future positions from: fine one-hot (real), fine with
                the ARRANGEMENT SHUFFLED within each plan (per-plan permutation of the 16 fine values: the plan's code
                frequencies kept), fine with codes RELABELLED by a random bijection per plan (arrangement kept), the
                arrangement alone (120 pairwise-equality indicators), coarse one-hot, all 24
Item 7, decoder sensitivity to the PLAN ITSELF (not to the graph used to generate it): ARDM reconstruction NLL of the
recorded future tokens (hrc_lik.rec_ardm, 2 keyed masks, nats per video) on GD evaluation contexts 1024..1151 under
  own z* | fine hidden | all hidden | z* of an independent valid future of the same context (z*alt) | a prior plan of
  the same context (GD comp_S2_p0_r0) | another context's z* (derangement) | z* with the fine arrangement shuffled |
  z* with fine codes relabelled | z* with another context's fine level
  python gd_fine_code_audit.py -> results/hrc/gd/gd_fine_code_audit.json"""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hrc_common as H  # noqa: E402
H.set_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402

import hrc_model as HM, hrc_sd as SD, hrc_sd_d as DD, hrc_sd_eval as SE, hrc_lik as HK  # noqa: E402
import cd_common as CC, gd_run as GR  # noqa: E402

C = H.C
S, K1, CZ = SD.S, HM.K1, SD.CZ
OUT = os.path.join(H.RES, "gd", "gd_fine_code_audit.json")
N_E0 = 2048
N_DEC = 128


def canon(row):
    m, out = {}, []
    for v in row:
        m.setdefault(int(v), len(m)); out.append(m[int(v)])
    return tuple(out)


def collision_bits(keys):
    """Renyi-2 entropy from the unbiased pair-collision probability (valid when most keys are distinct; inf if no pair
    collides, then a lower bound log2 C(N, 2) is reported)."""
    _, cnt = np.unique(np.array([hash(k) for k in keys]), return_counts=True)
    N = len(keys)
    coll = (cnt * (cnt - 1)).sum() / (N * (N - 1))
    return dict(distinct=int(len(cnt)), n=N, renyi2_bits=float(-np.log2(coll)) if coll > 0 else None,
                renyi2_lower_bound_bits=float(np.log2(N * (N - 1) / 2)) if coll == 0 else None,
                plugin_bits=float(-(cnt / N * np.log2(cnt / N)).sum()))


def onehot(z, C_):
    n, k = z.shape
    X = np.zeros((n, k * C_)); X[np.arange(n)[:, None], np.arange(k)[None] * C_ + z] = 1.0
    return X


def probe(ev, n, feats):
    pos, st4 = ev.pos[:n].numpy(), np.asarray(ev.state4[:n], np.float64)
    g = np.arange(n)
    lin = np.concatenate([st4.reshape(n, -1), pos[:, 0].reshape(n, -1)], 1)
    lin = (lin - lin.mean(0)) / (lin.std(0) + 1e-9)
    Y = [pos[:, 1:, d, :].reshape(n, -1).astype(np.float64) for d in (0, 1)]
    Yc = np.concatenate(Y, 1)
    base = SE.ridge_pred(lin, Yc, g)
    out = {}
    for name, X in feats.items():
        pj = SE.ridge_pred(np.concatenate([lin, X], 1), Yc, g)
        out[name] = [float(SE.r2_fold(Y[d], pj[:, 20 * d:20 * d + 20], g) - SE.r2_fold(Y[d], base[:, 20 * d:20 * d + 20], g)) for d in (0, 1)]
    return out


def shuffle_arrangement(zf, rng):
    return np.stack([row[rng.permutation(len(row))] for row in zf])


def relabel(zf, used, rng):
    out = zf.copy()
    for b in range(len(zf)):
        perm = dict(zip(used, rng.permutation(used)))
        out[b] = [perm[int(v)] for v in zf[b]]
    return out


def main():
    ev = C.dev2()
    tok = C.load_tok("A_ovr", dev="cpu")
    rng = np.random.default_rng(87_980)
    enc = os.path.join(GR.RUNS, "gd", "e0_codes_ctx.pt")
    if not os.path.exists(enc):
        cs, xs = [], []
        for a in range(0, N_E0, 128):
            c_, x_ = C.encode(tok, ev.frames[a:a + 128], bs=64, dev="cpu"); cs.append(c_); xs.append(x_)
        torch.save(dict(codes=torch.cat(cs), ctx=torch.cat(xs)), enc)
    E = torch.load(enc)
    inp = torch.load(os.path.join(GR.RUNS, "gd", "inputs.pt"))
    res = {}
    for seed in (40, 41):
        m = SE.load_sd(os.path.join(DD.ROOT, f"gen_DENSE_s{seed}", "gen.pt"), "cpu")
        zs = torch.cat([CC.zstar(m, E["ctx"][a:a + 256], E["codes"][a:a + 256]) for a in range(0, N_E0, 256)]).numpy().astype(np.int64)
        zf, zc = zs[:, K1:], zs[:, :K1]
        used = sorted(set(zf.ravel().tolist()))
        R = {}
        # ---- item 6a diversity
        ent = lambda col: float(-sum((c / len(col)) * np.log2(c / len(col)) for c in np.unique(col, return_counts=True)[1]))
        R["fine_slot_codes_used"] = [int(len(np.unique(zf[:, k]))) for k in range(zf.shape[1])]
        R["fine_slot_entropy_bits"] = [round(ent(zf[:, k]), 3) for k in range(zf.shape[1])]
        R["coarse_slot_entropy_bits"] = [round(ent(zc[:, k]), 3) for k in range(zc.shape[1])]
        R["fine_codes_used_total"] = len(used)
        R["fine_tuple"] = collision_bits([tuple(r) for r in zf])
        R["fine_arrangement"] = collision_bits([canon(r) for r in zf])
        R["fine_multiset"] = collision_bits([tuple(sorted(r)) for r in zf])
        R["coarse_tuple"] = collision_bits([tuple(r) for r in zc])
        R["fine_distinct_codes_per_plan_mean"] = float(np.mean([len(set(r)) for r in zf]))
        # ---- item 6b predictable information (probe)
        eqf = np.stack([(zf[:, i] == zf[:, j]).astype(float) for i in range(16) for j in range(i + 1, 16)], 1)
        feats = dict(fine_real=onehot(zf, CZ)[:, onehot(zf, CZ).any(0)],
                     fine_arrangement_shuffled=None, fine_codes_relabelled=None, fine_arrangement_only=eqf,
                     coarse=onehot(zc, CZ)[:, onehot(zc, CZ).any(0)], all24=onehot(zs, CZ)[:, onehot(zs, CZ).any(0)])
        sh = shuffle_arrangement(zf, rng); rl = relabel(zf, used, rng)
        feats["fine_arrangement_shuffled"] = onehot(sh, CZ)[:, onehot(sh, CZ).any(0)]
        feats["fine_codes_relabelled"] = onehot(rl, CZ)[:, onehot(rl, CZ).any(0)]
        R["probe_r2_gain_digit0_digit1"] = probe(ev, N_E0, feats)
        # ---- item 7 decoder sensitivity to the plan itself
        d = os.path.join(GR.RUNS, "gd", f"s{seed}")
        ids = torch.tensor(GR.EVAL[:N_DEC])
        ctx, codes = inp["ctx_e"][:N_DEC], inp["codes_e"][:N_DEC].long()
        zstar = torch.load(os.path.join(d, "zstar.pt"))["z"][:N_DEC]
        zalt = torch.load(os.path.join(d, "zstar_alt.pt"))["z"][:N_DEC]
        zprior = torch.load(os.path.join(d, "comp_S2_p0_r0.pt"))["z"][:N_DEC]
        pi = GR.derange(N_DEC, 87_981)
        zsh = zstar.clone(); zsh[:, K1:] = torch.from_numpy(shuffle_arrangement(zstar[:, K1:].numpy(), rng))
        zrl = zstar.clone(); zrl[:, K1:] = torch.from_numpy(relabel(zstar[:, K1:].numpy(), used, rng))
        zdf = zstar.clone(); zdf[:, K1:] = zstar[pi, K1:]
        masks = HK.ardm_masks_keyed(ids, 87_982, 2, "cpu")
        no1 = torch.zeros(N_DEC, HM.K1, dtype=torch.bool); no2 = torch.zeros(N_DEC, HM.K2, dtype=torch.bool)
        variants = dict(own=(zstar, no1, no2), fine_hidden=(zstar, no1, ~no2), all_hidden=(zstar, ~no1, ~no2),
                        alt_future_same_context=(zalt, no1, no2), prior_plan_same_context=(zprior, no1, no2),
                        other_context=(zstar[pi], no1, no2), fine_arrangement_shuffled=(zsh, no1, no2),
                        fine_codes_relabelled=(zrl, no1, no2), other_context_fine=(zdf, no1, no2))
        rec = {}
        for name, (z, h1, h2) in variants.items():
            rec[name] = torch.cat([HK.rec_ardm(m, ctx[a:a + 32], codes[a:a + 32], z[a:a + 32, :K1], z[a:a + 32, K1:], h1[a:a + 32], h2[a:a + 32], masks[:, a:a + 32])
                                   for a in range(0, N_DEC, 32)]).double().numpy()
            print(seed, name, round(float(rec[name].mean()), 1), flush=True)
        R["decoder_rec_nll_nats_per_video"] = {k: float(v.mean()) for k, v in rec.items()}
        R["decoder_minus_own"] = {k: SE.boot(v - rec["own"]) for k, v in rec.items() if k != "own"}
        R["alt_future_plans_identical"] = int((zalt == zstar).all(1).sum())
        res[seed] = R
    json.dump(dict(note="POST-HOC EXPLORATORY; CPU; no verdict changes", seeds=res), open(OUT, "w", encoding="utf-8", newline="\n"), indent=1, default=float)
    print("written", OUT)


if __name__ == "__main__":
    main()
