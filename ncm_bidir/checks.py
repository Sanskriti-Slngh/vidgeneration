"""Gate G0 (DESIGN_v2 section 7): technical checks before any training. Items 1-7 need no MNIST (random glyphs / random
context latents); item 8 needs the assets from the Mac and runs with --assets. Results -> results/g0_checks.json.
usage: python checks.py [--assets]
"""
import argparse, json, os, sys, time
import numpy as np
import torch

import paths
from paths import NCM
from util import dump, ledger, setup_gpu
from train_gen import load_tok
from revise import M, RANDOM, load_rev
from simdata import candidate_videos, choose_targets, determined, futures, make_batch_state
from data import make_batch

GEN = os.path.join(NCM, "runs", "gen_ncm_10k", "gen.pt")
TOK = os.path.join(NCM, "runs", "tok_joint")


def rand_digits(n=500, seed=0):
    return np.random.default_rng(seed).integers(0, 256, size=(n, 32, 32)).astype(np.uint8)


def ctx_latent(tok, B, seed, dev):
    """Realistic context latents: encode 5 frames of random-glyph SM-MNIST videos."""
    v, _, _ = make_batch_state(np.random.default_rng(seed), rand_digits(seed=seed), B)
    return tok.encode_latent(torch.from_numpy(v[:, :5]).to(dev))


def check_device(dev, res):
    tag = dev.type
    tok = load_tok(TOK, dev)
    g, lr = load_rev(GEN, tok, dev, init_only=True)
    g.eval()
    res[f"1_load_{tag}"] = dict(missing=lr.missing_keys, unexpected=lr.unexpected_keys, ok=lr.missing_keys == ["rev_emb"])
    z = ctx_latent(tok, 8, 1, dev)

    # 2. revision off == original generate, bit for bit
    ok2 = True
    for s in (0, 1, 2):
        torch.manual_seed(s)
        _, z1 = g.generate(tok, z, random_levels=list(RANDOM))
        torch.manual_seed(s)
        z2, _ = g.generate_rev(tok, z, "off")
        ok2 &= torch.equal(z1, z2)
    res[f"2_off_equals_original_{tag}"] = ok2

    # 3. masks
    P, R, roff, rl = g.P, g.R, g.roff, g.rlens
    ref_full = torch.zeros(P + R, P + R, dtype=torch.bool); ref_full[:P, :P] = True; ref_full[P:, :] = True
    ref_blind = torch.zeros_like(ref_full); ref_blind[:, :P] = True
    for k in range(M + 1):
        ref_blind[P + roff[k]:P + roff[k] + rl[k], P:P + roff[k] + rl[k]] = True
    ref_blind[:P, P:] = False
    res["3_masks"] = dict(full=torch.equal(g.rev_dense_mask("full"), ref_full), blind=torch.equal(g.rev_dense_mask("blind"), ref_blind))

    # 4. blind isolation (perturb finer draft levels: blind logits of levels <= k unchanged; full mode must change)
    with torch.no_grad():
        torch.manual_seed(10)
        c_a, _, pkv = g.draft(tok, z)
        torch.manual_seed(11)
        c_b, _, _ = g.draft(tok, ctx_latent(tok, 8, 2, dev))  # an unrelated draft supplies the perturbation
        iso, sens, prefix_same = {}, {}, True
        for k in range(M):
            pert = c_a[:k + 1] + c_b[k + 1:]
            for path in ("train", "gen"):
                kw = dict(z_ctx=z) if path == "train" else dict(pkv=pkv)
                la = g.rev_logits(tok, c_a, "blind", **kw)
                lb = g.rev_logits(tok, pert, "blind", **kw)
                iso[f"k{k}_{path}"] = all(torch.equal(la[j], lb[j]) for j in range(k + 1))
                fa = g.rev_logits(tok, c_a, "full", **kw)
                fb = g.rev_logits(tok, pert, "full", **kw)
                sens[f"k{k}_{path}"] = not torch.equal(fa[0], fb[0])
            for mode in ("full", "blind"):  # prefix outputs in the training path never depend on the revise tokens
                xa = torch.cat([g.prefix(z, g.pos), g.rev_inputs(tok, c_a, mode)], 1)
                xb = torch.cat([g.prefix(z, g.pos), g.rev_inputs(tok, pert, mode)], 1)
                ha, _ = g.tf(xa, segments=g.rev_segments(mode, True))
                hb, _ = g.tf(xb, segments=g.rev_segments(mode, True))
                prefix_same &= torch.equal(ha[:, :P], hb[:, :P])
        # pkv is computed from the context only: recomputing it gives the same tensors
        _, pkv2 = g.tf(g.prefix(z, g.pos))
        pkv_same = all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) for a, b in zip(pkv, pkv2))
        res[f"4_blind_isolation_{tag}"] = dict(blind_unchanged=iso, full_changes=sens, prefix_outputs_unchanged=prefix_same, prefix_kv_context_only=pkv_same,
                                              ok=all(iso.values()) and all(sens.values()) and prefix_same and pkv_same)

        # 5. training path == generation path
        diffs = {}
        for mode in ("full", "blind"):
            lt = g.rev_logits(tok, c_a, mode, z_ctx=z)
            lg = g.rev_logits(tok, c_a, mode, pkv=pkv)
            diffs[mode] = max((a - b).abs().max().item() for a, b in zip(lt, lg))
        res[f"5_train_vs_gen_maxdiff_{tag}"] = dict(diffs, ok=max(diffs.values()) < 1e-3)

        # 7. a draft equal to the true codes picks targets equal to them
        digits = rand_digits(seed=3)
        v, b4, gl = make_batch_state(np.random.default_rng(3), digits, 16)
        vt = torch.from_numpy(v).to(dev)
        true = tok.encode_codes(vt[:, 5:])
        dz = tok.vq.cumulative(true[:M + 1])[-1]
        cands = candidate_videos(torch.from_numpy(v), b4, torch.from_numpy(gl), 16, 5, dev)
        tgt, j, dist = choose_targets(tok, cands, dz, M)
        res[f"7_true_draft_targets_true_{tag}"] = dict(ok=all(torch.equal(tgt[k], true[k]) for k in range(M + 1)),
                                                     chose_recorded=int((j == 0).sum()), n=16, min_dist=float(dist.min(1).values.max()))
    return tok


def check_sim(res):
    digits = rand_digits(seed=4)
    a = make_batch(np.random.default_rng(5), digits, 300, 15)
    v, b4, gl = make_batch_state(np.random.default_rng(5), digits, 300)
    det = determined(b4)
    f, _ = futures(b4, 40, 3)
    same = (f == f[:, :1]).all(-1).all(1)  # n, 10, 2
    cands = candidate_videos(torch.from_numpy(v), b4, torch.from_numpy(gl), 8, 7, torch.device("cpu"))
    full_det = det.all((1, 2))
    rec_ok = torch.equal(cands[:, 0], torch.from_numpy(v[:, 5:]))
    det_videos_ok = bool((cands[full_det] == cands[full_det][:, :1]).all())
    res["6_sim"] = dict(make_batch_identical=bool(np.array_equal(a, v)), candidate0_is_recorded=rec_ok,
                        candidates_agree_on_determined=bool(same[det].all()), fully_determined_videos_identical=det_videos_ok,
                        n_fully_determined=int(full_det.sum()), share_digit_frames_determined=round(float(det.mean()), 3))
    res["6_sim"]["ok"] = all(v for k, v in res["6_sim"].items() if isinstance(v, bool))


def check_assets(res, tok, dev):
    """Item 8: real data and evaluation assets (needs the files copied from the Mac)."""
    from data import eval_set
    from sim import simulate
    from train_gen import encode_batch
    from fvd import I3DFeatures, frechet
    out = {}
    test = eval_set("test", 2048, 15)
    s = simulate(4321, 2048, False)
    out["simulate_equals_eval_set"] = bool(np.array_equal(s["video"], test.numpy()))
    # validation cross-entropy of gen_ncm_10k vs its final_val.json (256 val videos, clean inputs, as train_gen.val_loss)
    g, _ = load_rev(GEN, tok, dev, init_only=True)
    g.eval(); g.corrupt = False
    val = eval_set("val", 256, 15)
    ces = 0
    with torch.no_grad():
        for i in range(0, 256, 32):
            x = val[i:i + 32].to(dev)
            zc, codes = encode_batch(tok, x)
            torch.manual_seed(i)
            _, c, _ = g.loss(tok, zc, codes)
            ces = ces + c.cpu() * len(x)
    ces = (ces / 256).tolist()
    ref = json.load(open(os.path.join(NCM, "runs", "gen_ncm_10k", "final_val.json")))["val_ce"]
    out["val_ce"] = [round(v, 3) for v in ces]
    out["val_ce_ref"] = ref
    out["val_ce_maxdiff"] = round(max(abs(a - b) for a, b in zip(ces, ref)), 4)
    i3d = I3DFeatures(dev)
    f = i3d(test, bs=8)
    cached = np.load(os.path.join(NCM, "results", "real_i3d_test2048.npy"))
    # sqrtm stand-in: trace of sqrtm(s1 s2) against the symmetric formula tr sqrt(s1^1/2 s2 s1^1/2), on test vs val features
    import scipy.linalg
    fv = np.load(os.path.join(NCM, "results", "real_i3d_val2048.npy"))
    s1, s2 = np.cov(f, rowvar=False), np.cov(fv, rowvar=False)
    tr_eig = np.trace(scipy.linalg.sqrtm(s1 @ s2).real)
    w1, V1 = np.linalg.eigh(s1); r1 = (V1 * np.sqrt(np.clip(w1, 0, None))) @ V1.T
    tr_sym = np.sqrt(np.clip(np.linalg.eigvalsh(r1 @ s2 @ r1), 0, None)).sum()
    out["sqrtm_trace_rel_diff"] = float(abs(tr_eig - tr_sym) / tr_sym)
    out["fvd_real_test_vs_val"] = round(float(frechet(f, fv)), 3)
    out["i3d_real_vs_cached_fvd"] = round(float(frechet(f, cached)), 4)
    out["i3d_max_abs_diff"] = float(np.abs(f - cached).max())
    out["ok"] = out["sqrtm_trace_rel_diff"] < 1e-6 and out["simulate_equals_eval_set"] and out["val_ce_maxdiff"] <= 0.03 and out["i3d_real_vs_cached_fvd"] < 0.5
    res["8_assets"] = out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", action="store_true")
    a = ap.parse_args()
    res, t0 = {}, time.time()
    check_sim(res)
    check_device(torch.device("cpu"), res)
    dev = setup_gpu()
    t1 = time.time()
    tok = check_device(dev, res)
    if a.assets:
        check_assets(res, tok, dev)
    torch.cuda.synchronize()
    gpu = time.time() - t1
    res["gpu_sec"] = round(gpu, 1)
    oks = [v.get("ok", True) if isinstance(v, dict) else v for k, v in res.items() if k[0].isdigit()]
    oks += [res["3_masks"]["full"], res["3_masks"]["blind"]]
    res["ALL_OK"] = all(bool(o) for o in oks)
    dump(res, "g0_checks_assets.json" if a.assets else "g0_checks.json")
    total = ledger("g0_checks" + ("_assets" if a.assets else ""), gpu)
    print(json.dumps(res, indent=1, default=str))
    print("GPU minutes used so far:", round(total, 2))
    sys.exit(0 if res["ALL_OK"] else 1)


if __name__ == "__main__":
    main()
