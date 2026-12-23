"""Evaluation with the audit addendum (AUDIT.md; approved 2026-12-23 before any evaluation of trained models). eval_bidir.py is kept
unchanged; this script reproduces its preregistered verdict exactly and adds, separately:
  arms A6 (A2 weights, post-hoc argmax of the draft's own logits at levels 0-2), A7 (A1 weights, coherent greedy cascade at levels 0-2),
       A8 (A2 weights, coherent greedy cascade);
  transformer calls as executed (+1 prefix pass for every arm);
  a trajectory-associated identity (swap) metric, validated first on controls (rule fixed below);
  correction counts for A6 too; the amended verdict; a GPU budget guard.
-> results/eval_v2.json, results/eval_v2_rows.jsonl, results/swap_metric_controls.json
"""
import json, os, sys, time
import numpy as np
import torch

import paths
from paths import NCM
from util import dump, ledger, setup_gpu, used_min, BUDGET_TOTAL_MIN
from train_gen import load_tok
from revise import M, RANDOM, load_rev
from simdata import make_batch_state, determined
from data import eval_set, load_digits
from evaluate import ssim_frames, psnr_frames
from fvd import I3DFeatures, frechet
from probe import load_probe, locate, track, identity, fit_positions, render
from eval_bidir import corrected_truth, score_v2, boot, seed_for, TOK, A0P, A1P, A2P

ARMS = dict(A0=("A0", "off"), A1=("A1", "off"), A2=("A2", "full"), A2off=("A2", "off"), A3=("A2", "blind"), A4=("A2", "reencode"),
            A5=("A0", "oracle"), A6=("A2", "argmax_redecide"), A7=("A1", "greedy"), A8=("A2", "greedy"))
CALLS = dict(A0=8, A1=8, A2=9, A2off=8, A3=9, A4=8, A5=8, A6=8, A7=8, A8=8)          # executed level passes; every arm +1 prefix pass
CALLS_NOTE = dict(A4="8 + residual re-quantization of the draft", A5="8 executed, 3 necessary (oracle levels still run the network)")
EST_MIN = 30.0                         # estimated GPU minutes of this script (budget guard)
SWAP_SEP, SWAP_RULE = 8.0, dict(true_max=0.10, true_tokenizer_max=0.15, swapped_min=0.85)   # fixed before running


@torch.no_grad()
def gen(models, tok, arm, x, j, dev, bs=256, want_info=False):
    w, mode = ARMS[arm]
    g = models[w]
    out, infos = [], []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs].to(dev)
        z = tok.encode_latent(xb[:, :5])
        if mode == "oracle":
            codes = tok.encode_codes(xb[:, 5:])
            torch.manual_seed(seed_for(j, i))
            _, zhat = g.generate(tok, z, oracle=codes, oracle_levels=M + 1, random_levels=list(RANDOM))
            info = {}
        else:
            torch.manual_seed(seed_for(j, i))
            zhat, info = g.generate_rev(tok, z, mode)
        out.append(tok.decode_latent(zhat.float()).cpu())
        if want_info:
            infos.append({k: [c.cpu() for c in v] for k, v in info.items()})
    return torch.cat(out), infos


def swap_metric(videos, truth, nets):
    """videos (n, k, T, 64, 64). Frames scored: tracked trajectories >= SWAP_SEP px apart AND the identity classifier finds both digits.
    swapped = true glyph 0 fits nearer trajectory 1 and glyph 1 nearer trajectory 0. -> dict(swap_rate, share_scored), per-context rate."""
    net, loc = nets
    n, k, T = videos.shape[:3]
    flat = videos.reshape(-1, 64, 64)
    start = truth.pos[:n, 0, 0, None].expand(-1, k, -1, -1).reshape(-1, 2, 2)
    traj = track(locate(loc, flat).view(n * k, T, 2, 2), start).view(n, k, T, 2, 2)
    g = truth.glyphs[:n, None, None].expand(-1, k, T, -1, -1, -1).reshape(-1, 2, 32, 32)
    fit, _ = fit_positions(flat, g)
    fit = fit.view(n, k, T, 2, 2).float()
    ident = identity(net, flat, truth.labels[:n, None, None].expand(-1, k, T, -1).reshape(-1, 2)).view(n, k, T)
    same = (fit[..., 0, :] - traj[..., 0, :]).norm(dim=-1) + (fit[..., 1, :] - traj[..., 1, :]).norm(dim=-1)
    cross = (fit[..., 0, :] - traj[..., 1, :]).norm(dim=-1) + (fit[..., 1, :] - traj[..., 0, :]).norm(dim=-1)
    scored = ((traj[..., 0, :] - traj[..., 1, :]).norm(dim=-1) >= SWAP_SEP) & (ident == 1)
    sw = (cross < same) & scored
    per = sw.float().sum((1, 2)) / scored.float().sum((1, 2)).clamp_min(1)
    return dict(swap_rate=round((sw.sum() / scored.sum().clamp_min(1)).item(), 4), share_scored=round(scored.float().mean().item(), 4)), per, scored.sum((1, 2)) > 0


class _Shifted:
    """truth view whose future starts at frame t0 (tracking starts from the recorded positions at t0)."""
    def __init__(self, truth, t0, n):
        self.pos, self.glyphs, self.labels = truth.pos[:n, :, t0:], truth.glyphs[:n], truth.labels[:n]


def _shift(truth, t0, n):
    return _Shifted(truth, t0, n)


def draw(glyphs, pos):
    """glyphs (n, 2, 32, 32), pos (n, T, 2, 2) -> (n, 1, T, 64, 64)."""
    return torch.stack([render(glyphs, pos[:, t, None].long())[:, 0] for t in range(pos.shape[1])], 1)[:, None]


@torch.no_grad()
def swap_controls(truth, nets, tok, dev, n):
    pos = truth.pos[:n, 0].long()
    g = truth.glyphs[:n]
    true = draw(g, pos)
    swapped = true.clone()
    swapped[:, :, 3:] = draw(g.flip(1), pos[:, 3:])
    rec = torch.cat([tok.decode_codes(tok.encode_codes(true[i:i + 128, 0].to(dev))).float().cpu() for i in range(0, n, 128)])[:, None]
    res = {}
    # the exchanged control is scored on the frames after the exchange (future frames 3-9), as in audit_identity_swap.py
    res["glyphs exchange paths from future frame 3 (frames 3-9 only)"] = swap_metric(swapped[:, :, 3:], _shift(truth, 3, n), nets)[0]
    for name, v in (("true futures", true), ("true futures through the multiscale tokenizer", rec), ("glyphs exchange paths from future frame 3", swapped),
                    ("one glyph on both paths", draw(torch.stack([g[:, 0], g[:, 0]], 1), pos)), ("wrong digits", draw(g.roll(1, 0), pos))):
        res[name] = swap_metric(v, truth, nets)[0]
        print("swap control", name, res[name], flush=True)
    res["rule"] = SWAP_RULE
    res["valid"] = (res["true futures"]["swap_rate"] <= SWAP_RULE["true_max"] and
                    res["true futures through the multiscale tokenizer"]["swap_rate"] <= SWAP_RULE["true_tokenizer_max"] and
                    res["glyphs exchange paths from future frame 3 (frames 3-9 only)"]["swap_rate"] >= SWAP_RULE["swapped_min"])
    return res


@torch.no_grad()
def speed(models, tok, arm, dev, bs=32, reps=5):
    x = eval_set("test", bs, 15).to(dev)
    z = tok.encode_latent(x[:, :5])
    w, mode = ARMS[arm]
    g = models[w]
    codes = tok.encode_codes(x[:, 5:])
    ts = []
    for _ in range(reps + 2):
        torch.cuda.synchronize(); t = time.time()
        if mode == "oracle":
            g.generate(tok, z, oracle=codes, oracle_levels=M + 1, random_levels=list(RANDOM))
        else:
            g.generate_rev(tok, z, mode)
        torch.cuda.synchronize()
        ts.append(time.time() - t)
    return round(1000 * float(np.median(ts[2:])) / bs, 3)


@torch.no_grad()
def code_changes(models, tok, dev, pool=40000, chunk=2000, k=4):
    digits = load_digits(train=False)
    rng = np.random.default_rng(9999)
    keep = []
    for _ in range(pool // chunk):
        v, b4, _ = make_batch_state(rng, digits, chunk)
        keep.append(v[determined(b4).all((1, 2))])
    x = torch.from_numpy(np.concatenate(keep))
    true = [torch.cat(c).cpu() for c in zip(*[tok.encode_codes(x[i:i + 256, 5:].to(dev)) for i in range(0, len(x), 256)])]
    res = dict(n_videos=len(x), k=k, definition="fully determined futures only; changed = revised code != draft code; corrected = changed and "
               "revised == recorded; corrupted = changed and draft == recorded; shares of all codes of the level")
    for arm in ("A2", "A3", "A4", "A6"):
        tot = {key: torch.zeros(M + 1) for key in ("changed", "corrected", "corrupted", "draft_right", "rev_right")}
        cnt = torch.zeros(M + 1)
        for j in range(k):
            _, infos = gen(models, tok, arm, x, j, dev, want_info=True)
            dc = [torch.cat([inf["draft_codes"][l] for inf in infos]) for l in range(M + 1)]
            rc = [torch.cat([inf["rev_codes"][l] for inf in infos]) for l in range(M + 1)]
            for l in range(M + 1):
                ch = dc[l] != rc[l]
                tot["changed"][l] += ch.sum(); tot["corrected"][l] += (ch & (rc[l] == true[l])).sum()
                tot["corrupted"][l] += (ch & (dc[l] == true[l])).sum()
                tot["draft_right"][l] += (dc[l] == true[l]).sum(); tot["rev_right"][l] += (rc[l] == true[l]).sum()
                cnt[l] += dc[l].numel()
        res[arm] = {key: [round(v, 4) for v in (val / cnt).tolist()] for key, val in tot.items()}
        res[arm]["counts_corrected_vs_corrupted"] = [int(tot["corrected"].sum()), int(tot["corrupted"].sum())]
    return res


def better(pr, key):
    m, lo, hi = pr[key]
    return lo > 0 if key in ("identity",) else hi < 0      # identity: higher is better; det_err, swap: lower is better


def main():
    quick = '--quick' in sys.argv  # code test: tiny sizes, A0 stands in for A1 if it is not trained yet; nothing reported
    dev = setup_gpu()
    used = used_min()
    if used + EST_MIN > BUDGET_TOTAL_MIN:
        print(f"budget guard: {used:.1f} used + {EST_MIN} estimated > {BUDGET_TOTAL_MIN}; not starting"); sys.exit(2)
    t0 = time.time()
    n_fvd, n_ctx, K = (64, 16, 2) if quick else (2048, 256, 10)
    tok = load_tok(TOK, dev)
    models = {"A0": load_rev(A0P, tok, dev, init_only=True)[0].eval(), "A1": (load_rev(A1P, tok, dev)[0] if os.path.exists(A1P) else load_rev(A0P, tok, dev, init_only=True)[0]).eval(), "A2": load_rev(A2P, tok, dev)[0].eval()}
    test = eval_set("test", 2048, 15)
    i3d = I3DFeatures(dev)
    real_f = np.load(os.path.join(NCM, "results", "real_i3d_test2048.npy"))
    truth, nets = corrected_truth(n_ctx), load_probe()
    sc = swap_controls(truth, nets, tok, dev, n_ctx)
    dump(sc, "swap_metric_controls_quick.json" if quick else "swap_metric_controls.json")
    rows, per, partial = {}, {}, False
    rowf = open(os.path.join(paths.RESULTS, "eval_v2_rows_quick.jsonl" if quick else "eval_v2_rows.jsonl"), "a")
    for arm in ARMS:
        if used + (time.time() - t0) / 60 > BUDGET_TOTAL_MIN - 3:
            print("budget guard: stopping before", arm); partial = True; break
        ta = time.time()
        f, _ = gen(models, tok, arm, test[:n_fvd], 0, dev)
        fvd = frechet(i3d(torch.cat([test[:n_fvd, :5], f], 1), bs=8), real_f[:n_fvd])
        samples, infos = [], []
        for j in range(K):
            s, inf = gen(models, tok, arm, test[:n_ctx], j, dev, want_info=True)
            samples.append(s); infos.append(inf)
        v = torch.stack(samples, 1)
        gt = test[:n_ctx, 5:]
        ss = torch.stack([ssim_frames(v[:, j].reshape(-1, 64, 64), gt.reshape(-1, 64, 64)).view(n_ctx, 10) for j in range(K)])
        ps = torch.stack([psnr_frames(v[:, j].reshape(-1, 64, 64), gt.reshape(-1, 64, 64)).view(n_ctx, 10) for j in range(K)])
        ar = torch.arange(n_ctx)
        r, p = score_v2(v, truth, nets)
        sw, sw_per, sw_has = swap_metric(v, truth, nets)
        p["swap"], p["has_swap"] = sw_per, sw_has
        r.update(arm=arm, model=ARMS[arm][0], mode=ARMS[arm][1], transformer_calls=CALLS[arm], prefix_passes=1, calls_note=CALLS_NOTE.get(arm, ""),
                 fvd=round(float(fvd), 2), n_fvd=n_fvd, **sw,
                 ssim_best=round(ss[ss.mean(-1).argmax(0), ar].mean().item(), 4), ssim_mean=round(ss.mean().item(), 4),
                 psnr_best=round(ps[ps.mean(-1).argmax(0), ar].mean().item(), 3), psnr_mean=round(ps.mean().item(), 3),
                 ms_per_video=speed(models, tok, arm, dev))
        if infos[0] and "rev_codes" in infos[0][0]:
            ch = torch.zeros(M + 1); nn_ = torch.zeros(M + 1)
            for inf_j in infos:
                for inf in inf_j:
                    for l in range(M + 1):
                        ch[l] += (inf["draft_codes"][l] != inf["rev_codes"][l]).sum(); nn_[l] += inf["draft_codes"][l].numel()
            r["codes_changed_all_videos"] = [round(x_, 4) for x_ in (ch / nn_).tolist()]
        r["arm_gpu_sec"] = round(time.time() - ta, 1)
        rows[arm], per[arm] = r, p
        rowf.write(json.dumps(r) + "\n"); rowf.flush()
        print(json.dumps(r), flush=True)
    res = dict(rows=rows, swap_controls=sc, partial=partial)
    if not partial:
        pairs = {}
        for x_, y_ in (("A2", "A1"), ("A2", "A3"), ("A2", "A2off"), ("A2", "A6"), ("A2", "A8"), ("A2", "A7"), ("A1", "A0"), ("A8", "A2off"), ("A6", "A2off")):
            pr = dict(identity=boot(per[x_]["identity"], per[y_]["identity"]),
                      det_err=boot(per[x_]["det_err"], per[y_]["det_err"], per[x_]["has_det"]),
                      swap=boot(per[x_]["swap"], per[y_]["swap"], per[x_]["has_swap"] & per[y_]["has_swap"]),
                      fvd=round(rows[x_]["fvd"] - rows[y_]["fvd"], 2))
            pairs[f"{x_}-{y_}"] = pr
        c2, c0 = rows["A2"], rows["A2off"]
        collapse = dict(free_spread_ratio=round(c2["free_spread"] / max(c0["free_spread"], 1e-9), 4),
                        energy_free_diff=round(c2["energy_free"] - c0["energy_free"], 4),
                        free_dist_to_recorded_diff=round(c2["free_dist_to_recorded"] - c0["free_dist_to_recorded"], 4),
                        illegal_diff=round(c2["illegal"] - c0["illegal"], 4), spread_corr=[c0["spread_corr"], c2["spread_corr"]])
        collapse["flag"] = collapse["free_spread_ratio"] < 0.8 and collapse["energy_free_diff"] > 0
        codes = code_changes(models, tok, dev, pool=4000, k=1) if quick else code_changes(models, tok, dev)
        b = lambda y_: any(better(pairs[f"A2-{y_}"], kk) for kk in ("identity", "det_err"))
        prereg = dict(beats_A1=b("A1"), beats_A3=b("A3"), fvd_not_worse_than_A1_by_10=pairs["A2-A1"]["fvd"] <= 10, collapse_flag=collapse["flag"])
        prereg["revision_helps"] = prereg["beats_A1"] and prereg["beats_A3"] and prereg["fvd_not_worse_than_A1_by_10"] and not collapse["flag"]
        cc = codes["A2"]["counts_corrected_vs_corrupted"]
        amended = dict(beats_A2off=b("A2off"), beats_A6_posthoc_argmax=b("A6"), beats_A8_greedy_cascade=b("A8"),
                       fvd_not_worse_than_A2off_by_10=pairs["A2-A2off"]["fvd"] <= 10, collapse_flag=collapse["flag"],
                       corrects_more_than_corrupts=cc[0] > cc[1],
                       exploratory=dict(beats_A3_blind=b("A3"), beats_A1=b("A1"), beats_A7=b("A7"), swap_metric_valid=sc["valid"]))
        amended["revision_helps"] = all(amended[k] for k in ("beats_A2off", "beats_A6_posthoc_argmax", "beats_A8_greedy_cascade",
                                                             "fvd_not_worse_than_A2off_by_10", "corrects_more_than_corrupts")) and not collapse["flag"]
        res.update(pairs=pairs, collapse=collapse, code_changes_fully_determined=codes, verdict_preregistered=prereg, verdict_amended=amended)
    torch.cuda.synchronize()
    sec = time.time() - t0
    res["gpu_sec"] = round(sec, 1)
    res["quick"] = quick
    dump(res, "eval_v2_quick.json" if quick else "eval_v2.json")
    print(json.dumps({k: res[k] for k in res if k not in ("rows",)}, indent=1, default=str))
    print("GPU minutes used so far:", round(ledger("eval_v2_quick" if quick else "eval_v2", sec), 2))


if __name__ == "__main__":
    main()
