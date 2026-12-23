"""Evaluation of all arms (DESIGN_v2 sections 2 and 6), matched seeds, fp32. -> results/eval.json (+ per-arm rows in eval_rows.jsonl)

Per arm:   FVD (2048 test videos, 1 sample), SSIM/PSNR best@10 and mean (256 x 10), probe scores on the same 256 x 10 samples with
           the corrected truth (determined frames and legal trajectories from the state BEFORE the last context frame's wall check),
           revision code changes, ms per video.
Pairs:     paired bootstrap over the 256 contexts for A2-A1, A2-A3, A2-A2off (identity, determined position error).
Collapse:  A2 vs A2off on identical drafts: free-frame spread, energy distance, distance to the recorded future.
Codes:     on ~1.7% fully determined videos from a pool of 40,000 (seed 9999): per level, codes changed / corrected / corrupted.
usage: python eval_bidir.py [--quick]   (--quick: tiny sizes, code test only, nothing reported)
"""
import argparse, json, os, sys, time
import numpy as np
import torch

import paths
from paths import NCM
from util import dump, ledger, setup_gpu
from train_gen import load_tok
from revise import M, RANDOM, load_rev
from simdata import make_batch_state, determined, futures
from data import eval_set, load_digits
from sim import simulate
from evaluate import ssim_frames, psnr_frames
from fvd import I3DFeatures, frechet
from probe import Truth, _graph, legal_distance, load_probe, locate, track, identity, _pair_dist

TOK = os.path.join(NCM, "runs", "tok_joint")
A0P = os.path.join(NCM, "runs", "gen_ncm_10k", "gen.pt")
A1P = os.path.join(paths.HERE, "runs", "ft_norev", "gen.pt")
A2P = os.path.join(paths.HERE, "runs", "ft_rev", "gen.pt")
ARMS = dict(A0=("A0", "off"), A1=("A1", "off"), A2=("A2", "full"), A2off=("A2", "off"), A3=("A2", "blind"), A4=("A2", "reencode"), A5=("A0", "oracle"))
PASSES = dict(A0=8, A1=8, A2=9, A2off=8, A3=9, A4=8, A5=3)


def seed_for(j, i):
    return 777_000 + 100_003 * j + i


@torch.no_grad()
def gen(models, tok, arm, x, j, dev, bs=256, want_info=False):
    """Frames (n, 10, 64, 64) for sample j of every context in x (cpu), and per-batch info (draft / revised codes)."""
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


def corrected_truth(n, m=50):
    """probe.Truth with the determined frames, the true futures and the legal-trajectory graphs taken from the state before the last
    context frame's wall check (concept_study/sim.py definition), so a hidden bounce in frame 4 counts as uncertainty, not error."""
    tr = Truth("test", n, m=1)
    s = simulate(4321, 2048, False)  # the test split is one batch of 2048: simulate all, keep the first n
    assert torch.equal(torch.from_numpy(s["video"][:n, 5:]), tr.video)
    b4 = s["before4"][:n]
    rec = torch.from_numpy(s["pos"][:n, 5:]).float()[:, None]                       # n, 1, 10, 2, 2
    fut, _ = futures(b4, m - 1, 1)
    tr.pos = torch.cat([rec, torch.from_numpy(fut).float()], 1)                     # n, m, 10, 2, 2
    tr.det = torch.from_numpy(determined(b4))                                       # n, 10, 2
    tr.graphs11 = [[_graph(tuple(int(v) for v in b4[i, d]), 11) for d in range(2)] for i in range(n)]
    return tr


def score_v2(videos, truth, nets):
    """probe.score with the corrected truth; also returns per-context values for the bootstrap."""
    net, loc = nets
    n, k, T = videos.shape[:3]
    flat = videos.reshape(-1, 64, 64)
    true, det = truth.pos[:n], truth.det[:n]
    pos = track(locate(loc, flat).view(n * k, T, 2, 2), true[:, 0, 0, None].expand(-1, k, -1, -1).reshape(-1, 2, 2)).view(n, k, T, 2, 2)
    free = ~det
    err = (pos - true[:, :1]).norm(dim=-1).mean(1)                                   # n, T, 2  (vs the recorded future)
    mine, real, cross = _pair_dist(pos), _pair_dist(true), _pair_dist(pos, true)
    energy = 2 * cross - mine - real
    ill = []
    for i in range(n):
        for d in range(2):
            fr = np.r_[False, free[i, :, d].numpy()]                                  # layer 0 = frame 4 (not scored)
            p = np.concatenate([np.zeros((k, 1, 2), np.float32), pos[i, :, :, d].numpy()], 1)
            ill.append(legal_distance(p, truth.graphs11[i][d], fr))
    ill = np.concatenate(ill)
    ident = identity(net, flat, truth.labels[:n, None, None].expand(-1, k, T, -1).reshape(-1, 2)).view(n, k, T)
    rec_dist = (pos - true[:, :1]).norm(dim=-1)                                       # n, k, T, 2
    dm = det.float()
    per = dict(identity=ident.mean((1, 2)),
               det_err=(err * dm).sum((1, 2)) / dm.sum((1, 2)).clamp_min(1),
               free_spread=(mine * (1 - dm)).sum((1, 2)) / (1 - dm).sum((1, 2)).clamp_min(1),
               true_free_spread=(real * (1 - dm)).sum((1, 2)) / (1 - dm).sum((1, 2)).clamp_min(1),
               has_det=dm.sum((1, 2)) > 0, has_free=(1 - dm).sum((1, 2)) > 0)
    hf = per["has_free"]
    r = dict(n=n, k=k, identity=ident.mean().item(), identity_per_frame=[round(v, 3) for v in ident.mean((0, 1)).tolist()],
             det_err=err[det].mean().item(), det_spread=mine[det].mean().item(), free_spread=mine[free].mean().item(),
             true_free_spread=real[free].mean().item(), illegal=float(np.nanmean(ill)), energy=energy.mean().item(),
             energy_det=energy[det].mean().item(), energy_free=energy[free].mean().item(),
             free_dist_to_recorded=rec_dist.mean(1)[free].mean().item(),
             spread_corr=float(np.corrcoef(per["free_spread"][hf].numpy(), per["true_free_spread"][hf].numpy())[0, 1]))
    return {a: round(b, 4) if isinstance(b, float) else b for a, b in r.items()}, per


def boot(a, b, mask=None, B=2000, seed=0):
    """Paired bootstrap of mean(a - b) over contexts -> (mean, lo, hi)."""
    d = (a - b).numpy().astype(np.float64)
    if mask is not None:
        d = d[mask.numpy()]
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return [round(float(d.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


@torch.no_grad()
def speed(models, tok, arm, dev, bs=32, reps=5):
    x = eval_set("test", bs, 15).to(dev)
    z = tok.encode_latent(x[:, :5])
    w, mode = ARMS[arm]
    g = models[w]
    codes = tok.encode_codes(x[:, 5:])
    ts = []
    for r in range(reps + 2):
        torch.cuda.synchronize(); t = time.time()
        if mode == "oracle":
            g.generate(tok, z, oracle=codes, oracle_levels=M + 1, random_levels=list(RANDOM))
        else:
            g.generate_rev(tok, z, mode)
        torch.cuda.synchronize()
        ts.append(time.time() - t)
    return round(1000 * float(np.median(ts[2:])) / bs, 3)


@torch.no_grad()
def code_changes(models, tok, dev, pool=40000, chunk=2000, k=4, quick=False):
    """Fully determined videos only: per level, share of codes changed, corrected (to the recorded code) and corrupted (away from it)."""
    digits = load_digits(train=False)
    rng = np.random.default_rng(9999)
    keep = []
    for _ in range(pool // chunk):
        v, b4, _ = make_batch_state(rng, digits, chunk)
        keep.append(v[determined(b4).all((1, 2))])
    x = torch.from_numpy(np.concatenate(keep))
    res = dict(n_videos=len(x), k=k)
    true = [torch.cat(c) for c in zip(*[tok.encode_codes(x[i:i + 256, 5:].to(dev)) for i in range(0, len(x), 256)])]
    true = [t.cpu() for t in true]
    for arm in ("A2", "A3", "A4"):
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
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    dev = setup_gpu()
    t0 = time.time()
    n_fvd, n_ctx, K, pool = (64, 16, 3, 4000) if a.quick else (2048, 256, 10, 40000)
    tok = load_tok(TOK, dev)
    models = {"A0": load_rev(A0P, tok, dev, init_only=True)[0].eval()}
    if a.quick:  # code test before training: the fine-tuned runs do not exist yet, so stand in with A0
        models["A1"] = models["A2"] = models["A0"]
    else:
        models["A1"] = load_rev(A1P, tok, dev)[0].eval()
        models["A2"] = load_rev(A2P, tok, dev)[0].eval()
    test = eval_set("test", 2048, 15)
    i3d = I3DFeatures(dev)
    real_f = np.load(os.path.join(NCM, "results", "real_i3d_test2048.npy"))
    truth, nets = corrected_truth(n_ctx), load_probe()
    rows, per = {}, {}
    rowf = open(os.path.join(paths.RESULTS, "eval_rows_quick.jsonl" if a.quick else "eval_rows.jsonl"), "a")
    for arm in ARMS:
        ta = time.time()
        f, _ = gen(models, tok, arm, test[:n_fvd], 0, dev)
        fvd = frechet(i3d(torch.cat([test[:n_fvd, :5], f], 1), bs=8), real_f[:n_fvd])
        samples, infos = [], []
        for j in range(K):
            s, inf = gen(models, tok, arm, test[:n_ctx], j, dev, want_info=True)
            samples.append(s); infos.append(inf)
        v = torch.stack(samples, 1)                                                   # n, K, 10, 64, 64
        gt = test[:n_ctx, 5:]
        ss = torch.stack([ssim_frames(v[:, j].reshape(-1, 64, 64), gt.reshape(-1, 64, 64)).view(n_ctx, 10) for j in range(K)])
        ps = torch.stack([psnr_frames(v[:, j].reshape(-1, 64, 64), gt.reshape(-1, 64, 64)).view(n_ctx, 10) for j in range(K)])
        ar = torch.arange(n_ctx)
        r, p = score_v2(v, truth, nets)
        r.update(arm=arm, passes=PASSES[arm], fvd=round(float(fvd), 2), n_fvd=n_fvd,
                 ssim_best=round(ss[ss.mean(-1).argmax(0), ar].mean().item(), 4), ssim_mean=round(ss.mean().item(), 4),
                 psnr_best=round(ps[ps.mean(-1).argmax(0), ar].mean().item(), 3), psnr_mean=round(ps.mean().item(), 3),
                 ms_per_video=speed(models, tok, arm, dev))
        if "rev_codes" in (infos[0][0] if infos[0] else {}):
            ch = torch.zeros(M + 1); nn_ = torch.zeros(M + 1)
            for inf_j in infos:
                for inf in inf_j:
                    for l in range(M + 1):
                        ch[l] += (inf["draft_codes"][l] != inf["rev_codes"][l]).sum(); nn_[l] += inf["draft_codes"][l].numel()
            r["codes_changed_all_videos"] = [round(x_, 4) for x_ in (ch / nn_).tolist()]
        r["arm_sec"] = round(time.time() - ta, 1)
        rows[arm], per[arm] = r, p
        rowf.write(json.dumps(r) + "\n"); rowf.flush()
        print(json.dumps(r), flush=True)
    pairs = {}
    for x_, y_ in (("A2", "A1"), ("A2", "A3"), ("A2", "A2off"), ("A1", "A0")):
        pairs[f"{x_}-{y_}"] = dict(identity=boot(per[x_]["identity"], per[y_]["identity"]),
                                  det_err=boot(per[x_]["det_err"], per[y_]["det_err"], per[x_]["has_det"]),
                                  fvd=round(rows[x_]["fvd"] - rows[y_]["fvd"], 2))
    c2, c0 = rows["A2"], rows["A2off"]
    collapse = dict(free_spread_ratio=round(c2["free_spread"] / max(c0["free_spread"], 1e-9), 4),
                    energy_free_diff=round(c2["energy_free"] - c0["energy_free"], 4),
                    free_dist_to_recorded_diff=round(c2["free_dist_to_recorded"] - c0["free_dist_to_recorded"], 4))
    collapse["flag"] = collapse["free_spread_ratio"] < 0.8 and collapse["energy_free_diff"] > 0
    codes = code_changes(models, tok, dev, pool=pool, k=2 if a.quick else 4)

    def better(pr, key):  # identity: higher is better; det_err: lower is better; interval excludes 0
        m, lo, hi = pr[key]
        return lo > 0 if key == "identity" else hi < 0
    helps_vs = {y_: any(better(pairs[f"A2-{y_}"], kk) for kk in ("identity", "det_err")) for y_ in ("A1", "A3")}
    verdict = dict(beats_A1=helps_vs["A1"], beats_A3=helps_vs["A3"], fvd_not_worse_than_A1_by_10=pairs["A2-A1"]["fvd"] <= 10,
                   collapse_flag=collapse["flag"])
    verdict["revision_helps"] = verdict["beats_A1"] and verdict["beats_A3"] and verdict["fvd_not_worse_than_A1_by_10"] and not collapse["flag"]
    torch.cuda.synchronize()
    sec = time.time() - t0
    res = dict(rows=rows, pairs=pairs, collapse=collapse, code_changes_fully_determined=codes, verdict=verdict, gpu_sec=round(sec, 1),
               quick=a.quick)
    dump(res, "eval_quick.json" if a.quick else "eval.json")
    print(json.dumps(dict(pairs=pairs, collapse=collapse, codes=codes, verdict=verdict), indent=1))
    print("GPU minutes used so far:", round(ledger("eval_quick" if a.quick else "eval", sec), 2))


if __name__ == "__main__":
    main()
