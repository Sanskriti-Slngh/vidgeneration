"""E0 items 2-5 (EXPERIMENT_ROADMAP.md): leakage tests, coupled-Gumbel reproducibility, overfit criteria, the metric
re-check on GPU with the frozen thresholds, and the FVD sanity check on dev. Writes results/e0_checks.json.

usage: venv python rncm/e0_checks.py leakage|overfit|metrics|fvd
  overfit expects runs/e0/tok_{A,B,C}_overfit/tok.pt and runs/e0/gen_B_overfit/gen.pt (train_tok/train_gen --overfit 64)
"""
import json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import models as Mo  # noqa: E402
import simcoupled as S  # noqa: E402
import evalmetrics as E  # noqa: E402
import splits, ledger  # noqa: E402

dev = torch.device("cuda")
OUT = os.path.join(HERE, "results", "e0_checks.json")


def save(key, val):
    d = json.load(open(OUT)) if os.path.exists(OUT) else {}
    d[key] = val
    json.dump(d, open(OUT, "w"), indent=1)
    print(key, json.dumps(val, indent=1))


@torch.no_grad()
def leakage():
    torch.manual_seed(0)
    gen = Mo.AOGen().to(dev).eval()
    ctx = torch.randn(8, 64, 5, 8, 8, device=dev)
    codes = torch.randint(0, 1024, (8, Mo.N_TOK), device=dev)
    mask = torch.rand(8, Mo.N_TOK, device=dev) < 0.5
    other = torch.where(mask, torch.randint(0, 1024, codes.shape, device=dev), codes)
    l1, l2 = gen(ctx, codes, mask), gen(ctx, other, mask)
    r = dict(ao_logits_bit_identical_under_masked_swap=bool(torch.equal(l1, l2)))
    # gradient of the output w.r.t. the embedding rows of the masked codes' true values is zero: the masked inputs are
    # replaced by [MASK] before the lookup, so the true codes never reach the network
    gen.train()
    with torch.enable_grad():
        e = gen.emb[3].weight
        lg = gen(ctx, codes, mask)
        lg.float().sum().backward()
        used = torch.zeros(1025, dtype=torch.bool, device=dev)
        vis = codes[:, Mo.OFFS[3]:][~mask[:, Mo.OFFS[3]:]]
        used[vis] = True; used[1024] = True
        only_masked = torch.zeros(1025, dtype=torch.bool, device=dev)
        only_masked[codes[:, Mo.OFFS[3]:][mask[:, Mo.OFFS[3]:]]] = True
        only_masked &= ~used
        r["grad_on_masked_only_code_rows"] = float(e.grad[only_masked].abs().max()) if only_masked.any() else 0.0
    gen.eval()
    # decoder depends on codes only: decoding the same codes in two batches with different videos around them
    for arm in ("A", "B"):
        tok = Mo.make_tokenizer(arm).to(dev).eval()
        x = S.Source(5).single(4)[:, 5:].to(dev)
        c = tok.encode(x)
        d1 = tok.decode(c)
        c2 = [torch.cat([a, torch.randint(0, 1024, a.shape, device=dev)]) for a in c]
        d2 = tok.decode(c2)[:4]
        r[f"decoder_{arm}_function_of_codes_maxdiff"] = float((d1 - d2).abs().max())
    # coupled Gumbel tables: the same sampler run twice gives identical codes
    a, _ = Mo.run_sampler(gen, ctx, "fwd1", gumbel_seed=123)
    b, _ = Mo.run_sampler(gen, ctx, "fwd1", gumbel_seed=123)
    c, _ = Mo.run_sampler(gen, ctx, "fwd1", gumbel_seed=124)
    r["gumbel_reproducible"] = bool(torch.equal(a, b))
    r["gumbel_seed_changes_draws"] = bool(not torch.equal(a, c))
    for name in ("fwd1", "fwd2", "fwd4", "f2c16", "blind16", "rand16", "fwd2_f2c8", "f2cb1_16"):
        r[f"passes_{name}"] = Mo.run_sampler(gen, ctx, name)[1]
    r["pass"] = (r["ao_logits_bit_identical_under_masked_swap"] and r["grad_on_masked_only_code_rows"] == 0.0
                 and r["gumbel_reproducible"] and r["gumbel_seed_changes_draws"]
                 and max(r["decoder_A_function_of_codes_maxdiff"], r["decoder_B_function_of_codes_maxdiff"]) < 1e-3
                 and all(r[f"passes_{n}"] == 16 for n in ("fwd4", "f2c16", "blind16", "rand16", "fwd2_f2c8", "f2cb1_16")))
    save("leakage", r)


@torch.no_grad()
def overfit():
    r = {}
    fixed = S.Source(777).single(64)[:, 5:].to(dev)
    fa, fb, info = S.Source(778).pairs(64, "single")
    fa, fb = fa[:, 5:].to(dev), fb[:, 5:].to(dev)
    for arm in ("A", "B", "C"):
        tok = Mo.make_tokenizer(arm).to(dev)
        tok.load_state_dict(torch.load(os.path.join(HERE, "runs", "e0", f"tok_{arm}_overfit8k", "tok.pt"), map_location="cpu"))
        tok.eval()
        x = fa if arm == "C" else fixed
        rec = tok.decode(tok.encode(x)).float()
        mse = (rec - x).pow(2).flatten(1).mean(1)
        r[f"tok_{arm}_psnr"] = round(float((10 * torch.log10(1 / mse.clamp_min(1e-10))).mean()), 2)
        if arm == "C":
            za, zb = tok.embed(fa), tok.embed(fb)
            delta = (za - zb).float().pow(2).sum(-1)
            thr = 0.5 * (delta.max(1, keepdim=True).values + delta.min(1, keepdim=True).values)
            Sel = delta > thr
            sw = torch.sigmoid(tok.dec_from_q(tok.vq(torch.where(Sel[..., None], zb, za), update=False)[0]).float())
            rb = tok.decode(tok.encode(fb)).float()
            # position error of the changed digit after the draw: locator on swap-decode vs on recon of b, against
            # the true positions of b (unordered, per frame)
            det_sw, det_rb, det_true = E.detect(sw[:, None])[:, 0], E.detect(rb[:, None])[:, 0], E.detect(fb[:, None])[:, 0]
            def err(p, q):
                return torch.minimum((p - q).norm(dim=-1).sum(-1), (p - q.flip(2)).norm(dim=-1).sum(-1)) / 2
            after = torch.arange(10)[None] + 5 > torch.as_tensor(info[:, 1])[:, None]
            r["swap_err_px"] = round(float(err(det_sw, det_true)[after].mean()), 3)
            r["recon_floor_px"] = round(float(err(det_rb, det_true)[after].mean()), 3)
            r["swap_selected_median"] = float(Sel.float().sum(1).median())
    gtok = Mo.make_tokenizer("B").to(dev)
    gtok.load_state_dict(torch.load(os.path.join(HERE, "runs", "e0", "tok_B_overfit", "tok.pt"), map_location="cpu")); gtok.eval()
    gen = Mo.AOGen().to(dev)
    gen.load_state_dict(torch.load(os.path.join(HERE, "runs", "e0", "gen_B_overfit", "gen.pt"), map_location="cpu")); gen.eval()
    x = S.Source(777).single(64).to(dev)
    with torch.autocast("cuda", dtype=torch.float16):
        codes = torch.cat(gtok.encode(x[:, 5:]), 1); ctx = gtok.context(x[:, :5]).float()
        g = torch.Generator(device=dev).manual_seed(1)
        mask = torch.rand(codes.shape, generator=g, device=dev) < 0.5
        lg = gen(ctx, codes, mask)
    r["ao_recovered_r05"] = round(float((lg.argmax(-1) == codes)[mask].float().mean()), 4)
    r["pass"] = (min(r["tok_A_psnr"], r["tok_B_psnr"], r["tok_C_psnr"]) > 30 and r["ao_recovered_r05"] >= 0.99
                 and r["swap_err_px"] < r["recon_floor_px"] + 1.0)
    save("overfit", r)


@torch.no_grad()
def metrics_recheck():
    ev = S.EvalSet.cached("metric_cal", splits.seed("metric_cal"), 1024, 0, "train", 0)
    idx = np.arange(ev.n)
    fr = ev.frames[:, 5:]
    det = E.detect(fr[:, None])
    sc = E.score(det, ev, idx, frames=fr)
    r = dict(pool="metric_cal", n=ev.n, ILL_false_alarm=round(float(np.mean(sc["ill"])), 4),
             IDN_false_alarm=round(float(np.nanmean(sc["idn"])), 4), IDN_determinable=round(float(np.mean(~np.isnan(sc["idn"]))), 3),
             DET_px_on_simulator=round(float(np.nanmean(sc["det_px"])), 3))
    r["pass"] = r["ILL_false_alarm"] <= 0.025 and r["IDN_false_alarm"] <= 0.025
    save("metrics_recheck", r)


@torch.no_grad()
def fvd_sanity():
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ncm_mac", "src"))
    from fvd import I3DFeatures, frechet
    ev = S.EvalSet.cached("dev", splits.seed("dev"), 2048, 64, "train", 16)
    i3d = I3DFeatures(dev)
    fut = ev.frames[:, 5:]
    f_all = i3d(fut)
    copy = ev.frames[:, 4:5].expand(-1, 10, -1, -1)
    f_copy = i3d(copy[:1024])
    np.save(os.path.join(HERE, "runs", "evalsets", "dev_i3d_real2048.npy"), f_all)
    r = dict(pool="dev", real_vs_real_halves=round(frechet(f_all[:1024], f_all[1024:]), 2),
             copy_last_vs_real=round(frechet(f_copy, f_all[1024:]), 2))
    r["pass"] = r["real_vs_real_halves"] < r["copy_last_vs_real"]
    r["note"] = "gen_ncm_10k continuity check on dev deferred (continuity only; no study-1 decision depends on it)"
    save("fvd_sanity", r)


if __name__ == "__main__":
    job = ledger.Job(f"E0 checks {sys.argv[1]}")
    dict(leakage=leakage, overfit=overfit, metrics=metrics_recheck, fvd=fvd_sanity)[sys.argv[1]]()
    job.close()
