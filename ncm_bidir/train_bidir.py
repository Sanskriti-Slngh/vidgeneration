"""Fine-tunes for DESIGN_v2 (all settings fixed in CFG before training; precision and step count come from the profile).

  --mode norev   A1: gen_ncm_10k + the normal NCM loss on all 16 videos of each batch.
  --mode rev     A2: gen_ncm_10k + the normal NCM loss on 8 videos + the revision loss on 8
                 (6 full: 3 on-policy + 3 corrupted; 2 blind: 1 on-policy + 1 corrupted).
  --overfit      G2: start from overfit_ncm, its 128 videos, revision objective, then test revision of corrupted drafts.
  --profile      G1: seconds per step and memory for both modes and each precision (random glyphs if MNIST is missing).
On-policy drafts come from a frozen copy of the starting model; their targets are the nearest of 16 valid futures (simdata.choose_targets).
"""
import argparse, contextlib, json, math, os, sys, time
import numpy as np
import torch

import paths
from paths import NCM, RESULTS
from util import dump, ledger, setup_gpu, used_min, BUDGET_TRAIN_MIN
from train_gen import load_tok, encode_batch
from revise import M, load_rev
from simdata import SimStream, candidate_videos, choose_targets

CFG = dict(batch=16, lr=1e-4, lr_floor=0.1, warmup=100, wd=0.05, betas=(0.9, 0.95), clip=1.0, seed=0, data_seed=20261222,
           n_fwd=8, n_full_on=3, n_full_cor=3, n_blind_on=1, n_blind_cor=1, m_cand=16, temperature=1.0, ckpt_every=500,
           overfit_steps=300, overfit_pass=0.95, overfit_rho=0.5)
START = os.path.join(NCM, "runs", "gen_ncm_10k", "gen.pt")
OVERFIT_START = os.path.join(NCM, "runs", "overfit_ncm", "gen.pt")
TOK = os.path.join(NCM, "runs", "tok_joint")
SETTINGS = os.path.join(RESULTS, "SETTINGS.json")


def autocast(prec):
    if prec == "fp32":
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=torch.float16 if prec == "fp16" else torch.bfloat16)


def digits_or_random(allow_random):
    try:
        from data import load_digits
        return load_digits(train=True), "mnist"
    except FileNotFoundError:
        if not allow_random:
            raise
        return np.random.default_rng(0).integers(0, 256, size=(60000, 32, 32)).astype(np.uint8), "random_glyphs"


def corrupt_contribs(tok, codes, rho_fixed=None):
    """True codes of levels 0..M with a share rho ~ U(0,1) per video (or fixed) replaced by uniform random codes -> contributions."""
    B, dev = codes[0].shape[0], codes[0].device
    rho = torch.full((B, 1), rho_fixed, device=dev) if rho_fixed is not None else torch.rand(B, 1, device=dev)
    out = []
    with torch.no_grad():
        for k in range(M + 1):
            c = torch.where(torch.rand(codes[k].shape, device=dev) < rho, torch.randint_like(codes[k], tok.vq.vocab[k]), codes[k])
            out.append(tok.vq.embed_level(k, c))
    return out


def onpolicy(tok, teacher, z_ctx, x, b4, gl, seed, prec):
    """Frozen model's draft of levels 0..M and the codes of the nearest valid future. Returns contribs, targets, chose_recorded, times."""
    t0 = time.time()
    with torch.no_grad(), autocast(prec):
        contribs, _, _ = teacher.draft(tok, z_ctx, CFG["temperature"])
    torch.cuda.synchronize(); t1 = time.time()
    cands = candidate_videos(x.cpu(), b4, gl, CFG["m_cand"], seed, z_ctx.device)
    tgt, j, _ = choose_targets(tok, cands, sum(contribs), M)
    torch.cuda.synchronize(); t2 = time.time()
    return contribs, tgt, (j == 0), (t1 - t0, t2 - t1)


def cat_contribs(a, b):
    return [torch.cat([x, y]) for x, y in zip(a, b)]


def step_losses(mode, model, teacher, tok, x, b4, gl, step_seed, prec, timing=None):
    """One batch -> (loss, log dict)."""
    z_ctx, codes = encode_batch(tok, x)
    log = {}
    if mode == "norev":
        with autocast(prec):
            l, ces, accs = model.loss(tok, z_ctx, codes)
        log.update(fwd_ce=ces.tolist())
        return l, log
    n = CFG["n_fwd"]
    with autocast(prec):
        lf, ces, _ = model.loss(tok, z_ctx[:n], [c[:n] for c in codes])
    log.update(fwd_ce=ces.tolist())
    total, cnt = lf * n, n
    i = n
    for rmode, n_on, n_cor in (("full", CFG["n_full_on"], CFG["n_full_cor"]), ("blind", CFG["n_blind_on"], CFG["n_blind_cor"])):
        on, cor = slice(i, i + n_on), slice(i + n_on, i + n_on + n_cor)
        i += n_on + n_cor
        c_on, t_on, rec, tt = onpolicy(tok, teacher, z_ctx[on], x[on], b4[on.start:on.stop], gl[on], step_seed * 7 + (rmode == "blind"), prec)
        if timing is not None:
            timing["draft"] += tt[0]; timing["cand"] += tt[1]
        c_cor = corrupt_contribs(tok, [c[cor] for c in codes])
        contribs = cat_contribs(c_on, c_cor)
        targets = [torch.cat([a, c[cor]]) for a, c in zip(t_on, codes)]
        zc = torch.cat([z_ctx[on], z_ctx[cor]])
        with autocast(prec):
            lr_, ces_r, accs_r = model.rev_loss(tok, zc, contribs, targets, rmode)
        total, cnt = total + lr_ * (n_on + n_cor), cnt + n_on + n_cor
        log[f"{rmode}_ce"] = ces_r.tolist()
        log[f"{rmode}_acc"] = accs_r.tolist()
        log[f"{rmode}_target_is_recorded"] = rec.float().mean().item()
    return total / cnt, log


def make_opt(model, steps):
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        (decay if p.ndim >= 2 and "emb" not in n_ and "query" not in n_ else no_decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": CFG["wd"]}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=CFG["lr"], betas=CFG["betas"], fused=True)
    f = CFG["lr_floor"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / CFG["warmup"]) * (f + (1 - f) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))
    return opt, sched


def train(mode, steps, prec, out, start, fixed=0, digits=None, log_every=50):
    dev = torch.device("cuda")
    torch.manual_seed(CFG["seed"])
    tok = load_tok(TOK, dev)
    model, _ = load_rev(start, tok, dev, init_only=True)
    model.train()
    teacher = None
    if mode == "rev":
        teacher, _ = load_rev(start, tok, dev, init_only=True)
        teacher.eval().requires_grad_(False)
    stream = SimStream(digits, CFG["batch"], CFG["data_seed"], fixed=fixed)
    opt, sched = make_opt(model, steps)
    scaler = torch.amp.GradScaler("cuda", enabled=(prec == "fp16"))
    os.makedirs(out, exist_ok=True)
    base_cfg = torch.load(start, map_location="cpu", weights_only=True)["cfg"]
    cfg = dict(base_cfg, model="rev_ncm", bidir_mode=mode, start=os.path.relpath(start, paths.HERE), steps=steps, precision=prec,
               fixed=fixed, bidir_cfg=CFG)
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1, default=str)
    logf = open(os.path.join(out, "log.jsonl"), "a")
    torch.cuda.synchronize(); t0 = time.time()
    for step in range(1, steps + 1):
        x, b4, gl = stream.next()
        x = x.to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        loss, log = step_losses(mode, model, teacher, tok, x, b4, gl, step, prec)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["clip"])
        scaler.step(opt); scaler.update(); sched.step()
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        if step % log_every == 0 or step == 1:
            row = dict(step=step, loss=round(loss.item(), 4), gnorm=round(gn.item(), 3), lr=sched.get_last_lr()[0],
                       sec=round(time.time() - t0, 1), **{k: (round(v, 4) if isinstance(v, float) else [round(u, 3) for u in v]) for k, v in log.items()})
            logf.write(json.dumps(row) + "\n"); logf.flush()
            print(json.dumps(row), flush=True)
        if step % CFG["ckpt_every"] == 0 or step == steps:
            torch.save({"cfg": cfg, "state": model.state_dict()}, os.path.join(out, f"step{step:06d}.pt"))
    torch.cuda.synchronize()
    sec = time.time() - t0
    torch.save({"cfg": cfg, "state": model.state_dict()}, os.path.join(out, "gen.pt"))
    json.dump(dict(steps=steps, train_sec=round(sec, 1), peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)),
              open(os.path.join(out, "final.json"), "w"), indent=1)
    return model, tok, sec


@torch.no_grad()
def overfit_test(model, tok, digits):
    """Revision of corrupted drafts (rho fixed) on the 128 pool videos: share of true codes recovered per level 0..M (full mode)."""
    model.eval()
    dev = torch.device("cuda")
    from simdata import make_batch_state
    v, _, _ = make_batch_state(np.random.default_rng(777), digits, 128)
    g = torch.Generator(device=dev).manual_seed(1)
    hits = torch.zeros(M + 1)
    for i in range(0, 128, 32):
        x = torch.from_numpy(v[i:i + 32]).to(dev)
        z_ctx, codes = encode_batch(tok, x)
        torch.manual_seed(100 + i)
        contribs = corrupt_contribs(tok, codes, CFG["overfit_rho"])
        logits = model.rev_logits(tok, contribs, "full", z_ctx=z_ctx)
        hits += torch.stack([(lg.argmax(-1) == codes[k]).float().sum(1).mean().cpu() / codes[k].shape[1] for k, lg in enumerate(logits)]) * len(x)
    return (hits / 128).tolist()


def profile(precs, n_steps=12):
    dev = setup_gpu()
    digits, src = digits_or_random(allow_random=True)
    res = dict(digits=src, bf16_native=torch.cuda.is_bf16_supported(including_emulation=False), runs={})
    tok = load_tok(TOK, dev)
    model, _ = load_rev(START, tok, dev, init_only=True)
    teacher, _ = load_rev(START, tok, dev, init_only=True)
    teacher.eval().requires_grad_(False)
    t_all = time.time()
    for prec in precs:
        for mode in ("norev", "rev"):
            model.train()
            opt, _ = make_opt(model, 100)
            scaler = torch.amp.GradScaler("cuda", enabled=(prec == "fp16"))
            stream = SimStream(digits, CFG["batch"], 123)
            torch.cuda.reset_peak_memory_stats()
            times, timing, finite = [], dict(draft=0.0, cand=0.0), True
            for s in range(n_steps):
                x, b4, gl = stream.next()
                x = x.to(dev)
                torch.cuda.synchronize(); t = time.time()
                if s == 4:
                    timing = dict(draft=0.0, cand=0.0)
                opt.zero_grad(set_to_none=True)
                loss, _ = step_losses(mode, model, teacher, tok, x, b4, gl, s, prec, timing=timing)
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
                torch.cuda.synchronize()
                times.append(time.time() - t)
                finite &= bool(torch.isfinite(loss))
            m = n_steps - 4
            res["runs"][f"{mode}_{prec}"] = dict(sec_per_step=round(float(np.mean(times[4:])), 4), draft_sec_per_step=round(timing["draft"] / m, 4),
                                                cand_sec_per_step=round(timing["cand"] / m, 4), peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                                                loss_finite=finite)
            print(prec, mode, res["runs"][f"{mode}_{prec}"], flush=True)
            model.load_state_dict(torch.load(START, map_location="cpu", weights_only=True)["state"], strict=False)
            with torch.no_grad():
                model.rev_emb.zero_()
    torch.cuda.synchronize()
    sec = time.time() - t_all
    # choice rule fixed in DESIGN_v2 G1: bf16 if native; else fp16 if >= 1.3x faster than fp32 with finite losses; else fp32
    r = res["runs"]
    if res["bf16_native"] and "rev_bf16" in r:
        prec = "bf16"
    elif "rev_fp16" in r and r["rev_fp16"]["loss_finite"] and r["norev_fp16"]["loss_finite"] and r["rev_fp32"]["sec_per_step"] >= 1.3 * r["rev_fp16"]["sec_per_step"]:
        prec = "fp16"
    else:
        prec = "fp32"
    s_rev, s_norev = r[f"rev_{prec}"]["sec_per_step"], r[f"norev_{prec}"]["sec_per_step"]
    budget = BUDGET_TRAIN_MIN * 60
    t_overfit = CFG["overfit_steps"] * s_rev
    steps = int((budget * 0.95 - t_overfit) / (s_rev + s_norev) // 100 * 100)  # 5% margin, whole hundreds
    res["choice"] = dict(precision=prec, steps_each=steps, est_overfit_min=round(t_overfit / 60, 2), est_rev_min=round(steps * s_rev / 60, 2),
                         est_norev_min=round(steps * s_norev / 60, 2), est_total_train_min=round((t_overfit + steps * (s_rev + s_norev)) / 60, 2))
    res["gpu_sec"] = round(sec, 1)
    dump(res, "profile.json")
    ledger("profile", sec)
    print(json.dumps(res["choice"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["norev", "rev"])
    ap.add_argument("--overfit", action="store_true")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--precs", default="fp32,fp16")
    a = ap.parse_args()
    if a.profile:
        return profile(a.precs.split(","))
    setup_gpu()
    st = json.load(open(SETTINGS))  # written from profile.json before training
    digits, _ = digits_or_random(allow_random=False)
    if a.overfit:
        model, tok, sec = train("rev", CFG["overfit_steps"], st["precision"], os.path.join(paths.HERE, "runs", "overfit_rev"), OVERFIT_START,
                                fixed=128, digits=digits, log_every=25)
        acc = overfit_test(model, tok, digits)
        r = dict(recovered_per_level=[round(v, 4) for v in acc], threshold=CFG["overfit_pass"], ok=min(acc) >= CFG["overfit_pass"], train_sec=round(sec, 1))
        dump(r, "g2_overfit.json")
        ledger("g2_overfit", sec)
        print(json.dumps(r))
        sys.exit(0 if r["ok"] else 1)
    out = os.path.join(paths.HERE, "runs", f"ft_{a.mode}")
    assert not os.path.exists(os.path.join(out, "gen.pt")), "run exists: not overwriting"
    _, _, sec = train(a.mode, st["steps_each"], st["precision"], out, START, digits=digits)
    total = ledger(f"train_{a.mode}", sec)
    print("GPU minutes used so far:", round(total, 2))


if __name__ == "__main__":
    main()
