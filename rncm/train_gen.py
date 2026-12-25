"""Study 1, stage S1b: train the any-order (AO) generator on a frozen tokenizer arm (identical recipe for every arm).

Data: coupled simulator, single videos (MNIST train digits, held-out class pairs excluded), batch 32, 480k videos.
Conditioning: the arm's frozen encoder applied to frames 0-4 -> (B, 64, 5, 8, 8). Targets: the arm's codes of frames
5-14. Masks (fixed in advance): 50% forward pattern, 35% any-order, 15% single group; 10% of visible codes corrupted.
Loss: CE on masked positions. AdamW 4e-4, cosine, 2% warm-up, grad clip 1, fp16 + GradScaler.

Logged: training CE every 100 steps; every 7,500 videos... (VAL_EVERY steps) on 512 dev contexts, the forward-pattern
CE per group (group g masked fully, coarser visible, finer masked) and the any-order CE at r = 0.5; at 60k-video
intervals, 8 dev contexts sampled with forward s = 2 and decoded (runs/s1/gen_<arm>/samples_<videos>.pt) for the visual
record. Checkpoints at 120k, 240k and 480k videos (M3); resumable checkpoint every 1,000 steps.
usage: venv python rncm/train_gen.py --arm C
"""
import argparse, json, math, os, sys, time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import models as Mo  # noqa: E402
import simcoupled as S  # noqa: E402
import splits, ledger, rngstate  # noqa: E402

dev = torch.device("cuda")
VAL_EVERY = 1000


def load_tok(arm, path=None):
    tok = Mo.make_tokenizer(arm)
    tok.load_state_dict(torch.load(path or os.path.join(HERE, "runs", "s1", f"tok_{arm}", "tok.pt"), map_location="cpu"))
    return tok.to(dev).eval()


@torch.no_grad()
def encode_batch(tok, x):
    with torch.autocast("cuda", dtype=torch.float16):
        codes = torch.cat(tok.encode(x[:, 5:]), 1)
        ctx = tok.context(x[:, :5]).float()
    return codes, ctx


@torch.no_grad()
def val_ce(gen, vcodes, vctx):
    gen.eval()
    B = len(vcodes)
    gid = Mo.GROUP_OF.to(dev)[None].expand(B, -1)
    out = dict(fwd_ce=[])
    for g in range(4):
        mask = gid >= g
        tot = 0.0
        for i in range(0, B, 128):
            with torch.autocast("cuda", dtype=torch.float16):
                lg = gen(vctx[i:i + 128], vcodes[i:i + 128], mask[i:i + 128])
            sel = (gid[i:i + 128] == g)
            tot += F.cross_entropy(lg[sel].float(), vcodes[i:i + 128][sel], reduction="sum").item()
        out["fwd_ce"].append(round(tot / (B * Mo.GROUPS[g]), 4))
    gen_ = torch.Generator(device=dev).manual_seed(0)
    mask = torch.rand(B, Mo.N_TOK, generator=gen_, device=dev) < 0.5
    tot, n = 0.0, 0
    for i in range(0, B, 128):
        with torch.autocast("cuda", dtype=torch.float16):
            lg = gen(vctx[i:i + 128], vcodes[i:i + 128], mask[i:i + 128])
        m = mask[i:i + 128]
        tot += F.cross_entropy(lg[m].float(), vcodes[i:i + 128][m], reduction="sum").item(); n += int(m.sum())
    out["ao_ce_r05"] = round(tot / n, 4)
    gen.train()
    return out


@torch.no_grad()
def sample_record(gen, tok, x, path):
    gen.eval()
    codes, ctx = encode_batch(tok, x)
    torch.manual_seed(0)
    with torch.autocast("cuda", dtype=torch.float16):
        s, _ = Mo.run_sampler(gen, ctx, "fwd2")
        vid = tok.decode(Mo.split_codes(s)).float().cpu()
    torch.save(dict(context=x[:, :5].cpu().half(), truth=x[:, 5:].cpu().half(), sample=vid.half()), path)
    gen.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices="ABCD")
    ap.add_argument("--videos", type=int, default=480_000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tok", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--overfit", type=int, default=0)
    ap.add_argument("--forward_only", action="store_true", help="arm A0: forward-pattern masks only")
    ap.add_argument("--ckpt_every", type=int, default=1000)
    ap.add_argument("--stop_after", type=int, default=0, help="reproducibility check: hard-exit (code 3) after this step")
    ap.add_argument("--fingerprint", action="store_true")
    a = ap.parse_args()
    out = a.out or os.path.join(HERE, "runs", "s1", f"gen_{a.arm}")
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(a.seed)
    job = ledger.Job(f"S1b generator {a.arm}" + (" A0 forward-only" if a.forward_only else "") + (" overfit" if a.overfit else ""))
    tok = load_tok(a.arm, a.tok)
    gen = Mo.AOGen().to(dev).train()
    total = math.ceil(a.videos / a.batch)
    opt = torch.optim.AdamW(gen.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.01)
    warm = max(1, int(0.02 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler()
    cfg = dict(vars(a), out=out, total_steps=total, params_M=round(sum(p.numel() for p in gen.parameters()) / 1e6, 3),
               block_params_M=round(sum(p.numel() for p in gen.tf.parameters()) / 1e6, 3), precision="fp16 autocast + GradScaler")
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    step, sec0, c = 0, 0.0, None
    ck = os.path.join(out, "ckpt.pt")
    if os.path.exists(ck):
        c = torch.load(ck, map_location="cpu", weights_only=False)
        gen.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); scaler.load_state_dict(c["scaler"])
        step, sec0 = c["step"], c["sec"]
        print("resumed at", step, flush=True)
    src = S.Source(20_000 + a.seed * 1000)  # state restored on resume
    ev = S.EvalSet.cached("dev", splits.seed("dev"), 2048, 64, "train", 16)
    vx = ev.frames[:512].to(dev)
    vcodes, vctx = [torch.cat(t) for t in zip(*[encode_batch(tok, vx[i:i + 128]) for i in range(0, len(vx), 128)])]
    torch.cuda.empty_cache()   # shared GPU: return the start-up encoding's cached blocks
    rec_x = ev.frames[1024:1032].to(dev)  # visual record contexts (never used for decisions)
    if a.overfit:
        fx = S.Source(777).single(a.overfit).to(dev)
        fcodes, fctx = encode_batch(tok, fx)
        vcodes, vctx = fcodes, fctx
    log = open(os.path.join(out, "log.jsonl"), "a")
    t0 = time.time() - sec0
    ck_videos = {120_000: "gen_120k.pt", 240_000: "gen_240k.pt"}
    if c is not None:
        if "rng" in c:
            rngstate.restore(c["rng"], src=src)
        else:
            torch.manual_seed(a.seed + step); src = S.Source(20_000 + a.seed * 1000 + step)
    fp = open(os.path.join(out, "fingerprint.jsonl"), "a") if a.fingerprint else None
    while step < total:
        step += 1
        if a.overfit:
            ii = torch.randint(0, a.overfit, (a.batch,), device=dev)
            codes, ctx = fcodes[ii], fctx[ii]
        else:
            codes, ctx = encode_batch(tok, src.single(a.batch).to(dev, non_blocking=True))
        if fp:
            hd, hr = rngstate.fingerprint(codes, src=src)
        mask, _ = Mo.train_masks(a.batch, dev, forward_only=a.forward_only)
        if fp:
            hm = rngstate.fingerprint(mask.to(torch.uint8))[0]
        with torch.autocast("cuda", dtype=torch.float16):
            lg = gen(ctx, Mo.corrupt(codes, mask), mask)
        loss = F.cross_entropy(lg[mask].float(), codes[mask])
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        videos = step * a.batch
        if fp:
            fp.write(json.dumps(dict(step=step, data=hd, rng=hr, mask=hm, loss=loss.item())) + "\n"); fp.flush()
        if step % 100 == 0 or step == 1:
            row = dict(step=step, videos=videos, loss=round(loss.item(), 4), lr=sched.get_last_lr()[0], sec=round(time.time() - t0, 1))
            log.write(json.dumps(row) + "\n"); log.flush()
            if step % 500 == 0 or step == 1:
                print(json.dumps(row), flush=True)
        job.tick()
        if step % a.ckpt_every == 0 and step < total:
            torch.save(dict(model=gen.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                            step=step, sec=time.time() - t0, rng=rngstate.capture(src=src)), ck + ".tmp")
            os.replace(ck + ".tmp", ck)
        if step % VAL_EVERY == 0 or step == total:
            with rngstate.isolated():
                vout = val_ce(gen, vcodes, vctx)
            e = dict(step=step, videos=videos, **vout, sec=round(time.time() - t0, 1))
            torch.cuda.empty_cache()
            log.write(json.dumps(dict(eval=e)) + "\n"); log.flush()
            print(json.dumps(dict(eval=e)), flush=True)
        if not a.overfit and (videos % 60_000 < a.batch or step == total):
            with rngstate.isolated():  # sample_record reseeds torch; keep the training streams untouched
                sample_record(gen, tok, rec_x, os.path.join(out, f"samples_{videos // 1000}k.pt"))
        for v, name in ck_videos.items():
            if videos - a.batch < v <= videos:
                torch.save(gen.state_dict(), os.path.join(out, name))
        if a.stop_after and step == a.stop_after:
            print("simulated interruption after step", step, flush=True); log.close(); job.tick(force=True); os._exit(3)
    torch.save(gen.state_dict(), os.path.join(out, "gen.pt"))
    json.dump(e, open(os.path.join(out, "final_eval.json"), "w"), indent=1)
    if os.path.exists(ck):
        os.remove(ck)
    job.close()


if __name__ == "__main__":
    main()
