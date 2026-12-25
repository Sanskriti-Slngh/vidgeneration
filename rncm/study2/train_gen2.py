"""Study 2: train the AO generator on a frozen tokenizer arm (prereg/S2.md sections 1, 4.1).

Recipe = Study 1's train_gen.py except the schedule length: 240,000 videos (7,500 steps of 32), cosine ending at 240k,
2% warm-up, AdamW 4e-4, betas (0.9, 0.95), wd 0.01, grad clip 1, fp16; masks 50% forward / 35% any-order / 15% single
group, 10% visible-code corruption. Every arm uses stream Source(1000 * seed) and torch seed `seed` (default 40), so
initialization, videos and mask draws are identical across arms.

Options:
  --ctx_arm X   condition on tokenizer X's frozen context encoder instead of the arm's own (B_ctxA: --arm B --ctx_arm A)
  --fine_only   B_fine: G0-G2 always hidden (MASK inputs) in training; G3 masked at a cosine rate (MaskGIT); 10% of
                visible G3 codes corrupted; loss on masked G3 positions only. Same sequence length, steps and FLOPs per step.
Logs: training CE every 100 steps; every 500 steps, the forward-pattern CE per group on 512 dev2 contexts (G3 only for
--fine_only, with G0-G2 hidden). Checkpoints gen_120k.pt, gen.pt; resumable ckpt.pt every 1,000 steps with RNG state.
usage: venv python rncm/study2/train_gen2.py --arm B --name B_ref240
"""
import argparse, json, math, os, sys, time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s2common as C  # noqa: E402
import models as Mo, simcoupled as S, ledger, rngstate, tok2  # noqa: E402

dev = torch.device("cuda")
VAL_EVERY = 500


def fine_masks(B, device):
    """--fine_only training mask: G0-G2 hidden; a cosine share of G3 hidden (at least one)."""
    gid = Mo.GROUP_OF.to(device)[None].expand(B, -1)
    u = torch.rand(B, device=device)
    k = Mo.cosine_count(Mo.GROUPS[3], u)
    score = torch.where(gid == 3, torch.rand(B, Mo.N_TOK, device=device), torch.full((B, Mo.N_TOK), 2.0, device=device))
    rank = score.argsort(1).argsort(1)
    return (gid < 3) | ((gid == 3) & (rank < k[:, None]))


@torch.no_grad()
def val_ce(gen, vcodes, vctx, fine_only):
    gen.eval()
    B = len(vcodes)
    gid = Mo.GROUP_OF.to(dev)[None].expand(B, -1)
    out = dict(fwd_ce=[])
    for g in ((3,) if fine_only else range(4)):
        mask = gid >= g if not fine_only else torch.ones_like(gid, dtype=torch.bool)
        tot = 0.0
        for i in range(0, B, 128):
            with torch.autocast("cuda", dtype=torch.float16):
                lg = gen(vctx[i:i + 128], vcodes[i:i + 128], mask[i:i + 128])
            sel = gid[i:i + 128] == g
            tot += F.cross_entropy(lg[sel].float(), vcodes[i:i + 128][sel], reduction="sum").item()
        out["fwd_ce"].append(round(tot / (B * Mo.GROUPS[g]), 4))
    gen.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=tok2.ARMS)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ctx_arm", default=None, choices=tok2.ARMS)
    ap.add_argument("--fine_only", action="store_true")
    ap.add_argument("--videos", type=int, default=240_000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=C.GEN_SEED)
    ap.add_argument("--ckpt_every", type=int, default=1000)
    ap.add_argument("--stop_after", type=int, default=0)
    ap.add_argument("--fingerprint", action="store_true")
    ap.add_argument("--max_wall_h", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(C.RUNS2, f"gen_{a.name}")
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(a.seed)
    job = ledger.Job(f"S2 generator {a.name}", mem_gib=C.MEM_TRAIN)
    tok = C.load_tok(a.arm)
    ctx_tok = C.load_tok(a.ctx_arm) if a.ctx_arm else None
    gen = Mo.AOGen().to(dev).train()
    total = math.ceil(a.videos / a.batch)
    opt = torch.optim.AdamW(gen.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.01)
    warm = max(1, int(0.02 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler()
    cfg = dict(vars(a), out=out, total_steps=total, data_stream=1000 * a.seed, tok=C.tok_path(a.arm),
               ctx_tok=C.tok_path(a.ctx_arm) if a.ctx_arm else None, params_M=round(sum(p.numel() for p in gen.parameters()) / 1e6, 3))
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    step, sec0, c = 0, 0.0, None
    ck = os.path.join(out, "ckpt.pt")
    if os.path.exists(ck):
        c = torch.load(ck, map_location="cpu", weights_only=False)
        gen.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); scaler.load_state_dict(c["scaler"])
        step, sec0 = c["step"], c["sec"]
        print("resumed at", step, flush=True)
    src = S.Source(1000 * a.seed)
    vx = C.dev2().frames[:512]
    vcodes, vctx = C.encode(tok, vx, ctx_tok, bs=128)
    torch.cuda.empty_cache()
    if c is not None:
        rngstate.restore(c["rng"], src=src)
    log = open(os.path.join(out, "log.jsonl"), "a")
    fp = open(os.path.join(out, "fingerprint.jsonl"), "a") if a.fingerprint else None
    t0, t_start = time.time() - sec0, time.time()
    gid = Mo.GROUP_OF.to(dev)
    e = None
    while step < total:
        step += 1
        codes, ctx = C.encode(tok, src.single(a.batch), ctx_tok, bs=a.batch)
        if fp:
            hd, hr = rngstate.fingerprint(codes, src=src)
        if a.fine_only:
            mask = fine_masks(a.batch, dev)
            inp = torch.where(gid[None] == 3, Mo.corrupt(codes, mask), codes)
            tgt = mask & (gid[None] == 3)
        else:
            mask, _ = Mo.train_masks(a.batch, dev)
            inp, tgt = Mo.corrupt(codes, mask), mask
        if fp:
            hm = rngstate.fingerprint(mask.to(torch.uint8))[0]
        with torch.autocast("cuda", dtype=torch.float16):
            lg = gen(ctx, inp, mask)
        loss = F.cross_entropy(lg[tgt].float(), codes[tgt])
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
            if a.max_wall_h and time.time() - t_start > a.max_wall_h * 3600:
                print(f"wall limit {a.max_wall_h} h reached at step {step}: clean exit", flush=True)
                job.close(); sys.exit(4)
        if step % VAL_EVERY == 0 or step == total:
            with rngstate.isolated():
                e = dict(step=step, videos=videos, **val_ce(gen, vcodes, vctx, a.fine_only), sec=round(time.time() - t0, 1))
            log.write(json.dumps(dict(eval=e)) + "\n"); log.flush()
            print(json.dumps(dict(eval=e)), flush=True)
        if videos - a.batch < a.videos // 2 <= videos:
            torch.save(gen.state_dict(), os.path.join(out, f"gen_{a.videos // 2000}k.pt"))
        if a.stop_after and step == a.stop_after:
            print("simulated interruption after step", step, flush=True); log.close(); job.tick(force=True); os._exit(3)
    torch.save(gen.state_dict(), os.path.join(out, "gen.pt"))
    json.dump(e, open(os.path.join(out, "final_eval.json"), "w"), indent=1)
    if os.path.exists(ck):
        os.remove(ck)
    job.close()


if __name__ == "__main__":
    main()
