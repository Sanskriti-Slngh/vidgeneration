"""Study 2: train one tokenizer arm of the family in tok2.py (prereg/S2.md section 4.1).

Recipe identical to Study 1's train_tok.py for single videos: 400,000 videos (25,000 steps of 16), AdamW 4e-4, betas
(0.9, 0.95), wd 0, cosine with 2% warm-up, grad clip 1.0, fp16 autocast + GradScaler, quantizer warm-up of 1,000 steps for
learned-query arms (kind "Q"). Training data: Study 1's tokenizer stream Source(10_000 + 1000 * seed) and torch seed
`seed`, i.e. for seed 0 exactly the videos, in the same order, that Study 1's A and B were trained on.

Logged (runs/s2/tok_<arm>/log.jsonl): loss every 100 steps; every 2,500 steps on 256 dev2 videos: PSNR from groups <= g,
usage and perplexity per group. Resumable checkpoint every 1,000 steps with all RNG state; --stop_after / --fingerprint for
the resume-equivalence test; --max_wall_h: clean exit (code 4) at the next checkpoint once exceeded (prereg section 7).
usage: venv python rncm/study2/train_tok2.py --arm B_flat [--steps 25000]
"""
import argparse, json, math, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s2common as C  # noqa: E402  (routes the ledger to results/s2 before ledger is used)
import models as Mo, simcoupled as S, ledger, rngstate, tok2  # noqa: E402

EVAL_EVERY = 2500
dev = torch.device("cuda")


def psnr(a, b):
    return 10 * torch.log10(1.0 / (a - b).pow(2).flatten(1).mean(1).clamp_min(1e-10))


@torch.no_grad()
def evaluate(tok, val):
    tok.eval()
    out = dict(psnr_upto=[], usage=[], perplexity=[])
    codes = [torch.cat(c) for c in zip(*[tok.encode(val[i:i + 64]) for i in range(0, len(val), 64)])]
    for g in range(4):
        rec = torch.cat([tok.decode([c[i:i + 64] for c in codes], upto=g).float() for i in range(0, len(val), 64)])
        out["psnr_upto"].append(round(float(psnr(rec, val).mean()), 3))
        h = torch.bincount(codes[g].flatten(), minlength=Mo.VOCAB).float()
        p = h / h.sum()
        out["usage"].append(int((h > 0).sum()))
        out["perplexity"].append(round(float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum())), 1))
    tok.train()
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=tok2.ARMS)
    ap.add_argument("--steps", type=int, default=25_000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--ckpt_every", type=int, default=1000)
    ap.add_argument("--stop_after", type=int, default=0)
    ap.add_argument("--fingerprint", action="store_true")
    ap.add_argument("--max_wall_h", type=float, default=0.0)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    out = a.out or os.path.join(C.RUNS2, f"tok_{a.arm}")
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(a.seed)
    job = ledger.Job(f"S2 tokenizer {a.arm}{(' ' + a.label) if a.label else ''}", mem_gib=C.MEM_TRAIN)
    tok = tok2.make(a.arm).to(dev).train()
    B, total = a.batch, a.steps
    opt = torch.optim.AdamW(tok.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.0)
    warm = max(1, int(0.02 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler()
    vq_warm = min(1000, total // 5)
    cfg = dict(vars(a), out=out, total_steps=total, videos=total * B, vq_warmup_steps=vq_warm, data_stream=C.TOK_STREAM + 1000 * a.seed,
               params_M=round(tok2.n_params(tok) / 1e6, 4), precision="fp16 autocast + GradScaler")
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    step, sec0, c = 0, 0.0, None
    ck = os.path.join(out, "ckpt.pt")
    if os.path.exists(ck):
        c = torch.load(ck, map_location="cpu", weights_only=False)
        tok.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); scaler.load_state_dict(c["scaler"])
        step, sec0 = c["step"], c["sec"]
        print("resumed at", step, flush=True)
    src = S.Source(C.TOK_STREAM + 1000 * a.seed)
    val = C.dev2().frames[:256, 5:].to(dev)
    if c is not None:
        rngstate.restore(c["rng"], src=src)
    log = open(os.path.join(out, "log.jsonl"), "a")
    fp = open(os.path.join(out, "fingerprint.jsonl"), "a") if a.fingerprint else None
    t0, t_start = time.time() - sec0, time.time()
    e = None
    while step < total:
        step += 1
        if tok.kind == "Q" and step > vq_warm and not bool(tok.vq_on):
            tok.start_vq(); print("quantizer on at step", step, flush=True)
        batch = src.single(B)[:, 5:].to(dev, non_blocking=True)
        if fp:
            hd, hr = rngstate.fingerprint(batch, src=src)
        with torch.autocast("cuda", dtype=torch.float16):
            loss, st = tok.loss(batch)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(tok.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        if fp:
            fp.write(json.dumps(dict(step=step, data=hd, rng=hr, loss=loss.item())) + "\n"); fp.flush()
        if step % 100 == 0 or step == 1:
            row = dict(step=step, loss=round(loss.item(), 5), **{k: round(v, 5) for k, v in st.items()}, lr=sched.get_last_lr()[0],
                       sec=round(time.time() - t0, 1))
            log.write(json.dumps(row) + "\n"); log.flush()
            if step % 500 == 0 or step == 1:
                print(json.dumps(row), flush=True)
        job.tick()
        if step % a.ckpt_every == 0 and step < total:
            torch.save(dict(model=tok.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                            step=step, sec=time.time() - t0, rng=rngstate.capture(src=src)), ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            if a.max_wall_h and time.time() - t_start > a.max_wall_h * 3600:
                print(f"wall limit {a.max_wall_h} h reached at step {step}: clean exit", flush=True)
                job.close(); sys.exit(4)
        if step % EVAL_EVERY == 0 or step == total:
            with rngstate.isolated():
                e = dict(step=step, **evaluate(tok, val), sec=round(time.time() - t0, 1))
            log.write(json.dumps(dict(eval=e)) + "\n"); log.flush()
            print(json.dumps(dict(eval=e)), flush=True)
        if a.stop_after and step == a.stop_after:
            print("simulated interruption after step", step, flush=True); log.close(); job.tick(force=True); os._exit(3)
    torch.save(tok.state_dict(), os.path.join(out, "tok.pt"))
    json.dump(e, open(os.path.join(out, "final_eval.json"), "w"), indent=1)
    if os.path.exists(ck):
        os.remove(ck)
    job.close()


if __name__ == "__main__":
    main()
