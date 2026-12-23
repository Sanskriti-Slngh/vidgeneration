"""Stage 1: train a video tokenizer on 10-frame SM-MNIST clips.

usage: python src/train_tok.py --schedule joint --steps 12000 --out runs/tok_joint
"""
import argparse, json, math, os, sys, time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DEV, amp
from data import Stream, eval_set
from tokenizer import VideoTokenizer, SCHEDULES
from share_gpu import YIELD, should_yield


def psnr(a, b):
    mse = (a - b).pow(2).flatten(1).mean(1).clamp_min(1e-10)
    return (10 * torch.log10(1.0 / mse)).mean().item()


@torch.no_grad()
def evaluate(tok, val, dev, bs=64):
    """Reconstruction PSNR of every truncation zhat^(k), plus codebook usage per level."""
    tok.eval()
    K = tok.vq.K
    tot = torch.zeros(K)
    used = [set() for _ in range(K)]
    for i in range(0, len(val), bs):
        x = val[i:i + bs].to(dev)
        codes = tok.encode_codes(x)
        for k, c in enumerate(codes):
            used[k].update(c.unique().tolist())
        zh = tok.vq.cumulative(codes)
        for k in range(K):
            tot[k] += psnr(tok.decode_latent(zh[k]), x) * len(x)
    tok.train()
    return {"psnr_by_levels": [round(v, 3) for v in (tot / len(val)).tolist()],
            "codes_used": [len(u) for u in used], "vocab": tok.vq.vocab}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schedule", default="joint", choices=list(SCHEDULES))
    ap.add_argument("--vocab", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--recon_w", type=float, default=10.0)
    ap.add_argument("--fine_drop", type=float, default=0.5)
    ap.add_argument("--restart", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--polite", action="store_true", help="checkpoint and exit when an ollama model is loaded")
    ap.add_argument("--ckpt_every", type=int, default=250, help="resume checkpoint interval (steps)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    dev = DEV

    levels = SCHEDULES[a.schedule]
    fine_drop = a.fine_drop if len(levels) > 1 else 0.0
    tok = VideoTokenizer(levels, vocab=a.vocab, fine_drop=fine_drop, restart_threshold=a.restart).to(dev)
    cfg = dict(vars(a), levels=levels, params_M=sum(p.numel() for p in tok.parameters()) / 1e6)
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    print(json.dumps(cfg), flush=True)

    opt = torch.optim.AdamW(tok.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 500) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))))
    start, sec0, ck_path = 1, 0.0, os.path.join(a.out, "ckpt.pt")
    if os.path.exists(ck_path):  # resume after a crash
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        tok.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, sec0 = ck["step"] + 1, ck["sec"]
        torch.manual_seed(a.seed + start)  # fresh noise after a resume, not a replay of the first steps
        print(f"resumed from step {ck['step']}", flush=True)
    stream = Stream(a.batch, 10, seed=a.seed + (start - 1) * 7919)
    val = eval_set("val", 256, 15)[:, 5:]
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    t0 = time.time() - sec0
    for step in range(start, a.steps + 1):
        x = stream.next().to(dev)
        with amp():
            logits, vq_loss, _ = tok(x)
        rec = F.binary_cross_entropy_with_logits(logits.float(), x)
        loss = a.recon_w * rec + vq_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tok.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == 1:
            rec_psnr = psnr(torch.sigmoid(logits.float()), x)
            row = dict(step=step, loss=round(loss.item(), 5), bce=round(rec.item(), 5), vq=round(vq_loss.item(), 5),
                       train_psnr=round(rec_psnr, 2), lr=sched.get_last_lr()[0], sec=round(time.time() - t0, 1))
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n"); log.flush()
        give_way = a.polite and step % 10 == 0 and step < a.steps and should_yield()
        if (step % a.ckpt_every == 0 or give_way) and step < a.steps:
            torch.save(dict(model=tok.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step,
                            sec=time.time() - t0), ck_path + ".tmp")
            os.replace(ck_path + ".tmp", ck_path)
        if give_way:
            print(f"yielding the GPU at step {step} (another job needs the memory)", flush=True)
            sys.exit(YIELD)
        if step % 3000 == 0 or step == a.steps:
            ev = dict(step=step, **evaluate(tok, val, dev))
            print(json.dumps(ev), flush=True)
            log.write(json.dumps(ev) + "\n"); log.flush()
            torch.save({"cfg": cfg, "state": tok.state_dict()}, os.path.join(a.out, "tok.pt"))
    json.dump(ev, open(os.path.join(a.out, "final_eval.json"), "w"), indent=1)
    if os.path.exists(ck_path):
        os.remove(ck_path)


if __name__ == "__main__":
    main()
