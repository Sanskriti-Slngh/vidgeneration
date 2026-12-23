"""Stage 2: train a generator on codes of a frozen tokenizer (5 context frames -> 10 future frames).

--det: deterministic bounces; --fixed N: overfit a fixed pool of N training videos (validation = that pool).
usage: python src/train_gen.py --model ncm --tok runs/tok_joint --steps 10000 --out runs/gen_ncm
models: ncm (block-diagonal, corruption) | var (block-causal, no corruption) | ncm_ar / ncm_ar2 (within-level AR)
        | ncm_mask (NCM + MaskGIT refinement inside each level)
        | maskgit (needs a single-scale tokenizer)
        | flow (flow matching on the continuous latent; --concept_levels k = NCM concept + flow renderer, see flow.py)
"""
import argparse, json, math, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DEV, amp
from data import Stream, WorkerStream, eval_set
from tokenizer import VideoTokenizer
from flow import FlowTransformer
from generators import NCMGenerator, MaskGIT
from share_gpu import YIELD, should_yield


def load_tok(path, dev):
    ck = torch.load(os.path.join(path, "tok.pt"), map_location="cpu", weights_only=True)
    cfg = ck["cfg"]
    tok = VideoTokenizer(cfg["levels"], vocab=cfg["vocab"])
    tok.load_state_dict(ck["state"])
    tok.to(dev).eval().requires_grad_(False)
    return tok


def build(args, tok):
    lv, vocab = tok.vq.levels, tok.vq.vocab
    common = dict(D=args["D"], n_layer=args["layers"], n_head=args["heads"])
    m = args["model"]
    if m == "maskgit":
        assert tok.vq.K == 1, "maskgit needs a single-scale tokenizer"
        return MaskGIT(lv[0], vocab[0], **common)
    if m == "flow":
        return FlowTransformer(lv[-1], d_lat=tok.d_lat, concept_levels=args.get("concept_levels", 0), t_shift=args.get("t_shift", 1.0), **common)
    attn = "block_causal" if m == "var" else "block_diagonal"
    corrupt = (m != "var") and not args.get("no_corrupt", False)
    return NCMGenerator(lv, vocab, attn=attn, within_ar=m in ("ncm_ar", "ncm_ar2"), two_stream=(m == "ncm_ar2"),
                        masked=(m == "ncm_mask"), alpha=args["alpha"], corrupt=corrupt, **common)


def load_gen(path, dev):
    ck = torch.load(os.path.join(path, "gen.pt"), map_location="cpu", weights_only=True)
    args = ck["cfg"]
    tok = load_tok(args["tok"], dev)
    g = build(args, tok)
    g.load_state_dict(ck["state"])
    if args["model"] == "flow" and args.get("concept_levels"):
        g.concept_model = load_gen(args["concept_run"], dev)[0]
        assert json.load(open(os.path.join(args["concept_run"], "config.json")))["tok"] == args["tok"]
    return g.to(dev).eval(), tok, args


@torch.no_grad()
def encode_batch(tok, x, chunk=64):
    if len(x) <= chunk:
        return tok.encode_latent(x[:, :5]), tok.encode_codes(x[:, 5:])
    parts = [encode_batch(tok, x[i:i + chunk], chunk) for i in range(0, len(x), chunk)]
    return torch.cat([p[0] for p in parts]), [torch.cat(c) for c in zip(*[p[1] for p in parts])]


@torch.no_grad()
def targets(model, tok, x, codes):
    """What model.loss predicts: the codes, or for flow matching the continuous latent plus the codes (for the concept levels)."""
    if not getattr(model, "wants_latent", False):
        return codes
    return torch.cat([tok.encode_latent(c[:, 5:]) for c in x.split(64)]), codes


@torch.no_grad()
def val_loss(model, tok, val, dev, bs=64):
    model.eval()
    tot, ces, accs, n = 0.0, 0.0, 0.0, 0
    g = torch.Generator().manual_seed(0)  # same corruption draws each eval (only matters if corrupt)
    for i in range(0, len(val), bs):
        x = val[i:i + bs].to(dev)
        z_ctx, codes = encode_batch(tok, x)
        was = getattr(model, "corrupt", None)
        if was is not None:
            model.corrupt = False  # teacher-forced loss on clean inputs
        torch.manual_seed(i)
        with amp():
            l, c, a = model.loss(tok, z_ctx, targets(model, tok, x, codes))
        if was is not None:
            model.corrupt = was
        tot, ces, accs, n = tot + l.item() * len(x), ces + c.cpu() * len(x), accs + a.cpu() * len(x), n + len(x)
    model.train()
    return dict(val_loss=round(tot / n, 4), val_ce=[round(v, 3) for v in (ces / n).tolist()],
                val_acc=[round(v, 3) for v in (accs / n).tolist()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["ncm", "var", "ncm_ar", "ncm_ar2", "ncm_mask", "maskgit", "flow"])
    ap.add_argument("--concept_levels", type=int, default=0, help="flow only: condition on this many NCM levels")
    ap.add_argument("--concept_run", default="runs/gen_ncm_10k", help="flow only: the NCM that supplies those levels when sampling")
    ap.add_argument("--t_shift", type=float, default=1.0, help="flow only: > 1 trains more on noisy time steps")
    ap.add_argument("--ema", type=float, default=None, help="average the weights (default: 0.999 for flow, off otherwise)")
    ap.add_argument("--tok", required=True)
    ap.add_argument("--no_corrupt", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--D", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint", action="store_true")
    ap.add_argument("--init", default=None, help="continue from this run's gen.pt (fresh LR schedule)")
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--accum", type=int, default=1, help="split each batch into this many micro-batches (memory)")
    ap.add_argument("--det", action="store_true", help="deterministic bounces (train and validate on them)")
    ap.add_argument("--fixed", type=int, default=0, help="train on a fixed pool of this many videos (overfit test)")
    ap.add_argument("--polite", action="store_true", help="checkpoint and exit when an ollama model is loaded")
    ap.add_argument("--ckpt_every", type=int, default=250, help="resume checkpoint interval (steps)")
    ap.add_argument("--val_every", type=int, default=2500)
    ap.add_argument("--workers", type=int, default=0, help="CPU processes generating training videos (0 = in this process)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    dev = DEV
    tok = load_tok(a.tok, dev)
    model = build(vars(a), tok).to(dev)
    model.tf.checkpoint = a.checkpoint
    if a.init:
        model.load_state_dict(torch.load(os.path.join(a.init, "gen.pt"), map_location="cpu", weights_only=True)["state"])
        print("initialised from", a.init, flush=True)
    ema = a.ema if a.ema is not None else 0.999 if a.model == "flow" else 0.0
    if a.model == "flow":
        z = torch.cat([tok.encode_latent(Stream(64, 15, seed=99 + i).next()[:, 5:].to(dev)).detach() for i in range(4)])
        model.set_stats(z)
    avg = {k: v.detach().clone() for k, v in model.state_dict().items()} if ema else None
    cfg = dict(vars(a), params_M=round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
               tok_levels=tok.vq.levels, tokens_per_video=sum(tok.vq.lens))
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    print(json.dumps(cfg), flush=True)

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if p.ndim >= 2 and "emb" not in n and "query" not in n else no_decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=True if dev.type == "cuda" else None)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))))
    start, sec0, ck_path = 1, 0.0, os.path.join(a.out, "ckpt.pt")
    if os.path.exists(ck_path):  # resume after a crash (e.g. out of memory when another job grabbed RAM)
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        avg = {k: v.to(dev) for k, v in ck["avg"].items()} if ema else None
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, sec0 = ck["step"] + 1, ck["sec"]
        torch.manual_seed(a.seed + start)  # fresh noise after a resume, not a replay of the first steps
        print(f"resumed from step {ck['step']}", flush=True)
    # data seed depends on the start step so a resumed run does not replay the same batches
    seed = 1000 + a.seed + (start - 1) * 7919
    if a.workers:
        assert not a.fixed
        stream = WorkerStream(a.batch, 15, seed=seed, deterministic=a.det, workers=a.workers)
    else:
        stream = Stream(a.batch, 15, seed=seed, deterministic=a.det, fixed=a.fixed)
    val = stream.pool[:256] if a.fixed else eval_set("val_det" if a.det else "val", 256, 15)
    val = torch.as_tensor(val)
    log = open(os.path.join(a.out, "log.jsonl"), "a")
    t0 = time.time() - sec0
    for step in range(start, a.steps + 1):
        x = stream.next().to(dev, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        parts = []
        for xm in x.chunk(a.accum):
            z_ctx, codes = encode_batch(tok, xm)
            with amp():
                lm, cm, am = model.loss(tok, z_ctx, targets(model, tok, xm, codes))
            (lm / a.accum).backward()
            parts.append((lm.detach(), cm, am))
        loss = sum(p[0] for p in parts) / a.accum
        ces = sum(p[1] for p in parts) / a.accum
        accs = sum(p[2] for p in parts) / a.accum
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if ema:
            d = min(ema, (1 + step) / (10 + step))
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    avg[k].lerp_(v, 1 - d) if v.is_floating_point() else avg[k].copy_(v)
        if step % 100 == 0 or step == 1:
            row = dict(step=step, loss=round(loss.item(), 4), ce=[round(v, 3) for v in ces.tolist()],
                       acc=[round(v, 3) for v in accs.tolist()], gnorm=round(gn.item(), 3),
                       lr=round(sched.get_last_lr()[0], 6), sec=round(time.time() - t0, 1))
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n"); log.flush()
        give_way = a.polite and step % 10 == 0 and step < a.steps and should_yield()
        if (step % a.ckpt_every == 0 or give_way) and step < a.steps:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), avg=avg, step=step,
                            sec=time.time() - t0), ck_path + ".tmp")
            os.replace(ck_path + ".tmp", ck_path)
        if give_way:
            print(f"yielding the GPU at step {step} (another job needs the memory)", flush=True)
            sys.exit(YIELD)
        if step % a.val_every == 0 or step == a.steps:
            if ema:  # validate and save the averaged weights
                raw = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(avg)
            ev = dict(step=step, sec=round(time.time() - t0, 1), **val_loss(model, tok, val, dev))
            print(json.dumps(ev), flush=True)
            log.write(json.dumps(ev) + "\n"); log.flush()
            torch.save({"cfg": cfg, "state": model.state_dict()}, os.path.join(a.out, "gen.pt"))
            if ema:
                model.load_state_dict(raw)
    json.dump(dict(ev, train_sec=round(time.time() - t0, 1)), open(os.path.join(a.out, "final_val.json"), "w"), indent=1)
    if os.path.exists(ck_path):
        os.remove(ck_path)


if __name__ == "__main__":
    main()
