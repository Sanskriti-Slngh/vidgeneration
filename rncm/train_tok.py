"""Study 1, stage S1a: train one tokenizer arm (A, B, C, D) at a fixed budget of single-video FLOP equivalents.

  A  residual + stochastic quantizer depth          single videos only
  B  learned queries + nested dropout                single videos only
  C  B + swap consistency on single-intervention coupled pairs, 50% of FLOPs on pairs
  D  B + the same pair loss on fully redrawn partners,          50% of FLOPs on pairs

FLOP matching: a pair step of P pairs costs PAIR_COST = 2.58 x a single step of P videos (2 trained encodes + 3 trained
decodes, compute.py). C and D take the next step from whichever half (single / pair) has used less of its budget.
Optimizer as preregistered: AdamW 4e-4, cosine, 2% warm-up, batch 16, grad clip 1.0, fp16 autocast + GradScaler
(bf16 runs 7x slower on this Turing GPU, results/throughput_raw.json).

Logs (runs/s1/tok_<arm>/log.jsonl): training loss every 100 steps; every EVAL_EVERY steps on 256 dev videos:
PSNR from groups <= g (g = 0..3), per-group code usage and perplexity, and on 256 held-out coupled pairs (test digits):
code-change counts per group, and for Q arms the swap-selection diagnostics. Resumable checkpoint every 1,000 steps;
snapshots at 25 / 50 / 100% of the budget. usage: venv python rncm/train_tok.py --arm C [--budget 400000]
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tools"))
import models as Mo  # noqa: E402
import simcoupled as S  # noqa: E402
import splits, ledger, swap_select, rngstate  # noqa: E402

PAIR_COST = 2.58
EVAL_EVERY = 2500
dev = torch.device("cuda")


def psnr(a, b):
    mse = (a - b).pow(2).flatten(1).mean(1).clamp_min(1e-10)
    return 10 * torch.log10(1.0 / mse)


@torch.no_grad()
def evaluate(tok, val, pa, pb, pinfo):
    tok.eval()
    out = dict(psnr_upto=[], usage=[], perplexity=[])
    codes = [torch.cat(c) for c in zip(*[tok.encode(val[i:i + 64]) for i in range(0, len(val), 64)])]
    for g in range(4):
        rec = torch.cat([tok.decode([c[i:i + 64] for c in codes], upto=g) for i in range(0, len(val), 64)])
        out["psnr_upto"].append(round(float(psnr(rec.float(), val).mean()), 3))
        h = torch.bincount(codes[g].flatten(), minlength=Mo.VOCAB).float()
        p = h / h.sum()
        out["usage"].append(int((h > 0).sum()))
        out["perplexity"].append(round(float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum())), 1))
    ca, cb = tok.encode(pa), tok.encode(pb)
    ps = [psnr(tok.decode([c[i:i + 64] for c in cc]).float(), x[i:i + 64]) for cc, x in ((ca, pa), (cb, pb)) for i in range(0, len(x), 64)]
    out["psnr_heldout_pair_members"] = round(float(torch.cat(ps).mean()), 3)
    out["pair_changed_codes_per_group"] = [round(float((a != b).float().sum(1).mean()), 2) for a, b in zip(ca, cb)]
    if tok.kind == "Q":
        za, zb = tok.embed(pa), tok.embed(pb)
        delta = (za - zb).float().pow(2).sum(-1).cpu().numpy()
        Sel = swap_select.midpoint_select(delta)
        kinds = pinfo[:, 0]
        dg = swap_select.diagnostics(delta, Sel, kinds)
        out["swap_diag"] = {k: (v if not isinstance(v, (np.floating, float)) else round(float(v), 4)) for k, v in dg.items()}
        sw = torch.where(torch.as_tensor(Sel, device=dev)[..., None], zb, za)
        rec_sw = torch.cat([torch.sigmoid(tok.dec_from_q(tok.vq(sw[i:i + 64], update=False)[0]).float()) for i in range(0, len(sw), 64)])
        out["swap_psnr_vs_b"] = round(float(psnr(rec_sw, pb).mean()), 3)
        out["swap_psnr_vs_a"] = round(float(psnr(rec_sw, pa).mean()), 3)
    tok.train()
    torch.cuda.empty_cache()   # return the evaluation's cached blocks: the GPU is shared with other users' jobs
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices="ABCD")
    ap.add_argument("--budget", type=float, default=400_000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--overfit", type=int, default=0, help="E0: train on a fixed set of this many videos / pairs")
    ap.add_argument("--ckpt_every", type=int, default=1000)
    ap.add_argument("--stop_after", type=int, default=0, help="reproducibility check: hard-exit (code 3) after this step")
    ap.add_argument("--fingerprint", action="store_true", help="log per-step data / RNG hashes to fingerprint.jsonl")
    a = ap.parse_args()
    out = a.out or os.path.join(HERE, "runs", "s1", f"tok_{a.arm}")
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(a.seed)
    job = ledger.Job(f"S1a tokenizer {a.arm}" + (" overfit" if a.overfit else ""))
    tok = Mo.make_tokenizer(a.arm).to(dev).train()
    paired = a.arm in "CD"
    kind = dict(C="single", D="rand").get(a.arm)
    B = a.batch
    single_budget = a.budget * (0.5 if paired else 1.0)          # single-video equivalents
    pair_budget = a.budget * 0.5 if paired else 0.0
    n_single_steps = math.ceil(single_budget / B)
    n_pair_steps = math.ceil(pair_budget / (PAIR_COST * B))
    total = n_single_steps + n_pair_steps
    opt = torch.optim.AdamW(tok.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.0)
    warm = max(1, int(0.02 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler()
    cfg = dict(vars(a), out=out, n_single_steps=n_single_steps, n_pair_steps=n_pair_steps, total_steps=total, pair_cost=PAIR_COST,
               params_M=round(sum(p.numel() for p in tok.parameters()) / 1e6, 3), precision="fp16 autocast + GradScaler")
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    step, s_done, p_done, sec0, c = 0, 0, 0, 0.0, None
    ck = os.path.join(out, "ckpt.pt")
    if os.path.exists(ck):
        c = torch.load(ck, map_location="cpu", weights_only=False)
        tok.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); scaler.load_state_dict(c["scaler"])
        step, s_done, p_done, sec0 = c["step"], c["s_done"], c["p_done"], c["sec"]
        print("resumed at", step, flush=True)
    src = S.Source(10_000 + a.seed * 1000)  # training stream (MNIST train digits); its state is restored on resume
    # validation: dev videos (test digits) and held-out coupled pairs (test digits, single interventions)
    ev = S.EvalSet.cached("dev", splits.seed("dev"), 2048, 64, "train", 16)
    val = ev.frames[:256, 5:].to(dev)
    vsrc = S.Source(splits.seed("dev") + 7, train=False)
    pa, pb, pinfo = vsrc.pairs(256, "single")
    pa, pb = pa[:, 5:].to(dev), pb[:, 5:].to(dev)
    if a.overfit:
        fixed = S.Source(777).single(a.overfit)[:, 5:]
        fa, fb, _ = S.Source(778).pairs(a.overfit, kind or "single")
        fixed_p = (fa[:, 5:], fb[:, 5:])
        val = fixed[:64].to(dev)
    log = open(os.path.join(out, "log.jsonl"), "a")
    t0 = time.time() - sec0
    snaps = {int(total * f): f for f in (0.25, 0.5)}
    vq_warm = min(1000, total // 5)
    cfg["vq_warmup_steps"] = vq_warm
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    if c is not None:
        if "rng" in c:
            rngstate.restore(c["rng"], src=src)
        else:  # checkpoint from before the RNG-state fix: legacy reseed (not resume-equivalent)
            torch.manual_seed(a.seed + step); src = S.Source(10_000 + a.seed * 1000 + step)
    fp = open(os.path.join(out, "fingerprint.jsonl"), "a") if a.fingerprint else None
    while step < total:
        step += 1
        if tok.kind == "Q" and step > vq_warm and not bool(tok.vq_on):
            tok.start_vq()
            print("quantizer on at step", step, flush=True)
        do_pair = paired and (p_done / max(n_pair_steps, 1) < s_done / max(n_single_steps, 1)) and p_done < n_pair_steps
        if paired and s_done >= n_single_steps:
            do_pair = True
        if a.overfit:
            ii = torch.randint(0, a.overfit, (B,))
            batch = (fixed_p[0][ii].to(dev), fixed_p[1][ii].to(dev)) if do_pair else fixed[ii].to(dev)
        elif do_pair:
            xa, xb, _ = src.pairs(B, kind)
            batch = (xa[:, 5:].to(dev, non_blocking=True), xb[:, 5:].to(dev, non_blocking=True))
        else:
            batch = src.single(B)[:, 5:].to(dev, non_blocking=True)
        if fp:
            hd, hr = rngstate.fingerprint(batch, src=src)
        with torch.autocast("cuda", dtype=torch.float16):
            loss, st = tok.pair_loss(*batch) if do_pair else tok.loss(batch)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(tok.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        p_done += do_pair; s_done += not do_pair
        if fp:
            fp.write(json.dumps(dict(step=step, data=hd, rng=hr, loss=loss.item())) + "\n"); fp.flush()
        if step % 100 == 0 or step == 1:
            row = dict(step=step, kind="pair" if do_pair else "single", loss=round(loss.item(), 5),
                       **{k: round(v, 5) for k, v in st.items()}, lr=sched.get_last_lr()[0], s_done=s_done, p_done=p_done,
                       sec=round(time.time() - t0, 1))
            log.write(json.dumps(row) + "\n"); log.flush()
            if step % 500 == 0 or step == 1:
                print(json.dumps(row), flush=True)
        job.tick()
        if step % a.ckpt_every == 0 and step < total:
            torch.save(dict(model=tok.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                            step=step, s_done=s_done, p_done=p_done, sec=time.time() - t0, rng=rngstate.capture(src=src)), ck + ".tmp")
            os.replace(ck + ".tmp", ck)
        if step % EVAL_EVERY == 0 or step == total:
            with rngstate.isolated():
                ev_out = evaluate(tok, val, pa, pb, pinfo)
            e = dict(step=step, videos_equiv=round(s_done * B + p_done * B * PAIR_COST), **ev_out, sec=round(time.time() - t0, 1))
            log.write(json.dumps(dict(eval=e)) + "\n"); log.flush()
            print(json.dumps(dict(eval=e)), flush=True)
        if step in snaps:
            torch.save(tok.state_dict(), os.path.join(out, f"tok_{int(snaps[step] * 100)}.pt"))
        if a.stop_after and step == a.stop_after:
            print("simulated interruption after step", step, flush=True); log.close(); job.tick(force=True); os._exit(3)
    torch.save(tok.state_dict(), os.path.join(out, "tok.pt"))
    json.dump(e, open(os.path.join(out, "final_eval.json"), "w"), indent=1)
    if os.path.exists(ck):
        os.remove(ck)
    job.close()


if __name__ == "__main__":
    main()
