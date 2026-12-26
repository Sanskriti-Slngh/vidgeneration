"""Study 3: train one 240k generator (S3-1 replication and S3-2 Phase 3 arms). Recipe = study2/train_gen2.py (Study 2's
240k recipe: 7,500 steps of 32, AdamW 4e-4, betas (0.9, 0.95), wd 0.01, cosine to 240k, 2% warm-up, clip 1, fp16,
10% visible-code corruption, stream Source(1000 * seed), torch seed = seed); only the arm-specific parts differ:

  --arm hier    standard AOGen, train_masks (G-HIER; S3-1 generators)
  --arm mask    G-MASK masks (latent_gen.gmask_masks)
  --arm flat    G-FLAT any-order masks only
  --arm lat | noise | naive   AOGenS with 20 shared tokens (latent_gen.step_loss); --K for noise (default 4)
  --videos N    schedule length (G-NOISE-EC, the equal-compute G-NOISE: --videos 102857, i.e. 7,500 x 3 / 7 steps)
Logs: training loss every 100 steps (plus arm stats and cumulative compute units: 1 unit = one forward of a batch);
every 500 steps the forward-pattern CE per group on 512 dev2 contexts (S arms: R given the S prior draw is not a
forward pattern, so their val CE is reported with S hidden: an upper bound). Checkpoints gen.pt (and gen_120k.pt);
resumable ckpt.pt every 1,000 steps with all RNG state; --stop_after / --fingerprint for the resume-equivalence test.
usage: venv python rncm/study3/train_gen3.py --arm lat --tok A_ovr --name GLAT_s40 --seed 40
"""
import argparse, json, math, os, sys, time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s3common as C  # noqa: E402  (Study 3 ledger)
import models as Mo, simcoupled as S, ledger, rngstate  # noqa: E402
import latent_gen as LG  # noqa: E402

dev = torch.device("cuda")
VAL_EVERY = 500
ARMS = ("hier", "mask", "flat", "lat", "noise", "naive")


def make_gen(arm):
    return LG.AOGenS(arm) if arm in ("lat", "noise", "naive") else Mo.AOGen()


@torch.no_grad()
def val_ce(gen, vcodes, vctx, arm):
    gen.eval()
    B = len(vcodes)
    gid = Mo.GROUP_OF.to(dev)[None].expand(B, -1)
    out = dict(fwd_ce=[])
    for g in range(4):
        mask = gid >= g
        tot = 0.0
        for i in range(0, B, 128):
            c, x, m = vcodes[i:i + 128], vctx[i:i + 128], mask[i:i + 128]
            with torch.autocast("cuda", dtype=torch.float16):
                if arm in ("lat", "noise", "naive"):
                    D = gen.ctx_type.shape[0]
                    s_vec = torch.zeros(len(c), LG.N_S, D, device=dev)
                    lg, _ = gen.forward_s(x, c, m, s_vec, torch.ones(len(c), LG.N_S, dtype=torch.bool, device=dev))
                else:
                    lg = gen(x, c, m)
            sel = gid[i:i + 128] == g
            tot += F.cross_entropy(lg[sel].float(), c[sel], reduction="sum").item()
        out["fwd_ce"].append(round(tot / (B * Mo.GROUPS[g]), 4))
    gen.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--tok", required=True, help="tokenizer name (s3common.tok_path): A, A_ovr, A_s1, A_ovr_s1")
    ap.add_argument("--name", required=True)
    ap.add_argument("--videos", type=int, default=240_000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=40)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--ckpt_every", type=int, default=1000)
    ap.add_argument("--stop_after", type=int, default=0)
    ap.add_argument("--fingerprint", action="store_true")
    ap.add_argument("--max_wall_h", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(C.RUNS3, f"gen_{a.name}")
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(a.seed)
    job = ledger.Job(f"S3 generator {a.name}", mem_gib=C.MEM_TRAIN)
    tok = C.load_tok(a.tok)
    gen = make_gen(a.arm).to(dev).train()
    total = math.ceil(a.videos / a.batch)
    opt = torch.optim.AdamW(gen.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.01)
    warm = max(1, int(0.02 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler()
    cfg = dict(vars(a), out=out, total_steps=total, data_stream=1000 * a.seed, tok_path=C.tok_path(a.tok),
               params_M=round(sum(p.numel() for p in gen.parameters()) / 1e6, 3),
               units_per_step=(a.K + 3.0) if a.arm == "noise" and a.K > 1 else 3.0)
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    step, sec0, c, comp = 0, 0.0, None, {"units": 0.0}
    ck = os.path.join(out, "ckpt.pt")
    if os.path.exists(ck):
        c = torch.load(ck, map_location="cpu", weights_only=False)
        gen.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); scaler.load_state_dict(c["scaler"])
        step, sec0, comp = c["step"], c["sec"], c.get("compute", comp)
        print("resumed at", step, flush=True)
    src = S.Source(1000 * a.seed)
    vx = C.dev2().frames[:512]
    vcodes, vctx = C.encode(tok, vx, bs=128)
    torch.cuda.empty_cache()
    if c is not None:
        rngstate.restore(c["rng"], src=src)
    log = open(os.path.join(out, "log.jsonl"), "a")
    fp = open(os.path.join(out, "fingerprint.jsonl"), "a") if a.fingerprint else None
    t0, t_start = time.time() - sec0, time.time()
    e = None
    while step < total:
        step += 1
        codes, ctx = C.encode(tok, src.single(a.batch), bs=a.batch)
        if fp:
            hd, hr = rngstate.fingerprint(codes, src=src)
        st = {}
        with torch.autocast("cuda", dtype=torch.float16):
            if a.arm in ("lat", "noise", "naive"):
                loss, st = LG.step_loss(gen, ctx, codes, K=a.K, compute=comp)
                hm = None
            else:
                if a.arm == "hier":
                    mask, _ = Mo.train_masks(a.batch, dev)
                elif a.arm == "mask":
                    mask, _ = LG.gmask_masks(a.batch, dev)
                else:
                    mask = LG.flat_masks(a.batch, dev)
                hm = rngstate.fingerprint(mask.to(torch.uint8))[0] if fp else None
                lg = gen(ctx, Mo.corrupt(codes, mask), mask)
                loss = F.cross_entropy(lg[mask].float(), codes[mask])
                comp["units"] += 3.0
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
            row = dict(step=step, videos=videos, loss=round(loss.item(), 4), lr=sched.get_last_lr()[0], units=comp["units"],
                       sec=round(time.time() - t0, 1), **{k: v for k, v in st.items() if k != "loss_r"})
            log.write(json.dumps(row) + "\n"); log.flush()
            if step % 500 == 0 or step == 1:
                print(json.dumps(row), flush=True)
        job.tick()
        if step % a.ckpt_every == 0 and step < total:
            torch.save(dict(model=gen.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                            step=step, sec=time.time() - t0, rng=rngstate.capture(src=src), compute=comp), ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            if a.max_wall_h and time.time() - t_start > a.max_wall_h * 3600:
                print(f"wall limit {a.max_wall_h} h reached at step {step}: clean exit", flush=True)
                job.close(); sys.exit(4)
        if step % VAL_EVERY == 0 or step == total:
            with rngstate.isolated():
                e = dict(step=step, videos=videos, **val_ce(gen, vcodes, vctx, a.arm), units=comp["units"], sec=round(time.time() - t0, 1))
            log.write(json.dumps(dict(eval=e)) + "\n"); log.flush()
            print(json.dumps(dict(eval=e)), flush=True)
        if videos - a.batch < a.videos // 2 <= videos:
            torch.save(gen.state_dict(), os.path.join(out, f"gen_{a.videos // 2000}k.pt"))
        if a.stop_after and step == a.stop_after:
            print("simulated interruption after step", step, flush=True); log.close(); job.tick(force=True); os._exit(3)
    torch.save(gen.state_dict(), os.path.join(out, "gen.pt"))
    json.dump(dict(final_eval=e, compute_units=comp["units"]), open(os.path.join(out, "final_eval.json"), "w"), indent=1)
    if os.path.exists(ck):
        os.remove(ck)
    job.close()


if __name__ == "__main__":
    main()
