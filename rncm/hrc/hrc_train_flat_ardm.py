"""E1 (PROTOCOL_HRC.md §12.4; EXPLORATORY, user approval 2026-12-30): the G-FLAT network trained with HRC's
video-reconstruction objective and mask distribution, everything else as G-FLAT (study3/train_gen3.py --arm flat).

Identical to G-FLAT: Mo.AOGen (660 tokens) initialized after torch.manual_seed(seed); stream Source(1000 * seed); A_ovr
tokenizer; 7,500 steps of 32 (240k videos, every row a direct video row); AdamW 4e-4 betas (0.9, 0.95) wd 0.01; 2%
warm-up + cosine; clip 1; CUDA fp16 + GradScaler; 10% visible-code corruption.
Changed (only): masks and estimator of HRC's video rows (hrc_loss.step_loss realizer part, no concepts):
  rows take HRC's video roles in HRC's video proportions: role_counts(32, SHARES_V2 restricted to R/R1/R2/R0/RH) =
  R 14, R1 6, R2 3, R0 3, RH 6; R-type rows hide k ~ U{1..340} positions (hrc_loss.ardm_mask), RH rows hide all 340;
  per-row loss = mean CE over the row's hidden positions (L_ARDM / N); batch loss = sum_r WEIGHTS[r] * mean over role r.
Checkpoints: gen_step<N>.pt every --ckpt_every (kept), gen_120k.pt at half, gen.pt at the end; resumable ckpt.pt with
all RNG state. HRC ledger (results/hrc/gpu_ledger.json); refuses without PHASE_B_APPROVED and EXP12_APPROVED.
usage: venv python rncm/hrc/hrc_train_flat_ardm.py --name GFLATardm_s40 --seed 40
"""
import argparse, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import models as Mo, simcoupled as S, rngstate  # noqa: E402
import hrc_loss as HL  # noqa: E402

C = H.C
VAL_EVERY = 500
VIDEO_ROLES = ("R", "R1", "R2", "R0", "RH")
SHARES_VIDEO = {r: HL.SHARES_V2[r] / sum(HL.SHARES_V2[q] for q in VIDEO_ROLES) for r in VIDEO_ROLES}


def ardm_flat_loss(gen, ctx, codes, return_parts=False):
    """HRC's realizer objective without concepts (§12.4). -> loss (scalar), per-role mean per-row CE (floats)."""
    B, dev, N = codes.shape[0], codes.device, Mo.N_TOK
    role = HL.assign_roles(B, dev, SHARES_VIDEO)
    is_ = {r: role == i for i, r in enumerate(HL.ROLES)}
    v_mask = HL.ardm_mask(B, N, dev)
    v_mask = torch.where(is_["RH"][:, None], torch.ones_like(v_mask), v_mask)
    lg = gen(ctx, Mo.corrupt(codes, v_mask, HL.CORRUPT), v_mask)
    ce = F.cross_entropy(lg.float().reshape(-1, Mo.VOCAB), codes.reshape(-1), reduction="none").view(B, N)
    vm = v_mask.float()
    row = (ce * vm).sum(1) / vm.sum(1).clamp_min(1)                      # L_ARDM / N per row
    terms = {r: row[is_[r]].mean() if is_[r].any() else row.sum() * 0 for r in VIDEO_ROLES}
    loss = sum(HL.WEIGHTS[r] * terms[r] for r in VIDEO_ROLES)
    st = {f"rec_{r}": round(terms[r].item(), 4) for r in VIDEO_ROLES}
    st["hidden_frac"] = round(vm.mean().item(), 4)
    return (loss, st, row, role) if return_parts else (loss, st)


@torch.no_grad()
def val_ce(gen, vcodes, vctx, dev):
    """forward-pattern CE per group on the 512 dev2 validation contexts (as train_gen3.val_ce, arm flat)."""
    gen.eval()
    B = len(vcodes)
    gid = Mo.GROUP_OF.to(dev)[None].expand(B, -1)
    out = dict(fwd_ce=[])
    for g in range(4):
        mask = gid >= g
        tot = 0.0
        for i in range(0, B, 128):
            c, x, m = vcodes[i:i + 128], vctx[i:i + 128], mask[i:i + 128]
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                lg = gen(x, c, m)
            sel = gid[i:i + 128] == g
            tot += F.cross_entropy(lg[sel].float(), c[sel], reduction="sum").item()
        out["fwd_ce"].append(round(tot / (B * Mo.GROUPS[g]), 4))
    gen.train()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--videos", type=int, default=240_000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--ckpt_every", type=int, default=500)
    ap.add_argument("--max_wall_h", type=float, default=0.0)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--stop_after", type=int, default=0, help="test hook: exit 3 after this step (no checkpoint)")
    ap.add_argument("--val_n", type=int, default=512)
    a = ap.parse_args(argv)
    cuda = a.device == "cuda"
    dev = torch.device(a.device)
    if not a.name.startswith("GFLATardm_s"):
        raise SystemExit("refused: E1 arms are GFLATardm_s<seed>")
    out = a.out or os.path.join(H.RUNS, f"gen_{a.name}")
    os.makedirs(out, exist_ok=True)
    job = None
    if cuda:
        H.require_gpu_approval(f"training {a.name}")
        H.require_experiment_approval(a.name)
        job = C.ledger.Job(f"HRC E1 train {a.name}", mem_gib=C.MEM_TRAIN)
    torch.manual_seed(a.seed)                                             # as train_gen3: seed, then tokenizer, then net
    tok = C.load_tok("A_ovr", dev=a.device)
    gen = Mo.AOGen().to(dev).train()
    total = math.ceil(a.videos / a.batch)
    opt = torch.optim.AdamW(gen.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.01)
    warm = max(1, int(0.02 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler(enabled=cuda)
    cfg = dict(vars(a), out=out, total_steps=total, data_stream=1000 * a.seed, tok_path=C.tok_path("A_ovr"),
               params_M=round(sum(p.numel() for p in gen.parameters()) / 1e6, 3), units_per_step=3.0,
               objective="HRC realizer objective without concepts (PROTOCOL_HRC.md §12.4)",
               role_counts={r: n for r, n in HL.role_counts(a.batch, SHARES_VIDEO).items() if n},
               weights={r: HL.WEIGHTS[r] for r in VIDEO_ROLES}, corrupt=HL.CORRUPT,
               experiment_label=H.EXPERIMENTS["GFLATardm"]["label"])
    ck = os.path.join(out, "ckpt.pt")
    resuming = os.path.exists(ck)
    json.dump(cfg, open(os.path.join(out, "config_resume.json" if resuming else "config.json"), "w"), indent=1)
    step, sec0, c, comp = 0, 0.0, None, {"units": 0.0}
    if resuming:
        c = torch.load(ck, map_location="cpu", weights_only=False)
        gen.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); scaler.load_state_dict(c["scaler"])
        step, sec0, comp = c["step"], c["sec"], c.get("compute", comp)
        print("resumed at", step, flush=True)
    src = S.Source(1000 * a.seed)
    vx = C.dev2().frames[:a.val_n]
    vcodes, vctx = C.encode(tok, vx, bs=128, dev=a.device)
    if cuda:
        torch.cuda.empty_cache()
    if c is not None:
        rngstate.restore(c["rng"], src=src)
    log = open(os.path.join(out, "log.jsonl"), "a")
    t0, t_start = time.time() - sec0, time.time()
    e = None
    p0 = next(gen.parameters())

    def save_ckpt():
        torch.save(dict(model=gen.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                        step=step, sec=time.time() - t0, rng=rngstate.capture(src=src), compute=comp), ck + ".tmp")
        os.replace(ck + ".tmp", ck)

    while step < total:
        step += 1
        codes, ctx = C.encode(tok, src.single(a.batch), bs=a.batch, dev=a.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            loss, st = ardm_flat_loss(gen, ctx, codes)
        comp["units"] += 3.0
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        videos = step * a.batch
        if step % 100 == 0 or step == 1:
            skipped = step - int(opt.state[p0]["step"]) if p0 in opt.state else step
            row = dict(step=step, videos=videos, loss=round(loss.item(), 4), lr=sched.get_last_lr()[0], gnorm=round(float(gn), 4),
                       units=comp["units"], sec=round(time.time() - t0, 1), amp_scale=scaler.get_scale() if cuda else None,
                       amp_skipped_cum=skipped, **st)
            log.write(json.dumps(row) + "\n"); log.flush()
            if step % 500 == 0 or step == 1:
                print(json.dumps(row), flush=True)
        if job:
            job.tick()
        if step % a.ckpt_every == 0 and step < total:
            save_ckpt()
            torch.save(gen.state_dict(), os.path.join(out, f"gen_step{step:05d}.pt"))
            if a.max_wall_h and time.time() - t_start > a.max_wall_h * 3600:
                print(f"wall limit {a.max_wall_h} h reached at step {step}: clean exit", flush=True)
                if job:
                    job.close()
                sys.exit(4)
        if step % VAL_EVERY == 0 or step == total:
            with rngstate.isolated():
                e = dict(step=step, videos=videos, **val_ce(gen, vcodes, vctx, dev), units=comp["units"], sec=round(time.time() - t0, 1))
            log.write(json.dumps(dict(eval=e)) + "\n"); log.flush()
            print(json.dumps(dict(eval=e)), flush=True)
        if videos - a.batch < a.videos // 2 <= videos:
            torch.save(gen.state_dict(), os.path.join(out, f"gen_{a.videos // 2000}k.pt"))
        if a.stop_after and step == a.stop_after:
            print("simulated interruption after step", step, flush=True); log.close()
            if job:
                job.tick(force=True)
            os._exit(3)
    torch.save(gen.state_dict(), os.path.join(out, "gen.pt"))
    torch.save(gen.state_dict(), os.path.join(out, f"gen_step{step:05d}.pt"))
    json.dump(dict(final_eval=e, compute_units=comp["units"]), open(os.path.join(out, "final_eval.json"), "w"), indent=1)
    if os.path.exists(ck):
        os.replace(ck, os.path.join(out, "ckpt_last_resumable.pt"))
    if job:
        job.close()


if __name__ == "__main__":
    main()
