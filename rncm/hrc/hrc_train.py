"""HRC training (PROTOCOL_HRC.md §3). Recipe = G-FLAT's (study3/train_gen3.py / ppl2/train_p2.py), line for line except
the step: 240k videos (7,500 steps of 32), AdamW 4e-4 betas (0.9, 0.95) wd 0.01, 2% warm-up + cosine, clip 1, CUDA fp16
autocast + GradScaler, data stream simcoupled.Source(1000 * seed), torch seed = seed, frozen A_ovr tokenizer.
Step: hrc_loss.step_loss (one M forward of 684 tokens per row + one E forward).

Protections:
  - GPU runs refuse to start without runs/hrc/PHASE_B_APPROVED and open a Job on HRC's own ledger (cap 8.0).
  - Every --ckpt_every steps: gen_step<N>.pt (model, kept) and the resumable ckpt.pt (kept at the end as
    ckpt_last_resumable.pt); training curves in log.jsonl.
  - Resumable: ckpt.pt every --ckpt_every steps with model, optimizer, scheduler, scaler, step, compute and every RNG
    stream (rngstate); a resumed run follows the same sequence as an uninterrupted one (tested on CPU).
  - Pause: if RNCM_PAUSE_FILE exists after a step -> full checkpoint, exit 5. Stop: if gen_<name>/STOP exists (midpoint
    stop rule) -> full checkpoint, exit 6. Wall limit --max_wall_h -> checkpoint, exit 4.
  - Non-finite loss -> RuntimeError (no silent skip). Every 100 steps a log row; every 500 steps lik_stats on 256 dev2
    contexts (T1 / T2b inputs); gen_120k.pt at half the schedule (midpoint checks, PROTOCOL_HRC.md §4.1).
  - --pause_at_midpoint (v2, user 2026-12-30): right after gen_120k.pt -> full checkpoint, MIDPOINT_PAUSED marker, exit 7;
    the orchestrator resumes the run only if the midpoint rule does not stop it (no training past the midpoint before
    the decision). --extra_steps: additional preserved checkpoints + validations (v2: 1600, 1750, around the switch from
    relaxed to hard slot inputs at 1,500). Each validation also writes its per-video arrays to val_step<N>.npz.
  - --device cpu: smoke runs only (no ledger, no approval, CUDA never initialized; asserted).
  - Metadata (audit 2026-12-30, PROTOCOL_HRC.md §11.1): config.json records the shares ACTUALLY used (the recipe's; it
    used to record the module constant HL.SHARES = v1's shares even for v2 runs; training always used the recipe's).
    A resumed launch no longer overwrites config.json: it writes config_resume_step<N>.json. Log rows also record the
    GradScaler scale and the cumulative number of skipped optimizer updates (scheduler steps minus AdamW steps). None
    of this changes training.
  - --exploratory_continuation (user amendment 2026-12-30, PROTOCOL_HRC.md §11): resume a run that the midpoint rule
    stopped. Requires the approval marker (hrc_common.CONTINUATIONS) and an existing ckpt.pt; the rule's STOP file is
    left in place untouched and the run watches STOP_CONTINUATION instead; the midpoint checkpoint is first copied to
    ckpt_step<N>_midpoint_preserved.pt. Same schedule, same recipe, nothing else changes.
usage: venv python rncm/hrc/hrc_train.py --name HRC_s40 --seed 40 [--device cpu --videos 200 --batch 4 ...]"""
import argparse, contextlib, json, math, os, random, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
H.set_threads()
import torch  # noqa: E402
C = H.C
import simcoupled as S  # noqa: E402
import hrc_model as HM, hrc_loss as HL, hrc_lik as HK  # noqa: E402

VAL_EVERY, N_VAL, SEED_VAL = 500, 256, 61_001


def rng_capture(src, cuda):
    return dict(torch_cpu=torch.get_rng_state(), torch_cuda=torch.cuda.get_rng_state_all() if cuda else [],
                py=random.getstate(), np_global=np.random.get_state(), src=src.rng.bit_generator.state)


def rng_restore(st, src, cuda):
    torch.set_rng_state(st["torch_cpu"])
    if cuda and st["torch_cuda"]:
        torch.cuda.set_rng_state_all(st["torch_cuda"])
    random.setstate(st["py"]); np.random.set_state(st["np_global"]); src.rng.bit_generator.state = st["src"]


@contextlib.contextmanager
def isolated(cuda):
    py, npg = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if cuda else []):
        yield
    random.setstate(py); np.random.set_state(npg)


@torch.no_grad()
def val_stats(model, vctx, vcodes, save_to=None):
    model.eval()
    ids = torch.arange(len(vctx), device=vctx.device)
    parts = [HK.lik_stats(model, vctx[i:i + 64], vcodes[i:i + 64], ids[i:i + 64], SEED_VAL, n_masks=2) for i in range(0, len(vctx), 64)]
    res = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    model.train()
    if save_to:
        np.savez_compressed(save_to, **res)
    s = HK.summarize(res)
    keep = ("rec_full", "rec_z1", "rec_z2", "rec_none", "gain", "bound", "rec_shuf_full", "rec_z1_shuf", "rec_z2_shuf",
            "gain_shuf", "gain1_shuf", "gain2_shuf", "gain1", "gain2", "gain2_given_1", "active1_share", "active2_share", "kl1_level", "kl2_level", "active1", "active2",
            "kl2_given_c_level", "hit1", "hit2", "ce_fac1", "ce_fac2", "ce_mask1", "ce_mask2", "Hq1", "Hq2",
            "distinct_z1_codes", "distinct_z2_codes")
    return {k: round(s[k], 4) if isinstance(s[k], float) else s[k] for k in keep if k in s}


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
    ap.add_argument("--val_n", type=int, default=N_VAL)
    ap.add_argument("--val_every", type=int, default=VAL_EVERY)
    ap.add_argument("--profile_steps", type=int, default=0)
    ap.add_argument("--recipe", default="v1", choices=tuple(HL.RECIPES))
    ap.add_argument("--pause_at_midpoint", action="store_true")
    ap.add_argument("--extra_steps", default="", help="comma list: extra preserved checkpoints + validations")
    ap.add_argument("--warm_steps", type=int, default=None, help="override the recipe's warm-up length (CPU checks only)")
    ap.add_argument("--exploratory_continuation", action="store_true", help="resume a midpoint-stopped run (approved amendment)")
    a = ap.parse_args(argv)
    cuda = a.device == "cuda"
    dev = torch.device(a.device)
    out = a.out or os.path.join(H.RUNS, f"gen_{a.name}")
    os.makedirs(out, exist_ok=True)
    job = None
    if cuda:
        H.require_gpu_approval(f"training {a.name}")
        H.require_experiment_approval(a.name)                               # §12 arms (HRCe2) need EXP12_APPROVED
        job = C.ledger.Job(f"HRC {'profile ' if a.profile_steps else ''}train {a.name}", mem_gib=C.MEM_TRAIN)
    torch.manual_seed(a.seed)
    tok = C.load_tok("A_ovr", dev=a.device)
    model = HM.HRCGen().to(dev).train()
    total = math.ceil(a.videos / a.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.01)
    warm = max(1, int(0.02 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler(enabled=cuda)
    cfg = dict(vars(a), out=out, total_steps=total, data_stream=1000 * a.seed, tok_path=C.tok_path("A_ovr"),
               params=HM.param_report(model), shares=dict(HL.RECIPES[a.recipe]["shares"]), weights=HL.WEIGHTS,
               free_bits=HL.LAMBDA, corrupt=HL.CORRUPT, K1=HM.K1, K2=HM.K2, C1=HM.C1, C2=HM.C2, threads=H.THREADS,
               recipe_spec=HL.RECIPES[a.recipe],
               experiment_label=(H.EXPERIMENTS.get(H.split_arm(a.name)[0]) or {}).get("label"))
    if a.warm_steps is not None and HL.RECIPES[a.recipe]["warm"] > 0:         # v1 has no warm-up: override ignored
        HL.RECIPES[a.recipe] = dict(HL.RECIPES[a.recipe], warm=a.warm_steps)
    shares = HL.RECIPES[a.recipe]["shares"]
    extra = {int(t) for t in a.extra_steps.split(",") if t.strip()}
    step, sec0, comp, c = 0, 0.0, {"units": 0.0}, None
    ck = os.path.join(out, "ckpt.pt")
    resuming = os.path.exists(ck) and not a.profile_steps
    if a.exploratory_continuation:
        cont = H.require_run_continuation(a.name)
        if not resuming:
            raise SystemExit("refused: --exploratory_continuation needs the run's existing ckpt.pt")
    if resuming:
        c = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); scaler.load_state_dict(c["scaler"])
        step, sec0, comp = c["step"], c["sec"], c["compute"]
        print("resumed at", step, flush=True)
        if a.exploratory_continuation:
            keep = os.path.join(out, f"ckpt_step{step:05d}_midpoint_preserved.pt")
            if not os.path.exists(keep):
                import shutil
                shutil.copy2(ck, keep + ".tmp"); os.replace(keep + ".tmp", keep)
            cfg["exploratory_continuation"] = dict(from_step=step, label=cont["label"], protocol=cont["protocol"],
                                                   preserved_checkpoint=os.path.basename(keep))
    if not a.profile_steps:
        cfg_name = f"config_resume_step{step:05d}.json" if resuming else "config.json"     # config.json never overwritten
        json.dump(cfg, open(os.path.join(out, cfg_name), "w"), indent=1)
    src = S.Source(1000 * a.seed)
    ev = C.dev2()
    vcodes, vctx = C.encode(tok, ev.frames[:a.val_n], bs=128, dev=a.device)
    if c is not None:
        rng_restore(c["rng"], src, cuda)
    log = open(os.path.join(out, "log.jsonl" if not a.profile_steps else "profile.jsonl"), "a")
    t0, t_start = time.time() - sec0, time.time()
    pause_file = os.environ.get("RNCM_PAUSE_FILE") or None
    stop_file = os.path.join(out, "STOP_CONTINUATION" if a.exploratory_continuation else "STOP")
    p0 = next(iter(model.parameters()))
    amp_skipped = lambda: step - int(opt.state[p0]["step"]) if p0 in opt.state else step     # scheduler minus AdamW steps
    trace = open(os.environ["RNCM_STEP_TRACE"], "a") if os.environ.get("RNCM_STEP_TRACE") else None
    ac = (lambda: torch.autocast("cuda", dtype=torch.float16)) if cuda else contextlib.nullcontext
    prof_t, e = [], None

    def save_ckpt():
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                        step=step, sec=time.time() - t0, rng=rng_capture(src, cuda), compute=comp), ck + ".tmp")
        os.replace(ck + ".tmp", ck)

    def finish(code=None):
        if job is not None:
            job.close()
        if not cuda:
            assert not torch.cuda.is_initialized(), "CPU run initialized CUDA"
        if code is not None:
            sys.exit(code)
    while step < total:
        step += 1
        ts = time.time()
        codes, ctx = C.encode(tok, src.single(a.batch), bs=a.batch, dev=a.device)
        with ac():
            tau = HL.tau_at(a.recipe, step)
            loss, st = HL.step_loss(model, ctx, codes, compute=comp, shares=shares, tau=tau)
            st["tau"] = tau
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        videos = step * a.batch
        if trace is not None:
            trace.write(json.dumps(dict(step=step, loss=loss.item(), data=float(codes.float().sum()))) + "\n"); trace.flush()
        if a.profile_steps:
            if cuda:
                torch.cuda.synchronize()
            prof_t.append(time.time() - ts)
            if step >= a.profile_steps:
                med = sorted(prof_t[10:])[len(prof_t[10:]) // 2] if len(prof_t) > 10 else float(np.median(prof_t))
                r = dict(name=a.name, steps=step, sec_per_step_median_after10=med, projected_h_240k=med * total / 3600,
                         max_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else None, last_stats=st,
                         at=time.strftime("%Y-%m-%d %H:%M:%S"))
                log.write(json.dumps(r) + "\n"); log.close(); print(json.dumps(r), flush=True)
                return finish()
            continue
        if step % 100 == 0 or step == 1:
            row = dict(step=step, videos=videos, loss=round(loss.item(), 4), lr=sched.get_last_lr()[0], gnorm=round(float(gn), 4),
                       units=comp["units"], sec=round(time.time() - t0, 1), amp_scale=scaler.get_scale() if cuda else None,
                       amp_skipped_cum=amp_skipped(), **st)
            log.write(json.dumps(row) + "\n"); log.flush()
            if step % 500 == 0 or step == 1:
                print(json.dumps(row), flush=True)
        if job is not None:
            job.tick()
        if a.stop_after and step == a.stop_after:
            print("simulated interruption after step", step, flush=True); log.close()
            if job is not None:
                job.tick(force=True)
            os._exit(3)
        if (step % a.ckpt_every == 0 or step in extra) and step < total:
            save_ckpt()
            torch.save(model.state_dict(), os.path.join(out, f"gen_step{step:05d}.pt"))     # preserved (user 2026-12-30)
            if a.max_wall_h and time.time() - t_start > a.max_wall_h * 3600:
                print(f"wall limit {a.max_wall_h} h reached at step {step}: clean exit", flush=True)
                finish(4)
        if step % a.val_every == 0 or step == total or step in extra:
            with isolated(cuda):
                e = dict(step=step, videos=videos, **val_stats(model, vctx, vcodes, os.path.join(out, f"val_step{step:05d}.npz")),
                         units=comp["units"], sec=round(time.time() - t0, 1))
            log.write(json.dumps(dict(eval=e)) + "\n"); log.flush()
            print(json.dumps(dict(eval=e)), flush=True)
        if videos - a.batch < a.videos // 2 <= videos:
            torch.save(model.state_dict(), os.path.join(out, f"gen_{a.videos // 2000}k.pt"))
            json.dump(dict(step=step, videos=videos, last_eval=e), open(os.path.join(out, "midpoint.json"), "w"), indent=1)
            if a.pause_at_midpoint and step < total:
                save_ckpt()
                open(os.path.join(out, "MIDPOINT_PAUSED"), "w").write(f"paused at step {step} for the midpoint decision")
                print(f"midpoint pause: checkpoint at step {step}; exit 7", flush=True); log.close(); finish(7)
        if step < total and pause_file and os.path.exists(pause_file):
            save_ckpt(); print(f"pause requested: checkpoint at step {step}; exit 5", flush=True); finish(5)
        if step < total and os.path.exists(stop_file):
            save_ckpt(); print(f"STOP file present: checkpoint at step {step}; exit 6", flush=True); finish(6)
    torch.save(model.state_dict(), os.path.join(out, "gen.pt"))
    torch.save(model.state_dict(), os.path.join(out, f"gen_step{step:05d}.pt"))
    json.dump(dict(final_eval=e, compute_units=comp["units"]), open(os.path.join(out, "final_eval.json"), "w"), indent=1)
    if os.path.exists(ck):
        os.replace(ck, os.path.join(out, "ckpt_last_resumable.pt"))                       # preserved, not deleted
    finish()


if __name__ == "__main__":
    main()
