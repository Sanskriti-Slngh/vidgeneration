"""PPL-2 training (PROTOCOL_PPL2.md §2-§3). The recipe is train_gen3.py's, line for line (7,500 steps of 32 = 240k
videos, AdamW 4e-4 betas (0.9, 0.95) wd 0.01, 2% warm-up + cosine to 240k, clip 1, CUDA fp16 autocast + GradScaler,
stream Source(1000 * seed), torch seed = seed, 10% visible-code corruption, resumable ckpt.pt with all RNG state);
only the arm-specific step differs:

  --arm cat     catgen.CatGenS, catgen.step_loss_cat(beta, nd): C0 (beta 0), CA (beta > 0), CB (beta 0, --nd), CAB
  --arm lat40   latent_gen.AOGenS('lat') with latent_gen.step_loss(prior_share = 0.40): G-LAT-40 (unchanged G-LAT
                otherwise)
  --arm dprior  catgen.DPrior on the frozen G-LAT posterior of seed --glat_seed (tokenizer, posterior encoder and
                realizer frozen: requires_grad False, eval mode, never in the optimizer)
  --arm flat    delegates to study3/train_gen3.py --arm flat (G-FLAT, identical code path to G-FLAT s40)
  --stop_videos N   pilot: run the 240k schedule but stop after N videos (saves gen_stop.pt, exit 0)
The step function used here is the one the gradient-flow tests run (make_step).
Logs as train_gen3 (+ arm stats); every 500 steps: forward-pattern CE (S hidden, as train_gen3) and, for plan arms, the
posterior gain on 256 dev2 contexts (CE with another row's plan minus CE with the own plan, all codes hidden).
"""
import argparse, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p2common as P  # noqa: E402  (PPL-2 ledger)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
C = P.C
import models as Mo, simcoupled as S, ledger, rngstate  # noqa: E402
import latent_gen as LG  # noqa: E402
import catgen as CG  # noqa: E402
assert ledger.PATH == P.LEDGER_P2 and ledger.CAP_H == P.CAP_P2

dev = torch.device("cuda")
VAL_EVERY = 500


def make_model(a):
    if a.arm == "cat":
        return CG.CatGenS()
    if a.arm == "lat40":
        return LG.AOGenS("lat")
    if a.arm == "dprior":
        return CG.DPrior()
    raise ValueError(a.arm)


def load_frozen_glat(seed):
    g = LG.AOGenS("lat")
    g.load_state_dict(torch.load(P.GLAT_GEN(seed), map_location="cpu"))
    g = g.to(dev).eval()
    for p in g.parameters():
        p.requires_grad_(False)
    return g


PRIOR_PATH_DEFAULT = dict(cat=False, lat40=True)       # PPL-2 / Study 3 behavior of each family


def prior_grad_of(arm, prior_path):
    """--prior_path (PPL-3): 'default' = the family's PPL-2 behavior; 'open' / 'blocked' = the prior CE's gradient through
    prior rows' visible plan inputs reaches / does not reach the posterior encoder."""
    if prior_path in (None, "default"):
        return PRIOR_PATH_DEFAULT[arm]
    return dict(open=True, blocked=False)[prior_path]


def make_step(arm, model, beta=0.0, nd=False, glat=None, prior_path=None):
    """-> f(ctx, codes, compute) -> (loss, stats): the production step of each arm."""
    if arm == "cat":
        pg = prior_grad_of(arm, prior_path)
        return lambda ctx, codes, comp=None: CG.step_loss_cat(model, ctx, codes, beta=beta, nd=nd, compute=comp, prior_grad=pg)
    if arm == "lat40":
        pg = prior_grad_of(arm, prior_path)
        return lambda ctx, codes, comp=None: LG.step_loss(model, ctx, codes, compute=comp, prior_share=0.40, prior_grad=pg)
    if arm == "dprior":
        return lambda ctx, codes, comp=None: CG.step_loss_dprior(model, glat, ctx, codes, compute=comp)
    raise ValueError(arm)


@torch.no_grad()
def val_stats(model, arm, vcodes, vctx, glat=None):
    model.eval()
    out = {}
    if arm in ("cat", "lat40"):
        import train_gen3 as TG
        out.update(TG.val_ce(model, vcodes, vctx, "lat"))
        n = 256
        c, x = vcodes[:n], vctx[:n]
        if arm == "cat":
            idx, _ = model.post.sample_keyed(x, c, torch.arange(n, device=dev))
        else:
            idx = model.post(x, c)[2]
        allh = torch.ones_like(c, dtype=torch.bool)
        noh = torch.zeros(idx.shape, dtype=torch.bool, device=dev)
        ce = []
        for s in (idx, idx.roll(1, 0)):
            with torch.autocast("cuda", dtype=torch.float16):
                lc, _ = model.forward_s(x, c, allh, model.s_embed_ids(s), noh)
            ce.append(F.cross_entropy(lc.float().reshape(-1, Mo.VOCAB), c.reshape(-1)).item())
        out["posterior_gain"] = round(ce[1] - ce[0], 4)
        out["ce_own_plan"] = round(ce[0], 4)
    else:
        idx = CG.glat_targets(glat, vctx, vcodes)
        hid = torch.ones(idx.shape, dtype=torch.bool, device=dev)
        tot = 0.0
        for i in range(0, len(idx), 128):
            with torch.autocast("cuda", dtype=torch.float16):
                lg = model(vctx[i:i + 128], idx[i:i + 128], hid[i:i + 128])
            tot += F.cross_entropy(lg.float().reshape(-1, CG.V), idx[i:i + 128].reshape(-1), reduction="sum").item()
        out["prior_ce_all_hidden"] = round(tot / idx.numel(), 4)
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=("cat", "lat40", "dprior", "flat"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--nd", action="store_true")
    ap.add_argument("--glat_seed", type=int, default=None)
    ap.add_argument("--videos", type=int, default=240_000)
    ap.add_argument("--stop_videos", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--ckpt_every", type=int, default=1000)
    ap.add_argument("--max_wall_h", type=float, default=0.0)
    ap.add_argument("--profile_steps", type=int, default=0, help="profiling only: run N steps, report s/step, save nothing")
    ap.add_argument("--prior_path", choices=("default", "open", "blocked"), default="default",
                    help="PPL-3: gradient of the prior CE through prior rows' visible plan inputs into the encoder")
    a = ap.parse_args()
    if a.arm == "flat":
        import train_gen3 as TG
        sys.argv = [sys.argv[0], "--arm", "flat", "--tok", "A_ovr", "--name", a.name, "--seed", str(a.seed),
                    "--max_wall_h", str(a.max_wall_h)]
        return TG.main()
    out = os.path.join(P.RUNS, f"gen_{a.name}")
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(a.seed)
    job = ledger.Job(f"PPL2 {'profile ' if a.profile_steps else ''}train {a.name}", mem_gib=C.MEM_TRAIN)
    tok = C.load_tok("A_ovr")
    glat = load_frozen_glat(a.glat_seed) if a.arm == "dprior" else None
    model = make_model(a).to(dev).train()
    total = math.ceil(a.videos / a.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.01)
    warm = max(1, int(0.02 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler()
    step_fn = make_step(a.arm, model, a.beta, a.nd, glat, a.prior_path)
    cfg = dict(vars(a), out=out, total_steps=total, data_stream=1000 * a.seed, tok_path=C.tok_path("A_ovr"),
               params_M=round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
               prior_share=CG.PRIOR_SHARE if a.arm == "cat" else (0.40 if a.arm == "lat40" else None),
               free_nats=CG.FREE_NATS, unimix=CG.UNIMIX, nd_rows=CG.ND_ROWS, nd_p=CG.ND_P, nd_mean_m=CG.nd_mean(),
               glat_path=P.GLAT_GEN(a.glat_seed) if glat is not None else None,
               prior_grad=prior_grad_of(a.arm, a.prior_path) if a.arm in PRIOR_PATH_DEFAULT else None)
    if not a.profile_steps:
        json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    step, sec0, c, comp = 0, 0.0, None, {"units": 0.0}
    ck = os.path.join(out, "ckpt.pt")
    if os.path.exists(ck) and not a.profile_steps:
        c = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); scaler.load_state_dict(c["scaler"])
        step, sec0, comp = c["step"], c["sec"], c.get("compute", comp)
        print("resumed at", step, flush=True)
    src = S.Source(1000 * a.seed)
    vx = C.dev2().frames[:512]
    vcodes, vctx = C.encode(tok, vx, bs=128)
    torch.cuda.empty_cache()
    if c is not None:
        rngstate.restore(c["rng"], src=src)
    log = open(os.path.join(out, "log.jsonl" if not a.profile_steps else "profile.jsonl"), "a")
    t0, t_start = time.time() - sec0, time.time()
    e = None
    stop_step = math.ceil(a.stop_videos / a.batch) if a.stop_videos else 0
    prof_t = []
    # PPL-3 pause/resume (approved 2026-12-28; all off unless the environment sets them, so every earlier run is unchanged):
    #   RNCM_PAUSE_FILE        if this file exists after a step: save the full checkpoint at that step, exit 5 (paused)
    #   RNCM_PAUSE_AFTER_STEP  test hook: behave as if the pause file appeared after this step
    #   RNCM_STEP_TRACE        test hook: append per-step data / RNG fingerprints, lr used, loss
    # tput.jsonl (every 25 steps: wall time, step, pid) is the scheduler's throughput measurement.
    pause_file = os.environ.get("RNCM_PAUSE_FILE") or None
    pause_after = int(os.environ.get("RNCM_PAUSE_AFTER_STEP", "0") or 0)
    trace = open(os.environ["RNCM_STEP_TRACE"], "a") if os.environ.get("RNCM_STEP_TRACE") else None
    tput = open(os.path.join(out, "tput.jsonl"), "a") if not a.profile_steps else None

    def save_ckpt():
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                        step=step, sec=time.time() - t0, rng=rngstate.capture(src=src), compute=comp), ck + ".tmp")
        os.replace(ck + ".tmp", ck)
    while step < total:
        step += 1
        ts = time.time()
        codes, ctx = C.encode(tok, src.single(a.batch), bs=a.batch)
        if trace is not None:
            fp_data, fp_rng = rngstate.fingerprint((codes, ctx), src=src)
            lr_used = sched.get_last_lr()[0]
        with torch.autocast("cuda", dtype=torch.float16):
            loss, st = step_fn(ctx, codes, comp)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        videos = step * a.batch
        if trace is not None:
            trace.write(json.dumps(dict(step=step, data=fp_data, rng=fp_rng, lr=lr_used, loss=loss.item(), scale=scaler.get_scale())) + "\n"); trace.flush()
        if a.profile_steps:
            torch.cuda.synchronize(); prof_t.append(time.time() - ts)
            if step >= a.profile_steps:
                r = dict(name=a.name, arm=a.arm, steps=step, sec_per_step_median_after10=sorted(prof_t[10:])[len(prof_t[10:]) // 2],
                         projected_h_240k=sorted(prof_t[10:])[len(prof_t[10:]) // 2] * total / 3600, max_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                         last_stats=st, at=time.strftime("%Y-%m-%d %H:%M:%S"))
                log.write(json.dumps(r) + "\n"); log.close(); print(json.dumps(r), flush=True)
                job.close(); return
            continue
        if step % 100 == 0 or step == 1:
            row = dict(step=step, videos=videos, loss=round(loss.item(), 4), lr=sched.get_last_lr()[0], units=comp["units"],
                       sec=round(time.time() - t0, 1), **{k: v for k, v in st.items()})
            log.write(json.dumps(row) + "\n"); log.flush()
            if step % 500 == 0 or step == 1:
                print(json.dumps(row), flush=True)
        job.tick()
        if step % a.ckpt_every == 0 and step < total:
            save_ckpt()
            if a.max_wall_h and time.time() - t_start > a.max_wall_h * 3600:
                print(f"wall limit {a.max_wall_h} h reached at step {step}: clean exit", flush=True)
                job.close(); sys.exit(4)
        if step % VAL_EVERY == 0 or step == total or step == stop_step:
            with rngstate.isolated():
                e = dict(step=step, videos=videos, **val_stats(model, a.arm, vcodes, vctx, glat), units=comp["units"], sec=round(time.time() - t0, 1))
            log.write(json.dumps(dict(eval=e)) + "\n"); log.flush()
            print(json.dumps(dict(eval=e)), flush=True)
        if videos - a.batch < a.videos // 2 <= videos:
            torch.save(model.state_dict(), os.path.join(out, f"gen_{a.videos // 2000}k.pt"))
        if stop_step and step == stop_step:
            torch.save(model.state_dict(), os.path.join(out, "gen_stop.pt"))
            json.dump(dict(final_eval=e, compute_units=comp["units"], stopped_at_videos=videos), open(os.path.join(out, "final_eval.json"), "w"), indent=1)
            if os.path.exists(ck):
                os.remove(ck)
            job.close(); return
        if tput is not None and step % 25 == 0:
            tput.write(json.dumps(dict(t=round(time.time(), 2), step=step, pid=os.getpid())) + "\n"); tput.flush()
        if step < total and ((pause_file and os.path.exists(pause_file)) or step == pause_after):
            save_ckpt()
            print(f"pause requested: full checkpoint at step {step}; exit 5", flush=True)
            job.close(); sys.exit(5)
    torch.save(model.state_dict(), os.path.join(out, "gen.pt"))
    json.dump(dict(final_eval=e, compute_units=comp["units"]), open(os.path.join(out, "final_eval.json"), "w"), indent=1)
    if os.path.exists(ck):
        os.remove(ck)
    job.close()


if __name__ == "__main__":
    main()
