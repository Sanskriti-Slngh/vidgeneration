"""SD-HRC fine-tuning (PROPOSAL_HRC_SELECTIVE.md §7, experiment S1). Implemented 2026-12-31 under the user's approval
of "implementing SD-HRC and its CPU correctness tests only. No GPU training yet."

GPU use REFUSES unless runs/hrc/SD_S1_APPROVED exists (written only after a separate approval of S1 and the
preregistration of PROTOCOL_HRC.md §14). CPU runs (tests, smoke) need no marker and never initialize CUDA.

Arms (identical except the gate mode): SDd (dense: every edge open), SDl (learned, lam = 0.02 nats per edge per
context), SDr (fixed random graph at SDl's final density of the same seed: --graph path to a (24, 24) tensor).
Initialization: the E2 final generator of the same seed (hrc_sd.load_from_hrc; only the gate network is new).
Schedule: --steps 3,000; AdamW; trunk LR 0.3 x E2's peak (1.2e-4), linear warm-up 200 steps then cosine to 0; the gate
network has its own group (LR 3e-3, no weight decay), so gate logits can move from b0 = 3 within the run; batch 32
(E2's rows) + 4 leave-few-out rows; recipe v2 shares, no relaxed warm-up (tau None: E is already trained).
Data: simcoupled.Source(1000 * seed + 500), the same stream for every arm of a seed (and not E2's stream).
Resumable (ckpt.pt: model, optimizer, scheduler, scaler, step, RNG state); gen_step<N>.pt kept every --ckpt_every.
Validation every --val_every steps on dev2 0..val_n-1: hrc_lik video terms (dense path, unchanged) + hrc_sd.sd_plan_stats.
usage: venv python rncm/hrc/hrc_sd_train.py --arm SDl_s40 --mode learned --seed 40 --init runs/hrc/gen_HRCe2_s40/gen.pt"""
import argparse, contextlib, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
H.set_threads()
import torch  # noqa: E402
C = H.C
import simcoupled as S  # noqa: E402
import hrc_loss as HL, hrc_lik as HK, hrc_sd as SD  # noqa: E402
import hrc_train as HT  # noqa: E402  (rng capture / restore, isolated)

MARK = os.path.join(H.RUNS, "SD_S1_APPROVED")
LR_PEAK, LR_SCALE, LR_GATE, WARM = 4e-4, 0.3, 3e-3, 200


def val(model, mode, vctx, vcodes):
    model.eval()
    ids = torch.arange(len(vctx), device=vctx.device)
    parts = [HK.lik_stats(model, vctx[i:i + 64], vcodes[i:i + 64], ids[i:i + 64], HT.SEED_VAL, n_masks=2) for i in range(0, len(vctx), 64)]
    res = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    s = HK.summarize(res)
    out = {f"video_{k}": round(float(s[k]), 4) for k in ("rec_full", "rec_z1", "rec_z2", "rec_none", "gain", "bound") if k in s}
    ps = [SD.sd_plan_stats(model, vctx[i:i + 64], vcodes[i:i + 64], mode) for i in range(0, len(vctx), 64)]
    out.update({f"plan_{k}": round(float(np.mean([p[k] for p in ps])), 4) for k in ps[0]})
    model.train()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--mode", required=True, choices=SD.MODES)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--init", default="", help="HRCGen state dict (E2 final); empty = random init (CPU tests only)")
    ap.add_argument("--graph", default="", help="fixed mode: path to a (24, 24) binary tensor")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lam", type=float, default=SD.LAM)
    ap.add_argument("--n_L", type=int, default=SD.N_L)
    ap.add_argument("--ckpt_every", type=int, default=500)
    ap.add_argument("--val_every", type=int, default=500)
    ap.add_argument("--val_n", type=int, default=256)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--est_h", type=float, default=SD.S1_EST_H["train_pair"], help="GPU: union-hour estimate of this job")
    ap.add_argument("--stop_after", type=int, default=0, help="test hook: save ckpt.pt and exit 3 after this step")
    a = ap.parse_args(argv)
    cuda = a.device == "cuda"
    dev = torch.device(a.device)
    out = a.out or os.path.join(H.RUNS, f"gen_{a.arm}")
    os.makedirs(out, exist_ok=True)
    job = None
    if cuda:
        H.require_gpu_approval(f"SD training {a.arm}")
        if not os.path.exists(MARK):
            raise SystemExit(f"refused: {MARK} missing (S1 is not approved; implementation and CPU tests only)")
        ok, msg = SD.s1_budget_check(C.ledger.total(), a.est_h)
        if not ok:
            raise SystemExit(f"refused: SD training {a.arm}: {msg} (PROTOCOL_HRC.md §14.6)")
        job = C.ledger.Job(f"HRC SD train {a.arm}", mem_gib=C.MEM_TRAIN)
    if not a.init and cuda:
        raise SystemExit("refused: GPU fine-tuning needs --init (the E2 final checkpoint)")
    torch.manual_seed(a.seed)
    model = SD.SDGen()
    if a.init:
        SD.load_from_hrc(model, torch.load(a.init, map_location="cpu"))
    if a.mode == "fixed":
        G = torch.load(a.graph, map_location="cpu") if a.graph else None
        assert G is not None and G.shape == (SD.S, SD.S), "fixed mode needs --graph"
        model.fixed_graph.copy_(G.float())
    model = model.to(dev).train()
    gate_p = list(model.gate.parameters())
    gid = {id(p) for p in gate_p}
    opt = torch.optim.AdamW([dict(params=[p for p in model.parameters() if id(p) not in gid], lr=LR_PEAK * LR_SCALE, weight_decay=0.01),
                             dict(params=gate_p, lr=LR_GATE, weight_decay=0.0)], betas=(0.9, 0.95))
    total = a.steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / WARM) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler(enabled=cuda)
    shares = HL.RECIPES["v2"]["shares"]
    cfg = dict(vars(a), out=out, label="EXPLORATORY SD-HRC S1 fine-tune (PROPOSAL_HRC_SELECTIVE.md §7)", shares=dict(shares),
               lr_trunk=LR_PEAK * LR_SCALE, lr_gate=LR_GATE, warm=WARM, data_stream=1000 * a.seed + 500, b0=SD.B0,
               hard_concrete=dict(beta=SD.BETA, gamma=SD.GAMMA, zeta=SD.ZETA), w_L=SD.W_L)
    step, sec0, c = 0, 0.0, None
    ck = os.path.join(out, "ckpt.pt")
    src = S.Source(1000 * a.seed + 500)
    rng0 = HT.rng_capture(src, cuda)                                        # fresh run: the state after model init
    with HT.isolated(cuda):                                                 # tokenizer + validation set: no RNG effect
        tok = C.load_tok("A_ovr", dev=a.device)
        ev = C.dev2()
        vcodes, vctx = C.encode(tok, ev.frames[:a.val_n], bs=128, dev=a.device)
    if os.path.exists(ck):
        c = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); scaler.load_state_dict(c["scaler"])
        step, sec0 = c["step"], c["sec"]
        print("resumed at", step, flush=True)
    json.dump(cfg, open(os.path.join(out, f"config{'_resume_step%05d' % step if c else ''}.json"), "w"), indent=1)
    HT.rng_restore(c["rng"] if c is not None else rng0, src, cuda)          # last action before the loop
    log = open(os.path.join(out, "log.jsonl"), "a")
    t0 = time.time() - sec0
    ac = (lambda: torch.autocast("cuda", dtype=torch.float16)) if cuda else contextlib.nullcontext

    def save_ckpt():
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                        step=step, sec=time.time() - t0, rng=HT.rng_capture(src, cuda)), ck + ".tmp")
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
        codes, ctx = C.encode(tok, src.single(a.batch), bs=a.batch, dev=a.device)
        with ac():
            loss, st = SD.sd_step_loss(model, ctx, codes, mode=a.mode, lam=a.lam, n_L=a.n_L, shares=shares, tau=None)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        if step % 100 == 0 or step == 1:
            log.write(json.dumps(dict(step=step, loss=round(loss.item(), 5), gnorm=round(float(gn), 4), lr=sched.get_last_lr()[0],
                                      sec=round(time.time() - t0, 1), **st)) + "\n"); log.flush()
        if job is not None:
            job.tick()
        if a.stop_after and step == a.stop_after:
            save_ckpt(); log.close(); print("stopped after", step, flush=True)
            finish(3)
        if step % a.ckpt_every == 0 and step < total:
            save_ckpt()
            torch.save(model.state_dict(), os.path.join(out, f"gen_step{step:05d}.pt"))
        if step % a.val_every == 0 or step == total:
            with HT.isolated(cuda):
                e = dict(step=step, **val(model, a.mode, vctx, vcodes))
            log.write(json.dumps(dict(eval=e)) + "\n"); log.flush()
            print(json.dumps(dict(eval=e)), flush=True)
    torch.save(model.state_dict(), os.path.join(out, "gen.pt"))
    if os.path.exists(ck):
        os.replace(ck, os.path.join(out, "ckpt_last_resumable.pt"))
    finish()


if __name__ == "__main__":
    main()
