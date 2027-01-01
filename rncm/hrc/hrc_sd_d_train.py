"""Approach D fine-tuning (APPROACH_D_PREREGISTRATION.md §2-§3, §7). Approved by the user on 2027-01-01 (option A, up to
1.90 union GPU-hours; 2.20 after run 1, PREREGISTRATION §0). GPU use REFUSES unless the Phase B marker and
runs/hrc/SD_D_APPROVED exist and ledger + --est_h <= hrc_sd_d.D_LIMIT_H. During the run, every 25 steps after the ledger
tick: ledger > D_LIMIT_H -> ckpt.pt, exit 6 (resumable). The ledger itself raises above the 16 h cap.
CPU runs (tests) need no marker and never initialize CUDA; --test_ledger_h feeds the mid-job check a fake ledger total.

Every arm of a seed: init = SDd_s<seed> (runs/hrc/gen_SDd_s<seed>/gen.pt, strict load), frozen encoder (post.*),
the same data stream simcoupled.Source(1000 * seed + 700), torch.manual_seed(seed), AdamW (trunk LR 1.2e-4, gate group
3e-3, betas 0.9 / 0.95, weight decay 0.01 / 0), warm-up 100 steps then cosine to 0, clip 1.0, batch 32 (recipe v2
roles), 1,000 steps, final step evaluated (no checkpoint selection). Only the graph differs (fixed_graph buffer); ADAPT
uses learned gates initialized at MEAS with the Lagrangian density constraint.
Validation (safety stops only) on dev2 0..255 at steps 0, 250, 500, 750, 1000: dense-path video terms (hrc_lik), RM-CE
of z* under the arm's graph (S1 masks), sample-vs-argmax agreement, ADAPT densities, encoder hash.
Stops: non-finite loss / encoder hash change / graph hash mismatch / tokenizer change -> exception at once (exit 1,
integrity abort); decoder damage, AMENDMENT 1 (user-approved 2027-01-01 after run 1 stopped every arm on the early
transient): decided ONCE at the final step for every arm - video rec_full worse than step 0 by > 10 nats -> gen.pt kept,
FAILED.json, exit 4 (not evaluated); otherwise the arm proceeds to evaluation. ADAPT expected density outside
[0.10, 0.30] at step 250 or 500 -> FAILED.json, exit 5 (unchanged; D3 not approved). ckpt.pt is written before each
validation, so a stop at a validation step is resumable.
usage: venv python rncm/hrc/hrc_sd_d_train.py --arm MEAS --seed 40"""
import argparse, contextlib, json, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
H.set_threads()
import torch  # noqa: E402
C = H.C
import simcoupled as SIM  # noqa: E402
import hrc_loss as HL, hrc_lik as HK, hrc_sd as SD, hrc_sd_d as DD  # noqa: E402
import hrc_train as HT  # noqa: E402
import hrc_sd_precheck as D0  # noqa: E402

LABEL = "EXPLORATORY-CONFIRMATORY Approach D fine-tune (APPROACH_D_PREREGISTRATION.md; approved 2027-01-01)"


def val(model, mode, vctx, vcodes, vids, masks, adapt=None):
    model.eval()
    parts = [HK.lik_stats(model, vctx[i:i + 64], vcodes[i:i + 64], vids[i:i + 64], HT.SEED_VAL, n_masks=2) for i in range(0, len(vctx), 64)]
    res = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    s = HK.summarize(res)
    out = {f"video_{k}": round(float(s[k]), 4) for k in ("rec_full", "rec_z1", "rec_z2", "rec_none", "gain", "bound") if k in s}
    rm, agree, pexp, dbin = [], [], [], []
    import hrc_sample as HS
    for i in range(0, len(vctx), 64):
        c, v, ids = vctx[i:i + 64], vcodes[i:i + 64], vids[i:i + 64]
        zs = DD.zstar(model, c, v)
        with torch.no_grad():
            g, pen = model.gates(c, mode, train=False)
            rm.append(DD.rmce_gates(model, c, zs, masks[i:i + 64], g).mean(1).cpu())
            z1, z2, _, _ = HS.posterior_plan(model, c, v, ids, HT.SEED_VAL)
            agree.append((torch.cat([z1, z2], 1) == zs).float().mean(1).cpu())
            dbin.append(g[:, DD.OFF.to(g.device)].float().mean(1).cpu())
            if mode == "learned":
                pexp.append((pen / float(DD.OFF.sum())).cpu())
    out.update(plan_rmce=round(float(torch.cat(rm).mean()), 4), sample_argmax_agree=round(float(torch.cat(agree).mean()), 5),
               density_binary=round(float(torch.cat(dbin).mean()), 5))
    if mode == "learned":
        out["density_expected"] = round(float(torch.cat(pexp).mean()), 5)
        out["mu"] = adapt.mu if adapt is not None else None
    model.train()
    return out


def build_opt(model):
    """AdamW over parameters with requires_grad only (the frozen encoder is never in the optimizer): trunk group and gate
    group (the gate group is unused, grad None, in fixed mode). -> opt, trunk params, gate params"""
    gate_p = [p for p in model.gate.parameters() if p.requires_grad]
    gid = {id(p) for p in gate_p}
    trunk_p = [p for p in model.parameters() if p.requires_grad and id(p) not in gid]
    opt = torch.optim.AdamW([dict(params=trunk_p, lr=DD.LR_TRUNK, weight_decay=0.01),
                             dict(params=gate_p, lr=DD.LR_GATE, weight_decay=0.0)], betas=(0.9, 0.95))
    return opt, trunk_p, gate_p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=DD.ARMS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--init", default=None, help="default: runs/hrc/gen_SDd_s<seed>/gen.pt; 'random' = CPU tests only")
    ap.add_argument("--graph_root", default=DD.SD1_ROOT, help="D0 / struct outputs (graph_for)")
    ap.add_argument("--graph", default="", help="tests only: path to a (24, 24) graph instead of graph_for")
    ap.add_argument("--steps", type=int, default=DD.D_STEPS)
    ap.add_argument("--batch", type=int, default=DD.BATCH)
    ap.add_argument("--warm", type=int, default=DD.WARM)
    ap.add_argument("--val_steps", default=",".join(map(str, DD.VAL_STEPS)))
    ap.add_argument("--val_n", type=int, default=len(DD.DISC))
    ap.add_argument("--ckpt_every", type=int, default=250)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--est_h", type=float, default=DD.EST_H["train_window"])
    ap.add_argument("--stop_after", type=int, default=0, help="test hook: save ckpt.pt and exit 3 after this step")
    ap.add_argument("--no_freeze", action="store_true", help="tests only (positive control): do not freeze the encoder")
    ap.add_argument("--damage_nats", type=float, default=DD.DAMAGE_NATS)
    ap.add_argument("--test_ledger_h", type=float, default=None, help="CPU tests only: fake ledger total for the mid-job cap check")
    a = ap.parse_args(argv)
    cuda = a.device == "cuda"
    dev = torch.device(a.device)
    if cuda and (a.steps != DD.D_STEPS or a.batch != DD.BATCH or a.warm != DD.WARM or a.graph or a.no_freeze
                 or a.test_ledger_h is not None
                 or a.val_steps != ",".join(map(str, DD.VAL_STEPS)) or a.val_n != len(DD.DISC) or a.damage_nats != DD.DAMAGE_NATS
                 or (a.init not in (None, DD.SDD_GEN(a.seed)))):
        raise SystemExit("refused: GPU runs use the preregistered settings only")
    name = DD.arm_name(a.arm, a.seed)
    out = a.out or os.path.join(DD.ROOT, f"gen_{name}")
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "DONE.json")) or os.path.exists(os.path.join(out, "FAILED.json")):
        print("already finished:", out, flush=True)
        return
    job = None
    if cuda:
        DD.require_d_approval(f"Approach D training {name}", a.est_h)
        job = C.ledger.Job(f"HRC SD-D train {name}", mem_gib=C.MEM_TRAIN)
    mode = DD.mode_of(a.arm)
    torch.manual_seed(a.seed)
    model = SD.SDGen()
    init = a.init or DD.SDD_GEN(a.seed)
    if init != "random":
        model.load_state_dict(torch.load(init, map_location="cpu"))          # strict: SDd is an SDGen
    G = torch.load(a.graph, map_location="cpu").float() if a.graph else DD.graph_for(a.arm, a.seed, a.graph_root)
    ghash = DD.graph_hash(G)
    model.fixed_graph.copy_(G.float() if mode == "fixed" else torch.zeros(SD.S, SD.S))
    adapt = None
    if mode == "learned":
        DD.init_adapt_gates(model, G)
        adapt = DD.AdaptState()
    frozen = [] if a.no_freeze else DD.freeze_encoder(model)
    enc0 = DD.encoder_hash(model)
    model = model.to(dev).train()
    opt, trunk_p, gate_p = build_opt(model)
    assert not any(id(p) in {id(q) for q in model.post.parameters()} for p in trunk_p + gate_p) or a.no_freeze
    total, warm = a.steps, a.warm
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler(enabled=cuda)
    shares = HL.RECIPES["v2"]["shares"]
    val_steps = sorted({int(x) for x in a.val_steps.split(",") if x} | {total})
    cfg = dict(vars(a), out=out, label=LABEL, arm_name=name, mode=mode, init=init, graph_hash=ghash,
               graph_edges=int((G > 0).sum()), graph_blocks=DD.block_counts(G), shares=dict(shares), lr_trunk=DD.LR_TRUNK,
               lr_gate=DD.LR_GATE, data_stream=DD.STREAM(a.seed), w_plan=DD.W_PLAN, plan_roles=list(DD.PLAN_ROLES),
               plan_rows_per_batch=sum(HL.role_counts(a.batch, shares)[r] for r in DD.PLAN_ROLES), frozen_params=len(frozen),
               encoder_hash=enc0, d_limit_h=DD.D_LIMIT_H, adapt=adapt.state_dict() if adapt else None,
               b_in=DD.B_IN, b_out=DD.B_OUT)
    step, sec0, c = 0, 0.0, None
    ck = os.path.join(out, "ckpt.pt")
    src = SIM.Source(DD.STREAM(a.seed))
    rng0 = HT.rng_capture(src, cuda)
    with HT.isolated(cuda):
        tok = C.load_tok("A_ovr", dev=a.device)
        tok_h0 = DD.module_hash(tok)
        ev = C.dev2()
        vcodes, vctx = C.encode(tok, ev.frames[:a.val_n], bs=128, dev=a.device)
        vids = torch.arange(a.val_n, device=dev)
        vmasks = D0.pm_masks_for(range(a.val_n))
    if os.path.exists(ck):
        c = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); scaler.load_state_dict(c["scaler"])
        step, sec0 = c["step"], c["sec"]
        if adapt is not None:
            adapt.load_state_dict(c["adapt"])
        assert DD.encoder_hash(model) == enc0, "integrity: encoder hash changed (resume)"
        print("resumed at", step, flush=True)
    json.dump(cfg, open(os.path.join(out, f"config{'_resume_step%05d' % step if c else ''}.json"), "w", newline="\n"), indent=1)
    log = open(os.path.join(out, "log.jsonl"), "a")
    t0 = time.time() - sec0
    ac = (lambda: torch.autocast("cuda", dtype=torch.float16)) if cuda else contextlib.nullcontext

    def check_graph():
        if mode == "fixed":
            if DD.graph_hash(model.fixed_graph.cpu()) != ghash:
                raise RuntimeError("integrity: graph hash mismatch")

    def do_val(s):
        with HT.isolated(cuda):
            e = dict(step=s, **val(model, mode, vctx, vcodes, vids, vmasks, adapt))
        e["encoder_hash_ok"] = DD.encoder_hash(model) == enc0
        log.write(json.dumps(dict(eval=e)) + "\n"); log.flush()
        print(json.dumps(dict(eval=e)), flush=True)
        if not e["encoder_hash_ok"] and not a.no_freeze:
            raise RuntimeError("integrity: encoder hash changed")
        return e

    def evals():
        p = os.path.join(out, "log.jsonl")
        return [json.loads(l)["eval"] for l in open(p) if '"eval"' in l] if os.path.exists(p) else []

    def save_ckpt():
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict(),
                        step=step, sec=time.time() - t0, rng=HT.rng_capture(src, cuda),
                        adapt=adapt.state_dict() if adapt else None), ck + ".tmp")
        os.replace(ck + ".tmp", ck)

    def finish(code=None):
        if job is not None:
            job.close()
        if not cuda:
            assert not torch.cuda.is_initialized(), "CPU run initialized CUDA"
        if code is not None:
            sys.exit(code)

    def fail(kind, code, **kw):
        rec = dict(arm=name, kind=kind, step=step, at=time.strftime("%Y-%m-%d %H:%M:%S"), **kw)
        json.dump(rec, open(os.path.join(out, "FAILED.json"), "w", newline="\n"), indent=1)
        print("FAILED", json.dumps(rec), flush=True)
        log.close()
        finish(code)

    def validate_at(s):
        check_graph()
        e = do_val(s)
        if mode == "learned" and (s in (250, 500) or (total < 250 and s == val_steps[0])) and \
                not (DD.DENS_VALID[0] <= e["density_expected"] <= DD.DENS_VALID[1]):
            fail("adapt_constraint", 5, density_expected=e["density_expected"], rule="outside [0.10, 0.30] (§7.5)")

    ledger_fn = (lambda: a.test_ledger_h) if a.test_ledger_h is not None else None       # None: the real ledger
    check_graph()
    if step == 0 and not any(e["step"] == 0 for e in evals()):
        do_val(0)
    if c is not None and step in val_steps and not any(e["step"] == step for e in evals()):
        validate_at(step)                        # resumed from the checkpoint written before this step's validation
    HT.rng_restore(c["rng"] if c is not None else rng0, src, cuda)          # last action before the loop
    while step < total:
        step += 1
        codes, ctx = C.encode(tok, src.single(a.batch), bs=a.batch, dev=a.device)
        with ac():
            loss, st = DD.rmce_step_loss(model, ctx, codes, mode, shares=shares, adapt=adapt)
        if not torch.isfinite(loss):
            raise RuntimeError(f"integrity: non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], DD.CLIP)
        scaler.step(opt); scaler.update(); sched.step()
        if adapt is not None:
            adapt.update(st["density_sampled"])
        if step == 1 and not a.no_freeze and DD.encoder_hash(model) != enc0:
            raise RuntimeError("integrity: encoder hash changed at step 1")
        if step % 50 == 0 or step == 1:
            log.write(json.dumps(dict(step=step, loss=round(loss.item(), 5), gnorm=round(float(gn), 4), lr=sched.get_last_lr()[0],
                                      sec=round(time.time() - t0, 1), **st)) + "\n"); log.flush()
        if job is not None:
            job.tick()                           # the ledger raises BudgetExceeded above its 16 h cap
        if (job is not None or a.test_ledger_h is not None) and step % 25 == 0 and DD.over_limit(ledger_fn):
            save_ckpt(); log.close()
            print(f"D limit {DD.D_LIMIT_H} h exceeded at step {step}: checkpoint saved, stopping", flush=True)
            finish(DD.LIMIT_EXIT)
        if a.stop_after and step == a.stop_after:
            save_ckpt(); log.close(); print("stopped after", step, flush=True)
            finish(3)
        if step % a.ckpt_every == 0 and step < total:
            save_ckpt()                          # before validation: any stop at a validation step is resumable
        if step in val_steps:
            validate_at(step)
    assert DD.module_hash(tok) == tok_h0, "integrity: tokenizer changed"
    if not a.no_freeze and DD.encoder_hash(model) != enc0:
        raise RuntimeError("integrity: encoder hash changed at the end")
    torch.save(model.state_dict(), os.path.join(out, "gen.pt"))
    # decoder-damage rule, AMENDMENT 1 (user-approved 2027-01-01 after run 1): decided once, at the final step, for every
    # arm: video rec_full (discovery contexts) worse than step 0 by > 10 nats -> FAILED (the model is kept, not evaluated)
    e0 = [x for x in evals() if x["step"] == 0][0]
    eT = [x for x in evals() if x["step"] == total][-1]
    dmg = eT["video_rec_full"] - e0["video_rec_full"]
    if dmg > a.damage_nats:
        fail("decoder_damage", 4, damage_nats=dmg, rec_full_step0=e0["video_rec_full"], rec_full_final=eT["video_rec_full"],
             rule="final-step video rec_full worse than step 0 by > 10 nats (PREREGISTRATION §0, amendment 1)")
    json.dump(dict(arm=name, steps=total, encoder_hash=DD.encoder_hash(model), graph_hash=ghash, tokenizer_hash=tok_h0,
                   adapt=adapt.state_dict() if adapt else None, at=time.strftime("%Y-%m-%d %H:%M:%S")),
              open(os.path.join(out, "DONE.json"), "w", newline="\n"), indent=1)
    if os.path.exists(ck):
        os.replace(ck, os.path.join(out, "ckpt_last_resumable.pt"))
    log.close()
    finish()


if __name__ == "__main__":
    main()
