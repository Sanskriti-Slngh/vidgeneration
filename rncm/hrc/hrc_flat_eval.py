"""E1 evaluation (PROTOCOL_HRC.md §12.5; EXPLORATORY): the G-FLAT-network arm GFLATardm_s<seed> under the Study 3 fwd2
protocol of the frozen baselines (study3/eval3.py std: 2,048 dev2 contexts x 1, keys 41_001 / 41_501; COV 256 x 16, keys
41_002 / 41_502; the 8-pass sampler of arm 'flat'), via the code path of hrc_baseline_mid.py (reproduction-checked:
256 / 256 videos identical on the frozen finals). Keys are per context, so the curve subsets below are the first
contexts / COV draws of the full protocol.
  --what final    gen.pt         -> runs/hrc/eval/<arm>/fwd2.pt
  --what at3750   gen_120k.pt    -> runs/hrc/eval/<arm>_at3750/fwd2.pt
  --what curve    every gen_step<N>.pt (+ gen_120k.pt as 3,750) -> runs/hrc/eval/<arm>/curve2_<N>.pt: contexts 0..255
                  (prior_det, prior_frames_u8) and COV 64 x 16 (cov_det); scored by hrc_eval.py score like HRC's curve2.
Scoring: hrc_eval.py score --arm <arm> (and <arm>_at3750). HRC ledger; refuses without PHASE_B_APPROVED / EXP12_APPROVED.
usage: venv python rncm/hrc/hrc_flat_eval.py --arm GFLATardm_s40 --what final,at3750,curve"""
import argparse, glob, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
H.set_threads()
import torch  # noqa: E402
C = H.C
N_CURVE, N_CURVE_COV = 256, 64


def ckpts(arm):
    gd = H.run_dir(arm)
    out = {int(os.path.basename(p)[8:13]): p for p in glob.glob(os.path.join(gd, "gen_step*.pt"))}
    if os.path.exists(os.path.join(gd, "gen_120k.pt")) and 3750 not in out:
        out[3750] = os.path.join(gd, "gen_120k.pt")
    return dict(sorted(out.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--what", default="final,at3750,curve")
    a = ap.parse_args()
    if not a.arm.startswith("GFLATardm_s"):
        raise SystemExit("refused: hrc_flat_eval evaluates the E1 arms GFLATardm_s<seed>")
    H.require_gpu_approval(f"E1 evaluation {a.arm}")
    e = H.require_experiment_approval(a.arm)
    sys.argv = [sys.argv[0], "gen"]                      # eval3 reads its stage from argv at import (GPU stage)
    import eval3 as E3
    import evalmetrics as EM
    assert C.ledger.PATH == H.LEDGER
    job = C.ledger.Job(f"HRC E1 eval {a.arm} {a.what}", mem_gib=C.MEM_EVAL)
    E3.JOB = job
    dev = E3.dev
    tok = C.load_tok("A_ovr")
    ev = C.dev2()
    true, ctx = C.encode(tok, ev.frames[:E3.N_VAL])
    gd = H.run_dir(a.arm)
    whats = a.what.split(",")

    def full(d, ckpt, step):
        if os.path.exists(os.path.join(d, "fwd2.pt")):
            return
        g = E3.load_gen("flat", ckpt)
        t = time.time()
        ids = torch.arange(E3.N_VAL, device=dev)
        codes = E3.batched_sample(g, "flat", ctx, ids, E3.SEED_VAL, E3.SEED_VAL + 500)
        fr = C.decode(tok, codes)
        cids = torch.arange(E3.N_COV * E3.K_COV, device=dev)
        cc = E3.batched_sample(g, "flat", ctx[:E3.N_COV].repeat_interleave(E3.K_COV, 0), cids, E3.SEED_COV, E3.SEED_COV + 500)
        cfr = C.decode(tok, cc)
        torch.save(dict(item="fwd2", det=EM.detect(fr[:, None])[:, 0], frames_u8=C.u8(fr), codes=codes.short().cpu(),
                        cov_det=EM.detect(cfr[:, None])[:, 0].view(E3.N_COV, E3.K_COV, 10, 2, 2),
                        sharp=E3.lap(fr) / E3.lap(ev.frames[:E3.N_VAL, 5:].float()), sec=time.time() - t, ckpt=ckpt, step=step,
                        protocol="study3/eval3.py std fwd2 (keys 41_001/41_501, COV 41_002/41_502)", label=e["label"]),
                   os.path.join(d, "fwd2.pt"))
        json.dump(dict(arm=a.arm, ckpt=ckpt, step=step, at=time.strftime("%Y-%m-%d %H:%M:%S"), label=e["label"]),
                  open(os.path.join(d, "config_gen.json"), "w"), indent=1)
        job.tick(force=True); print("saved fwd2", d, round(time.time() - t, 1), "s", flush=True)

    if "final" in whats:
        full(H.edir(a.arm), os.path.join(gd, "gen.pt"), 7500)
    if "at3750" in whats:
        full(H.edir(f"{a.arm}_at3750"), os.path.join(gd, "gen_120k.pt"), 3750)
    if "curve" in whats:
        d = H.edir(a.arm)
        ids = torch.arange(N_CURVE, device=dev)
        cids = torch.arange(N_CURVE_COV * E3.K_COV, device=dev)
        cctx = ctx[:N_CURVE_COV].repeat_interleave(E3.K_COV, 0)
        for step, p in ckpts(a.arm).items():
            q = os.path.join(d, f"curve2_{step:05d}.pt")
            if os.path.exists(q):
                continue
            g = E3.load_gen("flat", p)
            t = time.time()
            codes = E3.batched_sample(g, "flat", ctx[:N_CURVE], ids, E3.SEED_VAL, E3.SEED_VAL + 500)
            fr = C.decode(tok, codes)
            cc = E3.batched_sample(g, "flat", cctx, cids, E3.SEED_COV, E3.SEED_COV + 500)
            cfr = C.decode(tok, cc)
            torch.save(dict(item="curve2", step=step, ckpt=p, n=N_CURVE, prior_det=EM.detect(fr[:, None])[:, 0],
                            prior_frames_u8=C.u8(fr), cov_det=EM.detect(cfr[:, None])[:, 0].view(N_CURVE_COV, E3.K_COV, 10, 2, 2),
                            label=e["label"], note="E1 has no concepts: 'prior' = the model's ordinary fwd2 sampling"), q)
            job.tick(force=True); print("curve", step, round(time.time() - t, 1), "s", flush=True)
            del g
    job.close()


if __name__ == "__main__":
    main()
