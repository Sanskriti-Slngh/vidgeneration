"""Evaluation-only: the frozen baselines (G-FLAT, G-HIER) at their EXISTING step-3,750 checkpoints (gen_120k.pt), under
the Study 3 fwd2 protocol their final numbers use (study3/eval3.py std_stage: 2,048 dev2 contexts x 1 with keys 41_001 /
41_501, COV 256 x 16 with 41_002 / 41_502, 8-pass arm sampler s3sampler), so they compare with HRC at step 3,750 on the
same contexts, keys and sample counts (PROTOCOL_HRC.md §11, item 5). No training; checkpoints read-only; HRC's ledger.

Reproduction check first (--repro): the same code on the FINAL checkpoint must reproduce the existing fwd2 detections of
that baseline (first 256 contexts), so the step-3,750 numbers come from the identical protocol.
Outputs: runs/hrc/eval/<B>_s<seed>_at3750/fwd2.pt (scored by hrc_eval.py score --arm <B>_s<seed>_at3750).
usage: venv python rncm/hrc/hrc_baseline_mid.py [--repro] [--only GFLAT_s40,...]"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
H.set_threads()
import torch  # noqa: E402
C = H.C

MID = {("GFLAT", 40): os.path.join(C.RUNS3, "gen_GFLAT_s40", "gen_120k.pt"),
       ("GFLAT", 41): os.path.join(C.RUNS3, "gen_GFLAT_s41", "gen_120k.pt"),
       ("GHIER", 40): os.path.join(os.path.dirname(H.GHIER_GEN[40]), "gen_120k.pt"),
       ("GHIER", 41): os.path.join(os.path.dirname(H.GHIER_GEN[41]), "gen_120k.pt")}
FINAL = {("GFLAT", s): H.GFLAT_GEN(s) for s in H.SEEDS}
FINAL.update({("GHIER", s): H.GHIER_GEN[s] for s in H.SEEDS})
ARM = dict(GFLAT="flat", GHIER="hier")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repro", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    H.require_gpu_approval("baseline step-3,750 evaluation")
    sys.argv = [sys.argv[0], "gen"]                      # eval3 reads its stage from argv at import (GPU stage)
    import eval3 as E3
    import evalmetrics as EM
    assert C.ledger.PATH == H.LEDGER
    job = C.ledger.Job("HRC baseline step-3750 eval" + (" repro" if a.repro else ""), mem_gib=C.MEM_EVAL)
    E3.JOB = job
    dev = E3.dev
    tok = C.load_tok("A_ovr")
    ev = C.dev2()
    true, ctx = C.encode(tok, ev.frames[:E3.N_VAL])
    keys = [k for k in MID if not a.only or f"{k[0]}_s{k[1]}" in a.only.split(",")]
    if a.repro:
        out = {}
        for b, s in keys:
            g = E3.load_gen(ARM[b], FINAL[(b, s)])
            n = 256
            codes = E3.batched_sample(g, ARM[b], ctx[:n], torch.arange(n, device=dev), E3.SEED_VAL, E3.SEED_VAL + 500)
            ref = torch.load(os.path.join(H.BASE_FWD2[(b, s)], "fwd2.pt"), weights_only=False)["codes"][:n].long()
            out[f"{b}_s{s}"] = dict(code_agreement=float((codes.cpu() == ref).float().mean()),
                                    videos_identical=float((codes.cpu() == ref).all(1).float().mean()))
            print(b, s, out[f"{b}_s{s}"], flush=True); job.tick(force=True)
            del g
        json.dump(dict(at=time.strftime("%Y-%m-%d %H:%M:%S"), n=256, result=out), open(os.path.join(H.RES, "baseline_at3750_repro.json"), "w"), indent=1)
        job.close(); return
    for b, s in keys:
        d = H.edir(f"{b}_s{s}_at3750")
        if os.path.exists(os.path.join(d, "fwd2.pt")):
            continue
        assert os.path.exists(MID[(b, s)]), MID[(b, s)]
        g = E3.load_gen(ARM[b], MID[(b, s)])
        t = time.time()
        ids = torch.arange(E3.N_VAL, device=dev)
        codes = E3.batched_sample(g, ARM[b], ctx, ids, E3.SEED_VAL, E3.SEED_VAL + 500)
        fr = C.decode(tok, codes)
        cids = torch.arange(E3.N_COV * E3.K_COV, device=dev)
        cc = E3.batched_sample(g, ARM[b], ctx[:E3.N_COV].repeat_interleave(E3.K_COV, 0), cids, E3.SEED_COV, E3.SEED_COV + 500)
        cfr = C.decode(tok, cc)
        torch.save(dict(item="fwd2", det=EM.detect(fr[:, None])[:, 0], frames_u8=C.u8(fr), codes=codes.short().cpu(),
                        cov_det=EM.detect(cfr[:, None])[:, 0].view(E3.N_COV, E3.K_COV, 10, 2, 2),
                        sharp=E3.lap(fr) / E3.lap(ev.frames[:E3.N_VAL, 5:].float()), sec=time.time() - t,
                        ckpt=MID[(b, s)], protocol="study3/eval3.py std fwd2 (keys 41_001/41_501, COV 41_002/41_502)"),
                   os.path.join(d, "fwd2.pt"))
        json.dump(dict(baseline=b, seed=s, ckpt=MID[(b, s)], step=3750, at=time.strftime("%Y-%m-%d %H:%M:%S")),
                  open(os.path.join(d, "config_gen.json"), "w"), indent=1)
        job.tick(force=True); print("saved", b, s, round(time.time() - t, 1), "s", flush=True)
        del g
    job.close()


if __name__ == "__main__":
    main()
