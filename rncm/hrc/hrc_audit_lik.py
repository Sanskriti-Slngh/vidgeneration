"""CPU-only likelihood audit of an HRC checkpoint (post-hoc follow-up to PROTOCOL_HRC.md §12; EXPLORATORY; user request
2026-12-31: audit Part 1.2 / 1.4, Part 2 mechanism, Part 3, Direction B1). No training, no GPU (asserted), no new data:
dev2 contexts and the F2 valid futures already used by hrc_eval. Every plan is a SAVED code array of the evaluation
(cond.pt: posterior z1*/z2*, REGEN z2; fwd2.pt: the ordinary PRIOR plan), and every likelihood uses the SAME keyed ARDM
masks as hrc_eval's lik item (hrc_lik.ardm_masks_keyed(ids, SEED_POST, 4)), so conditions differ only in the plan.

L(cond) = hrc_lik.rec_ardm(v_true | c, plan, visibility) in nats per video (ARDM estimate, lower = better).

  (a) verification, contexts 0..127: FULL (z1*, z2*), Z1 (z1*, -), NONE (-, -) -> compared with lik.pt (GPU fp16)
  (b) contexts 0..511, 4 masks (Part 1.2 and the Part 2 mechanism factorial):
      Z1_Z2DONOR    z1*, z2* of context i-1 (shuffle z2 holding z1 fixed; donor z2 incoherent with z1*)
      Z1_Z2STRAT    z1*, z2* of the nearest other context with the IDENTICAL z1* tuple (conditional shuffle; NaN if none)
      Z1_Z2RAND     z1*, uniform random z2 (hrc_sample.random_codes, keyed: cond's RANDZ2 codes)
      Z1_Z2REGEN    z1*, z2 ~ p(z2 | c, z1*) (cond's REGEN z2)
      Z1_Z2PRIOR    z1*, the PRIOR's own z2 ~ p(z2 | c, z1hat): plausible for c, not informed by z1*
      H_Z2REGEN     z1 hidden, REGEN z2 (z1* acts only through the generated z2)
      H_Z2PRIOR     z1 hidden, PRIOR z2
      PRIOR         z1hat, z2hat (the ordinary prior plan)
      PRIOR_H2      z1hat, z2 hidden
  (c) contexts 0..255, masks 0..1 (B1 oracle edits and Part 1.4 slot ablation):
      EDIT_s        PRIOR_H2 with z1 slot s replaced by z1*_s (s = 0..7): single-slot coarse revision, privileged
      ABL_s         Z1 (z1*, z2 hidden) with z1 slot s hidden: unique contribution of each coarse slot
  (d) contexts 0..511: p(z1 | c, z2 visible) from M (an UNTRAINED conditional: role V had share 0), with z2* and with the
      REGEN z2, against p_fac(z1 | c): does fine information move M's coarse distribution toward z1*?
  (e) Part 3: p_fac(z1 | c) for contexts 0..255 and p_fac(z2 | c, z1 = f_z1) for the 4,096 F2 futures (post.pt's
      sampled posterior z1 of each future), saved for the information / prior-mismatch decomposition.
  (f) deterministic posterior codes for dev2 0..2047 (z1 = argmax q1, z2 = argmax q(z2 | c, v, z1)) and soft q2 given
      the deterministic z1 (trajectory probes).
-> runs/hrc/audit12/<arm>_lik.npz (per-video arrays; large) and results/hrc/audit12/<arm>_lik_meta.json
usage: venv python rncm/hrc/hrc_audit_lik.py --arm HRCe2_s40 --ckpt runs/hrc/gen_HRCe2_s40/gen.pt"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import hrc_common as H  # noqa: E402
import hrc_eval as HE, hrc_lik as HK, hrc_sample as HS, hrc_model as HM  # noqa: E402

N_MAIN, N_VER, N_EDIT, N_P3, N_DEV = 512, 128, 256, 256, 2048
BS = 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    say = lambda *x: print(f"[{time.time() - t0:7.0f}s]", *x, flush=True)
    out_dir = os.path.join(H.RUNS, "audit12"); os.makedirs(out_dir, exist_ok=True)
    res_dir = os.path.join(H.RES, "audit12"); os.makedirs(res_dir, exist_ok=True)
    ed = os.path.join(H.RUNS, "eval", a.arm)
    cond = torch.load(os.path.join(ed, "cond.pt"), weights_only=False)
    fwd2 = torch.load(os.path.join(ed, "fwd2.pt"), weights_only=False)
    post = torch.load(os.path.join(ed, "post.pt"), weights_only=False)
    lik = torch.load(os.path.join(ed, "lik.pt"), weights_only=False)["res"]
    m = HE.load_model(a.ckpt, torch.device("cpu"))
    ev = H.C.dev2()
    tok = H.C.load_tok("A_ovr", dev="cpu")
    with torch.no_grad():
        codes, ctx = H.C.encode(tok, ev.frames[:N_DEV], bs=64, dev="cpu")
    say("encoded", tuple(codes.shape))
    out = {}

    # (f) deterministic posterior codes
    z1d, z2d, q2d = [], [], []
    with torch.no_grad():
        for i in range(0, N_DEV, 256):
            lq1, lq2, z1 = m.posterior_logits(ctx[i:i + 256].float(), codes[i:i + 256])
            z1d.append(z1); z2d.append(lq2.argmax(-1)); q2d.append(F.softmax(lq2.float(), -1).half())
    out["det_z1"], out["det_z2"] = torch.cat(z1d).numpy(), torch.cat(z2d).numpy()
    out["det_q2"] = torch.cat(q2d).numpy()
    say("deterministic codes")

    ids_all = torch.arange(N_MAIN)
    masks4 = HK.ardm_masks_keyed(ids_all, HE.SEED_POST, 4, "cpu")             # (4, 512, 340): lik's masks for ids 0..511
    z1s, z2s = cond["z1"].long(), cond["z2"].long()                            # posterior z1*, z2* (512)
    z2r = cond["z2_regen"].long()
    z1p, z2p = fwd2["z1"][:N_MAIN].long(), fwd2["z2"][:N_MAIN].long()          # ordinary PRIOR plan
    z2rand = HS.random_codes(ids_all, HE.SEED_RAND2, HM.K2, HM.C2, "cpu", tag=871)
    T1, T2 = torch.ones_like(z1s, dtype=torch.bool), torch.ones_like(z2s, dtype=torch.bool)
    F1, F2 = ~T1, ~T2
    # conditional-shuffle donor: nearest other context (cyclic, forward) with the identical z1* tuple
    tup = [tuple(r) for r in z1s.tolist()]
    donor = np.full(N_MAIN, -1)
    for i in range(N_MAIN):
        for k in range(1, N_MAIN):
            j = (i + k) % N_MAIN
            if tup[j] == tup[i]:
                donor[i] = j; break
    has = donor >= 0
    z2strat = z2s[torch.from_numpy(np.where(has, donor, np.arange(N_MAIN)))]
    out["strat_donor"] = donor
    out["z2_strat_equal_own"] = (z2strat == z2s).float().mean(1).numpy()

    def rec(n, z1, z2, h1, h2, masks):
        r = []
        for i in range(0, n, BS):
            j = min(n, i + BS)
            r.append(HK.rec_ardm(m, ctx[i:j], codes[i:j], z1[i:j], z2[i:j], h1[i:j], h2[i:j], masks[:, i:j]))
        return torch.cat(r).numpy()

    # (a) verification against lik.pt
    for nm, z1, z2, h1, h2 in (("FULL", z1s, z2s, F1, F2), ("Z1", z1s, z2s, F1, T2), ("NONE", z1s, z2s, T1, T2)):
        out[f"ver_{nm}"] = rec(N_VER, z1, z2, h1, h2, masks4)
    out["ver_lik_full"], out["ver_lik_z1"], out["ver_lik_none"] = (lik[k][:N_VER] for k in ("rec_full", "rec_z1", "rec_none"))
    out["ver_lik_z1codes_equal"] = (lik["z1"][:N_VER] == z1s[:N_VER].numpy()).mean(1)
    say("verification", {k: float(np.abs(out[f"ver_{k}"] - out[f"ver_lik_{k.lower()}"]).mean()) for k in ("FULL", "Z1", "NONE")})

    # (b) main factorial
    spec = dict(FULL=(z1s, z2s, F1, F2), Z1=(z1s, z2s, F1, T2), NONE=(z1s, z2s, T1, T2),
                Z1_Z2DONOR=(z1s, z2s.roll(1, 0), F1, F2), Z1_Z2STRAT=(z1s, z2strat, F1, F2), Z1_Z2RAND=(z1s, z2rand, F1, F2),
                Z1_Z2REGEN=(z1s, z2r, F1, F2), Z1_Z2PRIOR=(z1s, z2p, F1, F2), H_Z2REGEN=(z1s, z2r, T1, F2),
                H_Z2PRIOR=(z1s, z2p, T1, F2), PRIOR=(z1p, z2p, F1, F2), PRIOR_H2=(z1p, z2p, F1, T2))
    for nm, (z1, z2, h1, h2) in spec.items():
        out[f"L_{nm}"] = rec(N_MAIN, z1, z2, h1, h2, masks4)
        say(nm, float(out[f"L_{nm}"].mean()))
    out["L_Z1_Z2STRAT"] = np.where(has, out["L_Z1_Z2STRAT"], np.nan)

    # (c) single-slot oracle edits of the prior z1 and slot ablation of z1*, 256 contexts, masks 0..1
    m2 = masks4[:2, :N_EDIT]
    out["L_PRIOR_H2_m2"] = rec(N_EDIT, z1p, z2p, F1, T2, m2)
    out["L_Z1_m2"] = rec(N_EDIT, z1s, z2s, F1, T2, m2)
    out["edit_differs"] = (z1p[:N_EDIT] != z1s[:N_EDIT]).numpy()
    for s in range(HM.K1):
        ze = z1p.clone(); ze[:, s] = z1s[:, s]
        out[f"L_EDIT_{s}"] = rec(N_EDIT, ze, z2p, F1, T2, m2)
        ha = F1.clone(); ha[:, s] = True
        out[f"L_ABL_{s}"] = rec(N_EDIT, z1s, z2s, ha, T2, m2)
    say("edits and ablations")

    # (d) M's (untrained) coarse-given-fine conditional vs p_fac(z1 | c)
    def lp1_of(z2, h2):
        r = []
        for i in range(0, N_MAIN, BS):
            j = min(N_MAIN, i + BS)
            lp1, _ = HS.plan_logprobs(m, ctx[i:j], z1s[i:j], z2[i:j], T1[i:j], h2[i:j])
            r.append(lp1)
        return torch.cat(r)
    for nm, z2, h2 in (("fac", z2s, T2), ("given_z2post", z2s, F2), ("given_z2regen", z2r, F2), ("given_z2prior", z2p, F2)):
        lp = lp1_of(z2, h2)
        out[f"cf_nll_z1post_{nm}"] = (-lp.gather(-1, z1s[..., None])[..., 0]).numpy()
        out[f"cf_nll_z1prior_{nm}"] = (-lp.gather(-1, z1p[..., None])[..., 0]).numpy()
        out[f"cf_argmax_hit_{nm}"] = (lp.argmax(-1) == z1s).numpy()
    say("coarse-given-fine")

    # (e) Part 3 priors
    fz1 = post["f_z1"].long()
    nf = fz1.shape[0]
    lp1c, lp2f = [], []
    with torch.no_grad():
        for i in range(0, N_P3, BS):
            j = min(N_P3, i + BS)
            lp1, _ = HS.plan_logprobs(m, ctx[i:j], z1s[i:j], z2s[i:j], T1[i:j], T2[i:j])
            lp1c.append(lp1.half())
        fctx = ctx[:nf // 16].repeat_interleave(16, 0)
        for i in range(0, nf, BS):
            j = min(nf, i + BS)
            h1 = torch.zeros(j - i, HM.K1, dtype=torch.bool)
            _, lp2 = HS.plan_logprobs(m, fctx[i:j], fz1[i:j], torch.zeros(j - i, HM.K2, dtype=torch.long), h1,
                                      torch.ones(j - i, HM.K2, dtype=torch.bool))
            lp2f.append(lp2.half())
    out["p3_lp1_fac"] = torch.cat(lp1c).numpy()
    out["p3_lp2_fac_given_fz1"] = torch.cat(lp2f).numpy()
    say("part 3 priors")
    assert not torch.cuda.is_initialized()
    np.savez_compressed(os.path.join(out_dir, f"{a.arm}_lik.npz"), **out)
    meta = dict(label="EXPLORATORY CPU audit (post hoc; PROTOCOL_HRC.md §12.11); no verdict depends on it", arm=a.arm,
                ckpt=os.path.relpath(a.ckpt, H.RNCM), n_main=N_MAIN, n_ver=N_VER, n_edit=N_EDIT, n_p3=N_P3,
                masks="hrc_lik.ardm_masks_keyed(ids, SEED_POST, 4) (lik's masks); edits/ablations masks 0..1",
                strat_donor_share=float(has.mean()), seconds=round(time.time() - t0), threads=a.threads,
                verification_mean_abs_diff={k: float(np.abs(out[f"ver_{k}"] - out[f"ver_lik_{k.lower()}"]).mean())
                                            for k in ("FULL", "Z1", "NONE")})
    json.dump(meta, open(os.path.join(res_dir, f"{a.arm}_lik_meta.json"), "w", newline="\n"), indent=1)
    say("wrote", meta)


if __name__ == "__main__":
    main()
