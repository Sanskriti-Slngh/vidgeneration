"""Approach D evaluation (APPROACH_D_PREREGISTRATION.md §4-§6; APPROACH_D_IMPLEMENTATION_PLAN.md §2.3, §4).
Approved 2027-01-01 (option A, up to 1.90 union GPU-hours; 2.20 after run 1, PREREGISTRATION §0). Every GPU stage refuses without the markers and the
ledger condition (hrc_sd_d.require_d_approval). dev2 only; confirm2 / confirm3 / Study 1 stay sealed.

Stages
  gpu      (GPU) for each arm of --arms at one seed (outputs runs/hrc/sd_d/eval/<ARM>_s<seed>/, each item resumable):
             rmce_primary.npz   dev2 1280..2047: hrc_sd_eval.lik_batch (RM-CE of z* with S1's masks, gated bound, rec_full,
                                LOO CE, gates) + RM-CE per mask + the f22-pattern CE (plan key 80_001) + z* agreement with SDd
             rmce_secondary.npz dev2 256..1279: RM-CE per mask
             rmce_swap.npz      MEAS / RANDB models under the other arm's graph (primary; exploratory)
             gen_k{0,1,2}.pt    f22 plans (keys 80_001..3) realized by the arm's own model (80_501..3)
             gen_k0_r2.pt       plan key 80_001, second realization 80_511 (realization consistency)
             xdec.pt            plan key 80_001 realized by the COMMON decoder SDd_s<seed> (untouched) with 80_601
             cov.pt             dev2 1280..1407 x 16 plans (80_011 / 80_611)
             sdgen.pt           sparse arms and ADAPT: dependency-aware sd_generate (P_max 4), key 80_001 / 80_501 (exploratory)
             struct.npz         DENSE only: dependence map I on dev2 256..383
  score    (CPU) hrc_eval.score_det per generation file (LEGAL, VREF, DET_px, VREF_dist, IDN); COV; consistency
  analyze  (CPU) -> results/hrc/sd_d/d1.json (or d.json with ADAPT), with decide() applying §6 mechanically.
           Post-result notes (APPROACH_D_POSTMORTEM.md §3.3): seed_block reports secondary metrics as point estimates
           only (their CIs: hrc_sd_d_secondary_ci.py); decide() does not apply DESIGN §7 row 10's 'confounded by code
           mismatch' label (sample-vs-argmax agreement < 0.9), and returns B = None when ADAPT was not run.
usage: venv python rncm/hrc/hrc_sd_d_eval.py gpu --seed 40 --arms MEAS,RANDB,DENSE,EMPTY --device cuda
       venv python rncm/hrc/hrc_sd_d_eval.py score --seed 40
       venv python rncm/hrc/hrc_sd_d_eval.py analyze"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hrc_common as H  # noqa: E402
H.set_threads()
import numpy as np  # noqa: E402
import torch  # noqa: E402
C = H.C
import hrc_model as HM, hrc_sample as HS, hrc_sd as SD, hrc_sd_d as DD  # noqa: E402
import hrc_sd_eval as SE, hrc_sd_precheck as D0  # noqa: E402
import hrc_eval as HE  # noqa: E402
import s3sampler as SS  # noqa: E402
import models as Mo  # noqa: E402

NBOOT = 2000
NONINF, C2_MARGIN, A_MARGIN, A_SUFF, B_MARGIN = -0.03, 0.02, 1.0, 0.75, 0.5
SPARSE = ("MEAS", "RANDB", "RANDU", "EMPTY", "ADAPT")


ITEMS = ("rmce", "gen")


def done_marker(root, seed, arms, items="rmce,gen"):
    os.makedirs(os.path.join(root, "eval"), exist_ok=True)
    return os.path.join(root, "eval", f"EVAL_DONE_s{seed}_{'-'.join(arms)}_{items.replace(',', '+')}.json")


def odir(root, arm, seed):
    d = os.path.join(root, "eval", DD.arm_name(arm, seed))
    os.makedirs(d, exist_ok=True)
    return d


def load_arm(models, arm, seed, dev, graph_root=DD.SD1_ROOT, check=True):
    """an arm's final model; integrity checks: the loaded fixed graph equals the registered graph (hash); the encoder
    equals SDd's (hash)."""
    p = os.path.join(models, f"gen_{DD.arm_name(arm, seed)}", "gen.pt")
    m = SE.load_sd(p, dev)
    if check:
        if DD.mode_of(arm) == "fixed" and DD.graph_hash(m.fixed_graph.cpu()) != DD.graph_hash(DD.graph_for(arm, seed, graph_root)):
            raise RuntimeError(f"integrity: {arm}_s{seed} loaded graph differs from its registered graph")
    return m


def save_pt(q, rec):
    torch.save(rec, q + ".tmp"); os.replace(q + ".tmp", q)


def savez(q, **kw):
    np.savez(q + ".tmp.npz", **kw); os.replace(q + ".tmp.npz", q)


@torch.no_grad()
def f22_ce(m, ctx, ids, zs, g, s_seed):
    """-log p of z* along the f22 schedule of key s_seed (z1 in 2 passes, z2 in 2 passes; fixed22's keyed orders)."""
    B, dev = ctx.shape[0], ctx.device
    kd = SS.KeyDraw(ids, s_seed, dev)
    hid = torch.ones(B, SD.S, dtype=torch.bool, device=dev)
    nll = torch.zeros(B, device=dev)
    for lvl, (K, off, counts, a) in enumerate(((HM.K1, 0, HS.Z1_COUNTS, 11), (HM.K2, HM.K1, HS.Z2_COUNTS, 12))):
        o = kd.perm(K, a=a)
        done = 0
        for c in counts:
            pk = torch.zeros(B, SD.S, dtype=torch.bool, device=dev)
            pk[:, off:off + K] = torch.zeros(B, K, dtype=torch.bool, device=dev).scatter_(1, o[:, done:done + c], True)
            lp = SD.plan_lp(m, ctx, zs, hid, g)
            nll += -(lp.gather(-1, zs[..., None])[..., 0] * pk).sum(1)
            hid = hid & ~pk; done += c
    return nll


@torch.no_grad()
def plans(m, mode, ctx, ids, s_seed, method="f22"):
    g, _ = m.gates(ctx, mode, train=False)
    if method == "sd":
        z, _, passes = SD.sd_generate(m, ctx, ids, s_seed, g, P_max=4)
    else:
        z, passes = SE.fixed22(m, ctx, ids, s_seed, g)
    return z, passes


@torch.no_grad()
def realize(m, ctx, ids, r_seed, z):
    return HS.realize(m, ctx, ids, r_seed, z[:, :HM.K1], z[:, HM.K1:])


CPU_STUB_DETECT = False     # tests only (--allow_small on the CPU): evalmetrics.detect always runs on the GPU


def decode_detect(tok, codes):
    """GPU: exactly hrc_eval.decode_detect (S1's path; evalmetrics.detect moves frames to CUDA). CPU: refused, except the
    tests' stub (decode without autocast; constant detections), so no CPU process ever touches the GPU."""
    if next(tok.parameters()).device.type == "cuda":
        return HE.decode_detect(tok, codes)
    if not CPU_STUB_DETECT:
        raise RuntimeError("detection runs on the GPU (evalmetrics.detect); CPU runs need the test stub")
    fr = torch.cat([tok.decode(Mo.split_codes(codes[i:i + 256].cpu()), upto=3).float().clamp(0, 1) for i in range(0, len(codes), 256)])
    det = torch.full((len(codes), 10, 2, 2), 32.0)
    return det, (fr * 255).round().clamp(0, 255).to(torch.uint8)


def gen_item(tok, m_plan, mode, m_dec, ctx, ids, s_seed, r_seed, method="f22", z=None, bs=HE.BS):
    """plans from m_plan (or given z), realized by m_dec. -> record with det, codes, z, passes, frames."""
    if z is None:
        z, passes = HE.batched(lambda i, j: plans(m_plan, mode, ctx[i:j], ids[i:j], s_seed, method), len(ids), bs)
    else:
        passes = torch.full((len(ids),), -1, dtype=torch.long)
    v = HE.batched(lambda i, j: realize(m_dec, ctx[i:j], ids[i:j], r_seed, z[i:j].to(ctx.device)), len(ids), bs)
    det, fr = decode_detect(tok, v)
    return dict(det=det.cpu(), codes=v.short().cpu(), z=z.cpu(), passes=passes.cpu(), frames_u8=fr.cpu(), ids=ids.cpu(),
                plan_seed=s_seed, real_seed=r_seed, method=method)


def stage_gpu(a):
    dev = torch.device(a.device)
    arms = [x for x in a.arms.split(",") if x]
    assert all(x in DD.ARMS for x in arms), arms
    items = set(a.items.split(","))
    assert items <= set(ITEMS) and items, a.items
    job = None
    if a.device == "cuda":
        DD.require_d_approval(f"Approach D eval s{a.seed} {a.arms}", a.est_h)
        job = C.ledger.Job(f"HRC SD-D eval s{a.seed} {a.arms}", mem_gib=C.MEM_EVAL)
    ledger_fn = (lambda: a.test_ledger_h) if a.test_ledger_h is not None else None       # None: the real ledger

    def tick():
        """mid-job cap, after every batch or item. Each item file is written only when complete, so a stop here loses at
        most the item in progress; the rerun recomputes it and skips every saved item. The ledger raises above 16 h."""
        if job is None and a.test_ledger_h is None:
            return
        if job is not None:
            job.tick(force=True)
        if DD.over_limit(ledger_fn):
            if job is not None:
                job.close()
            print(f"D limit {DD.D_LIMIT_H} h exceeded: stopping after the last saved item", flush=True)
            sys.exit(DD.LIMIT_EXIT)
    prim, sec = list(a.primary), list(a.secondary)
    DD.check_ids(prim); DD.check_ids(sec); DD.check_ids(a.cov_ids); DD.check_ids(a.struct_ids)
    tok = C.load_tok("A_ovr", dev=a.device)
    ev = C.dev2()
    need = sorted(set(prim) | set(sec) | set(a.struct_ids))
    codes_all, ctx_all = C.encode(tok, ev.frames[need], bs=64, dev=a.device)
    pos = {c: t for t, c in enumerate(need)}
    sel = lambda ids: torch.as_tensor([pos[c] for c in ids], device=dev)
    P = sel(prim); ctxP, codesP = ctx_all[P], codes_all[P]
    idsP = torch.as_tensor(prim, device=dev)
    common = SE.load_sd(DD.SDD_GEN(a.seed, a.common_models), dev)             # the untouched dense decoder SDd
    zs_common = torch.cat([DD.zstar(common, ctxP[i:i + a.bs], codesP[i:i + a.bs]) for i in range(0, len(prim), a.bs)])
    masksP, masksS = D0.pm_masks_for(prim), D0.pm_masks_for(sec)
    for arm in arms:
        d = odir(a.root, arm, a.seed)
        p_model = os.path.join(a.models, f"gen_{DD.arm_name(arm, a.seed)}", "gen.pt")
        if not os.path.exists(p_model) or os.path.exists(os.path.join(a.models, f"gen_{DD.arm_name(arm, a.seed)}", "FAILED.json")):
            print("skip", arm, "(no model or FAILED)", flush=True)
            continue
        mode = DD.mode_of(arm)
        m = load_arm(a.models, arm, a.seed, dev, a.graph_root, check=not a.no_graph_check)
        if DD.encoder_hash(m) != DD.encoder_hash(common):
            raise RuntimeError(f"integrity: {arm}_s{a.seed} encoder differs from SDd's")
        t0 = time.time()
        q = os.path.join(d, "rmce_primary.npz")
        if "rmce" in items and not os.path.exists(q):
            parts = []
            for i in range(0, len(prim), a.bs):
                j = min(len(prim), i + a.bs)
                r = SE.lik_batch(m, mode, ctxP[i:j], codesP[i:j], idsP[i:j], masksP[i:j])
                zs = torch.as_tensor(r["zstar"].astype(np.int64), device=dev)
                g, _ = m.gates(ctxP[i:j], mode, train=False)
                r["rmce_per_mask"] = DD.rmce_gates(m, ctxP[i:j], zs, masksP[i:j], g).cpu().numpy()
                r["f22_ce"] = f22_ce(m, ctxP[i:j], idsP[i:j], zs, g, DD.PLAN_KEYS[0]).cpu().numpy()
                parts.append(r); tick()
            res = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
            assert np.allclose(res["rmce_per_mask"].mean(1), res["plan_rmce"], atol=1e-3)
            res["zstar_agree_sdd"] = (res["zstar"].astype(np.int64) == zs_common.cpu().numpy()).mean(1)
            savez(q, ids=np.array(prim), mode=mode, **res)
            print("rmce", arm, a.seed, float(res["plan_rmce"].mean()), "z* agreement", float(res["zstar_agree_sdd"].mean()), flush=True)
        q = os.path.join(d, "rmce_secondary.npz")
        if "rmce" in items and not os.path.exists(q):
            Sx = sel(sec); out = []
            for i in range(0, len(sec), a.bs):
                c, v = ctx_all[Sx[i:i + a.bs]], codes_all[Sx[i:i + a.bs]]
                zs = DD.zstar(m, c, v)
                g, _ = m.gates(c, mode, train=False)
                out.append(DD.rmce_gates(m, c, zs, masksS[i:i + a.bs], g).cpu().numpy()); tick()
            savez(q, ids=np.array(sec), rmce_per_mask=np.concatenate(out))
        other = dict(MEAS="RANDB", RANDB="MEAS").get(arm)
        q = os.path.join(d, "rmce_swap.npz")
        if "rmce" in items and other and not os.path.exists(q):
            Go = DD.graph_for(other, a.seed, a.graph_root)
            out = []
            for i in range(0, len(prim), a.bs):
                c, v = ctxP[i:i + a.bs], codesP[i:i + a.bs]
                out.append(DD.rmce_gates(m, c, DD.zstar(m, c, v), masksP[i:i + a.bs], DD.graph_rows(Go, len(c), dev)).cpu().numpy()); tick()
            savez(q, ids=np.array(prim), other=other, rmce_per_mask=np.concatenate(out))
        if "gen" not in items:
            print("eval", arm, a.seed, "rmce", round(time.time() - t0), "s", flush=True)
            continue
        # generation (f22; identical schedule and passes for every arm)
        z0 = None
        for k, (ps, rs) in enumerate(zip(DD.PLAN_KEYS, DD.REAL_KEYS)):
            q = os.path.join(d, f"gen_k{k}.pt")
            if not os.path.exists(q):
                rec = gen_item(tok, m, mode, m, ctxP, idsP, ps, rs)
                rec.update(arm=arm, seed=a.seed, decoder="self", at=time.strftime("%Y-%m-%d %H:%M:%S")); save_pt(q, rec); tick()
        z0 = torch.load(os.path.join(d, "gen_k0.pt"), weights_only=False)["z"]
        q = os.path.join(d, "gen_k0_r2.pt")
        if not os.path.exists(q):
            rec = gen_item(tok, m, mode, m, ctxP, idsP, DD.PLAN_KEYS[0], DD.REAL2_KEY, z=z0)
            rec.update(arm=arm, seed=a.seed, decoder="self"); save_pt(q, rec); tick()
        q = os.path.join(d, "xdec.pt")
        if not os.path.exists(q):
            rec = gen_item(tok, m, mode, common, ctxP, idsP, DD.PLAN_KEYS[0], DD.XDEC_KEY, z=z0)
            rec.update(arm=arm, seed=a.seed, decoder="common SDd"); save_pt(q, rec); tick()
        q = os.path.join(d, "cov.pt")
        if not os.path.exists(q):
            cid = list(a.cov_ids)
            cc = sel(cid) if all(c in pos for c in cid) else None
            cctx = ctx_all[cc].repeat_interleave(DD.K_COV, 0)
            kids = torch.as_tensor([c * DD.K_COV + r for c in cid for r in range(DD.K_COV)], device=dev)
            rec = gen_item(tok, m, mode, m, cctx, kids, DD.COV_PLAN_KEY, DD.COV_REAL_KEY)
            save_pt(q, dict(cov_det=rec["det"].view(len(cid), DD.K_COV, 10, 2, 2), ids=np.array(cid), passes=rec["passes"],
                            arm=arm, seed=a.seed)); tick()
        q = os.path.join(d, "sdgen.pt")
        if arm in SPARSE and not os.path.exists(q):
            SD.CALLS.plan = 0
            rec = gen_item(tok, m, mode, m, ctxP, idsP, DD.PLAN_KEYS[0], DD.REAL_KEYS[0], method="sd")
            rec.update(arm=arm, seed=a.seed, plan_calls=SD.CALLS.plan, label="EXPLORATORY"); save_pt(q, rec); tick()
        q = os.path.join(d, "struct.npz")
        if arm == "DENSE" and not os.path.exists(q):
            Sx = sel(list(a.struct_ids)); parts = []
            for i in range(0, len(Sx), 32):
                c, v = ctx_all[Sx[i:i + 32]], codes_all[Sx[i:i + 32]]
                parts.append(SE.dep_info(m, c, DD.zstar(m, c, v)).cpu().numpy()); tick()
            savez(q, I=np.concatenate(parts).astype(np.float32), ids=np.array(list(a.struct_ids)))
        print("eval", arm, a.seed, round(time.time() - t0), "s", flush=True)
    json.dump(dict(seed=a.seed, arms=arms, items=a.items, at=time.strftime("%Y-%m-%d %H:%M:%S")),
              open(done_marker(a.root, a.seed, arms, a.items), "w", newline="\n"), indent=1)
    if job is not None:
        job.close()
    if a.device == "cpu":
        assert not torch.cuda.is_initialized()


# ------------------------------------------------------------------------------------------------ scoring
def stage_score(a):
    import evalmetrics as EM
    torch.set_num_threads(int(os.environ.get("RNCM_THREADS", "4")))
    ev = C.dev2()
    for arm in DD.ARMS:
        d = os.path.join(a.root, "eval", DD.arm_name(arm, a.seed))
        if not os.path.isdir(d):
            continue
        for item in ("gen_k0", "gen_k1", "gen_k2", "gen_k0_r2", "xdec", "sdgen"):
            p = os.path.join(d, f"{item}.pt")
            if os.path.exists(p):
                r = torch.load(p, weights_only=False)
                ids = np.asarray(r["ids"]); DD.check_ids(ids)
                HE.score_det(os.path.join(d, f"{item}_pv.npz"), r["det"], ev, ids, r["frames_u8"])
        p, q = os.path.join(d, "cov.pt"), os.path.join(d, "cov_scored.npz")
        if os.path.exists(p) and not os.path.exists(q):
            r = torch.load(p, weights_only=False)
            ids = np.asarray(r["ids"]); DD.check_ids(ids)
            parts = []
            for i in range(0, len(ids), 32):
                sc = EM.score(r["cov_det"][i:i + 32], ev, ids[i:i + 32], frames=None, cov=True)
                parts.append({k: np.asarray(v) for k, v in sc.items()})
            savez(q, ids=ids, **{k: np.concatenate([x[k] for x in parts]) for k in parts[0]})
    assert not torch.cuda.is_initialized()


# ------------------------------------------------------------------------------------------------ analysis
def boot(x):
    return SE.boot(x, seed=0, nboot=NBOOT)


def per_ctx_gen(d, items):
    """per-context LEGAL and VREF averaged over the given generation items (keys first). None if any is missing."""
    vals = []
    for it in items:
        p = os.path.join(d, f"{it}_pv.npz")
        if not os.path.exists(p):
            return None
        v = np.load(p)
        vals.append(dict(LEGAL=1 - v["ill"].astype(np.float64), VREF=v["vref"].astype(np.float64),
                         DET_px=v["det_px"].astype(np.float64), VREF_dist=v["vref_dist"].astype(np.float64),
                         IDN=v["idn"].astype(np.float64) if "idn" in v else np.full(len(v["ill"]), np.nan),
                         tracked=v["tracked"].astype(np.float64)))
    out = {k: np.mean([x[k] for x in vals], 0) for k in ("LEGAL", "VREF", "DET_px", "VREF_dist", "IDN")}
    return out


def consistency(d):
    a_, b_ = os.path.join(d, "gen_k0_pv.npz"), os.path.join(d, "gen_k0_r2_pv.npz")
    if not (os.path.exists(a_) and os.path.exists(b_)):
        return None
    ta, tb = np.load(a_)["tracked"].astype(np.float64), np.load(b_)["tracked"].astype(np.float64)
    dist = np.sqrt(((ta - tb) ** 2).sum(-1)).mean((1, 2))
    return dict(track_distance_px=boot(dist))


def seed_block(root, models, seed, allow_small=False):
    out = dict(arms={}, contrasts={}, failed={})
    rm, gen_self, gen_x = {}, {}, {}
    for arm in DD.ARMS:
        gd = os.path.join(models, f"gen_{DD.arm_name(arm, seed)}")
        if os.path.exists(os.path.join(gd, "FAILED.json")):
            out["failed"][arm] = json.load(open(os.path.join(gd, "FAILED.json")))
        d = os.path.join(root, "eval", DD.arm_name(arm, seed))
        p = os.path.join(d, "rmce_primary.npz")
        if arm in out["failed"] or not os.path.exists(p):
            continue
        L = dict(np.load(p))
        if not allow_small:
            assert list(L["ids"]) == list(DD.PRIMARY), "not the preregistered primary contexts"
        rm[arm] = L["plan_rmce"].astype(np.float64)
        off = SD.OFFDIAG.numpy()
        dens = L["gates"][:, off].astype(np.float64).mean(1)
        row = dict(rmce=float(rm[arm].mean()), bound_g=float(L["bound_g"].mean()), rec_full=float(L["rec_full"].mean()),
                   loo_ce=float(L["loo_ce"].mean()), f22_ce=float(L["f22_ce"].mean()), density=float(dens.mean()),
                   density_std_over_contexts=float(dens.std()), zstar_agree_sdd=float(L["zstar_agree_sdd"].mean()),
                   rmce_by_hidden=None)
        masks = D0.pm_masks_for(L["ids"]).numpy()
        kk = masks.sum(-1).ravel(); ce = L["rmce_per_mask"].ravel()
        row["rmce_by_hidden"] = {int(k): float(ce[kk == k].mean()) for k in np.unique(kk)}
        q = os.path.join(d, "rmce_secondary.npz")
        if os.path.exists(q):
            row["rmce_secondary"] = float(np.load(q)["rmce_per_mask"].mean())
        q = os.path.join(d, "rmce_swap.npz")
        if os.path.exists(q):
            Z = np.load(q); row["rmce_under_other_graph"] = dict(other=str(Z["other"]), rmce=float(Z["rmce_per_mask"].mean()))
        gs = per_ctx_gen(d, ("gen_k0", "gen_k1", "gen_k2"))
        gx = per_ctx_gen(d, ("xdec",))
        if gs is not None:
            gen_self[arm] = gs
            row["gen_self"] = {k: float(np.nanmean(v)) for k, v in gs.items()}
        if gx is not None:
            gen_x[arm] = gx
            row["gen_xdec"] = {k: float(np.nanmean(v)) for k, v in gx.items()}
        sg = per_ctx_gen(d, ("sdgen",))
        if sg is not None:
            r = torch.load(os.path.join(d, "sdgen.pt"), weights_only=False)
            row["sdgen_exploratory"] = dict({k: float(np.nanmean(v)) for k, v in sg.items()}, plan_passes=float(r["passes"].float().mean()))
        row["consistency"] = consistency(d)
        q = os.path.join(d, "cov_scored.npz")
        if os.path.exists(q):
            Z = np.load(q)
            row["COV_over_ceiling"] = float(np.nanmean(Z["cov"]) / np.nanmean(Z["cov_ceiling_ctx"]))
        if "p_open" in L:
            po = L["p_open"].astype(np.float64)[:, off]
            row["p_open_mean"] = float(po.mean())
        out["arms"][arm] = row
    c = out["contrasts"]
    if "RANDB" in rm and "MEAS" in rm:
        c["dRM_RANDB_minus_MEAS"] = boot(rm["RANDB"] - rm["MEAS"])
    if "RANDU" in rm and "MEAS" in rm:
        c["dRM_RANDU_minus_MEAS"] = boot(rm["RANDU"] - rm["MEAS"])
    if "ADAPT" in rm and "MEAS" in rm:
        c["dRM_MEAS_minus_ADAPT"] = boot(rm["MEAS"] - rm["ADAPT"])
    if all(k in rm for k in ("DENSE", "EMPTY")):
        for arm in rm:
            out["arms"][arm]["retention_trained"] = DD.retention(rm[arm], rm["DENSE"], rm["EMPTY"])
    for tag, G in (("self", gen_self), ("xdec", gen_x)):
        for x, y in (("MEAS", "DENSE"), ("MEAS", "RANDB"), ("MEAS", "EMPTY"), ("ADAPT", "MEAS"), ("MEAS", "RANDU")):
            if x in G and y in G:
                for met in ("LEGAL", "VREF"):
                    c[f"{tag}.{met}.{x}-{y}"] = boot(G[x][met] - G[y][met])
    # ADAPT validity (training log: expected density at 250/500/750/1000; final binary density on the primary set)
    lp = os.path.join(models, f"gen_{DD.arm_name('ADAPT', seed)}", "log.jsonl")
    if os.path.exists(lp):
        ev_ = {e["step"]: e for e in (json.loads(l)["eval"] for l in open(lp) if '"eval"' in l)}
        out["adapt_training"] = dict(density_expected={s: ev_.get(s, {}).get("density_expected") for s in DD.VAL_STEPS},
                                     mu={s: ev_.get(s, {}).get("mu") for s in DD.VAL_STEPS})
        if "ADAPT" in out["arms"]:
            G = np.load(os.path.join(root, "eval", DD.arm_name("ADAPT", seed), "rmce_primary.npz"))["gates"].astype(bool)
            Gm = DD.graph_for("MEAS", seed).numpy().astype(bool)
            off = SD.OFFDIAG.numpy()
            inter = (G & Gm[None]).sum((1, 2)); uni = (G | Gm[None]).sum((1, 2))
            out["adapt_graph"] = dict(jaccard_with_MEAS=float((inter / np.maximum(uni, 1)).mean()),
                                      edges_added=float((G & ~Gm[None] & off).sum((1, 2)).mean()),
                                      edges_removed=float((~G & Gm[None] & off).sum((1, 2)).mean()),
                                      edges_varying_over_contexts_share=float(((G.min(0) == 0) & (G.max(0) == 1))[off].mean()))
    sp = os.path.join(root, "eval", DD.arm_name("DENSE", seed), "struct.npz")
    if os.path.exists(sp):
        import hrc_sd_precheck as D0_
        I = np.load(sp)["I"]
        top = D0_.measured_graph(I, DD.RHO).numpy().astype(bool)
        Gm = DD.graph_for("MEAS", seed).numpy().astype(bool)
        off = SD.OFFDIAG.numpy()
        Im = np.nanmean(np.where(off[None], I, 0.0), 0)
        out["dense_structure"] = dict(jaccard_top110_with_MEAS=float((top & Gm).sum() / max((top | Gm).sum(), 1)),
                                      share_of_I_on_MEAS_edges=float(Im[Gm & off].sum() / max(Im[off].sum(), 1e-12)),
                                      n_contexts=int(len(I)))
    return out


def _ok(b, margin=None, lo_gt=None, lo_ge=None):
    """b: boot dict or None. -> None if missing, else bool."""
    if b is None:
        return None
    r = True
    if margin is not None:
        r = r and b["est"] >= margin
    if lo_gt is not None:
        r = r and b["ci95"][0] > lo_gt
    if lo_ge is not None:
        r = r and b["ci95"][0] >= lo_ge
    return bool(r)


def _all(vals):
    """both seeds: None if any is None, else all()."""
    vals = list(vals)
    return None if any(v is None for v in vals) else bool(all(vals))


def decide(per_seed):
    """PREREGISTRATION §6, mechanical. per_seed: {"40": seed_block, "41": seed_block}. A missing arm or comparator gives
    None, never a pass."""
    blocks = [per_seed.get(str(s)) for s in DD.SEEDS]
    if any(b is None for b in blocks):
        return dict(complete=False, A=None, B=None, C1=None, C2=None, reading=None)
    con = lambda b, k: b["contrasts"].get(k)
    # A
    a_s = [_ok(con(b, "dRM_RANDB_minus_MEAS"), margin=A_MARGIN, lo_gt=0) for b in blocks]
    A = _all(a_s)
    A = None if A is None else ("PASS" if A else "FAIL")
    ret = [b["arms"].get("MEAS", {}).get("retention_trained") for b in blocks]
    a_suff = None if any(r is None for r in ret) else bool(all(r >= A_SUFF for r in ret))
    # B (only if A-PASS)
    if A != "PASS":
        B = "NOT_RUN (conditional on A)" if A == "FAIL" else None
    else:
        have = [("ADAPT" in b["arms"]) or ("ADAPT" in b["failed"]) for b in blocks]
        if not all(have):
            B = None
        elif any("ADAPT" in b["failed"] for b in blocks):
            B = "FAIL"
        else:
            valid = []
            for b in blocks:
                de = b.get("adapt_training", {}).get("density_expected", {})
                ok_steps = all(de.get(s) is not None and DD.DENS_VALID[0] <= de[s] <= DD.DENS_VALID[1] for s in DD.VAL_STEPS)
                fd = b["arms"]["ADAPT"]["density"]
                valid.append(ok_steps and DD.DENS_FINAL[0] <= fd <= DD.DENS_FINAL[1])
            if not all(valid):
                B = "FAIL"
            else:
                pas, worse = [], []
                for b in blocks:
                    d = con(b, "dRM_MEAS_minus_ADAPT")
                    ni = [_ok(con(b, f"self.{m}.ADAPT-MEAS"), lo_ge=NONINF) for m in ("LEGAL", "VREF")]
                    p = _ok(d, margin=B_MARGIN, lo_gt=0)
                    pas.append(None if p is None or None in ni else bool(p and all(ni)))
                    worse.append(None if d is None else bool(d["est"] <= -B_MARGIN and d["ci95"][1] < 0))
                if None in pas or None in worse:
                    B = None
                elif all(pas):
                    B = "PASS"
                elif any(worse):
                    B = "WORSE"
                else:
                    B = "NEUTRAL"
    # C1
    c1 = [_all(_ok(con(b, f"self.{m}.MEAS-DENSE"), lo_ge=NONINF) for m in ("LEGAL", "VREF")) for b in blocks]
    C1 = _all(c1)
    C1 = None if C1 is None else ("PASS" if C1 else "FAIL")
    # C2
    cond1, cond2 = {}, {}
    for m in ("LEGAL", "VREF"):
        cond1[m] = _all(_all([_ok(con(b, f"self.{m}.MEAS-RANDB"), margin=C2_MARGIN, lo_gt=0),
                              _ok(con(b, f"self.{m}.MEAS-EMPTY"), margin=C2_MARGIN, lo_gt=0)]) for b in blocks)
        cond2[m] = _all(_all([_ok(con(b, f"xdec.{m}.MEAS-RANDB"), lo_gt=0),
                              _ok(con(b, f"xdec.{m}.MEAS-EMPTY"), lo_gt=0)]) for b in blocks)
    if any(v is None for v in list(cond1.values()) + list(cond2.values())):
        C2 = None
    elif any(cond1[m] and cond2[m] for m in cond1):
        C2 = "PASS"
    elif any(cond1.values()):
        C2 = "DECODER_ONLY"
    else:
        C2 = "FAIL"
    if A == "FAIL":
        reading = "R4"
    elif A == "PASS" and C1 == "FAIL":
        reading = "R3"
    elif A == "PASS" and C1 == "PASS" and C2 == "PASS":
        reading = "R1"
    elif A == "PASS" and C1 == "PASS" and C2 in ("FAIL", "DECODER_ONLY"):
        reading = "R2"
    else:
        reading = None
    return dict(complete=True, A=A, A_per_seed=a_s, A_SUFFICIENT=a_suff, retention_MEAS=ret, B=B, C1=C1, C2=C2,
                C2_cond_self=cond1, C2_cond_xdec=cond2, reading=reading, d3_gate_open=A == "PASS")


READINGS = dict(
    R1="structure, preserved quality, generative benefit: measured selective dependencies are predictive, survive training "
       "against a block-matched control, and improve sampled videos over random and empty graphs without losing quality vs dense",
    R2="predictive structure without generative benefit: the structure is real and sparse models lose no quality, but in "
       "this domain it does not change generated videos (S4 required for any generative claim)",
    R3="sparsity costs quality: predictive structure exists, but restricting to it harms generation",
    R4="structure not required: after training, the block-matched random graph does as well")


def analyze(root, models, allow_small=False):
    per = {}
    for s in DD.SEEDS:
        if os.path.isdir(os.path.join(root, "eval")):
            per[str(s)] = seed_block(root, models, s, allow_small)
    dec = decide(per)
    return dict(label="Approach D (APPROACH_D_PREREGISTRATION.md; approved 2027-01-01); rules applied mechanically by decide()",
                per_seed=per, decision=dec, reading_text=READINGS.get(dec.get("reading")),
                never_licensed=["hierarchical / coarse-to-fine dependencies", "claims about videos from RM-CE",
                                "claims from ORACLE / posterior plans", "sealed-set results"])


def stage_analyze(a):
    res = analyze(a.root, a.models, a.allow_small)
    os.makedirs(a.res, exist_ok=True)
    json.dump(res, open(os.path.join(a.res, a.out_name), "w", newline="\n"), indent=1, default=float)
    print(json.dumps(res["decision"], default=str), flush=True)
    assert not torch.cuda.is_initialized()
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("gpu", "score", "analyze"))
    ap.add_argument("--seed", type=int, choices=DD.SEEDS)
    ap.add_argument("--arms", default=",".join(DD.D1_ARMS))
    ap.add_argument("--items", default="rmce,gen", help="rmce (RM-CE: decides H-A) and / or gen (generation, xdec, COV, struct)")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--root", default=DD.ROOT)
    ap.add_argument("--models", default=DD.ROOT, help="directory holding gen_<ARM>_s<seed>/")
    ap.add_argument("--common_models", default=H.RUNS, help="directory holding gen_SDd_s<seed>/ (the common decoder)")
    ap.add_argument("--graph_root", default=DD.SD1_ROOT)
    ap.add_argument("--res", default=DD.RES)
    ap.add_argument("--out_name", default="d.json")
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--est_h", type=float, default=DD.EST_H["eval_seed"])
    ap.add_argument("--allow_small", action="store_true", help="tests only")
    ap.add_argument("--no_graph_check", action="store_true", help="tests only")
    ap.add_argument("--test_ledger_h", type=float, default=None, help="CPU tests only: fake ledger total for the mid-job cap check")
    ap.add_argument("--primary", default=None); ap.add_argument("--secondary", default=None)
    ap.add_argument("--cov_ids", default=None); ap.add_argument("--struct_ids", default=None)
    a = ap.parse_args(argv)
    rng = lambda s, dflt: dflt if s is None else range(*map(int, s.split(":")))
    a.primary, a.secondary = rng(a.primary, DD.PRIMARY), rng(a.secondary, DD.SECONDARY)
    a.cov_ids, a.struct_ids = rng(a.cov_ids, DD.COV_IDS), rng(a.struct_ids, DD.STRUCT_IDS)
    small = (a.primary, a.secondary, a.cov_ids, a.struct_ids) != (DD.PRIMARY, DD.SECONDARY, DD.COV_IDS, DD.STRUCT_IDS)
    if small and (a.device == "cuda" or not a.allow_small):
        raise SystemExit("refused: not the preregistered evaluation contexts")
    if a.device == "cuda" and (a.no_graph_check or a.allow_small or a.test_ledger_h is not None):
        raise SystemExit("refused: test flags on the GPU")
    if a.stage != "analyze" and a.seed is None:
        raise SystemExit("--seed is required")
    if a.stage != "gpu":
        a.device = "cpu"
    global CPU_STUB_DETECT
    CPU_STUB_DETECT = a.device == "cpu" and a.allow_small
    return {"gpu": stage_gpu, "score": stage_score, "analyze": stage_analyze}[a.stage](a)


if __name__ == "__main__":
    main()
