"""S3-0 readout calibration and gate G7 (PREREG.md section G7). GPU job, Study 3 ledger. Run once, after the
preregistration commit and before any generator is sampled for Phase 3; nothing here uses a generator.

Calibration contexts (mcal3, seed 5_100_594; never used for any generator result):
  0..1023     calibration: rho_present = 0.5% quantile of the glyph-fit presence on tokenizer reconstructions
              (frozen A_ovr seed-0 tokenizer). Rule fixed in PREREG.md before this runs.
  1024..1279  readout development (used while designing readout v2 / v2.1; reported, not used for the gate)
  1280..2047  held-out: G7 event accuracy (reconstructions, rho applied) and identity accuracy (reconstructions)
  1536..2047  held-out degradations (true frames degraded by simevents.degrade): false-valid <= 0.10 per invalid kind,
              accuracy >= 0.80 per legal kind
  corner / rapid pools (mcal3 seeds +1 / +2, 256 each): accuracy on true frames and reconstructions, reported
Writes results/s3/readout_calibration.json (rho_present, the G7 decision and every number). Exit 0 if G7 passes, 5 if not
(then no event metric is computed: a measurement failure, reported, never a result).
usage: venv python rncm/study3/readout_cal3.py"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s3common as C  # noqa: E402
import ledger  # noqa: E402
import simevents as SE  # noqa: E402
import gates as G  # noqa: E402

dev = torch.device("cuda")
OUT = SE.CAL_PATH
CAL, DEVEL, HELD, HELD_DEG = (0, 1024), (1024, 1280), (1280, 2048), (1536, 2048)
Q_RHO = 0.005


def recon(tok, frames):
    true, _ = C.encode(tok, frames)
    return C.decode(tok, true).cpu()                                   # n, 10, 64, 64 (frames 5..14)


def fit(pool, idx, fr10):
    """glyph-fit readout, raw (no presence rule): dict cls, reason, presence, blend (n,)."""
    det = SE.detect(fr10[:, None], "cuda")[:, 0]
    out = dict(cls=[], reason=[], presence=[], blend=[])
    for r, i in enumerate(idx):
        e = SE.events_gpu(fr10[r:r + 1], pool, int(i), det[r:r + 1], device="cuda")
        for k in out:
            out[k].append(e[k][0])
    return {k: np.array(v) for k, v in out.items()}


def apply_rho(e, rho):
    reason = e["reason"].copy()
    reason[(reason == 0) & (e["presence"] < rho)] = 3
    return np.where(reason == 0, e["cls"], SE.INVALID), reason


def identity_acc(pool, idx, fr10):
    """per (video, frame 5..14, digit): the crop at the digit's true position is closer (cosine) to its own glyph than to
    the other digit's glyph. -> accuracy over all items, and over items whose digits are >= 16 px apart."""
    import metrics as M
    pos = pool.pos[idx, 1:].float()                                    # n, 10, 2, 2
    gl = pool.glyphs[idx].float()                                      # n, 2, 32, 32
    ok, far = [], []
    for a in range(0, len(idx), 128):
        fr = fr10[a:a + 128].to(dev).float(); p = pos[a:a + 128]; g = gl[a:a + 128].to(dev)   # positions on CPU (metrics.crops)
        cr = M.crops(fr, p)                                            # n, 10, 2, 32, 32
        cos = F.cosine_similarity(cr.flatten(-2)[:, :, :, None], g.flatten(-2)[:, None, None], dim=-1, eps=1e-6)   # n,10,2dig,2gl
        own = torch.stack([cos[:, :, 0, 0], cos[:, :, 1, 1]], -1)
        oth = torch.stack([cos[:, :, 0, 1], cos[:, :, 1, 0]], -1)
        ok.append((own > oth).cpu())
        far.append(((p[:, :, 0] - p[:, :, 1]).norm(dim=-1) >= 16)[..., None].expand(-1, -1, 2).cpu())
    ok, far = torch.cat(ok), torch.cat(far)
    return float(ok.float().mean()), float(ok[far].float().mean()), int(ok.numel())


def main():
    job = ledger.Job("S3 readout calibration G7", mem_gib=C.MEM_EVAL)
    t0 = time.time()
    tok = C.load_tok("A_ovr")
    pool = SE.mcal3(2048, "primary")
    R = dict(rule=f"rho_present = {Q_RHO} quantile of presence on A_ovr-seed-0 reconstructions of mcal3 {CAL[0]}..{CAL[1] - 1}",
             readout="glyph-fit v2.1 (simevents.py)", tol_fit=SE.TOL_FIT, delta_blend=SE.DELTA_BLEND)
    # 1. calibration
    idx = np.arange(*CAL)
    rc = recon(tok, pool.frames[idx])
    e = fit(pool, idx, rc)
    rho = float(np.quantile(e["presence"], Q_RHO))
    R.update(rho_present=rho, cal_n=len(idx), cal_acc_raw=float((e["cls"] == pool.true_class[idx]).mean()),
             cal_reasons=np.bincount(e["reason"], minlength=5).tolist())
    job.tick(force=True); print("rho", rho, flush=True)
    # 2. held-out reconstructions (G7 event + identity) and true frames
    idx = np.arange(*HELD)
    rh = recon(tok, pool.frames[idx])
    c, rs = apply_rho(fit(pool, idx, rh), rho)
    R["held_recon"] = dict(n=len(idx), acc=float((c == pool.true_class[idx]).mean()), reasons=np.bincount(rs, minlength=5).tolist())
    c, rs = apply_rho(fit(pool, idx, pool.frames[idx, 5:].float()), rho)
    R["held_true"] = dict(n=len(idx), acc=float((c == pool.true_class[idx]).mean()), reasons=np.bincount(rs, minlength=5).tolist())
    ia, ia_far, n_id = identity_acc(pool, idx, rh)
    R["identity_recon"] = dict(acc=ia, acc_apart16=ia_far, n_items=n_id, n_videos=len(idx))
    job.tick(force=True); print("held", R["held_recon"], R["held_true"], R["identity_recon"], flush=True)
    # 3. development contexts (reported only)
    idx = np.arange(*DEVEL)
    c, rs = apply_rho(fit(pool, idx, recon(tok, pool.frames[idx])), rho)
    R["devel_recon"] = dict(n=len(idx), acc=float((c == pool.true_class[idx]).mean()), reasons=np.bincount(rs, minlength=5).tolist())
    # 4. corner and rapid pools
    for mode in ("corner", "rapid"):
        pm = SE.mcal3(256, mode)
        idx = np.arange(256)
        for src, fr in (("true", pm.frames[idx, 5:].float()), ("recon", recon(tok, pm.frames[idx]))):
            c, rs = apply_rho(fit(pm, idx, fr), rho)
            R[f"{mode}_{src}"] = dict(n=256, acc=float((c == pm.true_class[idx]).mean()), reasons=np.bincount(rs, minlength=5).tolist())
        job.tick(force=True); print(mode, R[f"{mode}_true"], R[f"{mode}_recon"], flush=True)
    # 5. held-out degradations
    idx = np.arange(*HELD_DEG)
    deg = {}
    for kind in SE.LEGAL_KINDS + SE.INVALID_KINDS:
        fr, legal = SE.degrade(pool, idx, kind, seed=17)
        c, rs = apply_rho(fit(pool, idx, fr), rho)
        if legal:
            deg[kind] = dict(kind="legal", acc=float((c == pool.true_class[idx]).mean()), n=len(idx))
        else:
            deg[kind] = dict(kind="invalid", false_valid=float((c >= 0).mean()), n=len(idx))
        deg[kind]["reasons"] = np.bincount(rs, minlength=5).tolist()
        job.tick(force=True); print(kind, deg[kind], flush=True)
    R["degraded"] = deg
    g = G.decide(G.readout_gate, R["held_recon"]["acc"], ia, R["held_recon"]["n"], len(np.arange(*HELD)),
                 degraded={k: {kk: v for kk, v in d.items() if kk != "reasons"} for k, d in deg.items()})
    R["G7"] = g
    R["sec"] = round(time.time() - t0, 1)
    json.dump(R, open(OUT + ".tmp", "w", encoding="utf-8"), indent=1, default=float)
    os.replace(OUT + ".tmp", OUT)
    job.close()
    print("G7", g["pass"], g.get("reason"), flush=True)
    sys.exit(0 if g["pass"] else 5)


if __name__ == "__main__":
    main()
