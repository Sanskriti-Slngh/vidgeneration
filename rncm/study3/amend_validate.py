"""Validation of readout v3 (proposed amendment S3-A) on CALIBRATION data only: mcal3 contexts 1024..1279 (used by no
earlier fit: rho used 0..1023, G7 held-out 1280..2047). No generator output is read.

Part A (GPU, ledger job, small): A_ovr reconstructions and true frames of the 256 contexts, and pixel-space perturbations
  of the recorded videos (rendered position jitter 1 / 2 / 3 px, blur, contrast + noise, identity swap, missing target,
  teleport, early bounce, frozen, rebounce, blend), locator detection, two trackers (legal graph, constant velocity).
  -> threshold rule for T_PRE / T_LIN (0.995 quantile on reconstructions, a-priori floors 2.5 / 1.0 px), broad-class
  accuracy on legal kinds, flagged rate on invalid kinds.
Part B (CPU): synthetic generators in position space from the simulator's 36 cell paths per context, with KNOWN
  coordination (future keyed by S, by R, half / half, collapsed, consistent pre-contact error keyed by S) under jitter,
  identity swaps, timing errors, missing objects and impossible motion -> the statistics' operating characteristics.
-> results/s3/amend/readout_v3_validation.json.  usage: python study3/amend_validate.py [A|B|both]
"""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simevents as SE  # noqa: E402
import traj3 as T  # noqa: E402

RNCM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RNCM, "tools"))
import metrics as M  # noqa: E402

IDX = np.arange(1024, 1280)
CACHE = os.path.join(RNCM, "runs", "s3", "amend_cache", "validation"); os.makedirs(CACHE, exist_ok=True)
OUT = os.path.join(RNCM, "results", "s3", "amend", "readout_v3_validation.json")
LEGAL_KINDS = ("true", "recon", "jitter1", "jitter2", "jitter3", "blur", "contrast_noise", "identity_swap")
INVALID_KINDS = ("missing_target", "teleport", "early_bounce", "frozen", "rebounce", "blend")
FLOOR_PRE, FLOOR_LIN = 2.5, 1.0


def render_jitter(pool, idx, sigma, seed):
    rng = np.random.default_rng(seed)
    P = pool.pos[idx, 1:].clone().float()
    d = torch.as_tensor(pool.target[idx]).long()
    noise = torch.as_tensor(rng.normal(0, sigma, (len(idx), 10, 2)), dtype=torch.float32)
    P[torch.arange(len(idx)), :, d] += noise
    P = P.clamp(0, SE.LIM - 1)
    return M._render(pool.glyphs[idx], P.round()).clamp(0, 1)


def render_identity_swap(pool, idx):
    """the target is drawn with the OTHER digit's glyph from frame t*+1 on (positions unchanged)."""
    fr = pool.frames[idx, 5:].float().clone()
    gl = pool.glyphs[idx].clone()
    for r, i in enumerate(idx):
        d = int(pool.target[i])
        g2 = gl[r:r + 1].clone(); g2[0, d] = gl[r, 1 - d]
        alt = M._render(g2, pool.pos[i:i + 1, 1:].float().round()).clamp(0, 1)[0]
        a = int(pool.t_star[i]) - 5
        fr[r, a + 1:] = alt[a + 1:]
    return fr


def tracks(pool, idx, det, method):
    n = len(idx)
    raw = torch.cat([pool.pos[idx, 0][:, None].float(), det.float()], 1)          # n, 11, 2, 2
    start = pool.pos[idx, 0].float()
    if method == "cv":
        return M.track_cv(raw, start).numpy()
    return M.track_legal(raw, start, [pool.graphs[i] for i in idx]).numpy()


def part_a():
    import s3common as C  # first: selects the Study 3 ledger
    import ledger
    p = os.path.join(CACHE, "partA.npz")
    if os.path.exists(p):
        return dict(np.load(p, allow_pickle=True))
    job = ledger.Job("S3-A readout v3 validation (calibration data)", mem_gib=C.MEM_EVAL)
    pool = SE.mcal3(2048, "primary")
    tok = C.load_tok("A_ovr")
    out = {}
    for kind in LEGAL_KINDS + INVALID_KINDS:
        if kind == "true":
            fr = pool.frames[IDX, 5:].float()
        elif kind == "recon":
            fr = torch.cat([C.decode(tok, C.encode(tok, pool.frames[IDX[j:j + 64]])[0]).cpu() for j in range(0, len(IDX), 64)])
        elif kind.startswith("jitter"):
            fr = render_jitter(pool, IDX, float(kind[-1]), seed=11)
        elif kind == "identity_swap":
            fr = render_identity_swap(pool, IDX)
        else:
            fr, _ = SE.degrade(pool, IDX, kind, seed=12)
        det = SE.detect(fr[:, None].float(), "cuda")[:, 0]
        for m in ("legal", "cv"):
            out[f"{kind}__{m}"] = tracks(pool, IDX, det, m)
        job.tick(force=True); print("partA", kind, flush=True)
    np.savez(p, **out)
    job.close()
    return out


def summarize_a(A, pool):
    res = {}
    truth = {}
    for r, i in enumerate(IDX):
        d = int(pool.target[i])
        truth[r] = T.features(pool.pos[i, :, d].numpy().astype(float), pool.ev[i])
    tb = np.array([truth[r]["broad"] for r in range(len(IDX))])
    tv = np.stack([truth[r]["v"] for r in range(len(IDX))])
    F = {}
    for key, tr in A.items():
        fs = [T.features(tr[r, :, int(pool.target[i])], pool.ev[i]) for r, i in enumerate(IDX)]
        F[key] = {k: np.array([f[k] for f in fs]) for k in fs[0]}
    # threshold rule: 0.995 quantile on reconstructions (constant-velocity tracker = the primary tracker), with floors
    rc = F["recon__cv"]
    T_PRE = float(max(FLOOR_PRE, np.quantile(rc["pre_dev"], 0.995)))
    T_LIN = float(max(FLOOR_LIN, np.quantile(rc["lin_res"], 0.995)))
    res["thresholds"] = dict(T_PRE=T_PRE, T_LIN=T_LIN, rule="max(floor, 0.995 quantile on A_ovr reconstructions, cv tracker)",
                             recon_q995_pre=float(np.quantile(rc["pre_dev"], 0.995)), recon_q995_lin=float(np.quantile(rc["lin_res"], 0.995)),
                             floors=[FLOOR_PRE, FLOOR_LIN])
    for key, f in F.items():
        kind, m = key.split("__")
        lg = T.legal(f, T_PRE, T_LIN)
        res[key] = dict(legal_rate=float(lg.mean()), broad_acc=float((f["broad"] == tb).mean()),
                        broad_acc_given_legal=float((f["broad"] == tb)[lg].mean()) if lg.any() else None,
                        v_rmse=float(np.sqrt(((f["v"] - tv) ** 2).sum(-1).mean())),
                        pre_dev_median=float(np.median(f["pre_dev"])), tau_exact=float((f["tau_err"] == 0).mean()),
                        tau_within1=float((np.abs(f["tau_err"]) <= 1).mean()), expected="legal" if kind in LEGAL_KINDS else "invalid")
    return res, T_PRE, T_LIN


# ---------------------------------------------------------------------------------------------------------- part B
GENS = ("coord", "uncoord", "half", "collapse", "consistent_error")


def synth(pool, i, gen, layout, sigma, mix, seed):
    """-> (k, 11, 2) synthetic target paths for context i. layout nested (16 S x 8 R) or coupled (16 x 4)."""
    cp = T.cell_paths(pool, i)                                      # 36, 11, 2, 2
    d = pool.ev[i]["d"]; t = pool.ev[i]["t"]
    if layout == "nested":
        S_ = np.repeat(np.arange(16), 8); R_ = np.arange(128) + 1000
    else:
        q = np.arange(16)
        S_ = np.stack([2 * q, 2 * q, 2 * q + 1, 2 * q + 1], 1).ravel(); R_ = np.stack([2 * q, 2 * q + 1, 2 * q, 2 * q + 1], 1).ravel() + 1000
    key = lambda a: np.random.default_rng([seed, i, int(a)])        # noqa: E731
    cS = np.array([key(s).integers(36) for s in S_]); cR = np.array([key(r).integers(36) for r in R_])
    uR = np.array([key(r + 7_000).random() for r in R_])
    c0 = np.random.default_rng([seed, i, 99]).integers(36)
    cell = dict(coord=cS, uncoord=cR, half=np.where(uR < 0.5, cS, cR), collapse=np.full(len(S_), c0), consistent_error=cR)[gen]
    P = cp[cell][:, :, d].copy()                                     # k, 11, 2
    O = cp[cell][:, :, 1 - d].copy()
    k = len(S_)
    if gen == "consistent_error":                                    # S shifts the whole path consistently (an error)
        off = np.stack([key(s + 50_000).normal(0, 2.0, 2) for s in S_])
        P[:, 1:] += off[:, None]
    for r in range(k):
        g = key(R_[r] + 90_000 + 10 ** 6 * S_[r])
        if mix:
            u = g.random()
            if u < 0.2:                                              # timing error: contact one frame early / late
                sh = 1 if g.random() < 0.5 else -1
                post = P[r, t - 4:].copy()
                if sh == 1:
                    P[r, t - 4 + 1:] = post[:-1]
                else:
                    P[r, t - 4:-1] = post[1:]
            elif u < 0.25:
                P[r, t - 4:] = O[r, t - 4:]                          # missing target: locator finds the other digit
            elif u < 0.30:
                P[r, t - 4 + 2:] += 6.0                              # teleport
            elif u < 0.35:
                P[r, t - 4 + 1:] = P[r, t - 4]                       # frozen
            sw = g.random(11) < 0.05                                 # identity swaps on single frames
            sw[0] = False
            P[r, sw] = O[r, sw]
        P[r, 1:] += g.normal(0, sigma, (10, 2))
    return P


def part_b(T_PRE, T_LIN):
    pool = SE.mcal3(2048, "primary")
    lawv = np.array([T.law(pool, i)["v"].var(0).sum() for i in IDX])
    res = {}
    for sigma in (1.0, 2.0, 3.0):
        for mix in (False, True):
            for gen in GENS:
                tag = f"{gen}_sigma{sigma:g}{'_mix' if mix else ''}"
                cp = os.path.join(CACHE, f"B_{tag}.npz")
                if os.path.exists(cp):
                    z = dict(np.load(cp)); res[tag] = json.loads(str(z["j"])); continue
                fn, fc = [], []
                for i in IDX:
                    fn.append(T.features(synth(pool, i, gen, "nested", sigma, mix, 5), pool.ev[i]))
                    fc.append(T.features(synth(pool, i, gen, "coupled", sigma, mix, 6), pool.ev[i]))
                vn = np.stack([f["v"] for f in fn]); vc = np.stack([f["v"] for f in fc])
                s = T.nested_stats(vn); c = T.coupled_stats(vc)
                cb = T.coupled_stats(np.eye(6)[np.stack([f["broad"] for f in fc])])
                lg = np.stack([T.legal(f, T_PRE, T_LIN) for f in fc])
                a, b = T.coupled_flags(lg)
                r = dict(between_over_law=T.boot_ratio(s["between"], lawv), within_over_law=T.boot_ratio(s["within"], lawv),
                         total_over_law=T.boot_ratio(s["total"], lawv), between_share=T.boot_ratio(s["between"], s["total"]),
                         dS_over_2law=T.boot_ratio(c["dS"], 2 * lawv), dR_over_2law=T.boot_ratio(c["dR"], 2 * lawv),
                         dS_share=T.boot_ratio(c["dS"], c["dS"] + c["dR"]),
                         broad_change_S=float(cb["dS"].mean() / 2), broad_change_R=float(cb["dR"].mean() / 2),
                         legal_rate=float(lg.mean()), legal_after_S_change_given_legal=float((a & b).sum() / max(a.sum(), 1)))
                np.savez(cp, j=json.dumps(r)); res[tag] = r
                print("partB", tag, round(r["dS_over_2law"][0], 3), round(r["dR_over_2law"][0], 3), flush=True)
    return res


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "both"
    out = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    out.update(status="calibration data only (mcal3 1024..1279); proposed amendment S3-A; no generator output read")
    pool = SE.mcal3(2048, "primary")
    if what in ("A", "both"):
        A = part_a()
        out["A"], T_PRE, T_LIN = summarize_a(A, pool)
    else:
        T_PRE, T_LIN = out["A"]["thresholds"]["T_PRE"], out["A"]["thresholds"]["T_LIN"]
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    if what in ("B", "both"):
        out["B"] = part_b(T_PRE, T_LIN)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    print("written", OUT)


if __name__ == "__main__":
    main()
