"""EXPLORATORY audit of G-HIER s40 (already observed; nothing here is confirmatory) for the proposed amendment S3-A.
CPU only, from the stored Phase 3 outputs (runs/s3/eval/<name>/{nested,coupled}.pt); every step cached (native crashes).

  1. decomposition of the 9.4% (tracked positions, pre + window at 1.5 px) vs 1.7% (glyph-fit readout) valid rates
  2. tracker sensitivity: legal-graph tracking (stored) vs constant-velocity (no graph) vs nearest-previous assignment
  3. separated measurements: target pre-contact vs post-contact, absolute vs normalized, appearance, aggregate
  4. coupled design: change when only S (coarse) vs only R (fine) randomness changes; validity preserved
-> results/s3/amend/audit_<name>.json.   usage: python study3/amend_audit.py [--name GHIER_s40]
"""
import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simevents as SE  # noqa: E402
import traj3 as T  # noqa: E402

RNCM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RNCM, "tools"))
import metrics as M  # noqa: E402

TOLS = (1.5, 2.5, 3.5)


def cached(path, fn):
    if os.path.exists(path):
        return dict(np.load(path, allow_pickle=True))
    out = fn()
    np.savez(path + ".tmp.npz", **out); os.replace(path + ".tmp.npz", path)
    return out


def track_nearest(raw, start):
    """raw (S, T, 2, 2) unordered, start (S, 2, 2) -> order each frame by distance to the previous assigned positions."""
    raw = torch.as_tensor(raw).float()
    out = torch.empty_like(raw)
    prev = torch.as_tensor(start).float()
    for t in range(raw.shape[1]):
        a, b = raw[:, t], raw[:, t].flip(1)
        ca = (a - prev).norm(dim=-1).sum(-1); cb = (b - prev).norm(dim=-1).sum(-1)
        cur = torch.where((ca <= cb)[:, None, None], a, b)
        out[:, t] = cur; prev = cur
    return out


def alt_tracks(pool, det, method):
    n, k = det.shape[:2]
    p4 = pool.pos[:n, 0][:, None, None].expand(-1, k, -1, -1, -1).float()
    raw = torch.cat([p4, det.float()], 2).reshape(n * k, 11, 2, 2)
    start = pool.pos[:n, 0][:, None].expand(-1, k, -1, -1).reshape(-1, 2, 2).float()
    tr = M.track_cv(raw, start) if method == "cv" else track_nearest(raw, start)
    return tr.view(n, k, 11, 2, 2).numpy()


def target_paths(pool, tracked):
    n = tracked.shape[0]
    return np.stack([tracked[i, :, :, int(pool.target[i])] for i in range(n)])      # n, k, 11, 2


def feats(pool, tp):
    keys = ("v", "broad", "pre_dev", "pre_dev_mean", "lin_res", "tau_err")
    out = {k: [] for k in keys}
    for i in range(tp.shape[0]):
        f = T.features(tp[i], pool.ev[i])
        for k in keys:
            out[k].append(f[k])
    return {k: np.stack(v) for k, v in out.items()}


def decomposition(pool, r, tp):
    """sequential acceptance on tracked positions vs the glyph-fit reasons."""
    n, k = tp.shape[:2]
    pre = np.zeros((n, k)); win = np.zeros((n, k)); winc = np.zeros((n, k))
    for i in range(n):
        ev = pool.ev[i]; off = ev["t"] - 4; p = tp[i]
        pre[i] = np.linalg.norm(p[:, 1:off + 1] - ev["pre"][None], axis=-1).max(1)
        b = np.full(k, np.inf); bc = np.full(k, np.inf)
        for cl in ev["classes"]:
            e = np.linalg.norm(p[:, off + 1:off + 1 + cl["L"]] - cl["sig"][None], axis=-1).max(1)
            ec = e
            if cl.get("Lc", 0):
                ec = np.maximum(e, np.linalg.norm(p[:, off + 1 + SE.W:off + 1 + SE.W + cl["Lc"]] - cl["cont"][None], axis=-1).max(1))
            b = np.minimum(b, e); bc = np.minimum(bc, ec)
        win[i], winc[i] = b, bc
    reason = r["ev_reason"]
    pres_ok = r["ev_presence"] >= SE.load_calibration_fit()
    rho_reason = np.where((reason == 0) & ~pres_ok, 3, reason)
    blend_reason = rho_reason                                               # blend already in ev_reason (reason 4)
    out = {}
    for tol in TOLS:
        a = pre <= tol; b = win <= tol; c = winc <= tol
        out[str(tol)] = dict(tracked_pre=float(a.mean()), tracked_window=float(b.mean()), tracked_pre_and_window=float((a & b).mean()),
                             tracked_pre_window_continuation=float((a & c).mean()))
    a = (pre <= 1.5) & (winc <= 1.5)
    g = blend_reason == 0
    out["glyph_fit_valid"] = float(g.mean())
    out["glyph_fit_reasons"] = {str(x): float((blend_reason == x).mean()) for x in range(5)}
    out["crosstab_tracked_strict_vs_glyph"] = dict(both_valid=float((a & g).mean()), tracked_only=float((a & ~g).mean()),
                                                    glyph_only=float((~a & g).mean()), neither=float((~a & ~g).mean()))
    # of the tracked-strict-valid samples, which glyph-fit reason rejects them
    out["tracked_strict_valid_by_glyph_reason"] = {str(x): float(((blend_reason == x) & a).sum() / max(a.sum(), 1)) for x in range(5)}
    return out


def nested_block(pool, tp_all, r, f, law_var, label):
    """separated nested statistics for one tracker."""
    n = tp_all.shape[0]
    out = {}
    # target post-contact velocity (absolute px^2/frame^2 and normalized by the true law's variance)
    s = T.nested_stats(f["v"])
    out["post_velocity"] = dict(
        between_abs=T.boot_mean(s["between"]), within_abs=T.boot_mean(s["within"]), total_abs=T.boot_mean(s["total"]),
        law_var=float(law_var.mean()),
        between_over_law=T.boot_ratio(s["between"], law_var), within_over_law=T.boot_ratio(s["within"], law_var),
        total_over_law=T.boot_ratio(s["total"], law_var), between_share=T.boot_ratio(s["between"], s["total"]))
    # target pre-contact positions (deterministic given the context): spread and absolute error
    pre_x = []
    for i in range(n):
        off = pool.ev[i]["t"] - 4
        pre_x.append(tp_all[i, :, 1:off + 1].reshape(tp_all.shape[1], -1))
    sp = [T.nested_stats(x[None]) for x in pre_x]
    nf = np.array([x.shape[1] / 2 for x in pre_x])
    pb = np.array([q["between"][0] for q in sp]) / nf; pw = np.array([q["within"][0] for q in sp]) / nf
    pt = np.array([q["total"][0] for q in sp]) / nf
    out["pre_contact_positions_per_frame"] = dict(between_abs=T.boot_mean(pb), within_abs=T.boot_mean(pw), total_abs=T.boot_mean(pt),
                                                  between_share=T.boot_ratio(pb, pt))
    out["pre_contact_abs_error_px"] = dict(max_median=float(np.median(f["pre_dev"])), mean_median=float(np.median(f["pre_dev_mean"])),
                                           max_q=np.quantile(f["pre_dev"], [0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist(),
                                           mean_of_mean=T.boot_mean(f["pre_dev_mean"].mean(1)))
    # S-explained part of the pre-contact ERROR (consistent errors): between-S share of the per-sample mean deviation
    se = T.nested_stats(f["pre_dev_mean"][..., None])
    out["pre_contact_error_between_share"] = T.boot_ratio(se["between"], se["total"])
    # aggregate two-digit trajectory (the 0.787 statistic: both digits, frames 5..14)
    agg = tp_all if tp_all.ndim == 4 else None
    return out


def aggregate_share(tracked):
    n, k = tracked.shape[:2]
    x = tracked[:, :, 1:].reshape(n, k, -1)
    s = T.nested_stats(x)
    return T.boot_ratio(s["between"], s["total"])


def appearance(r, pool, nested=True):
    app = r["app"].float().numpy()                                          # n, k, 2, 64
    n = app.shape[0]
    tgt = np.stack([app[i, :, int(pool.target[i])] for i in range(n)]); oth = np.stack([app[i, :, 1 - int(pool.target[i])] for i in range(n)])
    if nested:
        a, b = T.nested_stats(tgt), T.nested_stats(oth)
        return dict(target=dict(between_share=T.boot_ratio(a["between"], a["total"]), total_abs=T.boot_mean(a["total"])),
                    other=dict(between_share=T.boot_ratio(b["between"], b["total"]), total_abs=T.boot_mean(b["total"])))
    a, b = T.coupled_stats(tgt), T.coupled_stats(oth)
    return dict(target=dict(dS=T.boot_mean(a["dS"]), dR=T.boot_mean(a["dR"]), dS_share=T.boot_ratio(a["dS"], a["dS"] + a["dR"])),
                other=dict(dS=T.boot_mean(b["dS"]), dR=T.boot_mean(b["dR"]), dS_share=T.boot_ratio(b["dS"], b["dS"] + b["dR"])))


def coupled_block(pool, tp, f, law_var):
    out = {}
    c = T.coupled_stats(f["v"])
    out["post_velocity"] = dict(dS_abs=T.boot_mean(c["dS"]), dR_abs=T.boot_mean(c["dR"]),
                                dS_over_2law=T.boot_ratio(c["dS"], 2 * law_var), dR_over_2law=T.boot_ratio(c["dR"], 2 * law_var),
                                dS_share=T.boot_ratio(c["dS"], c["dS"] + c["dR"]))
    pre = []
    for i in range(tp.shape[0]):
        off = pool.ev[i]["t"] - 4
        x = tp[i, :, 1:off + 1].reshape(tp.shape[1], -1)
        q = T.coupled_stats(x[None]); pre.append([q["dS"][0] / (x.shape[1] / 2), q["dR"][0] / (x.shape[1] / 2)])
    pre = np.array(pre)
    out["pre_contact_per_frame"] = dict(dS_abs=T.boot_mean(pre[:, 0]), dR_abs=T.boot_mean(pre[:, 1]))
    cb = T.coupled_stats(np.eye(6)[f["broad"]])
    out["broad_class_change_rate"] = dict(S_only=T.boot_mean(cb["dS"] / 2), R_only=T.boot_mean(cb["dR"] / 2))
    for tol in TOLS:
        lg = T.legal(f, tol, tol)
        a, b = T.coupled_flags(lg)
        out[f"legal_{tol}"] = dict(rate=float(lg.mean()), legal_after_S_change_given_legal=float((a & b).sum() / max(a.sum(), 1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="GHIER_s40")
    a = ap.parse_args()
    d = os.path.join(RNCM, "runs", "s3", "eval", a.name)
    cdir = os.path.join(RNCM, "runs", "s3", "amend_cache", a.name); os.makedirs(cdir, exist_ok=True)
    od = os.path.join(RNCM, "results", "s3", "amend"); os.makedirs(od, exist_ok=True)
    SE.load_calibration_fit()
    pool = SE.dev3ev(512)
    law_var = []
    lawf = cached(os.path.join(cdir, "law.npz"), lambda: dict(v=np.stack([T.law(pool, i)["v"] for i in range(256)]),
                                                               broad=np.stack([T.law(pool, i)["broad"] for i in range(256)])))
    law_var = lawf["v"].var(1).sum(-1)                                      # n (population variance over the 36 cells)
    res = dict(name=a.name, status="EXPLORATORY (G-HIER s40 Phase 3 outputs already observed); proposed amendment S3-A",
               readout="v3 continuous (study3/traj3.py)", law_var_mean=float(law_var.mean()))
    for item in ("nested", "coupled"):
        r = torch.load(os.path.join(d, f"{item}.pt"), weights_only=False)
        trk = {"legal": np.asarray(r["tracked"])}
        for m in ("cv", "nearest"):
            trk[m] = cached(os.path.join(cdir, f"{item}_trk_{m}.npz"), lambda m=m: dict(t=alt_tracks(pool, r["det"], m)))["t"]
        blk = {}
        for m, tr in trk.items():
            tp = target_paths(pool, tr)
            f = cached(os.path.join(cdir, f"{item}_feat_{m}.npz"), lambda tp=tp: feats(pool, tp))
            if item == "nested":
                b = nested_block(pool, tp, r, f, law_var, m)
                b["aggregate_two_digit_between_share"] = aggregate_share(tr)
                b["broad_class_law"] = dict(gen=np.bincount(f["broad"].ravel(), minlength=6).tolist(),
                                            excess_tv_vs_law=float(0.5 * np.abs(np.bincount(f["broad"].ravel(), minlength=6) / f["broad"].size - 1 / 6).sum()))
                b["timing_error_dist"] = {str(x): float((f["tau_err"] == x).mean()) for x in range(-2, 3)}
                b["lin_res_q"] = np.quantile(f["lin_res"], [0.25, 0.5, 0.75, 0.9]).round(3).tolist()
                for tol in TOLS:
                    b[f"legal_rate_{tol}"] = float(T.legal(f, tol, tol).mean())
                if m == "legal":
                    b["decomposition"] = decomposition(pool, r, tp)
            else:
                b = coupled_block(pool, tp, f, law_var)
            blk[m] = b
        # identity-assignment agreement between trackers (frames 5..14, per frame)
        same = lambda x, y: float((np.abs(x[:, :, 1:] - y[:, :, 1:]).sum((-1, -2)) < 1e-3).mean())
        blk["tracker_frame_agreement"] = dict(legal_vs_cv=same(trk["legal"], trk["cv"]), legal_vs_nearest=same(trk["legal"], trk["nearest"]))
        res[item] = blk
        res[item]["appearance"] = appearance(r, pool, nested=(item == "nested"))
    p = os.path.join(od, f"audit_{a.name}.json")
    json.dump(res, open(p, "w", encoding="utf-8"), indent=1)
    print("cuda initialized (must be False):", torch.cuda.is_initialized())


if __name__ == "__main__":
    main()
