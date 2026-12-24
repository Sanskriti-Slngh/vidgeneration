"""Study-1 metrics on generated futures (EXPERIMENT_ROADMAP.md 0.2), with the thresholds frozen in prereg/E0.md.

Geometry: EvalSet's 11-layer graphs (frame 4, the last context frame, plus the 10 generated frames). Frame 4's true
positions are prepended to the detections, so tracking and legality start from what the context shows.

  detect()   GPU: locator detections of generated frames (n, k, 10, 2, 2)
  score()    CPU: per-context ILL, IDN (fit), DET, and with k > 1 COV / PREC, returned as arrays for paired bootstraps
"""
import os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "tools"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "ncm_bidir")); import paths  # noqa: F401,E402
import metrics as M  # noqa: E402
import probe  # noqa: E402

TOL_ILL = 4.361          # w = 2 windowed minimax, metric_cal (results/metric_validation.json)
ID_SWAP, ID_LOST = -0.0618, 0.5378
EPS_COV = 4.361
_LOC = {}


def locator():
    if "loc" not in _LOC:
        _LOC["loc"] = probe.load_probe()[1]
    return _LOC["loc"]


@torch.no_grad()
def detect(frames, bs=2048):
    """frames (n, k, 10, 64, 64) float in [0, 1] (any device) -> (n, k, 10, 2, 2) on CPU."""
    n, k, T = frames.shape[:3]
    f = frames.reshape(-1, 64, 64)
    loc = locator()
    out = [loc(f[i:i + bs].cuda().float()).float().cpu() for i in range(0, len(f), bs)]
    return torch.cat(out).view(n, k, T, 2, 2)


def with_frame4(det, ev, idx):
    """prepend the true frame-4 positions: (n, k, 10, 2, 2) -> (n, k, 11, 2, 2)."""
    p4 = ev.pos[idx, 0][:, None, None].expand(-1, det.shape[1], -1, -1, -1)
    return torch.cat([p4, det], 2)


def score(det, ev, idx, frames=None, cov=False):
    """det (n, k, 10, 2, 2) detections for contexts idx of EvalSet ev; frames (n, 10, 64, 64) of sample 0 for IDN.
    Returns a dict of per-context numpy arrays (nan where undefined)."""
    n, k = det.shape[:2]
    raw = with_frame4(det, ev, idx)                              # n, k, 11, 2, 2
    graphs = [ev.graphs[i] for i in idx]
    gk = [g for g in graphs for _ in range(k)]
    start = ev.pos[idx, 0][:, None].expand(-1, k, -1, -1).reshape(-1, 2, 2)
    tpos = M.track_legal(raw.reshape(n * k, 11, 2, 2), start, gk).view(n, k, 11, 2, 2)
    ill, worst = M.illegal_videos(raw.numpy(), graphs, TOL_ILL, unordered=True, w=2)
    out = dict(ill=ill.mean(1).astype(float), ill_worst_px=worst.mean(1))
    det_mask = ev.det[idx][:, None, 1:].expand(-1, k, -1, -1)    # determined generated frames, n, k, 10, 2
    err = (tpos[:, :, 1:] - ev.pos[idx][:, None, 1:]).norm(dim=-1)  # n, k, 10, 2
    num = (err * det_mask).sum((1, 2, 3)); den = det_mask.sum((1, 2, 3)).float()
    out["det_px"] = torch.where(den > 0, num / den.clamp_min(1), torch.full_like(num, float("nan"))).numpy()
    if frames is not None:
        f = M.identity_failures_fit(frames.float(), tpos[:, 0, 1:], ev.glyphs[idx], ID_SWAP, ID_LOST)
        d = f["determinable"].numpy()
        out["idn"] = np.where(d, f["fail"].numpy().astype(float), np.nan)
        out["idn_swap"] = np.where(d, f["swap"].numpy().astype(float), np.nan)
        out["idn_lost"] = np.where(d, f["lost"].numpy().astype(float), np.nan)
    if cov:
        refs = ev.refs[idx].numpy().astype(np.float64)
        free = ~ev.det[idx].all((1, 2)).numpy()                   # contexts with some free frame
        tp = tpos.numpy().astype(np.float64)
        dist = np.sqrt(((tp[:, :, None] - refs[:, None]) ** 2).sum(-1).mean((-1, -2)))  # n, k, M
        c = (dist.min(1) <= EPS_COV).mean(1); p = (dist.min(2) <= EPS_COV).mean(1)
        sim = ev.sim_samples[idx].numpy().astype(np.float64)[:, :k]
        ds = np.sqrt(((sim[:, :, None] - refs[:, None]) ** 2).sum(-1).mean((-1, -2)))
        out["cov"] = np.where(free, c, np.nan); out["prec"] = np.where(free, p, np.nan)
        out["cov_ceiling_ctx"] = np.where(free, (ds.min(1) <= EPS_COV).mean(1), np.nan)
        # spread: mean pairwise distance between samples on free frames, model vs simulator
        i, j = np.triu_indices(k, 1)
        fr = (~ev.det[idx][:, 1:]).numpy()                         # n, 10, 2
        sp = lambda a: (np.linalg.norm(a[:, i, 1:] - a[:, j, 1:], axis=-1).mean(1) * fr).sum((1, 2)) / np.maximum(fr.sum((1, 2)), 1)
        out["spread_model"] = np.where(free, sp(tp), np.nan); out["spread_sim"] = np.where(free, sp(sim), np.nan)
    return out


def summarize(per_ctx):
    """Point estimates. COV / ceiling is the ratio of means over free contexts."""
    s = {k: float(np.nanmean(v)) for k, v in per_ctx.items()}
    if "cov" in per_ctx:
        s["cov_over_ceiling"] = float(np.nanmean(per_ctx["cov"]) / np.nanmean(per_ctx["cov_ceiling_ctx"]))
        s["spread_ratio"] = float(np.nanmean(per_ctx["spread_model"]) / np.nanmean(per_ctx["spread_sim"]))
    return s


def paired_boot(a, b, n=10_000, seed=0, ratio_den=None):
    """95% and 90% intervals of mean(a) - mean(b) over contexts where both are defined (paired bootstrap)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    d = a[idx].mean(1) - b[idx].mean(1)
    if ratio_den is not None:
        den = np.asarray(ratio_den, float)[ok]
        d = d / den[idx].mean(1)
        est = (a.mean() - b.mean()) / den.mean()
    else:
        est = a.mean() - b.mean()
    return dict(est=float(est), ci95=[float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
                ci90=[float(np.quantile(d, 0.05)), float(np.quantile(d, 0.95))], n=int(ok.sum()))
