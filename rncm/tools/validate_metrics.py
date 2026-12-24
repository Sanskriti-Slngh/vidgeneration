"""Validate ILL and IDN (rncm/tools/metrics.py) on simulator videos with injected faults, using the real tracker
(ncm_mac locator + track, on CPU). Metric-calibration pool only (splits.SEEDS['metric_cal']); no model is involved.

Protocol: thresholds are calibrated on the first half of the contexts (legal videos only), then false-alarm and
detection rates are measured on the second half. Writes rncm/results/metric_validation.json.

usage: CUDA_VISIBLE_DEVICES=-1 python rncm/tools/validate_metrics.py [n_contexts]
"""
import json, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "ncm_bidir")); import paths  # noqa: F401,E402  (ncm_mac/src + torchvision shim)
sys.path.insert(0, HERE)
import diversity  # noqa: E402
import probe  # noqa: E402
from data import load_digits  # noqa: E402
import metrics as M  # noqa: E402
import splits  # noqa: E402

LIM = 31
WINDOWS = (1, 2)


CACHE = os.path.join(os.path.dirname(HERE), "runs", "metric_validation_cache")
_calls = dict(n=0)


@torch.no_grad()
def _cached_net(net, frames, tag, bs=128):
    """Run a CPU conv net batch by batch, caching every batch on disk (torch's CPU conv crashes intermittently on this
    VM; run_retry.py restarts the deterministic script, which then resumes from the cache)."""
    _calls["n"] += 1
    os.makedirs(CACHE, exist_ok=True)
    f = frames.reshape(-1, 64, 64)
    out = []
    for j, a in enumerate(range(0, len(f), bs)):
        path = os.path.join(CACHE, f"{tag}_{_calls['n']:03d}_{j:04d}.pt")
        if os.path.exists(path):
            out.append(torch.load(path))
            continue
        y = net(f[a:a + bs].float().contiguous()).float()
        torch.save(y, path)
        out.append(y)
    return torch.cat(out)


def detect(frames, loc):
    n, T = frames.shape[:2]
    return _cached_net(loc, frames, "loc").view(n, T, 2, 2)


def old_identity(net, frames, labels):
    pairs = torch.tensor(probe.PAIRS)
    p = pairs[_cached_net(net, frames, "cls").argmax(-1)]
    same = ((p == labels).sum(-1)).maximum((p == labels.flip(-1)).sum(-1))
    return same.float() / 2


TRACK = dict(fn=None)


def tracked(frames, start, loc, graphs):
    return M.track_legal(detect(frames, loc), start, graphs)


def main(n=512, seed=0):
    torch.set_num_threads(1)  # multi-threaded CPU convs crash intermittently (access violation) on this VM
    diversity.SEEDS["rncm_metric_cal"] = splits.seed("metric_cal")
    tr = probe.Truth("rncm_metric_cal", n, m=1)
    _, loc = probe.load_probe()
    rng = np.random.default_rng(seed)
    pos0 = tr.pos[:, 0].clone()                       # n, T, 2, 2 true positions of the recorded future
    glyphs = tr.glyphs                                 # n, 2, 32, 32
    frames0 = tr.video.float()                         # n, T, 64, 64
    start = pos0[:, 0]
    half = np.arange(n) < n // 2
    out = dict(pool="metric_cal", seed=splits.seed("metric_cal"), n_contexts=n)

    # exactness on true positions
    ill_true, b_true = M.illegal_videos(pos0[:, None].numpy(), tr.graphs, tol=1e-6)
    out["true_positions_max_bottleneck_px"] = float(b_true.max())

    # tracker on legal videos
    raw0 = detect(frames0, loc)
    tpos = M.track_legal(raw0, start, tr.graphs)
    tcv = M.track_cv(raw0, start)
    qs = lambda e: {q: round(float(torch.quantile(e.flatten(), q)), 3) for q in (0.5, 0.9, 0.99, 0.999)}
    out["tracker_error_px"] = dict(
        unordered_detection=qs(torch.minimum((raw0 - pos0).norm(dim=-1).sum(-1), (raw0 - pos0.flip(2)).norm(dim=-1).sum(-1)) / 2),
        probe_track_ordered=qs((probe.track(raw0, start) - pos0).norm(dim=-1)),
        track_cv_ordered=qs((tcv - pos0).norm(dim=-1)),
        track_legal_ordered=qs((tpos - pos0).norm(dim=-1)))
    out["order_errors_share_of_frames"] = dict(
        probe_track=round(float(((probe.track(raw0, start) - pos0).norm(dim=-1).max(-1).values > 6).float().mean()), 4),
        track_cv=round(float(((tcv - pos0).norm(dim=-1).max(-1).values > 6).float().mean()), 4),
        track_legal=round(float(((tpos - pos0).norm(dim=-1).max(-1).values > 6).float().mean()), 4))
    tols = {}
    for w in WINDOWS:
        _, b_leg = M.illegal_videos(raw0[:, None].numpy(), tr.graphs, tol=0, w=w)
        b_leg = b_leg[:, 0]
        tols[w] = float(np.quantile(b_leg[half], 0.99))
        out[f"w{w}_tol_ill_px"] = round(tols[w], 3)
        out[f"w{w}_ILL_false_alarm_heldout"] = round(float((b_leg[~half] > tols[w]).mean()), 4)
    m_swap, f_lost = M.calibrate_identity(frames0[half], tpos[half], glyphs[half])
    out["identity_thresholds"] = dict(m_swap=round(m_swap, 4), f_lost=round(f_lost, 4))
    idf = M.identity_failures(frames0[~half], tpos[~half], glyphs[~half], m_swap, f_lost)
    out["IDN_false_alarm_heldout"] = round(float(idf["fail"].float().sum() / idf["determinable"].float().sum()), 4)
    out["identity_determinable_share"] = round(float(idf["determinable"].float().mean()), 3)
    fs, fl = M.calibrate_identity_fit(frames0[half], tpos[half], glyphs[half])
    out["identity_fit_thresholds"] = dict(m_swap=round(fs, 4), f_lost=round(fl, 4))
    idf2 = M.identity_failures_fit(frames0[~half], tpos[~half], glyphs[~half], fs, fl)
    out["IDN_fit_false_alarm_heldout"] = round(float(idf2["fail"].float().sum() / idf2["determinable"].float().sum()), 4)
    out["identity_fit_determinable_share"] = round(float(idf2["determinable"].float().mean()), 3)

    # faults, on the held-out half
    idx = np.flatnonzero(~half)
    t0 = torch.as_tensor(rng.integers(2, 8, size=len(idx)))
    dg = torch.as_tensor(rng.integers(0, 2, size=len(idx)))
    P = pos0[idx].clone()
    T = P.shape[1]
    after = (torch.arange(T)[None] >= t0[:, None])  # m, T
    centre_sign = torch.where(P[torch.arange(len(idx)), 0, dg, 0] < 16, 1.0, -1.0)

    def with_digit(newpos_digit):
        Q = P.clone()
        Q[torch.arange(len(idx)), :, dg] = newpos_digit
        return Q.clamp(0, LIM)

    def render(Q, G=None):
        G = glyphs[idx] if G is None else G
        return probe.render(G, Q.round().long()).float()

    faults = {}
    own = P[torch.arange(len(idx)), :, dg]  # m, T, 2
    for mag in (1, 2, 4, 8):
        shift = torch.zeros_like(own); shift[..., 0] = mag * centre_sign[:, None]
        faults[f"teleport_{mag}px"] = with_digit(own + shift * after[..., None])
    for dv in (1, 2, 4):
        k = (torch.arange(T)[None] - t0[:, None] + 1).clamp(min=0).float()
        shift = torch.zeros_like(own); shift[..., 0] = dv * centre_sign[:, None, None].squeeze(-1) * k
        faults[f"midair_dv{dv}"] = with_digit(own + shift)
    frozen = own.clone()
    frozen[after] = own[torch.arange(len(idx)), (t0 - 1)].repeat_interleave(after.sum(1), 0)
    moving = (own[:, -1] - own[:, 0]).abs().sum(-1) > 0
    faults["freeze"] = with_digit(frozen)

    res = {}
    for name, Q in faults.items():
        fr = render(Q)
        dq = detect(fr, loc)[:, None].numpy()
        ill = {w: M.illegal_videos(dq, [tr.graphs[i] for i in idx], tols[w], w=w)[0] for w in WINDOWS}
        # ground truth: is the injected trajectory itself illegal (ordered bottleneck on the true positions > 0.5 px)?
        # ground truth: how far is the injected trajectory itself from every legal one (exact positions, same rule)?
        _, true_b = M.illegal_videos(Q[:, None].numpy(), [tr.graphs[i] for i in idx], tol=0, w=2)
        true_b = true_b[:, 0]
        ok = (moving.numpy() if name == "freeze" else np.ones(len(idx), bool))
        r = dict(true_dist_px_quantiles=[round(float(v), 2) for v in np.quantile(true_b[ok], (0.1, 0.5, 0.9))])
        T2 = tols[2]
        for lo, hi, lab in ((0.5, T2, "below_tol"), (T2, 2 * T2, "tol_to_2tol"), (2 * T2, 1e9, "above_2tol")):
            sel = ok & (true_b >= lo) & (true_b < hi)
            r[f"n_{lab}"] = int(sel.sum())
            for w in WINDOWS:
                r[f"w{w}_detected_{lab}"] = round(float(ill[w][sel, 0].mean()), 3) if sel.any() else None
        res[name] = r
    # identity faults
    G = glyphs[idx].clone()
    Gswap = G.flip(1)
    fr = render(P) * 0
    a = after[..., None, None].float()
    fr = (probe.render(G, P.round().long()) * (1 - a) + probe.render(Gswap, P.round().long()) * a).float()
    gi = [tr.graphs[i] for i in idx]
    tq = tracked(fr, P[:, 0], loc, gi)
    f = M.identity_failures(fr, tq, G, m_swap, f_lost)
    det = f["determinable"]
    res["identity_swap"] = dict(detected=round(float(f["fail"][det].float().mean()), 3), as_swap=round(float(f["swap"][det].float().mean()), 3))
    f2 = M.identity_failures_fit(fr, tq, G, fs, fl)
    res["identity_swap"]["fit_detected"] = round(float(f2["fail"][f2["determinable"]].float().mean()), 3)
    res["identity_swap"]["fit_as_swap"] = round(float(f2["swap"][f2["determinable"]].float().mean()), 3)
    # old metric on the same swapped videos: the unordered class-pair classifier
    net, _ = probe.load_probe()
    old = old_identity(net, fr, tr.labels[idx][:, None].expand(-1, T, -1).reshape(-1, 2)).view(len(idx), T)
    res["identity_swap"]["old_probe_identity_mean"] = round(float(old.mean()), 3)
    old0 = old_identity(net, frames0[idx], tr.labels[idx][:, None].expand(-1, T, -1).reshape(-1, 2)).view(len(idx), T)
    res["identity_swap"]["old_probe_identity_mean_on_unswapped"] = round(float(old0.mean()), 3)
    # morph: digit dg becomes a different MNIST digit from t0 on
    digits = load_digits(train=False)
    other = torch.as_tensor(digits[rng.integers(0, len(digits), size=len(idx))].astype(np.float32) / 255.0)
    Gm = G.clone(); Gm[torch.arange(len(idx)), dg] = other
    fr = (probe.render(G, P.round().long()) * (1 - a) + probe.render(Gm, P.round().long()) * a).float()
    tq = tracked(fr, P[:, 0], loc, gi)
    f = M.identity_failures(fr, tq, G, m_swap, f_lost)
    det = f["determinable"]
    res["identity_morph"] = dict(detected=round(float(f["fail"][det].float().mean()), 3))
    f2 = M.identity_failures_fit(fr, tq, G, fs, fl)
    res["identity_morph"]["fit_detected"] = round(float(f2["fail"][f2["determinable"]].float().mean()), 3)
    out["faults"] = res
    os.makedirs(os.path.join(os.path.dirname(HERE), "results"), exist_ok=True)
    with open(os.path.join(os.path.dirname(HERE), "results", "metric_validation.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 512)
