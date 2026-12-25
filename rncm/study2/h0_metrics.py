"""H0 metric validity on degraded simulator videos (prereg/S2.md section 6), mcal2 pool, CPU only.

Futures (frames 5..14) are re-rendered from the known positions and glyphs (render() reproduces the simulator frames
exactly; checked), then degraded:
  appearance only (the video stays legal, identity unchanged): Gaussian blur sigma in {0.5, 1, 1.5, 2, 3}; ghosting
    (0.7 f_t + 0.3 f_{t-1}); glyph interpolation of digit 0 toward another digit, alpha in {0.2, 0.4} (identity kept)
  faults: position jitter of digit 0 by 2 / 4 / 6 / 8 px at frame 9; a frozen frame (frame 9 repeats frame 8); a digit
    swap from frame 9 on; glyph interpolation alpha in {0.6, 0.8} (identity changed); the 8 px jitter and the swap also
    under blur sigma 1.5 (generated samples are blurred).
Reported per condition: ILL and IDN rates (false alarms for appearance-only conditions, detections for faults, minus the
clean rate), DET px, and the sharpness ratio (mean |Laplacian| relative to the clean video). Each condition is cached, so
a native crash loses one condition only. Writes results/s2/h0_metrics.json.
usage: CUDA_VISIBLE_DEVICES=-1 venv python rncm/tools/supervise.py 60 LOG rncm/study2/h0_metrics.py
"""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s2common as C  # noqa: E402
import evalmetrics as E  # noqa: E402

torch.set_grad_enabled(False)
CACHE = os.path.join(C.RUNS2, "h0"); os.makedirs(CACHE, exist_ok=True)
lap = lambda v: (4 * v[..., 1:-1, 1:-1] - v[..., :-2, 1:-1] - v[..., 2:, 1:-1] - v[..., 1:-1, :-2] - v[..., 1:-1, 2:]).abs().mean((1, 2, 3))


def render(pos, glyphs):
    """pos (n, T, 2, 2) drawn (x, y); glyphs (n, 2, 32, 32) or (n, T, 2, 32, 32) -> (n, T, 64, 64), clipped."""
    n, T = pos.shape[:2]
    out = torch.zeros(n, T, 64, 64)
    for t in range(T):
        for d in range(2):
            g = glyphs[:, d] if glyphs.dim() == 4 else glyphs[:, t, d]
            for i in range(n):
                x, y = int(pos[i, t, d, 0]), int(pos[i, t, d, 1])
                out[i, t, y:y + 32, x:x + 32] += g[i]
    return out.clamp(0, 1)


def blur(v, s):
    r = int(3 * s + 0.5)
    k = torch.exp(-torch.arange(-r, r + 1).float() ** 2 / (2 * s * s)); k = k / k.sum()
    n, T = v.shape[:2]
    x = v.reshape(n * T, 1, 64, 64)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))
    return x.view(n, T, 64, 64)


def detect_cpu(frames):
    loc = E.locator().cpu().float()
    f = frames.reshape(-1, 64, 64)
    return torch.cat([loc(f[i:i + 512]).float() for i in range(0, len(f), 512)]).view(len(frames), 10, 2, 2)


def main():
    ev = C.mcal2()
    n = ev.n
    pos = ev.pos[:, 1:].long()                    # frames 5..14
    g = ev.glyphs
    clean = render(pos, g)
    assert torch.allclose(clean, ev.frames[:, 5:].float(), atol=1e-6), "renderer does not reproduce the simulator frames"
    rng = np.random.default_rng(C.splits.seed("mcal2") + 5)
    other = g[torch.from_numpy(rng.permutation(n))][:, 0]
    conds = {"clean": lambda: clean}
    for s in (0.5, 1.0, 1.5, 2.0, 3.0):
        conds[f"blur{s}"] = lambda s=s: blur(clean, s)
    conds["ghost"] = lambda: torch.cat([clean[:, :1], 0.7 * clean[:, 1:] + 0.3 * clean[:, :-1]], 1)
    for al in (0.2, 0.4, 0.6, 0.8):
        def morph(al=al):
            gg = g.clone(); gg[:, 0] = (1 - al) * g[:, 0] + al * other
            return render(pos, gg)
        conds[f"morph{al}"] = morph
    for dpx in (2, 4, 6, 8):
        def jit(dpx=dpx):
            p = pos.clone()
            sgn =torch.where(pos[:, 4, 0, 0] + dpx > 31, -1, 1)
            p[:, 4, 0, 0] = pos[:, 4, 0, 0] + sgn * dpx
            return render(p, g)
        conds[f"jitter{dpx}"] = jit
    conds["freeze"] = lambda: torch.cat([clean[:, :4], clean[:, 3:4], clean[:, 5:]], 1)
    def swap():
        gt = g[:, None].expand(-1, 10, -1, -1, -1).clone()
        gt[:, 4:, 0], gt[:, 4:, 1] = g[:, None, 1], g[:, None, 0]
        return render(pos, gt)
    conds["swap"] = swap
    conds["jitter8_blur1.5"] = lambda: blur(conds["jitter8"](), 1.5)
    conds["swap_blur1.5"] = lambda: blur(swap(), 1.5)
    res = {}
    for name, fn in conds.items():
        p = os.path.join(CACHE, f"{name}.npz")
        if not os.path.exists(p):
            v = fn()
            det = detect_cpu(v)
            sc = C.score_chunked(os.path.join(CACHE, name), det, ev, frames=C.u8(v))
            np.savez(p, sharp=float((lap(v) / lap(clean)).mean()), **{k: sc[k] for k in ("ill", "idn", "det_px", "idn_swap", "idn_lost")})
            C.clear_chunks(os.path.join(CACHE, name))
        z = np.load(p)
        res[name] = dict(sharp=float(z["sharp"]), ill=float(np.nanmean(z["ill"])), idn=float(np.nanmean(z["idn"])),
                         idn_determinable=float(np.mean(~np.isnan(z["idn"]))), det_px=float(np.nanmean(z["det_px"])))
        print(name, json.dumps(res[name]), flush=True)
    base = res["clean"]
    for k, r in res.items():
        r["ill_minus_clean"] = r["ill"] - base["ill"]; r["idn_minus_clean"] = r["idn"] - base["idn"]
    appearance = [k for k in res if k.startswith(("blur", "ghost")) or k in ("morph0.2", "morph0.4")]
    faults_ill = ["jitter8", "freeze", "jitter8_blur1.5"]
    faults_idn = ["swap", "swap_blur1.5", "morph0.8"]
    valid = lambda k: res[k]["sharp"] >= 0.35
    verdict = dict(
        ill_false_alarm_ok={k: res[k]["ill"] <= 0.10 for k in appearance if valid(k)},
        idn_false_alarm_ok={k: res[k]["idn"] <= 0.10 for k in appearance if valid(k) and not k.startswith("morph")},
        ill_detection_ok={k: res[k]["ill"] >= 0.90 for k in faults_ill if valid(k)},
        idn_detection_ok={k: res[k]["idn"] >= 0.90 for k in faults_idn if valid(k)},
        note="criteria fixed in prereg/S2.md section 6: false alarms and misses <= 10% within sharpness ratio >= 0.35; "
             "misses counted for faults > 6 px only; jitter 2/4/6 px reported (below or near the 4.361 px tolerance)")
    json.dump(dict(conditions=res, verdict=verdict, n=n), open(os.path.join(C.RES2, "h0_metrics.json"), "w"), indent=1)
    print(json.dumps(verdict), flush=True)


if __name__ == "__main__":
    main()
