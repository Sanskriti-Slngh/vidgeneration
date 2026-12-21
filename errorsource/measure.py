"""Step 1 measurements: how faithful is the VAE round trip, in pixels and in the physical property each clip shows.

    python measure.py [--out results]    -> <out>/metrics.json, <out>/summary.md, <out>/<clip>/tracks.png

Original and reconstruction are measured the same way. The tracker takes its settings (object colour, threshold, size)
from the original only, so a colour or size change in the reconstruction shows up as an error instead of being tuned away.
"""
import argparse, json, os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------- pixels ----------

def luma(v): return v.astype(np.float32) @ np.array([.299, .587, .114], np.float32)


def psnr(o, r):
    mse = ((o.astype(np.float64) - r) ** 2).mean((1, 2, 3))
    return np.where(mse > 0, 10 * np.log10(255 ** 2 / np.maximum(mse, 1e-12)), 99.0)


def ssim(o, r):
    """per frame, on luma, Gaussian window sigma 1.5 (Wang et al. 2004 constants)"""
    c1, c2, out = (0.01 * 255) ** 2, (0.03 * 255) ** 2, []
    for x, y in zip(luma(o), luma(r)):
        g = lambda i: cv2.GaussianBlur(i, (11, 11), 1.5)
        mx, my = g(x), g(y); vx, vy, cxy = g(x * x) - mx ** 2, g(y * y) - my ** 2, g(x * y) - mx * my
        out.append((((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))).mean())
    return np.array(out)


def pixel_metrics(o, r):
    p, s = psnr(o, r), ssim(o, r)
    # The VAE works causally: frame 0 alone, then chunks of 4 frames per latent frame. Position 1..4 inside a chunk.
    pos = np.array([0] + [(t - 1) % 4 + 1 for t in range(1, len(o))])
    do, dr = np.diff(o.astype(np.float64), axis=0), np.diff(r.astype(np.float64), axis=0)
    lap = lambda v: np.mean([cv2.Laplacian(f, cv2.CV_32F).std() for f in luma(v)])
    return dict(psnr_mean=float(p.mean()), psnr_min=float(p.min()), ssim_mean=float(s.mean()), ssim_min=float(s.min()),
                psnr_by_chunk_position={int(k): float(p[pos == k].mean()) for k in np.unique(pos)},
                temporal_error=float(np.linalg.norm(dr - do) / np.linalg.norm(do)),  # error in frame-to-frame change, relative to the real change
                sharpness_ratio=float(lap(r) / lap(o)), brightness_ratio=float(r.mean() / o.mean()),
                psnr_frame=p.round(3).tolist(), ssim_frame=s.round(5).tolist())


# ---------- the moving object ----------

def lab(frame):
    """uint8 RGB -> CIE Lab with L in 0..100, a and b around 0"""
    return cv2.cvtColor(frame, cv2.COLOR_RGB2LAB).astype(np.float32) * np.array([100 / 255, 1, 1], np.float32) - np.array([0, 128, 128], np.float32)


def components(L, colour, thr, amin):
    m = cv2.morphologyEx((np.linalg.norm(L - colour, axis=2) < thr).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab_img, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    return [(cen[i], st[i, 4], lab_img == i) for i in range(1, n) if st[i, 4] >= amin]


def object_model(frame0, seed, r=12):
    """From the original's first frame: object colour, a colour threshold that separates it from its surroundings, start position and size."""
    L = lab(frame0); x, y = int(round(seed[0])), int(round(seed[1]))
    win = L[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
    border = np.concatenate([win[0], win[-1], win[:, 0], win[:, -1]]); bg = np.median(border, 0)
    d = np.linalg.norm(win - bg, axis=2); colour = np.median(win[d >= np.percentile(d, 70)], 0)
    thr = float(np.clip(.5 * np.linalg.norm(colour - bg), 10, 25))
    comps = components(L, colour, thr, 4)
    if not comps: return None
    cen, area, mask = min(comps, key=lambda c: np.hypot(*(c[0] - (x, y))))
    return dict(colour=colour.tolist(), background=bg.tolist(), threshold=thr, start=cen.tolist(), area=int(area), diameter=float(2 * np.sqrt(area / np.pi)))


def track(video, M, reach=3.0):
    """Nearest object-coloured region to the predicted position. -> (T, 3) x, y, area (NaN when not found), list of masks (None when not found)"""
    p, v, lost, out, masks = np.array(M["start"]), np.zeros(2), 0, [], []
    for f in video:
        c = components(lab(f), np.array(M["colour"], np.float32), M["threshold"], M["area"] / 5)
        q = min(c, key=lambda k: np.hypot(*(k[0] - p - v))) if c else None
        if q is not None and np.hypot(*(q[0] - p - v)) <= reach * M["diameter"] * (1 + .35 * min(lost, 10)):
            v = .5 * v + .5 * (q[0] - p) / (lost + 1); p, lost = q[0], 0; out.append((*q[0], q[1])); masks.append(q[2])
        else:
            lost += 1; p = p + v if lost < 15 else p; out.append((np.nan,) * 3); masks.append(None)
    return np.array(out, float), masks


def event_frame(T):
    """frame of the largest change in velocity (impact, bounce, stop): gaps filled linearly, 3-frame smoothing"""
    t = np.arange(len(T)); ok = ~np.isnan(T[:, 0])
    if ok.sum() < 5: return None
    P = np.stack([np.interp(t, t[ok], T[ok, i]) for i in (0, 1)], 1)
    P = np.stack([np.convolve(np.pad(P[:, i], 1, mode="edge"), np.ones(3) / 3, "valid") for i in (0, 1)], 1)
    return int(np.argmax(np.linalg.norm(np.diff(P, 2, axis=0), axis=1)) + 1)


# Provisional physical-preservation criteria, fixed before any clip is run. Continuous values are reported as well.
CRITERIA = {
    "position": ("median position error <= 0.25 object diameters", lambda q: q["position_error_diameters"] <= .25),
    "path": ("path length within 10%", lambda q: abs(q["path_length_ratio"] - 1) <= .10),
    "timing": ("collision / impact frame within 1 processed frame", lambda q: abs(q["event_shift_frames"]) <= 1),
    "area": ("median area within 20%", lambda q: abs(q["area_ratio_median"] - 1) <= .20),
}
CHECK_FRAMES = (0, 6, 12, 18, 24, 30, 36, 42, 48)  # visual verification frames, fixed in advance


def physical_metrics(o, r, seed_frac, pre, fps):
    sx, sy = seed_frac; seed = (sx * pre["scaled_size"][0] - pre["crop_left"], sy * pre["scaled_size"][1])
    M = object_model(o[0], seed)
    if M is None: return dict(valid=False, why="no object found near the seed in the original's first frame", seed_px=list(seed)), None, None, None, None
    To, mo = track(o, M); Tr, mr = track(r, M)
    so, sr = ~np.isnan(To[:, 0]), ~np.isnan(Tr[:, 0]); both = so & sr
    res = dict(object=M, seed_px=list(seed), frames=len(o), valid=bool(so.mean() >= .8),
               # detections, kept apart from position errors: no frame is dropped without being counted here
               detections=dict(original=int(so.sum()), recon=int(sr.sum()), both=int(both.sum()),
                               missing_in_recon=[int(t) for t in np.nonzero(so & ~sr)[0]],      # object found in the original, not in the reconstruction
                               extra_in_recon=[int(t) for t in np.nonzero(~so & sr)[0]],        # found in the reconstruction only
                               missing_in_both=[int(t) for t in np.nonzero(~so & ~sr)[0]]),
               frames_used_for_errors="position, path and area: only frames where both tracks found the object (count: detections.both)")
    res["detections"]["missing_in_recon_fraction"] = len(res["detections"]["missing_in_recon"]) / max(1, int(so.sum()))
    if not res["valid"]: res["why"] = "the tracker follows the object in under 80% of the original's frames"
    if both.sum() >= 2:
        e = np.hypot(*(To[both, :2] - Tr[both, :2]).T)
        pair = both[:-1] & both[1:]  # consecutive frames found in both, so a missed detection cannot shorten one path only
        step = lambda T: float(np.hypot(*np.diff(T[:, :2], axis=0)[pair].T).sum())
        res.update(position_error_px_median=float(np.median(e)), position_error_px_max=float(e.max()), position_error_px_frame={int(t): float(x) for t, x in zip(np.nonzero(both)[0], e)},
                   position_error_diameters=float(np.median(e) / M["diameter"]), path_length_px_original=step(To), path_length_px_recon=step(Tr),
                   path_length_ratio=step(Tr) / step(To) if step(To) > 0 else None, area_ratio_median=float(np.median(Tr[both, 2] / To[both, 2])))
    eo, er = event_frame(To), event_frame(Tr)
    res.update(event_frame_original=eo, event_frame_recon=er, event_shift_frames=(None if eo is None or er is None else er - eo),
               event_shift_s=(None if eo is None or er is None else (er - eo) / fps))
    # colour inside the original's object mask: is the object still the same colour in the reconstruction? (independent of the tracker)
    dE = [float(np.linalg.norm(lab(o[t])[m].mean(0) - lab(r[t])[m].mean(0))) for t, m in enumerate(mo) if m is not None]
    res["colour_shift_deltaE_median"] = float(np.median(dE)) if dE else None
    crit = {}
    for k, (text, test) in CRITERIA.items():
        if not res["valid"]:  # an invalid measurement can never pass: no test is run at all
            crit[k] = dict(criterion=text, passed=None, status="invalid", why=res["why"]); continue
        try: crit[k] = dict(criterion=text, passed=bool(test(res)), status="measured")
        except (KeyError, TypeError): crit[k] = dict(criterion=text, passed=None, status="not measurable")
    res["criteria"] = crit
    return res, To, Tr, mo, mr


def figure(path, o, r, To, Tr, mo, mr):
    """At each check frame: original | reconstruction | difference. Object outline and centre where the tracker found it, MISSED where not, track so far."""
    rows = []
    for t in CHECK_FRAMES:
        if t >= len(o): continue
        a, b = cv2.cvtColor(o[t], cv2.COLOR_RGB2BGR), cv2.cvtColor(r[t], cv2.COLOR_RGB2BGR)
        diff = cv2.applyColorMap(np.clip(np.abs(o[t].astype(int) - r[t]).mean(2) * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        for img, T, masks, col in ((a, To, mo, (0, 255, 0)), (b, Tr, mr, (255, 0, 255))):
            if T is None: continue
            P = T[:t + 1, :2]; P = P[~np.isnan(P[:, 0])].astype(int)
            if len(P) > 1: cv2.polylines(img, [P.reshape(-1, 1, 2)], False, col, 1)
            if masks[t] is not None:
                cs, _ = cv2.findContours(masks[t].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, cs, -1, (255, 255, 0), 1)
                cv2.drawMarker(img, tuple(T[t, :2].astype(int)), col, cv2.MARKER_CROSS, 8, 1)
            else:
                cv2.putText(img, "MISSED", (4, img.shape[0] - 6), 0, .5, (0, 0, 255), 2)
        cv2.putText(a, f"original t={t}", (4, 14), 0, .45, (255, 255, 255), 1); cv2.putText(b, f"reconstruction t={t}", (4, 14), 0, .45, (255, 255, 255), 1)
        cv2.putText(diff, "|difference| x4", (4, 14), 0, .45, (255, 255, 255), 1); rows.append(np.hstack([a, b, diff]))
    cv2.imwrite(path, np.vstack(rows))


def main():
    a = argparse.ArgumentParser(); a.add_argument("--out", default=os.path.join(HERE, "results")); a = a.parse_args()
    R = {}
    for name in sorted(d for d in os.listdir(a.out) if os.path.exists(os.path.join(a.out, d, "meta.json"))):
        d = os.path.join(a.out, name); meta = json.load(open(os.path.join(d, "meta.json")))
        o, r = np.load(os.path.join(d, "original.npy")), np.load(os.path.join(d, "recon.npy"))
        phys, To, Tr, mo, mr = physical_metrics(o, r, meta["seed"], meta["preprocessing"], meta["preprocessing"]["fps"])
        R[name] = dict(scene=meta["scene"], property=meta["property"], pixel=pixel_metrics(o, r), physical=phys)
        figure(os.path.join(d, "tracks.png"), o, r, To, Tr, mo, mr)
    json.dump(dict(criteria={k: v[0] for k, v in CRITERIA.items()}, check_frames=CHECK_FRAMES, clips=R), open(os.path.join(a.out, "metrics.json"), "w"), indent=1)

    f = lambda v, s="{:.2f}": "-" if v is None else s.format(v)
    L = ["# Step 1: VAE round trip of real Physics-IQ clips\n", "## Pixels\n",
         "| clip | scene | PSNR mean (min) dB | SSIM mean (min) | PSNR by chunk position 0 / 1 / 2 / 3 / 4 | temporal error | sharpness | brightness |", "|---|---|---|---|---|---|---|---|"]
    for k, v in R.items():
        p = v["pixel"]; L.append(f"| {k} | {v['scene']} | {p['psnr_mean']:.1f} ({p['psnr_min']:.1f}) | {p['ssim_mean']:.3f} ({p['ssim_min']:.3f}) | "
                                  + " / ".join(f"{x:.1f}" for x in p["psnr_by_chunk_position"].values()) + f" | {p['temporal_error']:.1%} | {p['sharpness_ratio']:.2f} | {p['brightness_ratio']:.3f} |")
    ok = lambda c: "-" if c is None else "pass" if c else "**fail**"
    L += ["\n## Detections (counted separately; missed frames are never folded into the errors)\n",
          "| clip | tracker valid on original | found in original | found in reconstruction | missing in reconstruction (frames) | only in reconstruction (frames) |", "|---|---|---|---|---|---|"]
    for k, v in R.items():
        q = v["physical"]; d = q.get("detections")
        if d is None: L.append(f"| {k} | NO: {q.get('why', '')} | - | - | - | - |"); continue
        L.append(f"| {k} | {'yes' if q['valid'] else 'NO: ' + q.get('why', '')} | {d['original']} / {q['frames']} | {d['recon']} / {q['frames']} | "
                 f"{len(d['missing_in_recon'])} {d['missing_in_recon'] or ''} | {len(d['extra_in_recon'])} {d['extra_in_recon'] or ''} |")
    L += ["\n## Physical property (tracker set up on the original only; errors over frames found in both)\n",
          "| clip | property | position error, median px (diameters) | path length ratio | event frame orig / recon (shift) | area ratio | colour shift dE |", "|---|---|---|---|---|---|---|"]
    for k, v in R.items():
        q = v["physical"]
        L.append(f"| {k}{'' if q.get('valid') else ' **(INVALID: for inspection only)**'} | {v['property']} | {f(q.get('position_error_px_median'), '{:.1f}')} ({f(q.get('position_error_diameters'))}) | {f(q.get('path_length_ratio'), '{:.3f}')} | "
                 f"{q.get('event_frame_original', '-')} / {q.get('event_frame_recon', '-')} ({q.get('event_shift_frames', '-')}) | {f(q.get('area_ratio_median'), '{:.3f}')} | {f(q.get('colour_shift_deltaE_median'), '{:.1f}')} |")
    L += ["\n## Provisional criteria\n", "| clip | " + " | ".join(v[0] for v in CRITERIA.values()) + " |", "|---" * (len(CRITERIA) + 1) + "|"]
    for k, v in R.items():
        q = v["physical"]; c = q.get("criteria", {}); d = q.get("detections", {})
        nm = f"not measurable (object missing in {len(d.get('missing_in_recon', []))} of {d.get('original', '?')} reconstructed frames)"
        def cell(n):
            s = c.get(n, {})
            if not q.get("valid", False) or s.get("status") == "invalid": return "**INVALID** (no verdict)"
            return nm if s.get("passed") is None else ok(s["passed"])
        L.append(f"| {k} | " + " | ".join(cell(n) for n in CRITERIA) + " |")
    L.append(f"\nCheck <clip>/tracks.png first (frames {', '.join(map(str, CHECK_FRAMES))}): green = track on the original, magenta = on the reconstruction, "
             "cyan = object outline found, MISSED = not found. A wrong object in the original column makes that clip's physical rows meaningless.")
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
