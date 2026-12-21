"""Revised, visibility-aware measurement (README: "Revised protocol"), on saved arrays only; the VAE is not run.

    python measure_v2.py [--out results_v2]   -> <out>/metrics_v2.json, <out>/summary_v2.md, <out>/<clip>/object_crops_v2.png

Uses the existing colour tracker from measure.py unchanged. What is new: which frames count (VISIBILITY, decided on the
original only), the 12-frame minimum, the timing condition, and errors inside the object region vs the static background.
"""
import argparse, json, os

import cv2
import numpy as np

from measure import CRITERIA, event_frame, lab, object_model, pixel_metrics, track
from visible import object_regions, lab as lab_video

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_FULL = 12          # prospective minimum of fully visible frames for quantitative measurements; shorter sequences: every criterion descriptive
GROW, KEEP_OUT = 2, 8  # px, as in visible.py

# Decided on the ORIGINAL video only, before any reconstruction measurement of these clips was looked at.
VISIBILITY = {
    "fall": dict(full=list(range(49)), partial=[],
                 method="visual inspection of the original (frames 0-4, 6, 8, 12, 24, 48 checked): the ball is in view in every frame; it lands on the cushion "
                        "around frame 2 and stays. The change-from-median rule (visible.py) does not apply: the ball at rest is part of the median, so it "
                        "reported frames 0-3 only and switched to the falling block at frame 2."),
    "duck": dict(full=[0, 1], partial=[2],
                 method="change-from-median rule (visible.py: frames 0-2), checked visually on enlarged frames 0-4 of the original: fully visible in 0 and 1, "
                        "partly hidden by the box rim in 2, inside the box (not visible) from 3 on."),
}


def grow(m, s): return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * s + 1, 2 * s + 1))) > 0


def measure(o, r, meta, V):
    pre = meta["preprocessing"]; sx, sy = meta["seed"]; seed = (sx * pre["scaled_size"][0] - pre["crop_left"], sy * pre["scaled_size"][1])
    M = object_model(o[0], seed)
    vis = sorted(V["full"] + V["partial"]); full = V["full"]
    res = dict(visibility=V, n_full=len(full), n_visible=len(vis), quantitative=len(full) >= MIN_FULL)
    if M is None: res.update(valid=False, why="no object found near the seed in the original's first frame"); return res, None, None, None, None
    To, mo = track(o, M); Tr, mr = track(r, M)
    so, sr = ~np.isnan(To[:, 0]), ~np.isnan(Tr[:, 0])
    fo = [t for t in full if so[t]]
    res.update(object=M, valid=len(fo) >= .8 * len(full) if full else False,
               detections=dict(found_original_in_full=len(fo), found_recon_in_full=int(sum(sr[t] for t in full)),
                               missing_in_recon=[t for t in vis if so[t] and not sr[t]],         # counted against the reconstruction, never dropped
                               missing_in_original=[t for t in vis if not so[t]],                # tracker failure on the original
                               found_outside_visible=[t for t in range(len(o)) if t not in vis and (so[t] or sr[t])]))
    if not res["valid"]: res["why"] = f"the tracker finds the object in {len(fo)} of {len(full)} fully visible frames of the original (80% needed)"
    both = [t for t in full if so[t] and sr[t]]
    if len(both) >= 2:
        e = np.hypot(*(To[both, :2] - Tr[both, :2]).T); b = np.zeros(len(o), bool); b[both] = True; pair = b[:-1] & b[1:]
        step = lambda T: float(np.hypot(*np.diff(T[:, :2], axis=0)[pair].T).sum())
        res.update(frames_compared=both, position_error_px_median=float(np.median(e)), position_error_px_max=float(e.max()),
                   position_error_diameters=float(np.median(e) / M["diameter"]), position_error_px_frame={int(t): round(float(x), 2) for t, x in zip(both, e)},
                   path_length_px_original=step(To), path_length_px_recon=step(Tr), path_length_ratio=step(Tr) / step(To) if step(To) > 0 else None,
                   area_ratio_median=float(np.median(Tr[both, 2] / To[both, 2])))
    inv = ~np.isin(np.arange(len(o)), vis)[:, None]
    eo, er = event_frame(np.where(inv, np.nan, To)), event_frame(np.where(inv, np.nan, Tr))
    timing_ok = eo is not None and sum(t < eo for t in vis) >= 2 and sum(t > eo for t in vis) >= 2
    res.update(event_frame_original=eo, event_frame_recon=er, event_shift_frames=None if eo is None or er is None else er - eo, timing_testable=timing_ok)
    dE = [float(np.linalg.norm(lab(o[t])[mo[t]].mean(0) - lab(r[t])[mo[t]].mean(0))) for t in vis if mo[t] is not None]
    res["colour_shift_deltaE_median"] = float(np.median(dE)) if dE else None

    crit = {}
    for k, (text, test) in CRITERIA.items():
        if not res["valid"]: crit[k] = dict(criterion=text, status="invalid", passed=None, why=res["why"]); continue
        if not res["quantitative"]: crit[k] = dict(criterion=text, status="descriptive", passed=None, why=f"{len(full)} fully visible frames, {MIN_FULL} needed"); continue
        if k == "timing" and not timing_ok: crit[k] = dict(criterion=text, status="not testable", passed=None, why="event not inside the visible frames with 2 on each side"); continue
        try: crit[k] = dict(criterion=text, status="measured", passed=bool(test(res)))
        except (KeyError, TypeError): crit[k] = dict(criterion=text, status="not measurable", passed=None)
    res["criteria"] = crit
    return res, To, Tr, mo, mr


def region_errors(o, r, mo, vis):
    """object region = tracker's outline in the ORIGINAL, grown 2 px; background = pixels never within 8 px of anything that changes in the original"""
    changed, _, _ = object_regions(o)                       # every moving thing in the original (ball, block, ...), from the change rule
    obj = np.zeros(o.shape[:3], bool)
    for t in vis:
        if mo[t] is not None: obj[t] = grow(mo[t], GROW)
    static = ~grow(changed.any(0) | obj.any(0), KEEP_OUT)
    e = np.abs(o.astype(np.float64) - r); dE = np.linalg.norm(lab_video(o) - lab_video(r), axis=-1)
    psnr = lambda x: float(10 * np.log10(255 ** 2 / max((x ** 2).mean(), 1e-12)))
    rows = [dict(frame=t, object_px=int(obj[t].sum()), object_mae=float(e[t][obj[t]].mean()), object_psnr=psnr(e[t][obj[t]]), object_dE=float(dE[t][obj[t]].mean()),
                 background_mae=float(e[t][static].mean()), background_psnr=psnr(e[t][static])) for t in vis if obj[t].any()]
    ob = np.concatenate([e[t][obj[t]] for t in vis if obj[t].any()]); bg = e[:, static]
    return rows, dict(object_mae=float(ob.mean()), object_psnr=psnr(ob), background_mae=float(bg.mean()), background_psnr=psnr(bg), background_px=int(static.sum())), obj


def crops(path, o, r, To, obj, frames, side=48, zoom=3, per_row=4):
    """for each frame: original | reconstruction | |difference| x4 | original + measured region, same window (placed from the original's track)"""
    H, W = o.shape[1:3]; tiles = []; h = side // 2; last = None
    for t in frames:
        c = To[t, :2] if not np.isnan(To[t, 0]) else last
        if c is None: continue
        last = c; x0, y0 = int(min(max(c[0] - h, 0), W - side)), int(min(max(c[1] - h, 0), H - side))
        a, b = o[t, y0:y0 + side, x0:x0 + side], r[t, y0:y0 + side, x0:x0 + side]
        d = cv2.cvtColor(cv2.applyColorMap(np.clip(np.abs(a.astype(int) - b).mean(2) * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        z = lambda x: cv2.resize(x, (side * zoom, side * zoom), interpolation=cv2.INTER_NEAREST)
        m = z(a.copy()); cs, _ = cv2.findContours(z(obj[t, y0:y0 + side, x0:x0 + side].astype(np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(m, cs, -1, (0, 255, 255), 1)
        g = np.full((side * zoom, 3, 3), 255, np.uint8); row = np.hstack([z(a), g, z(b), g, z(d), g, m])
        bar = np.full((18, row.shape[1], 3), 30, np.uint8); cv2.putText(bar, f"frame {t} ({t / 15:.2f} s)", (4, 13), 0, .45, (255, 255, 255), 1)
        tiles.append(np.vstack([bar, row, np.full((6, row.shape[1], 3), 0, np.uint8)]))
    while len(tiles) % per_row: tiles.append(np.zeros_like(tiles[0]))
    sep = np.full((tiles[0].shape[0], 10, 3), 0, np.uint8)
    grid = np.vstack([np.hstack([x for p in tiles[i:i + per_row] for x in (p, sep)][:-1]) for i in range(0, len(tiles), per_row)])
    head = np.zeros((22, grid.shape[1], 3), np.uint8); cv2.putText(head, "each frame: original | reconstruction | |difference| x4 | original + measured region (cyan)", (6, 15), 0, .5, (255, 255, 255), 1)
    cv2.imwrite(path, cv2.cvtColor(np.vstack([head, grid]), cv2.COLOR_RGB2BGR))


def main():
    a = argparse.ArgumentParser(); a.add_argument("--out", default=os.path.join(HERE, "results_v2")); a = a.parse_args()
    R = {}
    for name, V in VISIBILITY.items():
        d = os.path.join(a.out, name)
        if not os.path.exists(os.path.join(d, "meta.json")): continue
        meta = json.load(open(os.path.join(d, "meta.json"))); o, r = np.load(os.path.join(d, "original.npy")), np.load(os.path.join(d, "recon.npy"))
        phys, To, Tr, mo, mr = measure(o, r, meta, V)
        vis = sorted(V["full"] + V["partial"])
        rows, tot, obj = region_errors(o, r, mo, vis)
        crops(os.path.join(d, "object_crops_v2.png"), o, r, To, obj, [t for t in vis if t <= 12] + [t for t in vis if t > 12 and t % 6 == 0])
        R[name] = dict(scene=meta["scene"], property=meta["property"], pixel=pixel_metrics(o, r), physical=phys, region_errors=rows, region_totals=tot,
                       track_original=np.round(To, 2).tolist(), track_recon=np.round(Tr, 2).tolist())
    json.dump(dict(min_full_visible=MIN_FULL, criteria={k: v[0] for k, v in CRITERIA.items()}, clips=R),
              open(os.path.join(a.out, "metrics_v2.json"), "w"), indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))

    f = lambda v, s="{:.2f}": "-" if v is None else s.format(v)
    L = ["# Step 1, revised visibility-aware protocol: remaining clips\n", f"Quantitative criteria need at least {MIN_FULL} fully visible frames (set before these clips were measured); shorter sequences are descriptive only.\n",
         "## Visibility (original only)\n", "| clip | fully visible | partly visible | method |", "|---|---|---|---|"]
    for k, v in R.items():
        V = v["physical"]["visibility"]; L.append(f"| {k} | {len(V['full'])} ({V['full'][0]}-{V['full'][-1]}) | {V['partial'] or '-'} | {V['method']} |")
    L += ["\n## Moving object vs static background\n", "| clip | frames | object MAE | object PSNR dB | background MAE | background PSNR dB | whole-frame PSNR dB |", "|---|---|---|---|---|---|---|"]
    for k, v in R.items():
        t = v["region_totals"]; L.append(f"| {k} | {len(v['region_errors'])} | {t['object_mae']:.2f} | {t['object_psnr']:.1f} | {t['background_mae']:.2f} | {t['background_psnr']:.1f} | {v['pixel']['psnr_mean']:.1f} |")
    L += ["\n## Detections\n", "| clip | tracker valid on original | found in original (fully visible) | found in reconstruction (fully visible) | missing in reconstruction | tracker misses on original |", "|---|---|---|---|---|---|"]
    for k, v in R.items():
        q = v["physical"]; d = q["detections"]
        L.append(f"| {k} | {'yes' if q['valid'] else 'NO: ' + q['why']} | {d['found_original_in_full']} / {q['n_full']} | {d['found_recon_in_full']} / {q['n_full']} | {d['missing_in_recon'] or 'none'} | {d['missing_in_original'] or 'none'} |")
    L += ["\n## Physical property\n", "| clip | position error, median px (diameters) | path length ratio | event frame orig / recon | area ratio | colour shift dE |", "|---|---|---|---|---|---|"]
    for k, v in R.items():
        q = v["physical"]
        L.append(f"| {k}{'' if q['quantitative'] else ' (descriptive)'} | {f(q.get('position_error_px_median'), '{:.1f}')} ({f(q.get('position_error_diameters'))}) | {f(q.get('path_length_ratio'), '{:.3f}')} | "
                 f"{q.get('event_frame_original')} / {q.get('event_frame_recon')} | {f(q.get('area_ratio_median'), '{:.3f}')} | {f(q.get('colour_shift_deltaE_median'), '{:.1f}')} |")
    L += ["\n## Criteria\n", "| clip | " + " | ".join(v[0] for v in CRITERIA.values()) + " |", "|---" * (len(CRITERIA) + 1) + "|"]
    lab_ = {"invalid": "**INVALID**", "descriptive": "descriptive only", "not testable": "not testable", "not measurable": "not measurable"}
    for k, v in R.items():
        c = v["physical"]["criteria"]
        L.append(f"| {k} | " + " | ".join((("pass" if c[n]["passed"] else "**fail**") if c[n]["status"] == "measured" else lab_[c[n]["status"]]) for n in CRITERIA) + " |")
    open(os.path.join(a.out, "summary_v2.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
