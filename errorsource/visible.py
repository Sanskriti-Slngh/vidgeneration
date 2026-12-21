"""Where is the moving object visible, and how well is that region reconstructed compared with the static background?
Uses the saved arrays only (no VAE). The object region comes from the ORIGINAL video only.

    python visible.py roll [--out results]   -> <out>/<clip>/visible.json, <out>/<clip>/object_crops.png

Object region in frame t: pixels whose colour differs from the clip's static background by more than THRESHOLD dE,
largest connected region of at least MIN_AREA pixels. Background = per-pixel median over all frames of the original,
which is the empty scene as long as the object covers any pixel in under half the frames (true for an object that
moves through and leaves; checked below by the share of frames each pixel is in the region).
The region includes the object's shadow and anything else that moves with it.
"""
import argparse, json, os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
THRESHOLD, MIN_AREA = 15.0, 40     # dE; pixels (the ball is about 20 px across, about 340 px of area)
GROW, KEEP_OUT = 2, 8              # px: object region grown by 2 px to include its blurred edge; background keeps 8 px away from any object region
CROP, ZOOM = 64, 4                 # crop side in pixels, enlargement


def lab(v):
    """(..., 3) uint8 RGB -> CIE Lab float, L 0..100"""
    s = v.shape; x = cv2.cvtColor(v.reshape(-1, s[-2], 3), cv2.COLOR_RGB2LAB).astype(np.float32).reshape(s)
    return x * np.array([100 / 255, 1, 1], np.float32) - np.array([0, 128, 128], np.float32)


def object_regions(o):
    """-> per-frame mask (bool), per-frame info, background (uint8)"""
    bg = np.median(o, 0).astype(np.uint8); Lb = cv2.GaussianBlur(lab(bg), (0, 0), 1)
    masks, info = [], []
    for t, f in enumerate(o):
        d = np.linalg.norm(cv2.GaussianBlur(lab(f), (0, 0), 1) - Lb, axis=2)
        m = cv2.morphologyEx((d > THRESHOLD).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, l, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        big = [i for i in range(1, n) if st[i, 4] >= MIN_AREA]
        if not big: masks.append(np.zeros(m.shape, bool)); info.append(dict(frame=t, visible=False, max_region_px=int(st[1:, 4].max()) if n > 1 else 0)); continue
        i = max(big, key=lambda i: st[i, 4]); x, y, w, h = st[i, :4]
        edge = x == 0 or y == 0 or x + w == m.shape[1] or y + h == m.shape[0]
        masks.append(l == i); info.append(dict(frame=t, visible=True, area_px=int(st[i, 4]), centre=[float(cen[i, 0]), float(cen[i, 1])], box=[int(x), int(y), int(w), int(h)],
                                               touches_edge=bool(edge), other_regions=len(big) - 1))
    return np.array(masks), info, bg


def region_errors(o, r, masks, vis):
    """error inside the (grown) object region vs the static background, per visible frame"""
    k = lambda s: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * s + 1, 2 * s + 1))
    grown = np.array([cv2.dilate(m.astype(np.uint8), k(GROW)) > 0 for m in masks])
    static = ~(cv2.dilate(masks.any(0).astype(np.uint8), k(KEEP_OUT)) > 0)  # never near the object in any frame
    e = np.abs(o.astype(np.float64) - r)                                     # (T, H, W, 3), 0..255
    psnr = lambda x: float(10 * np.log10(255 ** 2 / max((x ** 2).mean(), 1e-12)))
    dE = np.linalg.norm(lab(o) - lab(r), axis=-1)
    rows = []
    for t in vis:
        ob, st = e[t][grown[t]], e[t][static]
        rows.append(dict(frame=t, object_px=int(grown[t].sum()), object_mae=float(ob.mean()), object_psnr=psnr(ob), object_max=float(ob.max()), object_dE=float(dE[t][grown[t]].mean()),
                         background_mae=float(st.mean()), background_psnr=psnr(st), background_dE=float(dE[t][static].mean())))
    allob = np.concatenate([e[t][grown[t]] for t in vis]) if vis else np.zeros((0, 3))
    allst = e[:, static]
    return rows, dict(object_mae=float(allob.mean()), object_psnr=psnr(allob), background_mae=float(allst.mean()), background_psnr=psnr(allst),
                      background_px_per_frame=int(static.sum()), object_frames=len(vis)), grown


def crops(path, o, r, info, grown, vis):
    """per visible frame, the same window in both videos (placed from the original): original | reconstruction | |difference| x4 | measured region"""
    H, W = o.shape[1:3]; rows = []; h = CROP // 2
    for t in vis:
        cx, cy = (int(round(v)) for v in info[t]["centre"]); x0, y0 = min(max(cx - h, 0), W - CROP), min(max(cy - h, 0), H - CROP)
        a, b = o[t, y0:y0 + CROP, x0:x0 + CROP], r[t, y0:y0 + CROP, x0:x0 + CROP]
        d = np.clip(np.abs(a.astype(int) - b).mean(2) * 4, 0, 255).astype(np.uint8)
        d = cv2.cvtColor(cv2.applyColorMap(d, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        z = lambda x: cv2.resize(x, (CROP * ZOOM, CROP * ZOOM), interpolation=cv2.INTER_NEAREST)
        out = z(a.copy()); cs, _ = cv2.findContours(z(grown[t, y0:y0 + CROP, x0:x0 + CROP].astype(np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, (0, 255, 255), 2)
        tiles = [z(a), z(b), z(d), out]; sep = np.full((CROP * ZOOM, 4, 3), 255, np.uint8)
        row = np.hstack([x for p in tiles for x in (p, sep)][:-1])
        bar = np.full((22, row.shape[1], 3), 30, np.uint8)
        cv2.putText(bar, f"frame {t}  ({t / 15:.2f} s)  window x {x0}-{x0 + CROP}, y {y0}-{y0 + CROP}  region {info[t]['area_px']} px{'  TOUCHES EDGE' if info[t]['touches_edge'] else ''}",
                    (6, 16), 0, .5, (255, 255, 255), 1)
        rows.append(np.vstack([bar, row]))
    head = np.full((26, rows[0].shape[1], 3), 0, np.uint8)
    for i, s in enumerate(["original", "reconstruction", "|difference| x4", "original + measured region"]):
        cv2.putText(head, s, (8 + i * (CROP * ZOOM + 4), 18), 0, .6, (255, 255, 255), 1)
    cv2.imwrite(path, cv2.cvtColor(np.vstack([head, *rows]), cv2.COLOR_RGB2BGR))


def main():
    a = argparse.ArgumentParser(); a.add_argument("clip"); a.add_argument("--out", default=os.path.join(HERE, "results")); a = a.parse_args()
    d = os.path.join(a.out, a.clip); o, r = np.load(os.path.join(d, "original.npy")), np.load(os.path.join(d, "recon.npy"))
    masks, info, bg = object_regions(o)
    vis = [i["frame"] for i in info if i["visible"]]
    occupancy = float(masks.mean(0).max())  # largest share of frames any single pixel is in the object region; must be under 0.5 for the median background
    rows, total, grown = region_errors(o, r, masks, vis)
    if vis: crops(os.path.join(d, "object_crops.png"), o, r, info, grown, vis)
    cv2.imwrite(os.path.join(d, "background_median.png"), cv2.cvtColor(bg, cv2.COLOR_RGB2BGR))
    runs = []  # contiguous visible intervals
    for t in vis:
        if runs and t == runs[-1][1] + 1: runs[-1][1] = t
        else: runs.append([t, t])
    R = dict(settings=dict(threshold_dE=THRESHOLD, min_area_px=MIN_AREA, grow_px=GROW, keep_out_px=KEEP_OUT), visible_frames=vis, visible_intervals=runs,
             partly_visible_frames=[i["frame"] for i in info if i.get("touches_edge")], max_pixel_occupancy=occupancy,
             background_is_valid=occupancy < .5, frames=info, region_errors=rows, region_totals=total)
    json.dump(R, open(os.path.join(d, "visible.json"), "w"), indent=1)

    print(f"visible intervals {runs}; frames touching the edge {R['partly_visible_frames']}; largest per-pixel occupancy {occupancy:.0%} (median background valid: {occupancy < .5})")
    print("\n| frame | time s | region px | centre x, y | edge | object MAE | object PSNR dB | object dE | background MAE | background PSNR dB | background dE |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for i, e in zip([info[t] for t in vis], rows):
        print(f"| {i['frame']} | {i['frame'] / 15:.2f} | {i['area_px']} | {i['centre'][0]:.0f}, {i['centre'][1]:.0f} | {'yes' if i['touches_edge'] else ''} | {e['object_mae']:.2f} | {e['object_psnr']:.1f} | {e['object_dE']:.2f} | "
              f"{e['background_mae']:.2f} | {e['background_psnr']:.1f} | {e['background_dE']:.2f} |")
    t = total; print(f"\nall visible frames: object MAE {t['object_mae']:.2f}, PSNR {t['object_psnr']:.1f} dB; static background (all {len(o)} frames, {t['background_px_per_frame']} px each): MAE {t['background_mae']:.2f}, PSNR {t['background_psnr']:.1f} dB")
    hid = [i for i in info if not i["visible"]]; print(f"not visible: {len(hid)} frames; largest leftover changed region in them {max((i['max_region_px'] for i in hid), default=0)} px")


if __name__ == "__main__":
    main()
