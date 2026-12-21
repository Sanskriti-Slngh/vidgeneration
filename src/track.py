"""Follow one object from its known position in the starting frame. Classical, no learning.

Background: the starting frame, with the moving object cut out and filled from the end of the real clip. Object pixels: closer to the object's colour than to the background,
and clearly different from the background. Generated clips are first aligned to the real starting frame and corrected for overall brightness, frame by frame.
"""
import functools, os, sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catalog as c
from prepare import CACHE, H, W, FPS, load

# approximate start of the moving object in the real starting frame (fraction of width, height), per camera: left, center, right
START = {"roll-front-box": [(.40, .40), (.46, .41), (.45, .33)], "roll-behind-box": [(.25, .43), (.22, .42), (.23, .33)], "ball-train": [(.52, .30), (.43, .35), (.36, .35)],
         "ball-rolls-off": [(.66, .54), (.62, .80), (.45, .52)], "ball-and-block-fall": [(.33, .27), (.28, .27), (.20, .27)], "ball-in-sand": [(None, None), (.53, .35), (None, None)],
         "duck-falls-in-box": [(None, None), (.50, .22), (None, None)]}


def lab(f):
    return cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32) * np.array([100 / 255, 1, 1], np.float32)


def blobs(m, amin):
    n, _, s, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    return [(cen[i], s[i, 4], s[i, :4]) for i in range(1, n) if s[i, 4] >= amin]


def real_path(scene, view, take=1):
    return os.path.join(CACHE, scene, f"REAL_take_{take}__{view}__0.mp4")


@functools.lru_cache(maxsize=64)
def setup(scene, view, take=1):
    """From a real clip: starting frame, background, object mask, colour, centre and diameter."""
    f = load(real_path(scene, view, take)); late = np.median(f[90::6], 0).astype(np.uint8); f0 = f[0]
    d = np.linalg.norm(cv2.GaussianBlur(lab(f0), (0, 0), 1) - cv2.GaussianBlur(lab(late), (0, 0), 1), axis=2)
    sx, sy = START[scene][c.VIEWS.index(view)]
    B = blobs(d > 18, 25)
    if sx is None:  # falling scenes: the object is the largest changed region that lies above its later resting place
        cand = [b for b in B if b[0][1] < .62 * H]; cen, area, box = max(cand, key=lambda b: b[1])
    else:
        cen, area, box = min(B, key=lambda b: np.hypot(b[0][0] - sx * W, b[0][1] - sy * H) - 4 * np.sqrt(b[1] / np.pi))
    m = np.zeros((H, W), bool); x, y, w, h = box
    n, l = cv2.connectedComponents((d > 18).astype(np.uint8)); m = l == l[(d * (l > 0))[y:y + h, x:x + w].argmax() // w + y, (d * (l > 0))[y:y + h, x:x + w].argmax() % w + x]
    # the changed region also holds the object's shadow: keep the part whose colour is farthest from a darkened background
    L0, Lb = lab(f0), lab(late); px = L0[m]; bg = Lb[m]
    shadow = np.abs(px[:, 1:] - bg[:, 1:]).sum(1) + np.maximum(0, np.abs(px[:, 0] - bg[:, 0]) - 18)
    core = np.zeros_like(m); core[m] = shadow > np.percentile(shadow, 45)
    core = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    bb = max(blobs(core, 5), key=lambda b: b[1]); cen = np.array(bb[0])
    n, l = cv2.connectedComponents(core.astype(np.uint8)); ys, xs = np.nonzero(l == np.bincount(l[l > 0]).argmax())
    col = np.median(L0[ys, xs], 0)
    back = f0.copy(); big = cv2.dilate(m.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0; back[big] = late[big]
    s = segment(f0, lab(back), col); near = [b for b in blobs(s, 20)]
    b = min(near, key=lambda b: np.hypot(*(b[0] - cen))); diam = 2 * np.sqrt(b[1] / np.pi)
    return dict(f0=f0, back=back, colour=col, start=np.array(b[0]), diam=diam)


def segment(frame, Lback, col, thr=14):
    L = lab(frame); db, do = np.linalg.norm(L - Lback, axis=2), np.linalg.norm(L - col, axis=2)
    m = (db > thr) & (do < db) & (do < 45)
    return cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0


def align(frames, S):
    """Warp a clip so that its first frame matches the real starting frame, and undo overall brightness changes."""
    a, b = cv2.cvtColor(S["f0"], cv2.COLOR_BGR2GRAY), cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    M = np.eye(2, 3, dtype=np.float32)
    try:
        _, M = cv2.findTransformECC(a, b, M, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5), None, 5)
    except cv2.error:
        pass
    ref = S["back"].reshape(-1, 3).astype(np.float32)[::7]; out, gain = [], []
    for f in frames:
        g = cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        k = np.median((ref + 8) / (g.reshape(-1, 3)[::7].astype(np.float32) + 8), 0); gain.append(k.mean())
        out.append(np.clip(g * k, 0, 255).astype(np.uint8))
    return np.stack(out), np.array(gain)


def detect(frames, S):
    """Per frame: object-coloured regions of at least a fifth of the object's size, as (x, y, area / starting area)."""
    Lb, a0 = lab(S["back"]), np.pi * S["diam"] ** 2 / 4
    return [[(b[0][0], b[0][1], b[1] / a0) for b in blobs(segment(f, Lb, S["colour"]), a0 / 5)] for f in frames]


def follow(D, start, diam, reach=3.0):
    """Nearest region to the predicted position, at most `reach` diameters away; keeps looking while the object is hidden. -> (T, 3), NaN when not seen."""
    p, v, lost, out = np.array(start, float), np.zeros(2), 0, []
    for d in D:
        q = min(d, key=lambda b: np.hypot(b[0] - p[0] - v[0], b[1] - p[1] - v[1])) if d else None
        lim = reach * diam * (1 + min(lost, 10) * .35)
        if q is not None and np.hypot(q[0] - p[0] - v[0], q[1] - p[1] - v[1]) <= lim:
            n = np.array(q[:2]); v = .5 * v + .5 * (n - p) / (lost + 1); p, lost = n, 0; out.append(q)
        else:
            lost += 1; p = p + v if lost < 15 else p; out.append((np.nan,) * 3)
    return np.array(out, float)


if __name__ == "__main__":  # overlay of the tracks on the real clips
    rows = []
    for sc in START:
        r = []
        for v in c.VIEWS:
            S = setup(sc, v)
            for t in (1, 2):
                f = load(real_path(sc, v, t)); St = setup(sc, v, t); fa, _ = align(f, S); T = follow(detect(fa, S), St["start"], S["diam"]); im = f[0].copy()
                cv2.circle(im, tuple(int(a) for a in S["start"]), int(S["diam"] / 2), (0, 255, 0), 1)
                ok = ~np.isnan(T[:, 0]); P = T[ok, :2]
                for a, b in zip(P[:-1], P[1:]):
                    cv2.line(im, tuple(a.astype(int)), tuple(b.astype(int)), (0, 0, 255), 2)
                cv2.putText(im, f"{sc} {v} T{t} d={S['diam']:.0f} seen={ok.sum()}", (5, 350), 0, .6, (255, 255, 255), 2); r.append(cv2.resize(im, (330, 186), interpolation=cv2.INTER_AREA))
        rows.append(np.hstack(r))
    cv2.imwrite(os.path.join(c.ROOT, "figures", "sheets", "tracks_real.jpg"), np.vstack(rows), [1, 88])
