"""Blind labelling sheets, one per scene and camera: real reference on top, then the clips shuffled, names removed. Key -> systematic/key_<set>.csv (not opened before labels are saved)."""
import concurrent.futures as cf, os, sys
import cv2, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [os.path.join(ROOT, "validation"), os.path.join(ROOT, "src")]
import catalog as c
from prepare import load
from select_scenes import get
CROP = {"ball-hits-nothing": [(0, 0, 1, .6), (0, .05, 1, .65), (0, .05, .95, .65)], "two-balls-pass": [(0, 0, 1, .85), (0, .05, 1, .8), (0, .05, 1, .9)], "glass-stays-same": [(.22, 0, .8, 1), (.22, 0, .78, 1), (.3, 0, .9, 1)],
        "magnet-domino": [(.25, .1, .95, .8), (.2, .2, .85, .75), (.12, .1, .8, .75)], "weight-protects-duck": [(.15, 0, 1, .6), (.15, 0, 1, .6), (.1, 0, .95, .65)], "stable-blocks": [(.3, 0, .9, .9), (.25, 0, .85, .9), (.3, 0, .9, .9)],
        "duck-and-dominos": [(.2, .1, .95, .8), (.12, .2, .98, .82), (.2, .15, 1, .85)], "ball-rolls-on-glass": [(0, .1, 1, .9)] * 3, "rolling-reflection": [(0, 0, 1, 1)] * 3,
        "dominos-with-space": [(.15, .08, .97, .70)] * 3, "weight-on-ceramic": [(0, 0, 1, 1)] * 3}
T = {"ball-rolls-on-glass": [0, .1, .2, .4, .7, 1.1, 1.7, 2.5, 3.5, 4.9], "rolling-reflection": [0, .1, .2, .4, .7, 1.1, 1.7, 2.5, 3.5, 4.9]}; T0 = [0, .2, .4, .7, 1.1, 1.6, 2.3, 3.1, 4.0, 4.9]; W = 184


def strip(f, idx, box):
    x0, y0, x1, y1 = box; g = [f[min(len(f) - 1, max(0, i))][int(y0 * 360):int(y1 * 360), int(x0 * 640):int(x1 * 640)] for i in idx]; h = min(130, int(W * g[0].shape[0] / g[0].shape[1])); w = int(h * g[0].shape[1] / g[0].shape[0])
    return np.hstack([cv2.copyMakeBorder(cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA), 0, 2, 0, W - w, cv2.BORDER_CONSTANT) for a in g])


def put(r, t, col):
    cv2.putText(r, t, (2, 13), 0, .45, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(r, t, (2, 13), 0, .45, col, 1, cv2.LINE_AA); return r


def build(d, name, seed):
    K = []
    for j, ((s, v), a) in enumerate(d.groupby(["scene", "view"], sort=False)):
        a = a[(a.model != "REAL take 1") | (j % 2 == 0)].sample(frac=1, random_state=seed + j).reset_index(drop=True); a["code"] = [f"{name}{j:02d}-{i:02d}" for i in range(len(a))]; K.append(a[["code", "scene", "view", "model", "sample", "small"]])
        ts = T.get(s, T0); box = CROP[s][c.VIEWS.index(v)]; rows = [put(strip(load(get(s, v, 1), 80), [30 + int(round(t * 10)) for t in ts], box), f"REAL {s} {v}", (0, 255, 0))]
        with cf.ThreadPoolExecutor(5) as ex:
            rows += [put(strip(f, [int(t * 30) for t in ts], box), code[-5:], (0, 255, 255)) for code, f in zip(a.code, ex.map(load, a.small))]
        hd = np.hstack([put(np.full((16, W, 3), 60, np.uint8), f"{t:.1f} s", (255, 255, 255)) for t in ts]); cv2.imwrite(os.path.join(ROOT, "figures", "sheets", "sys", f"{name}{j:02d}.jpg"), np.vstack([hd] + rows), [1, 88])
    pd.concat(K).to_csv(os.path.join(HERE, f"key_{name}.csv"), index=False); print(name, "sheets", len(K), "clips", sum(map(len, K)))


if __name__ == "__main__":
    for k in sys.argv[1:]:
        build(pd.read_parquet(os.path.join(c.META, f"sys_{k}.parquet")).sort_values(["scene", "view"]), k, {"A3": 500, "B2": 700, "B2w": 900}[k])
