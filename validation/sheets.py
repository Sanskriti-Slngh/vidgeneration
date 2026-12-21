"""Anonymous labelling sheets: per scene, the real timeline on top, then all clips (12 models, Cosmos prompt variants, hidden real controls) shuffled. Key: validation/key.csv"""
import concurrent.futures as cf, os, sys
import cv2, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "src")]
import catalog as c
from fetch import FAM
from prepare import load
from select_scenes import get
T = [0, .1, .2, .4, .6, .9, 1.4, 2.2, 3.3, 4.9]; P = [-1.5, -1.0, -.5, -.3, 0, .3, .6, 1.0, 2.0, 4.0]
CROP = {"block-domino": (.12, .25, .98, .95), "dominos-with-space": (.15, .08, .97, .70), "fill-glass-red-drink": (.22, .0, .82, 1.), "liquid-overfill": (.20, .0, .90, 1.), "cut-orange": (.28, .0, .78, .80), "cut-paper": (.0, .0, 1., .80), "potato-in-water": (.30, .0, .75, 1.),
        "domino-in-juice": (.28, .0, .78, .90), "silk-cover": (.0, .0, 1., 1.), "siphon": (.2, .0, .92, .95)}
W = 180


def strip(f, idx, s):
    x0, y0, x1, y1 = CROP[s]; g = [f[min(len(f) - 1, max(0, i))][int(y0 * 360):int(y1 * 360), int(x0 * 640):int(x1 * 640)] for i in idx]; h = min(120, int(W * g[0].shape[0] / g[0].shape[1])); w = int(h * g[0].shape[1] / g[0].shape[0])
    return np.hstack([cv2.copyMakeBorder(cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA), 0, 0, 0, W - w, cv2.BORDER_CONSTANT) for a in g])


def put(r, t, col):
    cv2.putText(r, t, (2, 13), 0, .45, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(r, t, (2, 13), 0, .45, col, 1, cv2.LINE_AA); return r


if __name__ == "__main__":
    d = pd.read_parquet(os.path.join(c.META, "val_clips.parquet")); q = pd.read_parquet(os.path.join(c.META, "val_prompt_clips.parquet")); K = []
    for j, s in enumerate(FAM):
        a = d[(d.scene == s) & (d["view"] == "center")]; a = a[(a.model != "REAL take 1") | (j % 2 == 0)]; k = pd.concat([a, q[q.scene == s]]).sample(frac=1, random_state=100 + j).reset_index(drop=True); k["code"] = [f"{chr(65 + j)}{i:02d}" for i in range(len(k))]; K.append(k[["code", "scene", "model", "sample", "small"]])
        R = load(get(s, "center", 1), 80); rows = [put(strip(R, [30 + int(round(t * 10)) for t in P], s), "REAL " + s, (0, 255, 0))]
        with cf.ThreadPoolExecutor(4) as ex:
            rows += [put(strip(f, [int(t * 30) for t in T], s), code, (0, 255, 255)) for code, f in zip(k.code, ex.map(load, k.small))]
        hd = lambda ts: np.hstack([put(np.full((16, W, 3), 60, np.uint8), f"{t:+.1f} s" if ts is P else f"{t:.1f} s", (255, 255, 255)) for t in ts]); cv2.imwrite(os.path.join(c.ROOT, "figures", "sheets", f"val_{j}_{s}.jpg"), np.vstack([hd(P), rows[0], hd(T)] + rows[1:]), [1, 88])
    pd.concat(K).to_csv(os.path.join(HERE, "key.csv"), index=False); print("sheets", len(K), "clips", sum(map(len, K)))
