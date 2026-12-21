"""Larger, denser views of undecided clips (still anonymous). usage: zoom.py out.jpg CODE ..."""
import os, sys
import cv2, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "src")]
import catalog as c
from prepare import load
from sheets import CROP, put
T = [0, .07, .13, .2, .3, .4, .5, .7, .9, 1.2, 1.6, 2.2]; k = pd.read_csv(os.path.join(HERE, "key.csv")).set_index("code"); rows = []; seen = set()
for code in sys.argv[2:]:
    s, p = k.loc[code, "scene"], k.loc[code, "small"]; x0, y0, x1, y1 = CROP[s]; cut = lambda a: cv2.resize(a[int(y0 * 360):int(y1 * 360), int(x0 * 640):int(x1 * 640)], (150, int(150 * (y1 - y0) * 360 / ((x1 - x0) * 640))), interpolation=cv2.INTER_AREA)
    if s not in seen:
        seen.add(s); r = load(os.path.join(c.ROOT, "data", "cache", s, "REAL_take_1__center__0.mp4"), 1)[0]; rows.append(put(np.hstack([cut(r)] + [np.zeros_like(cut(r))] * (len(T) - 1)), "given image", (0, 255, 0)))
    f = load(p); rows.append(put(np.hstack([cut(f[int(round(t * 30))]) for t in T]), code, (0, 255, 255)))
h = np.hstack([put(np.full((16, 150, 3), 60, np.uint8), f"{t:.2f} s", (255, 255, 255)) for t in T]); cv2.imwrite(sys.argv[1], np.vstack([h] + rows), [1, 90])
