"""Larger, denser strips for clips marked unclear on the blind sheets (codes only, no model names). zoom.py out.jpg code:t0-t1 ..."""
import os, sys
import cv2, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)

from sheets import CROP, load, put, c
K = pd.read_csv(os.path.join(HERE, f"key_{os.environ.get('SET', 'B2')}.csv")).set_index("code"); rows = []
for a in sys.argv[2:]:
    code, t = a.split(":"); t0, t1 = map(float, t.split("-")); r = K.loc[os.environ.get("SET", "B2") + code]; x0, y0, x1, y1 = CROP[r.scene][c.VIEWS.index(r["view"])]; f = load(r.small); g = []
    for s in np.linspace(t0, t1, 8):
        x = f[min(len(f) - 1, int(round(s * 30)))][int(y0 * 360):int(y1 * 360), int(x0 * 640):int(x1 * 640)]; h = 230 if x.shape[0] > .9 * x.shape[1] else int(230 * x.shape[0] / x.shape[1]); x = cv2.resize(x, (230, int(230 * x.shape[0] / x.shape[1])), interpolation=cv2.INTER_AREA); g.append(put(x, f"{code} {s:.2f}", (0, 255, 255)))
    rows.append(cv2.copyMakeBorder(np.hstack(g), 0, 4, 0, 0, cv2.BORDER_CONSTANT))
cv2.imwrite(sys.argv[1], np.vstack(rows), [1, 88])
