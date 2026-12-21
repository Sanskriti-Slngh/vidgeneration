import os, subprocess
import cv2, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); k = pd.read_csv(os.path.join(HERE, "physion_key.csv")).set_index("code"); C = open(os.path.join(HERE, "physion_pick.txt")).read().split(); T = [0, .3, .6, 1., 1.5, 2., 2.7, 3.5, 4.5]
for p in (0, 1):
    rows = []
    for code in C[14 * p:14 * p + 14]:
        c = cv2.VideoCapture(k.loc[code, "path"]); fps, n = c.get(5), int(c.get(7)); r = []
        for t in T:
            c.set(1, min(n - 1, int(t * fps))); ok, f = c.read(); g = np.zeros((112, 200, 3), np.uint8)
            if ok: h, w = f.shape[:2]; s = min(200 / w, 112 / h); q = cv2.resize(f, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA); g[:q.shape[0], :q.shape[1]] = q
            r.append(g)
        r = np.hstack(r); cv2.putText(r, code, (3, 14), 0, .5, (0, 0, 0), 3); cv2.putText(r, code, (3, 14), 0, .5, (0, 255, 255), 1); rows.append(r)
    cv2.imwrite(os.path.join(os.path.dirname(HERE), "figures", "sheets", f"physion_{p}.jpg"), np.vstack(rows), [1, 88])
