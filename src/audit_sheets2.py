"""Anonymous sheets of the domino-gap, crushed-cup, mug and hidden-ball scenes: frames at 0, 1, 2, 3.3 and 4.9 s. Key in results/audit2_key.csv."""
import os, sys
import cv2, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catalog as c
from prepare import load
d = pd.read_parquet(os.path.join(c.META, "clips.parquet")); d = d[~d.model.str.startswith("REAL")]; K = []
for j, s in enumerate(["dominos-with-space", "weight-on-paper", "weight-on-ceramic", "solid-ball-peakaboo"]):
    q = d[d.scene == s].sample(frac=1, random_state=21 + j).reset_index(drop=True); q["code"] = [f"{'DPMH'[j]}{i:02d}" for i in range(len(q))]; K.append(q[["code", "scene", "view", "model", "cache"]]); cells = []
    for _, r in q.iterrows():
        f = load(r.cache); row = np.hstack([cv2.resize(f[int(t * 30)][30:330] if s != "solid-ball-peakaboo" else f[int(t * 30)], (148, 78), interpolation=cv2.INTER_AREA) for t in (0, 1, 2, 3.3, 4.9)]); cv2.putText(row, r.code, (2, 12), 0, .45, (0, 0, 255), 1, cv2.LINE_AA); cells.append(row)
    while len(cells) % 2:
        cells.append(np.zeros_like(cells[0]))
    h = len(cells) // 2; cv2.imwrite(os.path.join(c.ROOT, "figures", "sheets", f"audit_{s}.jpg"), np.hstack([np.vstack(cells[:h]), np.zeros((78 * h, 12, 3), np.uint8), np.vstack(cells[h:])]), [1, 90])
pd.concat(K).to_csv(os.path.join(c.ROOT, "results", "audit2_key.csv"), index=False)
