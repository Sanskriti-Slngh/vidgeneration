"""Anonymous contact sheets for labelling by eye. The key (which clip is which) goes to results/audit_key.csv and is not looked at before labelling."""
import os, sys
import numpy as np, pandas as pd, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catalog as c
from prepare import load
from track import START
TS = [0, .13, .27, .4, .6, .85, 1.2, 1.7, 2.4, 3.3, 4.8]
d = pd.read_parquet(os.path.join(c.META, "clips.parquet")); g = d[~d.model.str.startswith("REAL") & d.scene.isin(START)]
k = pd.concat([x.sample(8, random_state=7) for _, x in g.groupby("scene", sort=True)]).sample(frac=1, random_state=11).reset_index(drop=True); k["code"] = [f"A{i:02d}" for i in range(len(k))]
k[["code", "scene", "view", "model", "cache"]].to_csv(os.path.join(c.ROOT, "results", "audit_key.csv"), index=False)
k = k.sort_values(["scene", "code"])
for p in range(0, 56, 14):
    rows = []
    for _, r in k.iloc[p:p + 14].iterrows():
        f = load(r.cache); row = np.hstack([cv2.resize(f[min(149, int(t * 30))], (176, 99), interpolation=cv2.INTER_AREA) for t in TS]); cv2.putText(row, r.code, (3, 14), 0, .5, (0, 255, 255), 1, cv2.LINE_AA); rows.append(row)
    h = np.zeros((14, 176 * len(TS), 3), np.uint8); [cv2.putText(h, f"{t:.2f}s", (i * 176 + 3, 11), 0, .4, (255, 255, 255), 1) for i, t in enumerate(TS)]
    cv2.imwrite(os.path.join(c.ROOT, "figures", "sheets", f"audit{p // 14}.jpg"), np.vstack([h] + rows), [1, 88])
