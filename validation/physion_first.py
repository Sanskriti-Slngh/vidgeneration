"""Stage 1 of the everyday-scene check: first available frame of randomly drawn clips whose caption has an opening, pouring or sliding. Model names are not shown or printed."""
import concurrent.futures as cf, io, json, os, re, subprocess, sys, threading
import cv2, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "src")]
from physion_list import KEY, M, archive
OUT = os.path.join(os.path.dirname(HERE), "data", "videos", "physion"); os.makedirs(OUT, exist_ok=True)
if __name__ == "__main__":
    d = pd.DataFrame(json.load(open(os.path.join(M, "physion_meta.json")))); files = {os.path.basename(x)[:-4]: x for x in json.load(open(os.path.join(M, "physion_files.json"))) if x.endswith(".mp4") and "__MACOSX" not in x}; d = d[d.filename.isin(files)]
    part, used = [], set()
    for k, n in (("door", 28), ("drawer", 20), ("slide", 16), ("pour", 20)):
        q = d[d.caption.str.contains(KEY[k], case=False, regex=True) & ~d.filename.isin(used)].drop_duplicates("filename").drop_duplicates("caption").sample(frac=1, random_state=17).head(n).assign(kind=k); used |= set(q.filename); part.append(q)
    q = pd.concat(part).reset_index(drop=True); q["code"] = [f"{r.kind[0].upper() if r.kind != 'drawer' else 'W'}{i:02d}" for i, r in q.iterrows()]; loc = threading.local()

    def get(f):
        p = os.path.join(OUT, f + ".mp4")
        if not os.path.exists(p):
            if not hasattr(loc, "z"): loc.z = archive()
            b = loc.z.read(files[f]); open(p + ".t", "wb").write(b); os.replace(p + ".t", p)
        return p

    with cf.ThreadPoolExecutor(4) as ex:
        q["path"] = list(ex.map(get, q.filename))
    q.to_csv(os.path.join(HERE, "physion_key.csv"), index=False); cells = []
    for _, r in q.iterrows():
        ok, f = cv2.VideoCapture(r.path).read(); h, w = f.shape[:2]; s = min(220 / w, 124 / h); g = cv2.resize(f, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA); c = np.zeros((124, 220, 3), np.uint8); c[:g.shape[0], :g.shape[1]] = g; cv2.putText(c, r.code, (3, 14), 0, .5, (0, 0, 0), 3); cv2.putText(c, r.code, (3, 14), 0, .5, (0, 255, 255), 1); cells.append(c)
    while len(cells) % 8: cells.append(np.zeros_like(cells[0]))
    cv2.imwrite(os.path.join(os.path.dirname(HERE), "figures", "sheets", "physion_first.jpg"), np.vstack([np.hstack(cells[i:i + 8]) for i in range(0, len(cells), 8)]), [1, 90]); print(len(q), q.kind.value_counts().to_dict())
