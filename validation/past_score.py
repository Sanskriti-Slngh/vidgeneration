"""Automatic check: is a clip closer to the real PAST (before the starting frame) than to the real present and future? -> validation/past_score.csv (nothing printed about generated clips)
Only pixels that changed between the real past (0.3 to 1.5 s before) and the starting frame are used. score(t) = (distance to the nearest real present or future frame - distance to the nearest real past frame) / distance between past and start.
Positive = looks like an earlier stage. A clip's value is the highest score held for 0.3 s."""
import concurrent.futures as cf, functools, os, sys
import cv2, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "src")]; cv2.setNumThreads(1)
import catalog as c
from prepare import load
from select_scenes import get
from track import lab
blur = lambda f: cv2.GaussianBlur(lab(f), (0, 0), 1.5)


@functools.lru_cache(maxsize=8)
def timeline(s, v):
    f = load(get(s, v, 1), 80); g = [blur(x) for x in f]; past = g[15:28]; m = np.max([np.linalg.norm(p - g[30], axis=2) for p in past], 0) > 12
    return f[30], m, np.stack([p[m] for p in past]), np.stack([x[m] for x in g[30:]]), np.median([np.linalg.norm(p[m] - g[30][m], axis=1).mean() for p in past])


def score(r):
    f0, m, P, F, D = timeline(r["scene"], r["view"]); f = load(r["small"])[::3]; a, b = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY), cv2.cvtColor(f[0], cv2.COLOR_BGR2GRAY); M = np.eye(2, 3, dtype=np.float32)
    try:
        _, M = cv2.findTransformECC(a, b, M, cv2.MOTION_AFFINE, (3, 60, 1e-5), None, 5)
    except cv2.error:
        pass
    e = np.zeros((360, 640), bool); e[:36] = e[-36:] = True; e[:, :48] = e[:, -48:] = True; out = []
    for x in f:
        g = cv2.warpAffine(x, M, (640, 360), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE); k = np.median((f0[e].astype(np.float32) + 8) / (g[e].astype(np.float32) + 8), 0); q = blur(np.clip(g * k, 0, 255).astype(np.uint8))[m]
        d = lambda R: np.linalg.norm(R - q, axis=2).mean(1).min(); out.append((d(F) - d(P)) / D)
    out = np.array(out); hold = np.min([out[i:len(out) - 2 + i] for i in range(3)], 0); return dict(scene=r["scene"], view=r["view"], model=r["model"], sample=r["sample"], small=r["small"], past=float(hold.max()), when=float(hold.argmax() / 10))


if __name__ == "__main__":
    d = pd.concat([pd.read_parquet(os.path.join(c.META, x)) for x in ("val_clips.parquet", "val_prompt_clips.parquet")]); d = d[~d.scene.str.contains("roll|ball")].sort_values(["scene", "view"])
    with cf.ProcessPoolExecutor(5) as ex:
        pd.DataFrame(ex.map(score, [r for _, r in d.iterrows()], chunksize=8)).to_csv(os.path.join(HERE, "past_score.csv"), index=False)
    print("scored", len(d))
