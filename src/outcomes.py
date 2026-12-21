"""The seven scenes without a single tracked object -> results/outcomes.parquet. Everything is relative to the real clip from the same camera; take 2 is the control."""
import concurrent.futures as cf, functools, os, sys
import cv2, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catalog as c
from prepare import H, W, FPS, load
from track import lab, real_path
cv2.setNumThreads(1)
SC = ["solid-ball-peakaboo", "dominos-with-space", "block-domino", "weight-on-paper", "weight-on-ceramic", "duck-static", "teapot-rotates"]
ROI = {"dominos-with-space": [(.25, .33, .50, .68), (.21, .33, .475, .55), (.22, .27, .42, .52)]}  # the second row, beyond the gap (x0, y0, x1, y1)
box = lambda b: (slice(int(b[1] * H), int(b[3] * H)), slice(int(b[0] * W), int(b[2] * W)))
blur = lambda f: cv2.GaussianBlur(lab(f), (0, 0), 1.5)
hsv = lambda f: cv2.cvtColor(f, cv2.COLOR_BGR2HSV)


def orange(f):
    h = hsv(f); return cv2.morphologyEx(((h[..., 0] < 17) & (h[..., 1] > 165) & (h[..., 2] > 110)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def yellow(f):
    h = hsv(f); return cv2.morphologyEx(((h[..., 0] > 17) & (h[..., 0] < 36) & (h[..., 1] > 150) & (h[..., 2] > 70)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def biggest(m, amin=60):
    n, l, s, cen = cv2.connectedComponentsWithStats(m, connectivity=8); k = [i for i in range(1, n) if s[i, 4] >= amin]
    return sorted([(s[i, 4], cen[i], s[i, :4], l == i) for i in k], key=lambda b: -b[0])


def prep(path, ref0):
    """Align the first frame to the real one; undo overall brightness (kept as a measurement). Same correction for the whole clip except brightness."""
    f = load(path); a, b = cv2.cvtColor(ref0, cv2.COLOR_BGR2GRAY), cv2.cvtColor(f[0], cv2.COLOR_BGR2GRAY); M = np.eye(2, 3, dtype=np.float32)
    try:
        _, M = cv2.findTransformECC(a, b, M, cv2.MOTION_AFFINE, (3, 60, 1e-5), None, 5)
    except cv2.error:
        pass
    g = np.stack([cv2.warpAffine(x, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) for x in f[::3]])  # 10 per second
    edge = np.r_[g[0][:40].reshape(-1, 3), g[0][:, :40].reshape(-1, 3), g[0][:, -40:].reshape(-1, 3)]; gain = []
    for i, x in enumerate(g):
        e = np.r_[x[:40].reshape(-1, 3), x[:, :40].reshape(-1, 3), x[:, -40:].reshape(-1, 3)]; gain.append(np.median((edge + 8.) / (e + 8.)))
    gain = np.array(gain); return g, np.clip(g * gain[:, None, None, None], 0, 255).astype(np.uint8), gain


@functools.lru_cache(maxsize=32)
def real(scene, view):
    r0 = load(real_path(scene, view), 1)[0]; raw, g, _ = prep(real_path(scene, view), r0); return r0, g, blur(g[0]), blur(np.median(g[-5:], 0).astype(np.uint8))


def measure(r):
    sc, v = r["scene"], r["view"]; r0, R, A, Z = real(sc, v); raw, g, gain = prep(r["cache"], r0)
    end = blur(np.median(g[-5:], 0).astype(np.uint8)); d = Z - A; chg = np.linalg.norm(d, axis=2) > 12; o = dict(scene=sc, view=v, model=r["model"], cache=r["cache"])
    if chg.mean() > .002:  # how far the clip ends towards the real ending, where reality changed: 0 = nothing happened, 1 = as in reality
        o["progress"] = float(((end - A)[chg] * d[chg]).sum() / (d[chg] ** 2).sum())
    out = ~cv2.dilate(chg.astype(np.uint8), np.ones((21, 21), np.uint8)).astype(bool); o["extra"] = float((np.linalg.norm(end - A, axis=2) > 12)[out].mean()); o["brightness"] = float(1 / gain[-5:].mean())
    if sc == "dominos-with-space":
        b = box(ROI[sc][c.VIEWS.index(v)]); e = (np.linalg.norm(end - A, axis=2) > 15)[b].mean(1 if False else None); o["beyond_gap"] = float(e)
        s = [(np.linalg.norm(blur(x) - A, axis=2) > 15)[b].mean() for x in g]; o["t_gap"] = next((i / 10 for i, q in enumerate(s) if q > .10), np.nan)
    if sc == "solid-ball-peakaboo":
        B = [biggest(orange(x)) for x in g]; rb = [biggest(orange(x)) for x in R]; ra = np.median([b[0][0] for b in rb[-10:] if b]); E = [b for b in B[-10:]]; big = [[q for q in b if q[0] > .25 * ra] for b in E]
        o["balls"] = int(np.median([len(b) for b in big])); o["ball_area"] = float(np.median([b[0][0] for b in big if b]) / ra) if any(big) else np.nan
        full = lambda Q, a: next((i / 10 for i, b in enumerate(Q) if b and b[0][0] > .8 * a), np.nan); o["t_event"] = full(B, np.median([b[0][0] for b in big if b]) if any(big) else 1e9); o["t_real"] = full(rb, ra)
        o["ball_shift"] = float(np.hypot(*(np.median([b[0][1] for b in big if b], 0) - np.median([b[0][1] for b in rb[-10:] if b], 0))) / np.sqrt(4 * ra / np.pi)) if any(big) else np.nan
    if sc in ("weight-on-ceramic", "duck-static"):
        q0 = biggest(yellow(g[0])); q1 = [biggest(yellow(x)) for x in g[-5:]]; a0 = q0[0]; h0 = a0[2][3]
        o["area"] = float(np.median([q[0][0] if q else 0 for q in q1]) / a0[0]); o["height"] = float(np.median([q[0][2][3] if q else 0 for q in q1]) / h0)
        o["shift"] = float(np.median([np.hypot(*(q[0][1] - a0[1])) if q else 99 for q in q1]) / np.sqrt(4 * a0[0] / np.pi)); o["pieces"] = int(np.median([len(q) for q in q1]))
        col = lambda x, m: np.median(lab(x)[m > 0], 0); o["colour"] = float(np.median([np.linalg.norm((col(x, q[0][3]) - col(g[0], a0[3]))[1:]) if q else 99 for x, q in zip(g[-5:], q1)]))
    if sc == "teapot-rotates":  # which real moment does each generated frame look like?
        pot = np.zeros((H, W), bool); pot[int(.02 * H):int(.75 * H), int(.25 * W):int(.75 * W)] = True
        Rs = np.stack([blur(x)[pot][::5] for x in R]); Gs = np.stack([blur(x)[pot][::5] for x in g]); D = np.stack([np.linalg.norm(Rs - x, axis=2).mean(1) for x in Gs]); j = D.argmin(1)
        o["pot_real_time"] = float(np.median(j[-5:]) / 10); o["pot_mismatch"] = float(np.median(D.min(1)[-15:])); o["pot_order"] = float(np.corrcoef(np.arange(len(j)), j)[0, 1]) if np.ptp(j) else 0.0
    return o


if __name__ == "__main__":
    d = pd.read_parquet(os.path.join(c.META, "clips.parquet")); d = d[d.scene.isin(SC)]
    with cf.ProcessPoolExecutor(5) as ex:
        m = pd.DataFrame(ex.map(measure, [r for _, r in d.iterrows()], chunksize=4))
    m.to_parquet(os.path.join(c.ROOT, "results", "outcomes.parquet")); R = m[m.model.str.startswith("REAL")]; pd.set_option("display.width", 250)
    for s, q in R.groupby("scene", sort=False):
        print(s); print(q.dropna(axis=1, how="all").drop(columns=["scene", "cache"]).round(3).to_string(index=False))
