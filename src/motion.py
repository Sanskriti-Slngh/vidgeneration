"""Motion measurements for the 7 scenes with one moving object -> results/motion.parquet (one row per clip) and results/tracks.npz.
s(t) = progress along the real direction of motion, in object diameters, from the clip's own starting position."""
import concurrent.futures as cf, functools, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catalog as c
from prepare import FPS, load
from track import START, align, detect, follow, lab, real_path, setup

import cv2
cv2.setNumThreads(1)


@functools.lru_cache(maxsize=64)
def reference(scene, view):
    """Direction of the real motion and the downstream mark both real takes pass: 80% of the shorter visible path."""
    S, ends = setup(scene, view), []
    for t in (1, 2):
        f, _ = align(load(real_path(scene, view, t)), S); T = follow(detect(f, S), setup(scene, view, t)["start"], S["diam"])
        ends.append(T[~np.isnan(T[:, 0])][:, :2])
    P = ends[0]; far = P[np.argmax(np.hypot(*(P - P[0]).T))]; u = (far - P[0]) / np.hypot(*(far - P[0]))
    part = .6 if scene == "ball-train" else .8  # its path ends at a collision: stay clear of the contact point
    return dict(u=u, mark=part * min(((e - e[0]) @ u).max() for e in ends) / S["diam"])


def events(s, mark):
    """restart (diameters moved backwards before getting 1 ahead), vanished backwards, time of passing the mark."""
    ahead = np.flatnonzero(s >= 1); first = ahead[0] if len(ahead) else len(s)
    pre = s[:first]; seen = np.flatnonzero(~np.isnan(pre)); back = max(0.0, -np.nanmin(pre)) if len(seen) else 0.0
    gone = False
    for a, b in zip(seen, list(seen[1:]) + [len(pre)]):  # gaps in which the object is out of sight
        if b - a > 3 and pre[a] <= -.3:
            gone = True
    hit = np.flatnonzero(s >= mark)
    return back, gone, (hit[0] / FPS if len(hit) else np.nan)


def measure(r):
    S, R = setup(r["scene"], r["view"]), reference(r["scene"], r["view"])
    f, gain = align(load(r["small"]), S); D = detect(f, S)
    st = setup(r["scene"], r["view"], 2)["start"] if r["model"] == "REAL take 2" else S["start"]
    T = follow(D, st, S["diam"]); p0 = T[0, :2] if not np.isnan(T[0, 0]) else st
    s = (T[:, :2] - p0) @ R["u"] / S["diam"]; back, gone, t = events(s, R["mark"])
    n = np.array([sum(.35 <= b[2] <= 3 for b in d) for d in D]); many = max([k for k in range(6) if np.convolve(n >= k, np.ones(4), "valid").max() >= 4] or [0])
    Lb = lab(S["back"]); still = np.mean([np.median(np.linalg.norm(lab(x) - Lb, axis=2)) for x in f[::15]]); moved = np.mean([(np.linalg.norm(cv2.GaussianBlur(lab(x) - Lb, (0, 0), 2), axis=2) > 15).mean() for x in f[::15]])
    ok = ~np.isnan(T[:, 2])
    return dict(scene=r["scene"], view=r["view"], model=r["model"], sample=r["sample"], small=r["small"], back=back, vanished_back=gone, restart=bool(back >= 1 or gone), t_mark=t, count=many,
                seen0=bool(ok[:3].any()), seen=float(ok.mean()), bg_median=still, bg_changed=moved, gain_range=float(np.ptp(gain))), s, T


def run(d, out):
    d = d[d.scene.isin(START)]
    with cf.ProcessPoolExecutor(6) as ex:
        R = list(ex.map(measure, [r for _, r in d.iterrows()], chunksize=4))
    m = pd.DataFrame([x[0] for x in R]); m.to_parquet(os.path.join(c.ROOT, "results", out + ".parquet"))
    np.savez(os.path.join(c.ROOT, "results", out + "_tracks.npz"), s=np.stack([x[1] for x in R]), T=np.stack([x[2] for x in R])); return m


if __name__ == "__main__":
    d = pd.read_parquet(os.path.join(c.META, "clips.parquet")); d["small"] = d.cache
    m = run(d, "motion"); real = m[m.model.str.startswith("REAL")]
    print(real[["scene", "view", "model", "back", "vanished_back", "t_mark", "count", "seen0", "bg_median", "bg_changed"]].round(3).to_string())
