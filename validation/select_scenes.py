"""Scene selection from real recordings only (rules 1 and 2 of the preregistration). -> validation/scene_scores.csv. Full 8 s recordings: the starting frame is at 3 s."""
import concurrent.futures as cf, os, subprocess, sys
import cv2, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src")); cv2.setNumThreads(1)
import catalog as c
from prepare import load
from track import lab
REAL = os.path.join(c.ROOT, "data", "real_full"); FPS = 10
BALL = {"ball", "balls", "roll", "rolling", "smiley", "peakaboo"}  # scenarios with a rolling, falling, hidden or rotating ball


def get(scene, view, take):
    """The whole real recording, 640 x 360, 10 frames a second: 30 frames before the starting frame, 50 from it on."""
    i = next(t for t in c.scenes()[scene]["takes"] if t["take"] == take)[view]; out = os.path.join(REAL, f"{scene}__{view}__{take}.mp4")
    if not os.path.exists(out):
        os.makedirs(REAL, exist_ok=True); raw = out + ".raw.mp4"; u = f"{c.BUCKET}full-videos/take-{take}/30FPS/{i:04d}_full-videos_30FPS_perspective-{view}_take-{take}_trimmed-{scene}.mp4"
        subprocess.run(["curl", "-sSfL", "--retry", "6", "--retry-all-errors", "-o", raw, u], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-i", raw, "-an", "-vf", f"fps={FPS},scale=640:360:flags=area", "-c:v", "libx264", "-preset", "veryfast", "-crf", "8", "-pix_fmt", "yuv444p", out + ".t.mp4"], check=True); os.remove(raw); os.replace(out + ".t.mp4", out)
    return out


def score(a):
    scene, view, take = a
    try:
        f = load(get(*a), 80)
    except subprocess.CalledProcessError as e:
        return dict(scene=scene, view=view, take=take, error=str(e)[:80])
    g = [cv2.GaussianBlur(lab(x), (0, 0), 1.5) for x in f]; now = g[30]; best = dict(progress=0., back=1., ago=np.nan)
    for k in range(3, 16):  # 0.3 to 1.5 s before
        past = g[30 - k]; m = np.linalg.norm(past - now, axis=2) > 12; p = m.mean()
        if p > best["progress"]:
            D = np.linalg.norm(past - now, axis=2)[m].mean(); best = dict(progress=float(p), back=float(min(np.linalg.norm(past - x, axis=2)[m].mean() for x in g[30:]) / D), ago=k / 10)
    return dict(scene=scene, view=view, take=take, **best)


if __name__ == "__main__":
    S = [s for s in c.scenes() if not BALL & set(s.split("-"))]; print(len(S), "scenarios without a ball", flush=True)
    with cf.ThreadPoolExecutor(6) as ex:
        R = pd.DataFrame(ex.map(score, [(s, v, t) for s in S for v in ("center",) for t in (1, 2)]))
    R.to_csv(os.path.join(HERE, "scene_scores.csv"), index=False); print(R[R.get("error").notna()] if "error" in R else "")
    w = R.groupby("scene").agg(progress=("progress", "min"), back=("back", "min"), ago=("ago", "max")); w["category"] = [c.scenes()[s]["category"] for s in w.index]; w["passes"] = (w.progress >= .001) & (w.back >= .6); print(w.sort_values("progress", ascending=False).round(4).to_string())
