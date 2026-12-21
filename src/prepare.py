"""Download the selected clips and bring them to one format: 640 x 360, 30 fps, 5 s -> data/cache/<scene>/<clip>.mp4."""
import json, os, subprocess, sys
import concurrent.futures as cf
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catalog as c

W, H, FPS, N = 640, 360, 30, 150
SCENES = ["roll-front-box", "roll-behind-box", "ball-train", "ball-rolls-off", "ball-and-block-fall", "ball-in-sand", "duck-falls-in-box", "solid-ball-peakaboo", "dominos-with-space", "block-domino", "weight-on-paper",
          "weight-on-ceramic", "duck-static", "teapot-rotates"]
CACHE = os.path.join(c.ROOT, "data", "cache")


def small(row):
    """A 640 x 360, 30 fps copy at near-lossless quality (about 1 MB); frames are decoded from it when needed."""
    out = os.path.join(CACHE, row["scene"], os.path.basename(row["path"]))
    if not os.path.exists(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-i", row["path"], "-an", "-vf", f"fps={FPS},scale={W}:{H}:flags=area", "-frames:v", str(N), "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "8", "-pix_fmt", "yuv444p", out + ".tmp.mp4"], check=True); os.replace(out + ".tmp.mp4", out)
    return out


def load(path, n=N):
    """(frames, 360, 640, 3) uint8 BGR"""
    p = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", path, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True)
    return np.frombuffer(p.stdout, np.uint8).reshape(-1, H, W, 3)[:n]


def main():
    M = list(json.load(open(os.path.join(c.META, "models.json"))))
    g = c.generated(); g = g[g.scene.isin(SCENES) & g.model.isin(M)]
    import pandas as pd
    d = pd.concat([c.real(SCENES), g], ignore_index=True); d, bad = c.fetch(d)
    print("clips", len(d), "missing", bad); d = d[[os.path.exists(p) for p in d.path]].copy()
    with cf.ThreadPoolExecutor(4) as ex:
        d["cache"] = list(ex.map(small, [r for _, r in d.iterrows()]))
    d["frames"] = [len(load(p)) for p in d.cache]
    d.to_parquet(os.path.join(c.META, "clips.parquet")); print(d.groupby(d.model.str.startswith("REAL")).size().to_dict(), "frames", d.frames.describe()[["min", "max"]].to_dict())
    print("per model:", d.groupby("model").size().to_dict())


if __name__ == "__main__":
    main()
