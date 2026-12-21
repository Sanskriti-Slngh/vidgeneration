"""Which clips exist and where. One row per clip: scenario, view, who made it, sample number, url, local path.

Generated: Rapidata v2 (one sample for each of the 3 camera views) and v1 (4 samples, one view). Real: Physics-IQ, both takes, the 5 s after the switch frame.
"""
import json, os, subprocess, concurrent.futures as cf
import pandas as pd, yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); META = os.path.join(ROOT, "data", "meta"); VID = os.path.join(ROOT, "data", "videos")
BUCKET = "https://storage.googleapis.com/physics-iq-benchmark/"
VIEWS = ("left", "center", "right")


def scenes():
    return {s["scene"]: s for s in yaml.safe_load(open(os.path.join(META, "physiq_data.yaml")))["scenes"]}


def generated():
    d = pd.read_parquet(os.path.join(META, "videos.parquet")); d = d[(d.bench == "v2") & (d.model != "Real footage (Physics-IQ)")].copy()
    t = d.tags.str.split("|", expand=True)
    d["category"], d["view"], d["scene"], d["take"] = t[0], t[1], t[2], t[3]
    d["sample"] = d.groupby(["model", "scene", "view"]).cumcount()
    return d[["scene", "view", "category", "model", "sample", "url"]].reset_index(drop=True)


def real(names, fps=30):
    """The 5 s after the switch frame, at the recording's own rate."""
    out = []
    for n in names:
        for t in scenes()[n]["takes"]:
            for v in VIEWS:
                i, k = t[v], t["take"]
                out.append(dict(scene=n, view=v, model=f"REAL take {k}", sample=0, id=i,
                                url=f"{BUCKET}split-videos/testing/{fps}FPS/{i:04d}_testing-videos_{fps}FPS_perspective-{v}_take-{k}_trimmed-{n}.mp4"))
    return pd.DataFrame(out)


def path(r):
    return os.path.join(VID, r.scene, f"{r['model'].replace(' ', '_')}__{r['view']}__{r['sample']}.mp4")


def fetch(df, workers=6):
    df = df.copy(); df["path"] = [path(r) for _, r in df.iterrows()]

    def one(r):
        if os.path.exists(r.path):
            return None
        os.makedirs(os.path.dirname(r.path), exist_ok=True)
        p = subprocess.run(["curl", "-sSfL", "--retry", "5", "--retry-all-errors", "--connect-timeout", "20", "-o", r.path + ".tmp", r.url.replace(" ", "%20")], capture_output=True, text=True)
        if p.returncode:
            return r.url + " " + p.stderr.strip()[:120]
        os.replace(r.path + ".tmp", r.path)

    with cf.ThreadPoolExecutor(workers) as ex:
        bad = [e for e in ex.map(one, [r for _, r in df.iterrows()]) if e]
    return df, bad
